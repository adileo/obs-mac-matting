// obs-mac-matting — AI background matting for OBS Studio on macOS (Apple Silicon).
// Copyright (C) 2026 adileo
//
// Derived from obs-ai-matting, Copyright (C) 2026 ale200x
// (https://github.com/ale200x/obs-ai-matting): same RVM model, same auto light match.
//
// This program is free software; you can redistribute it and/or modify it under the
// terms of the GNU General Public License version 2 as published by the Free Software
// Foundation. See the LICENSE file. Distributed WITHOUT ANY WARRANTY.
//
// Pipeline (render thread does no full-resolution CPU work):
//   camera -> ring texture (GPU, full res) -> downscale to matte size -> stage -> worker
//   worker: RVM on CoreML (Neural Engine / GPU) or CPU -> 8-bit matte + subject colour
//   render: matte texture + the ring texture of the SAME frame -> shader composite
#include <obs-module.h>
#include <graphics/graphics.h>
#include <graphics/vec2.h>
#include <graphics/vec3.h>
#include <util/platform.h>
#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <spawn.h>
#include <thread>
#include <unordered_map>
#include <vector>

extern char **environ;

OBS_DECLARE_MODULE()
OBS_MODULE_USE_DEFAULT_LOCALE("obs-mac-matting", "en-US")

#define LOG_TAG "[obs-mac-matting] "
#define mlog(level, fmt, ...) blog(level, LOG_TAG fmt, ##__VA_ARGS__)

// ---------------------------------------------------------------------------
// constants / settings enums

enum { MODE_TRANSPARENT = 0, MODE_BLUR = 1 };
enum { DEV_ANE = 0, DEV_GPU = 1, DEV_CPU = 2 };
// values are stored in scene files: never renumber
enum { MODEL_RESNET50 = 0, MODEL_MOBILENET = 1, MODEL_CUSTOM = 2, MODEL_BGM = 3 };
enum { ENGINE_RVM = 0, ENGINE_BGM = 1, ENGINE_BGM_SPLIT = 2 };

static constexpr int RING = 4;                 // full-res frame slots (see pick_slot)
static constexpr int BG_W = 64, BG_H = 36;     // background sample size (auto light match)

struct model_info {
	const char *file;
	const char *url;
	const char *file2 = nullptr;  // second part (BGMv2 refiner)
	const char *url2 = nullptr;
};
static const model_info MODEL_FILES[3] = {
	// Robust Video Matting (GPL-3.0), automatic
	{"rvm_resnet50_fp32.onnx",
	 "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_resnet50_fp32.onnx"},
	{"rvm_mobilenetv3_fp32.onnx",
	 "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx"},
	// Background Matting V2 (MIT), needs a photo of the empty scene. The official
	// onnx_mobilenetv2_hd.onnx split in two by tools/split_bgm.py: the base network runs on
	// the Neural Engine, the data-dependent refiner on the CPU.
	{"bgmv2_mobilenetv2_hd_base.onnx",
	 "https://github.com/adileo/obs-mac-matting/releases/download/models-v1/bgmv2_mobilenetv2_hd_base.onnx",
	 "bgmv2_mobilenetv2_hd_refine.onnx",
	 "https://github.com/adileo/obs-mac-matting/releases/download/models-v1/bgmv2_mobilenetv2_hd_refine.onnx"},
};

static const model_info &model_file(int choice)
{
	switch (choice) {
	case MODEL_MOBILENET: return MODEL_FILES[1];
	case MODEL_BGM: return MODEL_FILES[2];
	default: return MODEL_FILES[0];
	}
}

static const char *device_name(int d)
{
	switch (d) {
	case DEV_ANE: return "CoreML (Neural Engine)";
	case DEV_GPU: return "CoreML (GPU)";
	default: return "CPU";
	}
}

// ---------------------------------------------------------------------------
// paths

static std::string home_dir()
{
	const char *h = getenv("HOME");
	return h ? h : "";
}

static std::string models_dir()
{
	return home_dir() + "/Library/Application Support/obs-mac-matting/models";
}

static bool file_exists(const std::string &p)
{
	struct stat st;
	return !p.empty() && stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

// model choice -> path on disk (may not exist yet)
static std::string resolve_model_path(int choice, const char *custom)
{
	if (const char *env = getenv("OBS_MAC_MATTING_MODEL"))
		if (*env && file_exists(env)) return env;
	if (choice == MODEL_CUSTOM) return custom ? custom : "";
	const model_info &m = model_file(choice);
	std::string p = models_dir() + "/" + m.file;
	if (file_exists(p)) return p;
	// obs-ai-matting's file name, if the user already downloaded it that way
	if (choice == MODEL_RESNET50) {
		std::string alt = models_dir() + "/rvm_resnet50.onnx";
		if (file_exists(alt)) return alt;
	}
	// BGMv2: the unsplit official model still works (CPU only)
	if (choice == MODEL_BGM) {
		std::string full = models_dir() + "/onnx_mobilenetv2_hd.onnx";
		if (file_exists(full) && !file_exists(models_dir() + "/" + m.file2)) return full;
	}
	return p;
}

// photo of the empty scene for BGMv2, one per camera source
static std::string plate_path(obs_source_t *camera)
{
	const char *uuid = camera ? obs_source_get_uuid(camera) : nullptr;
	if (!uuid || !*uuid) return "";
	return home_dir() + "/Library/Application Support/obs-mac-matting/plates/" + uuid + ".plate";
}

// CoreML compiles the ONNX graph on first load; caching the compiled model makes the next
// OBS start fast. ONNX Runtime does not notice a replaced model file, so size+mtime are
// part of the directory name.
static std::string coreml_cache_dir(const std::string &model, int device)
{
	struct stat st = {};
	stat(model.c_str(), &st);
	std::string base = model.substr(model.find_last_of('/') + 1);
	std::string dir = home_dir() + "/Library/Caches/obs-mac-matting/coreml/" + base + "-" +
			  std::to_string((long long)st.st_size) + "-" + std::to_string((long long)st.st_mtime) +
			  (device == DEV_GPU ? "-gpu" : "-ane");
	os_mkdirs(dir.c_str());
	return dir;
}

// ---------------------------------------------------------------------------
// filter state

struct job_t {
	std::vector<uint8_t> bgra;  // matte-size frame, raw (the worker applies brightness/gamma)
	int w = 0, h = 0;
	int cam_w = 0, cam_h = 0;   // camera resolution (to validate the BGMv2 plate)
	int slot = -1;
	uint64_t ts = 0;
};

struct result_t {
	std::vector<uint8_t> alpha;  // w*h, 8-bit matte
	int w = 0, h = 0;
	int slot = -1;
	uint64_t ts = 0;
	float fg_mean[3] = {0, 0, 0};  // subject mean colour, BGR 0..1, alpha weighted
	bool fg_valid = false;
};

// RVM recurrent state (depends on the spatial size and downsample ratio)
struct rvm_state {
	std::vector<Ort::Value> rec;
	int w = 0, h = 0, ratio = 0;
};

// Background plate (BGMv2): full camera resolution, BGRA, averaged over a few frames.
struct plate_t {
	std::vector<uint8_t> bgra;
	int w = 0, h = 0;
	uint64_t gen = 0;  // bumped on every new capture
};

static constexpr int PLATE_FRAMES = 12;
static constexpr uint64_t CAPTURE_DELAY_NS = 5000000000ULL;

struct mm_filter {
	obs_source_t *context = nullptr;

	// ---- graphics (render thread only) ----
	gs_effect_t *effect = nullptr;
	gs_eparam_t *p_image = nullptr, *p_alpha = nullptr, *p_blur = nullptr;
	gs_eparam_t *p_gain = nullptr, *p_gamma = nullptr, *p_auto = nullptr;
	gs_eparam_t *p_texel = nullptr, *p_spread = nullptr;
	gs_texrender_t *ring[RING] = {};
	gs_texrender_t *small_tr = nullptr;
	gs_stagesurf_t *small_stage = nullptr;
	int small_w = 0, small_h = 0;
	gs_texture_t *alpha_tex = nullptr;
	int alpha_w = 0, alpha_h = 0;
	gs_texrender_t *blur_a = nullptr, *blur_b = nullptr;
	gs_texrender_t *bg_tr = nullptr;
	gs_stagesurf_t *bg_stage = nullptr;
	int shown_slot = -1;           // slot whose matte is in alpha_tex
	uint32_t frame_idx = 0;
	bool rendering_bg = false;     // re-entrancy guard (background scene contains us)
	bool new_tick = true;          // set once per video frame by video_tick
	int latest_slot = -1;          // newest camera frame (shown while there is no matte)
	// background capture (render thread)
	std::vector<uint32_t> cap_sum;
	int cap_frames = 0, cap_w = 0, cap_h = 0;
	gs_stagesurf_t *cap_stage = nullptr;
	int countdown_shown = -1;

	// ---- settings (written by update, read anywhere) ----
	std::atomic<int> mode{MODE_TRANSPARENT};
	std::atomic<double> blur{22.0};
	std::atomic<double> gain{1.0};
	std::atomic<double> gamma{1.0};
	std::atomic<double> alpha_gamma{0.75};
	std::atomic<int> matte_long{512};
	std::atomic<int> coarse_size{256};     // RVM internal (downsampled) long side, px
	std::atomic<bool> auto_match{false};
	std::atomic<double> match_strength{0.7};
	std::atomic<int> model_choice{MODEL_RESNET50};
	std::atomic<uint64_t> capture_at{0};   // capture deadline (ns), 0 = none

	// ---- worker ----
	std::thread worker;
	std::mutex in_mtx;
	std::condition_variable in_cv;
	job_t job;
	bool has_job = false;
	int processing_slot = -1;
	bool stop = false;
	std::string cfg_model;          // requested model path / device (in_mtx)
	int cfg_device = DEV_ANE;
	uint64_t cfg_gen = 0;           // bumped on every change -> worker reloads

	// worker-only
	std::unique_ptr<Ort::Env> env;
	std::unique_ptr<Ort::Session> session;
	Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
	rvm_state rvm;                        // main RVM engine
	int active_device = DEV_CPU;

	int engine = ENGINE_RVM;
	std::unique_ptr<Ort::Session> refine;  // BGMv2 refiner (split model), CPU
	std::atomic<bool> session_ok{false};  // readable from the UI thread
	uint8_t lut[256];
	double lut_gain = -1, lut_gamma = -1;
	std::vector<float> plate_f;           // plate resized to the matte size, planar RGB, graded
	int plate_fw = 0, plate_fh = 0;
	uint64_t plate_fgen = 0;
	double plate_fgain = -1, plate_fgamma = -1;
	bool plate_missing_reported = false;

	// ---- background plate (BGMv2) ----
	std::mutex plate_mtx;
	plate_t plate;
	std::string plate_file;               // where it is saved (known once the filter has a parent)
	bool plate_load_tried = false;

	// ---- worker -> render ----
	std::mutex out_mtx;
	result_t result;
	bool result_new = false;

	// ---- status for the properties panel ----
	std::mutex status_mtx;
	std::string status;
	std::atomic<double> infer_ms{0};
	std::atomic<bool> downloading{false};

	// ---- stats (OBS_MAC_MATTING_STATS=1) ----
	bool stats_on = false;
	uint64_t st_last = 0, st_age_ns = 0, st_infer_ns = 0;
	uint32_t st_frames = 0, st_results = 0, st_infer_n = 0;

	// ---- auto light match ----
	std::mutex bg_mtx;               // bg_name + bg_weak (UI <-> render)
	std::string bg_name;
	obs_weak_source_t *bg_weak = nullptr;
	int bg_retry = 0;
	int bg_miss = 0;
	float bg_mean[3] = {0, 0, 0};    // BGR 0..1 (render thread)
	bool bg_valid = false;
	float auto_gain[3] = {1, 1, 1};  // BGR, EMA-smoothed (render thread)
	float fg_mean[3] = {0, 0, 0};
	bool fg_valid = false;
};

static void set_status(mm_filter *f, const std::string &s)
{
	std::lock_guard<std::mutex> lk(f->status_mtx);
	f->status = s;
}

// ---------------------------------------------------------------------------
// ONNX Runtime (worker thread only)

static void reset_states(mm_filter *f, rvm_state &st)
{
	static float zero = 0.f;
	st.rec.clear();
	for (int i = 0; i < 4; i++) {
		int64_t shp[4] = {1, 1, 1, 1};
		st.rec.push_back(Ort::Value::CreateTensor<float>(f->mem, &zero, 1, shp, 4));
	}
	st.w = st.h = st.ratio = 0;
}

static std::unique_ptr<Ort::Session> make_session(mm_filter *f, const std::string &model, int device, int &active,
						  int cpu_threads = 0)
{
	if (!f->env) f->env = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_ERROR, "obs-mac-matting");

	if (device != DEV_CPU) {
		try {
			Ort::SessionOptions so;
			std::unordered_map<std::string, std::string> o;
			o["ModelFormat"] = "MLProgram";
			o["MLComputeUnits"] = device == DEV_GPU ? "CPUAndGPU" : "CPUAndNeuralEngine";
			o["RequireStaticInputShapes"] = "0";
			o["ModelCacheDirectory"] = coreml_cache_dir(model, device);
			so.AppendExecutionProvider("CoreML", o);
			// the few nodes CoreML leaves to the CPU are tiny: no big thread pool, no busy-wait
			so.SetIntraOpNumThreads(2);
			so.SetInterOpNumThreads(1);
			so.AddConfigEntry("session.intra_op.allow_spinning", "0");
			uint64_t t0 = os_gettime_ns();
			auto sess = std::make_unique<Ort::Session>(*f->env, model.c_str(), so);
			active = device;
			mlog(LOG_INFO, "%s ready in %.0f ms", device_name(device), (os_gettime_ns() - t0) / 1e6);
			return sess;
		} catch (const std::exception &e) {
			mlog(LOG_WARNING, "%s not available (%s); falling back to CPU", device_name(device), e.what());
		}
	}
	try {
		Ort::SessionOptions so;
		unsigned int threads = std::thread::hardware_concurrency();
		so.SetIntraOpNumThreads(cpu_threads > 0 ? cpu_threads : (int)std::clamp(threads / 2, 2u, 8u));
		so.SetInterOpNumThreads(1);
		// Without this the worker threads busy-wait between frames: measured ~570% vs
		// ~380% CPU for the same BGMv2 work at 60 fps, and inference got faster too.
		so.AddConfigEntry("session.intra_op.allow_spinning", "0");
		auto sess = std::make_unique<Ort::Session>(*f->env, model.c_str(), so);
		active = DEV_CPU;
		mlog(LOG_INFO, "CPU session ready");
		return sess;
	} catch (const std::exception &e) {
		mlog(LOG_ERROR, "cannot load model %s: %s", model.c_str(), e.what());
		return nullptr;
	}
}

// Tells the render thread there is no current matte (model reloading, BGMv2 without a
// background photo): it shows the live camera instead of freezing on the last matted frame.
static void publish_clear(mm_filter *f)
{
	std::lock_guard<std::mutex> lk(f->out_mtx);
	f->result = result_t();
	f->result_new = true;
}

static void load_model(mm_filter *f, const std::string &model, int device)
{
	publish_clear(f);
	f->session_ok = false;
	f->session.reset();
	if (!file_exists(model)) {
		mlog(LOG_WARNING, "model not found: %s (use \"Download model\" in the filter settings)",
		     model.c_str());
		set_status(f, obs_module_text("Status.NoModel"));
		return;
	}
	set_status(f, obs_module_text("Status.Loading"));
	f->session = make_session(f, model, device, f->active_device);
	if (f->session) {
		reset_states(f, f->rvm);
		// BGMv2 takes the empty-scene photo as a second input named "bgr"
		f->engine = ENGINE_RVM;
		f->refine.reset();
		Ort::AllocatorWithDefaultOptions alloc;
		for (size_t i = 0; i < f->session->GetInputCount(); i++)
			if (std::string(f->session->GetInputNameAllocated(i, alloc).get()) == "bgr") f->engine = ENGINE_BGM;
		bool has_pha = false;
		for (size_t i = 0; i < f->session->GetOutputCount(); i++)
			if (std::string(f->session->GetOutputNameAllocated(i, alloc).get()) == "pha") has_pha = true;
		if (f->engine == ENGINE_BGM && !has_pha) {
			// split BGMv2: this is the base network; the refiner sits next to it, on the CPU
			std::string rp = model;
			size_t at = rp.rfind("_base.onnx");
			if (at != std::string::npos) rp.replace(at, 10, "_refine.onnx");
			int dummy;
			if (file_exists(rp)) f->refine = make_session(f, rp, DEV_CPU, dummy, 4);
			if (!f->refine) {
				mlog(LOG_WARNING, "BGMv2 refiner missing: %s", rp.c_str());
				f->session.reset();
				set_status(f, obs_module_text("Status.NoModel"));
				return;
			}
			f->engine = ENGINE_BGM_SPLIT;
		}
		f->plate_fgen = 0;
		f->plate_missing_reported = false;
		f->session_ok = true;
		std::string base = model.substr(model.find_last_of('/') + 1);
		mlog(LOG_INFO, "model %s on %s", model.c_str(), device_name(f->active_device));
		set_status(f, std::string(device_name(f->active_device)) + " - " + base);
	} else {
		set_status(f, obs_module_text("Status.LoadFailed"));
	}
}

// Brightness/gamma LUT, applied to what the model sees (helps in low light) and, for
// BGMv2, to the plate too so both stay comparable. Worker thread.
static void update_lut(mm_filter *f)
{
	double g = f->gain.load(), ga = f->gamma.load();
	if (g == f->lut_gain && ga == f->lut_gamma) return;
	for (int i = 0; i < 256; i++) {
		double v = pow(i / 255.0, ga) * g;
		f->lut[i] = (uint8_t)std::clamp(v * 255.0, 0.0, 255.0);
	}
	f->lut_gain = g;
	f->lut_gamma = ga;
}

// BGRA frame -> planar RGB 0..1, graded with the LUT
static void to_planar(mm_filter *f, const uint8_t *bgra, size_t plane, std::vector<float> &dst)
{
	dst.resize(3 * plane);
	for (size_t i = 0; i < plane; i++) {
		const uint8_t *p = &bgra[i * 4];
		dst[i] = f->lut[p[2]] / 255.f;              // R
		dst[plane + i] = f->lut[p[1]] / 255.f;      // G
		dst[2 * plane + i] = f->lut[p[0]] / 255.f;  // B
	}
}

// pha (0..1) -> 8-bit matte + alpha-weighted subject colour
static void finish_result(mm_filter *f, const job_t &j, const float *pha, const std::vector<float> &src, result_t &r)
{
	const int W = j.w, H = j.h;
	const size_t plane = (size_t)W * H;
	const float ag = (float)f->alpha_gamma.load();
	r.alpha.resize(plane);
	double sr = 0, sg = 0, sb = 0, sa = 0;
	for (size_t i = 0; i < plane; i++) {
		float a = std::clamp(pha[i], 0.f, 1.f);
		if (ag != 1.f) a = powf(a, ag);
		r.alpha[i] = (uint8_t)lroundf(a * 255.f);
		// subject colour, alpha weighted (continuous alpha: steadier than a threshold on hair)
		sa += a;
		sr += src[i] * a;
		sg += src[plane + i] * a;
		sb += src[2 * plane + i] * a;
	}
	if (sa > 0) {
		r.fg_mean[0] = (float)(sb / sa);
		r.fg_mean[1] = (float)(sg / sa);
		r.fg_mean[2] = (float)(sr / sa);
	}
	r.fg_valid = sa / (double)plane > 0.02;  // <2% subject: not meaningful
	r.w = W;
	r.h = H;
	r.slot = j.slot;
	r.ts = j.ts;
}

static bool read_plate_file(const std::string &path, plate_t &p)
{
	FILE *fp = fopen(path.c_str(), "rb");
	if (!fp) return false;
	char magic[8];
	int32_t wh[2];
	bool ok = fread(magic, 1, 8, fp) == 8 && memcmp(magic, "OMMPLAT1", 8) == 0 && fread(wh, 4, 2, fp) == 2 &&
		  wh[0] > 0 && wh[1] > 0 && wh[0] <= 8192 && wh[1] <= 8192;
	if (ok) {
		p.w = wh[0];
		p.h = wh[1];
		p.bgra.resize((size_t)p.w * p.h * 4);
		ok = fread(p.bgra.data(), 1, p.bgra.size(), fp) == p.bgra.size();
	}
	fclose(fp);
	return ok;
}

static void write_plate_file(std::string path, plate_t p)
{
	std::string dir = path.substr(0, path.find_last_of('/'));
	os_mkdirs(dir.c_str());
	std::string tmp = path + ".part";
	FILE *fp = fopen(tmp.c_str(), "wb");
	if (!fp) return;
	int32_t wh[2] = {p.w, p.h};
	bool ok = fwrite("OMMPLAT1", 1, 8, fp) == 8 && fwrite(wh, 4, 2, fp) == 2 &&
		  fwrite(p.bgra.data(), 1, p.bgra.size(), fp) == p.bgra.size();
	fclose(fp);
	if (ok && os_rename(tmp.c_str(), path.c_str()) == 0)
		mlog(LOG_INFO, "background photo saved: %s", path.c_str());
	else
		os_unlink(tmp.c_str());
}

// Brings the plate to the matte size (bilinear) as planar graded RGB. False if there is no
// usable plate (none captured, or the camera resolution changed since).
static bool prepare_plate(mm_filter *f, const job_t &j)
{
	std::lock_guard<std::mutex> lk(f->plate_mtx);
	if (f->plate.bgra.empty() && !f->plate_load_tried && !f->plate_file.empty()) {
		f->plate_load_tried = true;
		plate_t p;
		if (read_plate_file(f->plate_file, p)) {
			p.gen = f->plate.gen + 1;
			f->plate = std::move(p);
			mlog(LOG_INFO, "background photo loaded: %s (%dx%d)", f->plate_file.c_str(), f->plate.w, f->plate.h);
		}
	}
	const plate_t &p = f->plate;
	if (p.bgra.empty()) return false;
	if (p.w != j.cam_w || p.h != j.cam_h) return false;
	if (f->plate_fgen == p.gen && f->plate_fw == j.w && f->plate_fh == j.h && f->plate_fgain == f->lut_gain &&
	    f->plate_fgamma == f->lut_gamma)
		return true;

	const int W = j.w, H = j.h;
	const size_t plane = (size_t)W * H;
	f->plate_f.resize(3 * plane);
	for (int y = 0; y < H; y++) {
		float fy = std::clamp((y + 0.5f) * p.h / H - 0.5f, 0.f, (float)(p.h - 1));
		int y0 = (int)fy, y1 = std::min(p.h - 1, y0 + 1);
		float wy = fy - y0;
		for (int x = 0; x < W; x++) {
			float fx = std::clamp((x + 0.5f) * p.w / W - 0.5f, 0.f, (float)(p.w - 1));
			int x0 = (int)fx, x1 = std::min(p.w - 1, x0 + 1);
			float wx = fx - x0;
			for (int c = 0; c < 3; c++) {  // c: 0=R 1=G 2=B ; BGRA offsets 2,1,0
				int o = 2 - c;
				auto px = [&](int xx, int yy) { return (float)p.bgra[((size_t)yy * p.w + xx) * 4 + o]; };
				float v = (px(x0, y0) * (1 - wx) + px(x1, y0) * wx) * (1 - wy) +
					  (px(x0, y1) * (1 - wx) + px(x1, y1) * wx) * wy;
				f->plate_f[c * plane + (size_t)y * W + x] = f->lut[(int)std::clamp(v + 0.5f, 0.f, 255.f)] / 255.f;
			}
		}
	}
	f->plate_fgen = p.gen;
	f->plate_fw = W;
	f->plate_fh = H;
	f->plate_fgain = f->lut_gain;
	f->plate_fgamma = f->lut_gamma;
	return true;
}

// Background Matting V2: frame + photo of the empty scene -> matte
static bool run_bgm(mm_filter *f, const job_t &j, result_t &r)
{
	if (!prepare_plate(f, j)) {
		if (!f->plate_missing_reported) {
			f->plate_missing_reported = true;
			set_status(f, obs_module_text("Status.NeedPlate"));
		}
		return true;  // not an error: just nothing to show yet
	}
	if (f->plate_missing_reported) {
		f->plate_missing_reported = false;
		set_status(f, f->engine == ENGINE_BGM_SPLIT
				      ? std::string(device_name(f->active_device)) + " + CPU - BGMv2"
				      : std::string("CPU - BGMv2"));
	}
	const int W = j.w, H = j.h;
	const size_t plane = (size_t)W * H;
	std::vector<float> src;
	to_planar(f, j.bgra.data(), plane, src);
	int64_t shape[4] = {1, 3, H, W};
	const char *in_names[2] = {"src", "bgr"};
	const char *out_names[1] = {"pha"};
	Ort::Value ins[2] = {
		Ort::Value::CreateTensor<float>(f->mem, src.data(), src.size(), shape, 4),
		Ort::Value::CreateTensor<float>(f->mem, f->plate_f.data(), f->plate_f.size(), shape, 4),
	};

	bool ok = false;
	std::vector<float> pha;
	try {
		std::vector<Ort::Value> outs;
		if (f->engine == ENGINE_BGM_SPLIT) {
			// base (Neural Engine / GPU) -> refiner (CPU), same names as in the original graph
			const char *mid[4] = {"785", "800", "err_sm", "pha_sm"};
			auto base = f->session->Run(Ort::RunOptions{nullptr}, in_names, ins, 2, mid, 4);
			const char *rin[6] = {"src", "bgr", "785", "800", "err_sm", "pha_sm"};
			std::vector<Ort::Value> rins;
			rins.push_back(std::move(ins[0]));
			rins.push_back(std::move(ins[1]));
			for (auto &v : base) rins.push_back(std::move(v));
			outs = f->refine->Run(Ort::RunOptions{nullptr}, rin, rins.data(), 6, out_names, 1);
		} else {
			outs = f->session->Run(Ort::RunOptions{nullptr}, in_names, ins, 2, out_names, 1);
		}
		auto shp = outs[0].GetTensorTypeAndShapeInfo().GetShape();
		if ((int)shp[2] != H || (int)shp[3] != W) throw std::runtime_error("unexpected matte size");
		const float *p = outs[0].GetTensorData<float>();
		pha.assign(p, p + plane);
		ok = true;
	} catch (const std::exception &e) {
		mlog(LOG_ERROR, "BGMv2 inference failed: %s", e.what());
	}
	if (!ok) return false;
	finish_result(f, j, pha.data(), src, r);
	return true;
}

// One RVM step on planar RGB. `pha` receives W*H alpha. Throws on failure.
static void rvm_infer(mm_filter *f, Ort::Session &sess, rvm_state &st, std::vector<float> &src, int W, int H,
		      std::vector<float> &pha)
{
	// RVM's downsample_ratio is derived from a fixed internal resolution: the model's
	// semantic pass works best around 256 px (the authors suggest 256-512). Going much
	// higher - e.g. 720 px x 0.75 = 540 - makes it drop thin parts such as ears.
	const int ratio_pct = std::clamp((int)lround(100.0 * f->coarse_size.load() / std::max(W, H)), 10, 100);
	// The recurrent states depend on the spatial size: reset them when it changes.
	if (st.w != W || st.h != H || st.ratio != ratio_pct || st.rec.size() != 4) {
		reset_states(f, st);
		st.w = W;
		st.h = H;
		st.ratio = ratio_pct;
	}
	int64_t src_shape[4] = {1, 3, H, W};
	float dsr = ratio_pct / 100.0f;
	int64_t dsr_shape[1] = {1};
	const char *in_names[6] = {"src", "r1i", "r2i", "r3i", "r4i", "downsample_ratio"};
	const char *out_names[5] = {"pha", "r1o", "r2o", "r3o", "r4o"};

	std::vector<Ort::Value> ins;
	ins.push_back(Ort::Value::CreateTensor<float>(f->mem, src.data(), src.size(), src_shape, 4));
	for (int i = 0; i < 4; i++) ins.push_back(std::move(st.rec[i]));
	ins.push_back(Ort::Value::CreateTensor<float>(f->mem, &dsr, 1, dsr_shape, 1));
	st.rec.clear();  // moved out: if Run throws, the next call resets

	auto outs = sess.Run(Ort::RunOptions{nullptr}, in_names, ins.data(), 6, out_names, 5);
	auto shp = outs[0].GetTensorTypeAndShapeInfo().GetShape();
	if ((int)shp[2] != H || (int)shp[3] != W) throw std::runtime_error("unexpected matte size");
	const float *p = outs[0].GetTensorData<float>();
	pha.assign(p, p + (size_t)W * H);
	for (int i = 1; i <= 4; i++) st.rec.push_back(std::move(outs[i]));
}

// RVM engine. Returns false on failure.
static bool run_rvm(mm_filter *f, const job_t &j, result_t &r)
{
	const size_t plane = (size_t)j.w * j.h;
	std::vector<float> src, pha;
	to_planar(f, j.bgra.data(), plane, src);
	try {
		rvm_infer(f, *f->session, f->rvm, src, j.w, j.h, pha);
		finish_result(f, j, pha.data(), src, r);
		return true;
	} catch (const std::exception &e) {
		mlog(LOG_ERROR, "inference failed on %s: %s", device_name(f->active_device), e.what());
		reset_states(f, f->rvm);
		return false;
	}
}

// OBS_MAC_MATTING_DUMP=<dir>: every ~3 s save what the model sees and the matte it
// returns (input.ppm / matte.pgm), to diagnose matte quality.
static void debug_dump(const job_t &j, const result_t &r)
{
	static const char *dir = getenv("OBS_MAC_MATTING_DUMP");
	static uint64_t last = 0;
	if (!dir || !*dir) return;
	uint64_t now = os_gettime_ns();
	if (now - last < 3000000000ULL) return;
	last = now;
	os_mkdirs(dir);
	std::string base = std::string(dir) + "/" + std::to_string(now / 1000000);
	if (FILE *fp = fopen((base + "-input.ppm").c_str(), "wb")) {
		fprintf(fp, "P6 %d %d 255\n", j.w, j.h);
		for (size_t i = 0; i < (size_t)j.w * j.h; i++) {
			uint8_t rgb[3] = {j.bgra[i * 4 + 2], j.bgra[i * 4 + 1], j.bgra[i * 4 + 0]};
			fwrite(rgb, 1, 3, fp);
		}
		fclose(fp);
	}
	if (FILE *fp = fopen((base + "-matte.pgm").c_str(), "wb")) {
		fprintf(fp, "P5 %d %d 255\n", r.w, r.h);
		fwrite(r.alpha.data(), 1, r.alpha.size(), fp);
		fclose(fp);
	}
}

static void worker_loop(mm_filter *f)
{
	uint64_t loaded_gen = 0;
	bool force_cpu = false;
	job_t j;
	std::string model;
	int device = DEV_ANE;

	for (;;) {
		bool reload = false;
		{
			std::unique_lock<std::mutex> lk(f->in_mtx);
			f->in_cv.wait(lk, [&] { return f->stop || f->has_job || f->cfg_gen != loaded_gen; });
			if (f->stop) break;
			if (f->cfg_gen != loaded_gen) {
				loaded_gen = f->cfg_gen;
				model = f->cfg_model;
				device = f->cfg_device;
				force_cpu = false;
				reload = true;
			}
		}
		if (reload) {
			load_model(f, model, device);
			continue;  // a newer frame will be queued by then
		}

		{
			std::lock_guard<std::mutex> lk(f->in_mtx);
			if (!f->has_job) continue;
			std::swap(j, f->job);
			f->has_job = false;
			f->processing_slot = j.slot;
		}

		if (f->session) {
			result_t r;
			uint64_t t0 = os_gettime_ns();
			update_lut(f);
			bool ok = f->engine != ENGINE_RVM ? run_bgm(f, j, r) : run_rvm(f, j, r);
			uint64_t dt = os_gettime_ns() - t0;
			if (ok && r.alpha.empty()) {
				publish_clear(f);  // BGMv2 waiting for the background photo
			} else if (ok) {
				debug_dump(j, r);
				f->infer_ms = f->infer_ms.load() * 0.9 + dt / 1e6 * 0.1;
				std::lock_guard<std::mutex> lk(f->out_mtx);
				f->result = std::move(r);
				f->result_new = true;
				if (f->stats_on) { f->st_infer_ns += dt; f->st_infer_n++; }
			} else if (f->active_device != DEV_CPU && !force_cpu) {
				// CoreML accepted the model but failed at run time: use the CPU instead
				force_cpu = true;
				load_model(f, model, DEV_CPU);
			}
		}

		std::lock_guard<std::mutex> lk(f->in_mtx);
		f->processing_slot = -1;
	}
	f->session_ok = false;
	f->session.reset();
}

static void start_worker(mm_filter *f)
{
	f->stop = false;
	f->worker = std::thread(worker_loop, f);
}

static void stop_worker(mm_filter *f)
{
	{
		std::lock_guard<std::mutex> lk(f->in_mtx);
		f->stop = true;
	}
	f->in_cv.notify_all();
	if (f->worker.joinable()) f->worker.join();
}

// ---------------------------------------------------------------------------
// auto light match (ported from obs-ai-matting)

// bg_mtx must be held. Drops the weak reference and balances inc_showing.
static void release_bg_source(mm_filter *f)
{
	if (f->bg_weak) {
		obs_source_t *s = obs_weak_source_get_source(f->bg_weak);
		if (s) {
			obs_source_dec_showing(s);
			obs_source_release(s);
		}
		obs_weak_source_release(f->bg_weak);
		f->bg_weak = nullptr;
	}
}

// Strong reference to the background source (caller releases) or nullptr. Resolved lazily
// by name with retries: covers OBS load order and sources deleted/recreated live.
static obs_source_t *acquire_bg_source(mm_filter *f)
{
	std::lock_guard<std::mutex> lk(f->bg_mtx);
	if (f->bg_name.empty()) return nullptr;
	if (f->bg_weak) {
		obs_source_t *s = obs_weak_source_get_source(f->bg_weak);
		if (s) return s;
		obs_weak_source_release(f->bg_weak);
		f->bg_weak = nullptr;
		mlog(LOG_INFO, "background source lost: %s", f->bg_name.c_str());
	}
	if (f->bg_retry-- > 0) return nullptr;
	f->bg_retry = 4;  // ~1 s (called every 15 frames)
	obs_source_t *s = obs_get_source_by_name(f->bg_name.c_str());
	if (!s) return nullptr;
	obs_source_inc_showing(s);  // keep it updating even when not visible
	f->bg_weak = obs_source_get_weak_source(s);
	mlog(LOG_INFO, "background source attached: %s", f->bg_name.c_str());
	return s;
}

// Renders the background source at BG_W x BG_H (GPU downscale) and takes its
// alpha-weighted mean colour. Render thread, every few frames.
static void sample_background(mm_filter *f)
{
	obs_source_t *bg = acquire_bg_source(f);
	if (!bg) {
		if (++f->bg_miss >= 3) f->bg_valid = false;
		return;
	}
	if (bg == obs_filter_get_parent(f->context) || bg == obs_filter_get_target(f->context)) {
		obs_source_release(bg);
		f->bg_valid = false;
		return;
	}
	uint32_t sw = obs_source_get_width(bg), sh = obs_source_get_height(bg);
	if (!sw || !sh) {
		obs_source_release(bg);
		return;
	}

	// If the background is a scene containing this camera, OBS re-enters mm_render;
	// rendering_bg makes the camera contribute nothing -> "the scene without the subject".
	f->rendering_bg = true;
	gs_texrender_reset(f->bg_tr);
	if (gs_texrender_begin(f->bg_tr, BG_W, BG_H)) {
		struct vec4 clr;
		vec4_zero(&clr);
		gs_clear(GS_CLEAR_COLOR, &clr, 0.0f, 0);
		gs_ortho(0.0f, (float)sw, 0.0f, (float)sh, -100.0f, 100.0f);
		gs_blend_state_push();
		gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);
		obs_source_video_render(bg);
		gs_blend_state_pop();
		gs_texrender_end(f->bg_tr);
	}
	f->rendering_bg = false;
	obs_source_release(bg);

	gs_stage_texture(f->bg_stage, gs_texrender_get_texture(f->bg_tr));
	uint8_t *map = nullptr;
	uint32_t ls = 0;
	if (!gs_stagesurface_map(f->bg_stage, &map, &ls)) return;
	double sum[3] = {0, 0, 0}, suma = 0;
	for (int y = 0; y < BG_H; y++) {
		const uint8_t *row = map + (size_t)y * ls;
		for (int x = 0; x < BG_W; x++) {
			sum[0] += row[x * 4 + 0] / 255.0;
			sum[1] += row[x * 4 + 1] / 255.0;
			sum[2] += row[x * 4 + 2] / 255.0;
			suma += row[x * 4 + 3] / 255.0;
		}
	}
	gs_stagesurface_unmap(f->bg_stage);
	if (suma < 0.02 * BG_W * BG_H) {  // empty background
		f->bg_valid = false;
		return;
	}
	for (int c = 0; c < 3; c++) f->bg_mean[c] = (float)(sum[c] / suma);  // exact for premultiplied
	f->bg_valid = true;
	f->bg_miss = 0;
}

// Target gains (partial exposure + subtle white balance), EMA-smoothed.
static void update_auto_gains(mm_filter *f)
{
	float target[3] = {1.f, 1.f, 1.f};
	if (f->auto_match.load() && f->mode.load() == MODE_TRANSPARENT && f->bg_valid && f->fg_valid) {
		auto luma = [](const float m[3]) {  // Rec.709 on BGR, gamma space
			return std::max(0.0722f * m[0] + 0.7152f * m[1] + 0.2126f * m[2], 0.02f);
		};
		float Yf = luma(f->fg_mean), Yb = luma(f->bg_mean);
		float st = (float)f->match_strength.load();
		// PARTIAL exposure (k=0.55): the subject stays a bit brighter than the background
		// (portrait convention); tight clamp so a black background never sinks the subject.
		float e = std::clamp(powf(Yb / Yf, 0.55f), 0.70f, 1.40f);
		for (int c = 0; c < 3; c++) {
			// white balance: move chromaticity closer; the clamp makes a saturated
			// background hint, not tint.
			float r = std::clamp((f->bg_mean[c] / Yb) / std::max(f->fg_mean[c] / Yf, 0.02f), 0.75f, 1.33f);
			target[c] = std::clamp(1.f + st * (e * r - 1.f), 0.5f, 2.f);
		}
	}
	for (int c = 0; c < 3; c++) f->auto_gain[c] += 0.04f * (target[c] - f->auto_gain[c]);  // ~0.5-1 s
}

// ---------------------------------------------------------------------------
// model download (button in the properties)

struct download_ctx {
	obs_weak_source_t *weak;
	mm_filter *f;
	std::vector<std::pair<std::string, std::string>> files;  // url, dest
};

static bool download_one(const std::string &url, const std::string &dest)
{
	std::string part = dest + ".part";
	const char *argv[] = {"/usr/bin/curl", "-fsSL", "--retry", "3", "-o", part.c_str(), url.c_str(), nullptr};
	pid_t pid = 0;
	int status = -1;
	mlog(LOG_INFO, "downloading %s", url.c_str());
	if (posix_spawn(&pid, argv[0], nullptr, nullptr, (char *const *)argv, environ) == 0)
		waitpid(pid, &status, 0);
	bool ok = status == 0 && os_rename(part.c_str(), dest.c_str()) == 0;
	if (!ok) os_unlink(part.c_str());
	mlog(ok ? LOG_INFO : LOG_ERROR, "download %s: %s", ok ? "done" : "FAILED", dest.c_str());
	return ok;
}

static void download_thread(download_ctx *ctx)
{
	os_mkdirs(models_dir().c_str());
	bool ok = true;
	for (auto &fl : ctx->files) ok = ok && download_one(fl.first, fl.second);

	obs_source_t *src = obs_weak_source_get_source(ctx->weak);
	if (src) {
		// the filter is still alive: reload with the new file
		ctx->f->downloading = false;
		if (!ok) set_status(ctx->f, obs_module_text("Status.DownloadFailed"));
		obs_source_update(src, nullptr);
		obs_source_release(src);
	}
	obs_weak_source_release(ctx->weak);
	delete ctx;
}

static bool download_clicked(obs_properties_t *, obs_property_t *, void *data)
{
	auto *f = static_cast<mm_filter *>(data);
	if (f->downloading.exchange(true)) return false;
	obs_data_t *s = obs_source_get_settings(f->context);
	int choice = (int)obs_data_get_int(s, "model");
	obs_data_release(s);
	const model_info &m = model_file(choice);
	auto *ctx = new download_ctx{obs_source_get_weak_source(f->context), f, {}};
	ctx->files.push_back({m.url, models_dir() + "/" + m.file});
	if (m.file2) ctx->files.push_back({m.url2, models_dir() + "/" + m.file2});
	set_status(f, obs_module_text("Status.Downloading"));
	std::thread(download_thread, ctx).detach();
	return false;
}

static bool capture_clicked(obs_properties_t *, obs_property_t *, void *data)
{
	auto *f = static_cast<mm_filter *>(data);
	f->capture_at = os_gettime_ns() + CAPTURE_DELAY_NS;
	return false;
}

// ---------------------------------------------------------------------------
// OBS source callbacks

static const char *mm_get_name(void *)
{
	return obs_module_text("FilterName");
}

static void mm_update(void *data, obs_data_t *s)
{
	auto *f = static_cast<mm_filter *>(data);
	f->mode = (int)obs_data_get_int(s, "mode");
	f->blur = obs_data_get_double(s, "blur");
	f->gain = obs_data_get_double(s, "gain");
	f->gamma = obs_data_get_double(s, "gamma");
	f->alpha_gamma = obs_data_get_double(s, "alpha_gamma");
	f->matte_long = (int)obs_data_get_int(s, "quality");
	f->coarse_size = (int)obs_data_get_int(s, "coarse_size");
	f->auto_match = obs_data_get_bool(s, "auto_match");
	f->match_strength = obs_data_get_double(s, "match_strength");

	const char *bn = obs_data_get_string(s, "bg_source");
	{
		std::lock_guard<std::mutex> lk(f->bg_mtx);
		if (f->bg_name != (bn ? bn : "")) {
			release_bg_source(f);
			f->bg_name = bn ? bn : "";
			f->bg_retry = 0;
		}
	}

	// model / device: the worker reloads in the background (CoreML compilation can take
	// seconds and must not block the UI). Also re-checks after a download.
	std::string model = resolve_model_path((int)obs_data_get_int(s, "model"), obs_data_get_string(s, "model_path"));
	int choice = (int)obs_data_get_int(s, "model");
	f->model_choice = choice;
	int device = (int)obs_data_get_int(s, "device");
	// (BGMv2: the device applies to the base network; the refiner always runs on the CPU)
	{
		std::lock_guard<std::mutex> lk(f->in_mtx);
		bool appeared = !f->session_ok && file_exists(model);
		if (model != f->cfg_model || device != f->cfg_device || appeared) {
			f->cfg_model = model;
			f->cfg_device = device;
			f->cfg_gen++;
		}
	}
	f->in_cv.notify_one();
}

static void *mm_create(obs_data_t *s, obs_source_t *src)
{
	auto *f = new mm_filter();
	f->context = src;
	if (const char *sv = getenv("OBS_MAC_MATTING_STATS")) f->stats_on = (*sv && *sv != '0');
	for (int i = 0; i < 256; i++) f->lut[i] = (uint8_t)i;

	char *path = obs_module_file("effects/matting.effect");
	obs_enter_graphics();
	f->effect = gs_effect_create_from_file(path, nullptr);
	if (f->effect) {
		f->p_image = gs_effect_get_param_by_name(f->effect, "image");
		f->p_alpha = gs_effect_get_param_by_name(f->effect, "alpha_tex");
		f->p_blur = gs_effect_get_param_by_name(f->effect, "blur_tex");
		f->p_gain = gs_effect_get_param_by_name(f->effect, "gain");
		f->p_gamma = gs_effect_get_param_by_name(f->effect, "gamma");
		f->p_auto = gs_effect_get_param_by_name(f->effect, "auto_gain");
		f->p_texel = gs_effect_get_param_by_name(f->effect, "texel");
		f->p_spread = gs_effect_get_param_by_name(f->effect, "spread");
	}
	for (auto &r : f->ring) r = gs_texrender_create(GS_BGRA, GS_ZS_NONE);
	f->small_tr = gs_texrender_create(GS_BGRA, GS_ZS_NONE);
	f->blur_a = gs_texrender_create(GS_BGRA, GS_ZS_NONE);
	f->blur_b = gs_texrender_create(GS_BGRA, GS_ZS_NONE);
	f->bg_tr = gs_texrender_create(GS_BGRA, GS_ZS_NONE);
	f->bg_stage = gs_stagesurface_create(BG_W, BG_H, GS_BGRA);
	obs_leave_graphics();
	if (!f->effect) mlog(LOG_ERROR, "cannot load effect %s", path ? path : "(null)");
	bfree(path);

	start_worker(f);
	mm_update(f, s);
	return f;
}

static void mm_destroy(void *data)
{
	auto *f = static_cast<mm_filter *>(data);
	stop_worker(f);
	{
		std::lock_guard<std::mutex> lk(f->bg_mtx);
		release_bg_source(f);
	}
	obs_enter_graphics();
	for (auto &r : f->ring)
		if (r) gs_texrender_destroy(r);
	for (gs_texrender_t *t : {f->small_tr, f->blur_a, f->blur_b, f->bg_tr})
		if (t) gs_texrender_destroy(t);
	if (f->small_stage) gs_stagesurface_destroy(f->small_stage);
	if (f->bg_stage) gs_stagesurface_destroy(f->bg_stage);
	if (f->cap_stage) gs_stagesurface_destroy(f->cap_stage);
	if (f->alpha_tex) gs_texture_destroy(f->alpha_tex);
	if (f->effect) gs_effect_destroy(f->effect);
	obs_leave_graphics();
	delete f;
}

// A free ring slot for the new frame. Never the slot being processed by the worker, nor
// the one whose result is waiting, nor the one on screen. A queued-but-not-started job is
// withdrawn and its slot reused (only the newest frame matters). RING=4 always suffices.
static int pick_slot(mm_filter *f)
{
	int processing, pending = -1;
	{
		std::lock_guard<std::mutex> lk(f->in_mtx);
		if (f->has_job) {
			f->has_job = false;
			return f->job.slot;
		}
		processing = f->processing_slot;
	}
	{
		std::lock_guard<std::mutex> lk(f->out_mtx);
		if (f->result_new) pending = f->result.slot;
	}
	for (int s = 0; s < RING; s++)
		if (s != processing && s != pending && s != f->shown_slot) return s;
	return 0;  // unreachable with RING >= 4
}

static void render_into(gs_texrender_t *tr, uint32_t w, uint32_t h, uint32_t cw, uint32_t ch,
			obs_source_t *src, gs_texture_t *tex)
{
	gs_texrender_reset(tr);
	if (!gs_texrender_begin(tr, w, h)) return;
	struct vec4 clr;
	vec4_zero(&clr);
	gs_clear(GS_CLEAR_COLOR, &clr, 0.0f, 0);
	gs_ortho(0.0f, (float)cw, 0.0f, (float)ch, -100.0f, 100.0f);
	gs_blend_state_push();
	gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);
	if (src) {
		obs_source_video_render(src);
	} else {
		gs_effect_t *def = obs_get_base_effect(OBS_EFFECT_DEFAULT);
		gs_effect_set_texture(gs_effect_get_param_by_name(def, "image"), tex);
		while (gs_effect_loop(def, "Draw")) gs_draw_sprite(tex, 0, cw, ch);
	}
	gs_blend_state_pop();
	gs_texrender_end(tr);
}

static void draw_plain(gs_texture_t *tex, uint32_t w, uint32_t h)
{
	gs_effect_t *def = obs_get_base_effect(OBS_EFFECT_DEFAULT);
	gs_effect_set_texture(gs_effect_get_param_by_name(def, "image"), tex);
	while (gs_effect_loop(def, "Draw")) gs_draw_sprite(tex, 0, w, h);
}

static void refresh_properties(mm_filter *f)
{
	obs_source_update_properties(f->context);
}

// Render thread. After the countdown, stage PLATE_FRAMES full-resolution frames and
// average them (less sensor noise), then hand the plate to the worker and save it.
static void capture_step(mm_filter *f, gs_texture_t *frame_tex, uint32_t w, uint32_t h, uint64_t now)
{
	{
		std::lock_guard<std::mutex> lk(f->plate_mtx);
		if (f->plate_file.empty()) f->plate_file = plate_path(obs_filter_get_parent(f->context));
	}
	uint64_t at = f->capture_at.load();
	if (!at) return;
	if (now < at) {
		int left = (int)((at - now + 999999999ULL) / 1000000000ULL);
		if (left != f->countdown_shown) {
			f->countdown_shown = left;
			char buf[256];
			snprintf(buf, sizeof(buf), obs_module_text("Status.Countdown"), left);
			set_status(f, buf);
			refresh_properties(f);
		}
		return;
	}
	if (f->cap_frames == 0) {
		f->cap_w = (int)w;
		f->cap_h = (int)h;
		f->cap_sum.assign((size_t)w * h * 4, 0);
		if (f->cap_stage) gs_stagesurface_destroy(f->cap_stage);
		f->cap_stage = gs_stagesurface_create(w, h, GS_BGRA);
		set_status(f, obs_module_text("Status.Capturing"));
		refresh_properties(f);
	}
	if (f->cap_w != (int)w || f->cap_h != (int)h) {  // camera changed mid-capture: restart
		f->cap_frames = 0;
		return;
	}
	gs_stage_texture(f->cap_stage, frame_tex);
	uint8_t *map = nullptr;
	uint32_t ls = 0;
	if (!gs_stagesurface_map(f->cap_stage, &map, &ls)) return;
	for (uint32_t y = 0; y < h; y++) {
		const uint8_t *row = map + (size_t)y * ls;
		uint32_t *acc = &f->cap_sum[(size_t)y * w * 4];
		for (uint32_t i = 0; i < w * 4; i++) acc[i] += row[i];
	}
	gs_stagesurface_unmap(f->cap_stage);
	if (++f->cap_frames < PLATE_FRAMES) return;

	plate_t p;
	p.w = f->cap_w;
	p.h = f->cap_h;
	p.bgra.resize(f->cap_sum.size());
	for (size_t i = 0; i < p.bgra.size(); i++) p.bgra[i] = (uint8_t)((f->cap_sum[i] + PLATE_FRAMES / 2) / PLATE_FRAMES);
	std::string file;
	{
		std::lock_guard<std::mutex> lk(f->plate_mtx);
		p.gen = f->plate.gen + 1;
		f->plate = p;
		file = f->plate_file;
	}
	if (!file.empty()) std::thread(write_plate_file, file, std::move(p)).detach();
	mlog(LOG_INFO, "background photo captured (%dx%d, %d frames)", f->cap_w, f->cap_h, PLATE_FRAMES);
	f->cap_frames = 0;
	f->cap_sum.clear();
	f->cap_sum.shrink_to_fit();
	gs_stagesurface_destroy(f->cap_stage);
	f->cap_stage = nullptr;
	f->capture_at = 0;
	f->countdown_shown = -1;
	set_status(f, obs_module_text("Status.Captured"));
	refresh_properties(f);
}

static void process_frame(mm_filter *f, obs_source_t *target, uint32_t w, uint32_t h, uint64_t now)
{

	// 0) background sample for auto light match (before other texrenders: no nesting)
	if (f->auto_match.load() && f->mode.load() == MODE_TRANSPARENT && (f->frame_idx % 15) == 0)
		sample_background(f);

	// 1) newest result -> matte texture (+ which full-res frame it belongs to)
	{
		std::lock_guard<std::mutex> lk(f->out_mtx);
		if (f->result_new && f->result.alpha.empty()) {
			f->shown_slot = -1;
			if (f->alpha_tex) gs_texture_destroy(f->alpha_tex);
			f->alpha_tex = nullptr;
			f->alpha_w = f->alpha_h = 0;
			f->result_new = false;
		} else if (f->result_new) {
			result_t &r = f->result;
			if (r.w != f->alpha_w || r.h != f->alpha_h || !f->alpha_tex) {
				if (f->alpha_tex) gs_texture_destroy(f->alpha_tex);
				f->alpha_tex = gs_texture_create(r.w, r.h, GS_R8, 1, nullptr, GS_DYNAMIC);
				f->alpha_w = r.w;
				f->alpha_h = r.h;
			}
			gs_texture_set_image(f->alpha_tex, r.alpha.data(), r.w, false);
			f->shown_slot = r.slot;
			for (int c = 0; c < 3; c++) f->fg_mean[c] = r.fg_mean[c];
			f->fg_valid = r.fg_valid;
			f->result_new = false;
			if (f->stats_on) { f->st_age_ns += now - r.ts; f->st_results++; }
		}
	}

	// 2) camera frame -> free ring slot (full res, GPU)
	int slot = pick_slot(f);
	render_into(f->ring[slot], w, h, w, h, target, nullptr);
	gs_texture_t *frame_tex = gs_texrender_get_texture(f->ring[slot]);
	f->latest_slot = slot;

	// 2b) photo of the empty scene for BGMv2 (countdown, then average a few frames)
	if (frame_tex) capture_step(f, frame_tex, w, h, now);

	// 3) downscale to matte size -> CPU -> worker
	if (frame_tex) {
		int ml = f->matte_long.load();
		float sc = (float)ml / std::max(w, h);
		int mw = std::max(16, ((int)lroundf(w * sc) / 16) * 16);
		int mh = std::max(16, ((int)lroundf(h * sc) / 16) * 16);
		if (mw != f->small_w || mh != f->small_h || !f->small_stage) {
			if (f->small_stage) gs_stagesurface_destroy(f->small_stage);
			f->small_stage = gs_stagesurface_create(mw, mh, GS_BGRA);
			f->small_w = mw;
			f->small_h = mh;
		}
		render_into(f->small_tr, mw, mh, w, h, nullptr, frame_tex);
		gs_stage_texture(f->small_stage, gs_texrender_get_texture(f->small_tr));

		uint8_t *map = nullptr;
		uint32_t ls = 0;
		if (gs_stagesurface_map(f->small_stage, &map, &ls)) {
			std::unique_lock<std::mutex> lk(f->in_mtx);
			job_t &j = f->job;
			j.bgra.resize((size_t)mw * mh * 4);
			for (int y = 0; y < mh; y++) {
				const uint8_t *s = map + (size_t)y * ls;
				uint8_t *d = &j.bgra[(size_t)y * mw * 4];
				memcpy(d, s, (size_t)mw * 4);
			}
			j.w = mw;
			j.h = mh;
			j.cam_w = (int)w;
			j.cam_h = (int)h;
			j.slot = slot;
			j.ts = now;
			f->has_job = true;
			lk.unlock();
			gs_stagesurface_unmap(f->small_stage);
			f->in_cv.notify_one();
		}
	}


	// matte-dependent per-frame work
	gs_texture_t *shown = f->shown_slot >= 0 ? gs_texrender_get_texture(f->ring[f->shown_slot]) : nullptr;
	if (!f->alpha_tex || !shown) return;
	update_auto_gains(f);
	int mode = f->mode.load();
	if (mode == MODE_BLUR) {
		// separable gaussian at half resolution; spread follows the slider
		uint32_t bw = std::max(1u, w / 2), bh = std::max(1u, h / 2);
		float spread = std::max(1.0f, (float)f->blur.load() / 8.0f);
		struct vec2 texel;
		for (int pass = 0; pass < 2; pass++) {
			gs_texrender_t *dst = pass == 0 ? f->blur_a : f->blur_b;
			gs_texture_t *src = pass == 0 ? shown : gs_texrender_get_texture(f->blur_a);
			uint32_t sw = pass == 0 ? w : bw, sh = pass == 0 ? h : bh;
			gs_texrender_reset(dst);
			if (!gs_texrender_begin(dst, bw, bh)) break;
			gs_ortho(0.0f, (float)bw, 0.0f, (float)bh, -100.0f, 100.0f);
			gs_blend_state_push();
			gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);
			vec2_set(&texel, 1.0f / sw, 1.0f / sh);
			gs_effect_set_vec2(f->p_texel, &texel);
			gs_effect_set_float(f->p_spread, pass == 0 ? spread * 2.0f : spread);
			gs_effect_set_texture(f->p_image, src);
			while (gs_effect_loop(f->effect, pass == 0 ? "BlurH" : "BlurV")) gs_draw_sprite(src, 0, bw, bh);
			gs_blend_state_pop();
			gs_texrender_end(dst);
		}
	}
}

static void mm_tick(void *data, float)
{
	static_cast<mm_filter *>(data)->new_tick = true;
}

static void mm_render(void *data, gs_effect_t *)
{
	auto *f = static_cast<mm_filter *>(data);
	if (f->rendering_bg) return;  // re-entered from sample_background: contribute nothing
	const uint64_t now = os_gettime_ns();
	obs_source_t *target = obs_filter_get_target(f->context);
	uint32_t w = target ? obs_source_get_base_width(target) : 0;
	uint32_t h = target ? obs_source_get_base_height(target) : 0;
	if (!w || !h || !f->effect) {
		obs_source_skip_video_filter(f->context);
		return;
	}
	// OBS renders a source once per view (preview, program, multiview, projectors...).
	// The heavy work happens once per video frame (flag set in video_tick); the other
	// calls of the same frame only redraw the result.
	if (f->new_tick) {
		f->new_tick = false;
		f->frame_idx++;
		f->st_frames++;
		process_frame(f, target, w, h, now);
	}

	// 4) no matte yet (model loading / missing): show the camera untouched
	gs_texture_t *shown = f->shown_slot >= 0 ? gs_texrender_get_texture(f->ring[f->shown_slot]) : nullptr;
	if (!f->alpha_tex || !shown) {
		gs_texture_t *latest = f->latest_slot >= 0 ? gs_texrender_get_texture(f->ring[f->latest_slot]) : nullptr;
		if (latest) draw_plain(latest, w, h);
		return;
	}

	int mode = f->mode.load();
	gs_effect_set_float(f->p_gain, (float)f->gain.load());
	gs_effect_set_float(f->p_gamma, (float)f->gamma.load());
	gs_effect_set_texture(f->p_alpha, f->alpha_tex);

	if (mode == MODE_BLUR) {
		gs_effect_set_texture(f->p_image, shown);
		gs_effect_set_texture(f->p_alpha, f->alpha_tex);
		gs_effect_set_texture(f->p_blur, gs_texrender_get_texture(f->blur_b));
		gs_effect_set_float(f->p_gain, (float)f->gain.load());
		gs_effect_set_float(f->p_gamma, (float)f->gamma.load());
		while (gs_effect_loop(f->effect, "BlurComposite")) gs_draw_sprite(shown, 0, w, h);
	} else {
		struct vec3 ag;
		vec3_set(&ag, f->auto_gain[2], f->auto_gain[1], f->auto_gain[0]);  // BGR -> RGB
		gs_effect_set_vec3(f->p_auto, &ag);
		gs_effect_set_texture(f->p_image, shown);
		while (gs_effect_loop(f->effect, "Transparent")) gs_draw_sprite(shown, 0, w, h);
	}

	// stats: "age" = how old the displayed frame is, i.e. the latency a viewer perceives
	if (f->stats_on) {
		if (!f->st_last) f->st_last = now;
		if (now - f->st_last >= 2000000000ULL) {
			double span = (now - f->st_last) / 1e9;
			uint64_t inf_ns, inf_n;
			{
				std::lock_guard<std::mutex> lk(f->out_mtx);
				inf_ns = f->st_infer_ns;
				inf_n = f->st_infer_n;
				f->st_infer_ns = 0;
				f->st_infer_n = 0;
			}
			mlog(LOG_INFO, "stats %ux%u matte %dx%d | %s | infer %.1f ms (%.0f/s) | age %.1f ms | %.0f frames/s",
			     w, h, f->small_w, f->small_h, device_name(f->active_device),
			     inf_n ? inf_ns / 1e6 / inf_n : 0.0, inf_n / span,
			     f->st_results ? f->st_age_ns / 1e6 / f->st_results : 0.0, f->st_frames / span);
			f->st_last = now;
			f->st_age_ns = 0;
			f->st_frames = f->st_results = 0;
		}
	}
}

// ---------------------------------------------------------------------------
// properties

struct bg_enum_ctx {
	obs_property_t *list;
	obs_source_t *parent, *target;
};

static bool add_bg_source(void *param, obs_source_t *src)
{
	auto *ctx = static_cast<bg_enum_ctx *>(param);
	if (src == ctx->parent || src == ctx->target) return true;
	if (!(obs_source_get_output_flags(src) & OBS_SOURCE_VIDEO)) return true;
	const char *name = obs_source_get_name(src);
	if (name && *name) obs_property_list_add_string(ctx->list, name, name);
	return true;
}

static bool visibility_changed(obs_properties_t *props, obs_property_t *, obs_data_t *s)
{
	bool transp = obs_data_get_int(s, "mode") == MODE_TRANSPARENT;
	obs_property_set_visible(obs_properties_get(props, "blur"), !transp);
	obs_property_set_visible(obs_properties_get(props, "auto_match"), transp);
	obs_property_set_visible(obs_properties_get(props, "bg_source"), transp);
	obs_property_set_visible(obs_properties_get(props, "match_strength"), transp);
	bool custom = obs_data_get_int(s, "model") == MODEL_CUSTOM;
	obs_property_set_visible(obs_properties_get(props, "model_path"), custom);
	obs_property_set_visible(obs_properties_get(props, "download"), !custom);
	bool bgm = obs_data_get_int(s, "model") == MODEL_BGM;
	obs_property_set_visible(obs_properties_get(props, "capture_bg"), bgm);


	obs_property_set_visible(obs_properties_get(props, "coarse_size"), !bgm);
	return true;
}

static obs_properties_t *mm_props(void *data)
{
	auto *f = static_cast<mm_filter *>(data);
	obs_properties_t *p = obs_properties_create();

	if (f) {
		std::string st;
		{
			std::lock_guard<std::mutex> lk(f->status_mtx);
			st = f->status;
		}
		if (f->infer_ms.load() > 0) {
			char buf[64];
			snprintf(buf, sizeof(buf), " - %.0f ms", f->infer_ms.load());
			st += buf;
		}
		// an OBS_TEXT_INFO property shows the value stored under its key
		obs_properties_add_text(p, "status", obs_module_text("Status"), OBS_TEXT_INFO);
		obs_data_t *s = obs_source_get_settings(f->context);
		obs_data_set_string(s, "status", st.c_str());
		obs_data_release(s);
	}

	obs_property_t *m = obs_properties_add_list(p, "mode", obs_module_text("Mode"), OBS_COMBO_TYPE_LIST,
						    OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(m, obs_module_text("Mode.Transparent"), MODE_TRANSPARENT);
	obs_property_list_add_int(m, obs_module_text("Mode.Blur"), MODE_BLUR);
	obs_property_set_modified_callback(m, visibility_changed);
	obs_properties_add_float_slider(p, "blur", obs_module_text("BlurStrength"), 4, 60, 1);

	obs_properties_add_bool(p, "auto_match", obs_module_text("AutoMatch"));
	obs_property_t *bl = obs_properties_add_list(p, "bg_source", obs_module_text("BgSource"),
						     OBS_COMBO_TYPE_EDITABLE, OBS_COMBO_FORMAT_STRING);
	obs_property_list_add_string(bl, obs_module_text("BgSource.None"), "");
	bg_enum_ctx ctx = {bl, f ? obs_filter_get_parent(f->context) : nullptr,
			   f ? obs_filter_get_target(f->context) : nullptr};
	obs_enum_scenes(add_bg_source, &ctx);  // scenes are not listed by enum_sources
	obs_enum_sources(add_bg_source, &ctx);
	obs_properties_add_float_slider(p, "match_strength", obs_module_text("MatchStrength"), 0.0, 1.0, 0.05);

	obs_properties_add_float_slider(p, "gain", obs_module_text("Gain"), 0.5, 4.0, 0.05);
	obs_properties_add_float_slider(p, "gamma", obs_module_text("Gamma"), 0.4, 1.6, 0.05);
	obs_properties_add_float_slider(p, "alpha_gamma", obs_module_text("AlphaGamma"), 0.4, 1.5, 0.05);

	obs_property_t *q = obs_properties_add_list(p, "quality", obs_module_text("Quality"), OBS_COMBO_TYPE_LIST,
						    OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(q, obs_module_text("Quality.Fast"), 384);
	obs_property_list_add_int(q, obs_module_text("Quality.Medium"), 512);
	obs_property_list_add_int(q, obs_module_text("Quality.High"), 720);
	obs_property_list_add_int(q, obs_module_text("Quality.VeryHigh"), 1280);
	obs_property_list_add_int(q, obs_module_text("Quality.Full"), 1920);
	obs_property_t *d = obs_properties_add_list(p, "coarse_size", obs_module_text("Detail"), OBS_COMBO_TYPE_LIST,
						    OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(d, obs_module_text("Detail.Stable"), 192);
	obs_property_list_add_int(d, obs_module_text("Detail.Balanced"), 256);
	obs_property_list_add_int(d, obs_module_text("Detail.Max"), 320);

	obs_property_t *dev = obs_properties_add_list(p, "device", obs_module_text("Device"), OBS_COMBO_TYPE_LIST,
						      OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(dev, obs_module_text("Device.ANE"), DEV_ANE);
	obs_property_list_add_int(dev, obs_module_text("Device.GPU"), DEV_GPU);
	obs_property_list_add_int(dev, obs_module_text("Device.CPU"), DEV_CPU);

	obs_property_t *mo = obs_properties_add_list(p, "model", obs_module_text("Model"), OBS_COMBO_TYPE_LIST,
						     OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(mo, obs_module_text("Model.ResNet50"), MODEL_RESNET50);
	obs_property_list_add_int(mo, obs_module_text("Model.MobileNet"), MODEL_MOBILENET);
	obs_property_list_add_int(mo, obs_module_text("Model.BGM"), MODEL_BGM);
	obs_property_list_add_int(mo, obs_module_text("Model.Custom"), MODEL_CUSTOM);
	obs_property_set_modified_callback(mo, visibility_changed);
	obs_properties_add_path(p, "model_path", obs_module_text("ModelPath"), OBS_PATH_FILE,
				obs_module_text("ModelFilter"), nullptr);
	obs_properties_add_button2(p, "download", obs_module_text("Download"), download_clicked, f);
	obs_properties_add_button2(p, "capture_bg", obs_module_text("CaptureBg"), capture_clicked, f);

	return p;
}

static void mm_defaults(obs_data_t *s)
{
	obs_data_set_default_int(s, "mode", MODE_TRANSPARENT);
	obs_data_set_default_double(s, "blur", 22);
	obs_data_set_default_double(s, "gain", 1.0);
	obs_data_set_default_double(s, "gamma", 1.0);
	obs_data_set_default_double(s, "alpha_gamma", 0.75);
	obs_data_set_default_int(s, "quality", 512);
	obs_data_set_default_int(s, "coarse_size", 256);
	obs_data_set_default_bool(s, "auto_match", false);
	obs_data_set_default_string(s, "bg_source", "");
	obs_data_set_default_double(s, "match_strength", 0.7);
	obs_data_set_default_int(s, "device", DEV_ANE);
	obs_data_set_default_int(s, "model", MODEL_RESNET50);

}

static struct obs_source_info mm_info = {};

bool obs_module_load(void)
{
	mm_info.id = "obs_mac_matting";
	mm_info.type = OBS_SOURCE_TYPE_FILTER;
	mm_info.output_flags = OBS_SOURCE_VIDEO;
	mm_info.get_name = mm_get_name;
	mm_info.create = mm_create;
	mm_info.destroy = mm_destroy;
	mm_info.video_render = mm_render;
	mm_info.video_tick = mm_tick;
	mm_info.update = mm_update;
	mm_info.get_properties = mm_props;
	mm_info.get_defaults = mm_defaults;
	obs_register_source(&mm_info);
	mlog(LOG_INFO, "loaded (version %s, ONNX Runtime %s)", PLUGIN_VERSION, OrtGetApiBase()->GetVersionString());
	return true;
}
