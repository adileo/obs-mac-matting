// matte — runs RVM on a still image (binary PPM) and writes the matte (PGM).
// The frame is fed `iters` times so the recurrent state settles, like a still camera.
// Usage: matte <model.onnx> <cpu|coreml-ane> <in.ppm> <out.pgm> [long_side=720] [ratio=0.75] [iters=12]
#include <onnxruntime_cxx_api.h>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>

static bool read_ppm(const char *path, int &w, int &h, std::vector<uint8_t> &rgb)
{
	FILE *fp = fopen(path, "rb");
	if (!fp) return false;
	int maxv;
	if (fscanf(fp, "P6 %d %d %d", &w, &h, &maxv) != 3) return false;
	fgetc(fp);
	rgb.resize((size_t)w * h * 3);
	bool ok = fread(rgb.data(), 1, rgb.size(), fp) == rgb.size();
	fclose(fp);
	return ok;
}

int main(int argc, char **argv)
{
	if (argc < 5) {
		fprintf(stderr, "usage: %s model.onnx cpu|coreml-ane in.ppm out.pgm [long] [ratio] [iters]\n", argv[0]);
		return 1;
	}
	int W, H;
	std::vector<uint8_t> rgb;
	if (!read_ppm(argv[3], W, H, rgb)) { fprintf(stderr, "cannot read %s\n", argv[3]); return 1; }
	int ml = argc > 5 ? atoi(argv[5]) : 720;
	float dsr = argc > 6 ? (float)atof(argv[6]) : 0.75f;
	int iters = argc > 7 ? atoi(argv[7]) : 12;
	float sc = (float)ml / std::max(W, H);
	int mw = std::max(16, ((int)(W * sc + 0.5f) / 16) * 16), mh = std::max(16, ((int)(H * sc + 0.5f) / 16) * 16);

	Ort::Env env(ORT_LOGGING_LEVEL_ERROR, "matte");
	Ort::SessionOptions so;
	if (std::string(argv[2]) != "cpu") {
		std::unordered_map<std::string, std::string> o{{"ModelFormat", "MLProgram"}, {"MLComputeUnits", "CPUAndNeuralEngine"}};
		so.AppendExecutionProvider("CoreML", o);
	}
	Ort::Session s(env, argv[1], so);
	Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

	// bilinear resize to mw x mh, planar RGB 0..1
	std::vector<float> src((size_t)3 * mw * mh);
	for (int y = 0; y < mh; y++) {
		float fy = (y + 0.5f) * H / mh - 0.5f;
		int y0 = std::max(0, (int)fy), y1 = std::min(H - 1, y0 + 1);
		float wy = std::min(1.f, std::max(0.f, fy - y0));
		for (int x = 0; x < mw; x++) {
			float fx = (x + 0.5f) * W / mw - 0.5f;
			int x0 = std::max(0, (int)fx), x1 = std::min(W - 1, x0 + 1);
			float wx = std::min(1.f, std::max(0.f, fx - x0));
			for (int c = 0; c < 3; c++) {
				auto px = [&](int xx, int yy) { return rgb[((size_t)yy * W + xx) * 3 + c] / 255.f; };
				float v = (px(x0, y0) * (1 - wx) + px(x1, y0) * wx) * (1 - wy) + (px(x0, y1) * (1 - wx) + px(x1, y1) * wx) * wy;
				src[((size_t)c * mh + y) * mw + x] = v;
			}
		}
	}

	float zero = 0.f;
	std::vector<Ort::Value> rec;
	for (int i = 0; i < 4; i++) {
		int64_t shp[4] = {1, 1, 1, 1};
		rec.push_back(Ort::Value::CreateTensor<float>(mem, &zero, 1, shp, 4));
	}
	const char *in_names[6] = {"src", "r1i", "r2i", "r3i", "r4i", "downsample_ratio"};
	const char *out_names[5] = {"pha", "r1o", "r2o", "r3o", "r4o"};
	int64_t src_shape[4] = {1, 3, mh, mw}, dsr_shape[1] = {1};
	std::vector<uint8_t> out((size_t)mw * mh);
	for (int it = 0; it < iters; it++) {
		std::vector<Ort::Value> ins;
		ins.push_back(Ort::Value::CreateTensor<float>(mem, src.data(), src.size(), src_shape, 4));
		for (auto &r : rec) ins.push_back(std::move(r));
		ins.push_back(Ort::Value::CreateTensor<float>(mem, &dsr, 1, dsr_shape, 1));
		auto outs = s.Run(Ort::RunOptions{nullptr}, in_names, ins.data(), 6, out_names, 5);
		const float *pha = outs[0].GetTensorData<float>();
		for (size_t i = 0; i < out.size(); i++) out[i] = (uint8_t)(std::min(1.f, std::max(0.f, pha[i])) * 255.f + 0.5f);
		rec.clear();
		for (int i = 1; i <= 4; i++) rec.push_back(std::move(outs[i]));
	}
	FILE *fp = fopen(argv[4], "wb");
	fprintf(fp, "P5 %d %d 255\n", mw, mh);
	fwrite(out.data(), 1, out.size(), fp);
	fclose(fp);
	return 0;
}
