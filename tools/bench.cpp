// bench — measures RVM inference speed with ONNX Runtime on macOS (CPU vs CoreML).
// Usage: bench <model.onnx> <cpu|coreml-all|coreml-gpu|coreml-ane> [long_side=512] [ratio=0.75] [frames=60]
#include <onnxruntime_cxx_api.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

int main(int argc, char **argv)
{
	if (argc < 3) {
		fprintf(stderr, "usage: %s model.onnx cpu|coreml-all|coreml-gpu|coreml-ane [long] [ratio] [frames] [static]\n", argv[0]);
		return 1;
	}
	std::string model = argv[1], ep = argv[2];
	int ml = argc > 3 ? atoi(argv[3]) : 512;
	float dsr = argc > 4 ? (float)atof(argv[4]) : 0.75f;
	int frames = argc > 5 ? atoi(argv[5]) : 60;
	bool stat = argc > 6 && atoi(argv[6]) != 0;
	int mw = (ml / 16) * 16, mh = ((int)(ml * 9.0 / 16.0) / 16) * 16;

	Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "bench");
	Ort::SessionOptions so;
	if (ep == "cpu") {
		so.SetIntraOpNumThreads((int)std::min(8u, std::thread::hardware_concurrency()));
	} else {
		std::unordered_map<std::string, std::string> o;
		o["ModelFormat"] = "MLProgram";
		o["MLComputeUnits"] = ep == "coreml-gpu" ? "CPUAndGPU" : ep == "coreml-ane" ? "CPUAndNeuralEngine" : "ALL";
		o["RequireStaticInputShapes"] = stat ? "1" : "0";
		o["ModelCacheDirectory"] = "/tmp/claude-501/s/243006242515/scratchpad/coreml-cache";
		so.AppendExecutionProvider("CoreML", o);
	}
	auto t0 = std::chrono::steady_clock::now();
	Ort::Session s(env, model.c_str(), so);
	auto t1 = std::chrono::steady_clock::now();
	printf("%s %s %dx%d dsr=%.2f load %.0f ms\n", model.c_str(), ep.c_str(), mw, mh, dsr,
	       std::chrono::duration<double, std::milli>(t1 - t0).count());

	Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
	std::vector<float> src((size_t)3 * mw * mh);
	for (size_t i = 0; i < src.size(); i++) src[i] = (float)((i * 2654435761u) % 255) / 255.f;
	float zero = 0.f;
	std::vector<Ort::Value> rec;
	for (int i = 0; i < 4; i++) {
		int64_t shp[4] = {1, 1, 1, 1};
		rec.push_back(Ort::Value::CreateTensor<float>(mem, &zero, 1, shp, 4));
	}
	const char *in_names[6] = {"src", "r1i", "r2i", "r3i", "r4i", "downsample_ratio"};
	const char *out_names[5] = {"pha", "r1o", "r2o", "r3o", "r4o"};
	int64_t src_shape[4] = {1, 3, mh, mw}, dsr_shape[1] = {1};
	double total = 0;
	int counted = 0;
	for (int f = 0; f < frames; f++) {
		std::vector<Ort::Value> ins;
		ins.push_back(Ort::Value::CreateTensor<float>(mem, src.data(), src.size(), src_shape, 4));
		for (auto &r : rec) ins.push_back(std::move(r));
		ins.push_back(Ort::Value::CreateTensor<float>(mem, &dsr, 1, dsr_shape, 1));
		auto a = std::chrono::steady_clock::now();
		auto outs = s.Run(Ort::RunOptions{nullptr}, in_names, ins.data(), 6, out_names, 5);
		auto b = std::chrono::steady_clock::now();
		double ms = std::chrono::duration<double, std::milli>(b - a).count();
		if (f < 3) printf("  frame %d: %.1f ms\n", f, ms);
		if (f >= 5) { total += ms; counted++; }
		rec.clear();
		for (int i = 1; i <= 4; i++) rec.push_back(std::move(outs[i]));
	}
	if (counted) printf("  steady: %.1f ms/frame (%.0f fps)\n", total / counted, 1000.0 * counted / total);
	return 0;
}
