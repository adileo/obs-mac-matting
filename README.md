# obs-mac-matting — AI background removal for OBS Studio on macOS (Apple Silicon)

![License: GPL v2](https://img.shields.io/badge/License-GPLv2-blue.svg)
![Platform: macOS arm64](https://img.shields.io/badge/Platform-macOS%20arm64-informational)
![OBS 33](https://img.shields.io/badge/OBS-33-302E31)

**obs-mac-matting** is an OBS Studio filter for **Apple Silicon Macs** that removes, blurs or
replaces your webcam background in real time, **without a green screen**. It uses AI
**video matting**, which predicts a soft alpha value for every pixel, so hair and soft edges
come out clean and the matte stays stable from frame to frame.

It offers two engines:

- **Robust Video Matting (RVM)**: fully automatic, no setup.
- **Background Matting V2 (BGMv2)**: you take one photo of the empty scene, and the
  filter treats everything that differs from it as the subject. It's more accurate
  (ears, hair, objects you hold), as long as the camera doesn't move.

It's a macOS port of **[obs-ai-matting](https://github.com/ale200x/obs-ai-matting)** by ale200x
(Linux + NVIDIA). It uses the same **[Robust Video Matting (RVM)](https://github.com/PeterL1n/RobustVideoMatting)**
model and the same **auto light match**: the subject's exposure and white balance follow
the background you put behind them, so you look like you're *in* the scene instead of pasted
on top of it.

## What's different on the Mac

| | obs-ai-matting (Linux) | **obs-mac-matting** |
|---|---|---|
| Inference | ONNX Runtime + CUDA | ONNX Runtime + **CoreML** (Neural Engine / GPU), CPU fallback |
| Compositing | CPU, full resolution, on the render thread | **GPU shader**: matte uploaded at inference size, upsampled on the GPU |
| Blur | CPU box blur | GPU separable gaussian (half resolution) |
| Model loading | on the UI thread | on the worker thread (CoreML compiles the model without freezing OBS) |
| Models | manual download | **"Download model" button** in the filter |
| Engines | RVM | RVM, plus **BGMv2 with a background photo** |
| RVM `downsample_ratio` | fixed ratio (0.4 / 0.75 / 1.0) | derived from a fixed **internal resolution** (192 / 256 / 320 px), see below |

The render thread does no CPU work at full resolution. Each camera frame goes into a small
ring of GPU textures, and only a downscaled copy at matte size is sent to the CPU for
inference. The matte is then composited over **the same frame it was computed on**, so
nothing smears when you move. obs-ai-matting composites the same way.

## Speed (Apple M4 Pro, ms per inference)

| Model | Matte size | CPU | Neural Engine (CoreML) |
|---|---|---|---|
| RVM ResNet50 | 720 px, 256 px internal | 28 | **30** |
| RVM MobileNetV3 | 720 px, 256 px internal | **16** | 19 |
| BGMv2 MobileNetV2 | 720×400 | 12 | **15** (base on the Neural Engine + refiner on the CPU) |

All of them run in real time. The Neural Engine is the default because it takes the load
off the CPU.

**BGMv2 on the Neural Engine.** BGMv2's refinement step picks a different number of
pixels on every frame, sometimes zero, and CoreML can't run that graph. The plugin
therefore uses the official model split in two by `tools/split_bgm.py`:

- the **base network** (the heavy, fixed-shape half) runs on the Neural Engine;
- the small **refiner** runs on 4 CPU threads.

The split is exact: same weights, same matte. Measured live in OBS at 720 px, 60 fps:
OBS went from ~500% to **~225% CPU**.

**No busy-waiting.** ONNX Runtime's CPU threads busy-wait between frames by default. The
plugin turns that off (`session.intra_op.allow_spinning=0`). For the same BGMv2 work,
that alone took CPU use from ~570% to ~380%, and inference got faster.

### Why RVM's "internal resolution" matters

RVM first looks at a downscaled copy of the frame to work out *who* the subject is, then
refines the edges at full matte size. If that first pass runs at too high a resolution,
the model loses thin parts. At 720 px × 0.75 it worked at 540 px and regularly dropped the
ears. The authors suggest 256–512 px, and in our tests 256 px kept the ears intact. The
filter therefore fixes the internal resolution (default 256 px) and derives
`downsample_ratio` from the matte size, so changing the quality no longer reintroduces
the problem. As a bonus, RVM ResNet50 at 720 px went from 61 ms to 23 ms.

## Install

1. Download `obs-mac-matting-<version>-macos-arm64.zip` from the
   [releases](https://github.com/adileo/obs-mac-matting/releases), quit OBS, then:

   ```bash
   unzip obs-mac-matting-*-macos-arm64.zip
   mkdir -p ~/Library/Application\ Support/obs-studio/plugins
   mv obs-mac-matting.plugin ~/Library/Application\ Support/obs-studio/plugins/
   xattr -dr com.apple.quarantine ~/Library/Application\ Support/obs-studio/plugins/obs-mac-matting.plugin
   ```

   The plugin is ad-hoc signed, not notarized, so the `xattr` line is needed for a
   downloaded copy.

2. Start OBS. Right-click your camera → **Filters** → **+** → **AI Background (Mac Matting)**.
3. Press **Download model** in the filter, once for each model you want to use. The model goes to
   `~/Library/Application Support/obs-mac-matting/models/`. Alternatively, run
   `scripts/download-models.sh`.

## Usage

**Model**:

- **RVM ResNet50** (default) or **RVM MobileNetV3**: automatic.
- **BGMv2 with background photo**:
  1. Lock your camera's exposure, white balance and focus.
  2. Press **Capture background**.
  3. Step out of the frame during the 5-second countdown. The filter averages 12 frames.

  The photo is saved per camera source in
  `~/Library/Application Support/obs-mac-matting/plates/` and reloaded on the next OBS
  start. Recapture it whenever you move the camera or the light changes. Things that
  weren't in the photo (a chair you moved, your shadow on the wall) count as subject.
  BGMv2 handles high resolutions well: try the 1280 quality.

**Background**:

- **Transparent**: outputs the subject with alpha. Put any image, video or color source
  *below* the camera in your scene.
- **Blur**: blurs the background, NVIDIA Broadcast style.
- **Match lighting to background (auto)**: pick the background source, or the whole scene.
  The plugin measures "the scene without you" and gently pulls exposure and white balance
  toward it. Use **Match strength** to control how much.
- **Brightness / gamma** help in low light. They are also applied to the frame the model sees.
- **Matte quality** (384 / 512 / 720 / 1280 / 1920) sets the matte resolution.
- **Model resolution** (RVM only, 192 / 256 / 320 px) is the internal resolution
  explained above.
- **Inference device**: Neural Engine (default), GPU, or CPU. For BGMv2 it applies to the
  base network. If CoreML can't run the model, the plugin falls back to the CPU and logs it.
- **Fast movement**: motion blur is the main enemy of any matting model. A faster camera
  shutter (1/100–1/125 s instead of 1/50) helps more than any setting.

The **Status** line shows the device actually in use and the inference time.

### Measuring latency

Start OBS with `OBS_MAC_MATTING_STATS=1` to log a line every 2 s:

```bash
OBS_MAC_MATTING_STATS=1 /Applications/OBS.app/Contents/MacOS/OBS
```

```
[obs-mac-matting] stats 1920x1080 matte 512x288 | CoreML (Neural Engine) | infer 31.0 ms (30/s) | age 45.2 ms | render 60 fps
```

`age` is how old the displayed frame is, which is the latency a viewer perceives.

`OBS_MAC_MATTING_DUMP=<folder>` saves what the model sees and the matte it returns every
3 seconds (`*-input.ppm`, `*-matte.pgm`). `tools/matte.cpp` runs RVM on one of those
frames offline, which is handy for comparing settings.

## Build from source

Requirements: Xcode command line tools, CMake ≥ 3.24, Homebrew, and OBS Studio 33 in
`/Applications`.

```bash
scripts/fetch-deps.sh          # ONNX Runtime 1.32 (arm64), libobs 33.0.3 headers, SIMDe
cmake -B build
cmake --build build
cmake --install build          # -> ~/Library/Application Support/obs-studio/plugins/
```

The bundle carries its own ONNX Runtime under a private name
(`Contents/Frameworks/libomm-onnxruntime.dylib`), so it cannot clash with other plugins
that ship a different ONNX Runtime.

Benchmark tool:

```bash
cmake --build build --target omm-bench
build/omm-bench ~/Library/Application\ Support/obs-mac-matting/models/rvm_resnet50_fp32.onnx coreml-ane 512 0.75
```

## How the auto light match works

Every 15 frames the filter renders the chosen background source at 64×36 on the GPU and
takes its alpha-weighted mean color. The worker computes the subject's alpha-weighted mean
color on the small inference buffer. Two gains are derived from these means:

- a **partial exposure** gain, `(Yb/Yf)^0.55`, clamped to 0.70–1.40;
- **per-channel white balance** gains, clamped to 0.75–1.33.

The gains are smoothed with an EMA, so they settle in about 0.5–1 s, and applied in the
shader. The subject statistics are measured before the adjustment, so there is no feedback
loop. The algorithm is the one in obs-ai-matting.

## Credits & license

- Original plugin, matting pipeline and auto light match:
  **[obs-ai-matting](https://github.com/ale200x/obs-ai-matting)** © 2026 ale200x, GPL-2.0.
- Matting models, not bundled, each downloaded separately from its official release:
  - **[Robust Video Matting](https://github.com/PeterL1n/RobustVideoMatting)** by Peter Lin
    et al. (GPL-3.0).
  - **[Background Matting V2](https://github.com/PeterL1n/BackgroundMattingV2)** by Lin,
    Ryabtsev et al. (MIT, © University of Washington). The split version is published in
    this repo's [`models-v1` release](https://github.com/adileo/obs-mac-matting/releases/tag/models-v1).
- Inference: **[ONNX Runtime](https://onnxruntime.ai/)** (MIT), bundled. Its license is in
  `Contents/Resources/LICENSE-onnxruntime.txt`.

This plugin is derived from obs-ai-matting and links `libobs`, so it is released under the
**GNU GPL version 2** (see [LICENSE](LICENSE)).
