# litert-lm-tensor-g5-npu

Run your **own AOT-compiled LLM on the Google Tensor G5 NPU (EdgeTPU)** of a Pixel 10, using LiteRT-LM built from source.

This repo is two things:

1. **A working recipe to get a custom `.litertlm` model *running* on the Tensor G5 NPU at full speed** — by building a version-matched LiteRT-LM runtime + Google Tensor dispatch shim from source. This gets past the public-frontier blocker ([LiteRT #7787](https://github.com/google-ai-edge/LiteRT/issues/7787): "no working public runtime+dispatcher+toolchain combo") and reaches real EdgeTPU execution (hundreds of tok/s prefill).
2. **A complete, data-backed map of which quantization recipes produce *clean* output and which don't.** Short version: getting the NPU to *run* is solvable from public sources; getting it to produce *correct* tokens for a custom fine-tune is **not**, because EdgeTPU requires statically-quantized activations (`wNa8o8`) and the quantizer that produces them is Google-internal. Every public recipe fails, each for a different reason. The full matrix is below so you don't have to rediscover it.

> **Honest status.** Runtime + dispatch: **solved** (EdgeTPU executes, benchmark prints tok/s). Clean output for a custom-quantized model: **not achievable with public tooling** — see [The quantization wall](#the-quantization-wall). If you only need a model Google already published (`litert-community` Tensor G5 builds use `wNa8o8`), it runs clean here. If you fine-tuned your own and quantized it with public tools, it will run but emit garbage.

---

## TL;DR

```bash
# 1. Build the version-matched runtime + dispatch shim from source (host: macOS/Linux + NDK)
./build.sh

# 2. Push everything + your model to the device and run on NPU
./run.sh /path/to/your_model_tensor_g5.litertlm "전동성당은 언제 지어졌어?"
```

You need: a Pixel 10 (Tensor G5), `adb`, an NDK (r28b+), and a `.litertlm` already AOT-compiled for `Tensor_G5`.

> ⚠️ **Pass an absolute `--model_path`.** The NPU dispatch library directory is derived from the model file's *parent directory*. A relative path like `model.litertlm` has no parent → the dispatch shim is never loaded → `DISPATCH_OP unresolved`. `run.sh` already uses an absolute path; if you invoke `litert_lm_main` by hand, do the same.

### Or skip the build: download a prebuilt runtime

Prebuilt `litert_lm_main` + `libLiteRtDispatch_GoogleTensor.so` + runtime libs are attached to the [Releases](../../releases). **Each release is tagged to mirror the exact upstream LiteRT-LM version it was built from** (e.g. `v0.14.0-alpha.0`), so you can match it to the framework your model was compiled with at a glance. A `VERSIONS.txt` inside the tarball records the exact LiteRT-LM tag, `@litert` commit, Bazel, and NDK used. The prebuilt `litert_lm_main` includes the sampler-flags patch (see [Build](#build-buildsh)).

```bash
tar xzf litert-g5-npu-runtime-*-android-arm64.tar.gz && cd litert-g5-npu-runtime-*/
adb push litert_lm_main lib/*.so /path/to/your_model.litertlm /data/local/tmp/litert-npu/
adb shell "cd /data/local/tmp/litert-npu && LD_LIBRARY_PATH=. \
  ./litert_lm_main --backend=npu --model_path=/data/local/tmp/litert-npu/your_model.litertlm --input_prompt='...'"
```

---

## The core idea: version matching (this is the part that works)

LiteRT NPU on Google Tensor has **three** moving pieces that must agree:

| Piece | What it is | Where it comes from |
|---|---|---|
| **Model** | `*_tensor_g5.litertlm` | AOT-compiled by the Tensor SDK Beta compiler (`ai-edge-litert-sdk-google-tensor`) on top of a specific `ai-edge-litert-nightly` framework |
| **Runtime** | `litert_lm_main` / `litertlm-android` | the LiteRT-LM + LiteRT runtime that loads the model |
| **Dispatch shim** | `libLiteRtDispatch_GoogleTensor.so` | thin C++ layer that `dlopen`s the device's `/vendor/lib64/libedgetpu_litert.so` (EdgeTPU) |

The `GOOGLE` backend only exists in **nightly (`2.2.0.dev*`)** builds — stable `2.1.5` reports `Unsupported backend id: GOOGLE`, so your model is effectively pinned to a nightly framework. But the only **publicly prebuilt** dispatch shim ships in the LiteRT `v2.1.5` release. Newer-than-2.1.5 model vs 2.1.5 dispatch ⇒ ABI/format mismatch ⇒ `Failed to initialize SB` and `DISPATCH_OP` unresolved.

LiteRT `v2.1.5` even documents the break: its release notes say *"Removed libLiteRt.so dependency from GPU Accelerator and Dispatch API shared libraries"* — i.e. the dispatch ABI changed at that version. And `CheckRuntimeCompatibility()` in the dispatch source returns OK unconditionally, so the mismatch surfaces as a hard failure deep in initialization rather than a clean version error.

**Fix:** build `litert_lm_main` and `dispatch_api_so` from the **same LiteRT-LM tag whose `@litert` pin matches your model's framework**. They are then guaranteed consistent. This repo pins **LiteRT-LM `v0.14.0-alpha.0`** (its `WORKSPACE` pins `@litert` to commit `43d8b4f...`, a `2.2.0.dev` tree). If you compiled your model with a different nightly, change `LITERTLM_TAG` in `build.sh` to the tag whose `@litert` pin matches.

With this done, the NPU **runs**: dispatch shim loads, `SouthBound symbols resolved by 'libedgetpu_litert.so'`, EdgeTPU executes, the benchmark prints prefill/decode tok/s. This already beats every public combo reported in #7787 (those SIGABRT or fall back to CPU).

---

## The quantization wall

Getting the NPU to *run* is necessary but not sufficient. Whether it emits **clean tokens or garbage** depends entirely on how the model's **activations** are quantized. EdgeTPU's compiled-model profile requires **static int8 activations** (`wNa8o8` = int4/8 weights, static int8 activations, int8 outputs). The official Tensor SDK FAQ says this directly: *"force-quantizing a trained FP16 model with PTQ does not match the Tensor NPU hardware profile (wNa8o8) and has a high failure rate — use the official QAT mobile checkpoints."*

The catch: **the quantizer that emits `wNa8o8` is Google-internal.** Google's own `litert-community` Tensor G5 models are built with it and run clean. Public quantization tools (`ai_edge_quantizer`, the Tensor SDK Beta compiler's recipes) cannot reproduce it. We tested every public path on a custom fine-tune (Gemma-4 E2B + LoRA). All fail, each differently:

### The matrix

Device: Pixel 10 / Pixel 10 Pro (Tensor G5), EdgeTPU southbound runtime `0.14`. Same prompt, same runtime, same dispatch shim — only the model's quantization differs.

| Quantization recipe | Activations | NPU result | Why |
|---|---|---|---|
| `dynamic_wi4` (int4) | dynamic | ❌ **garbage** | EdgeTPU silently mishandles dynamic-quant ops → corrupted logits → token-soup |
| `mixed_wNa8` / "b32" (PTQ) | dynamic | ❌ **garbage** | same — dynamic activations |
| "b32" on a **QAT** base | dynamic | ❌ **garbage** | QAT base alone does **not** help; the activation *quantization scheme* is what matters, not the training |
| `weight_only_wi4` (afp32) | fp32 | ❌ **error** | `INVALID_ARGUMENT: Unsupported table element type: 1` — EdgeTPU dispatch can't consume fp32 activations; decode never starts |
| `weight_only_wi8` / `dynamic_wi8` | (int8 weights) | ❌ **won't compile** | AOT hits a size ceiling — int8 weights are too large; `apply_plugin` runs for hours then fails |
| **`wNa8o8`** (Google-internal) | **static int8** | ✅ **clean** | the only recipe EdgeTPU accepts — and it's not public |

Sanity check that this is a *quantization* wall and not a firmware/version one: Google's official `litert-community` `gemma-4-E2B-it_Google_Tensor_G5.litertlm` runs **clean on the exact same device + runtime + southbound 0.14** (`"What is the capital of France?"` → `"The capital of France is Paris."`, decode 14.7 tok/s). Same warnings, clean output. So the device and our runtime are fine; the gap is purely the activation-quantization recipe.

**Bottom line:** if you have a model Google quantized (`wNa8o8`), this repo runs it cleanly on-device. If you fine-tuned your own, you can make it *run* on the NPU but not produce correct output — until Google ships a public `wNa8o8`-capable quantizer. The practical deliverable for a custom model today is **CPU (XNNPACK)**, which handles every public quantization correctly (see [Measured results](#measured-results)).

---

## Build (`build.sh`)

Host requirements:
- macOS (Apple Silicon) or Linux x86_64/arm64
- Android NDK **r28b or newer** (set `ANDROID_NDK_HOME`)
- Android SDK with a plain-numbered platform installed, e.g. `platforms;android-36` (set `ANDROID_HOME`)
- `bazelisk` (auto-fetches the pinned Bazel `7.6.1`), `git`, `git-lfs`
- ~125 GB free disk for the Bazel build tree

What it does:
1. clones LiteRT-LM at `$LITERTLM_TAG`
2. `git lfs pull` (the `prebuilt/android_arm64/*.so` are LFS pointers otherwise — see gotchas)
3. `bazel build --config=android_arm64 //runtime/engine:litert_lm_main`
4. `bazel build --config=android_arm64 @litert//litert/vendors/google_tensor/dispatch:dispatch_api_so`

Outputs:
- `bazel-bin/runtime/engine/litert_lm_main` (arm64 CLI, ~36 MB)
- `bazel-bin/external/litert/litert/vendors/google_tensor/dispatch/libLiteRtDispatch_GoogleTensor.so`
- `prebuilt/android_arm64/*.so` (runtime/accelerator libs)

First build pulls in TensorFlow/XLA and takes a while (tens of minutes on an M-series Mac). See [docs/gotchas.md](docs/gotchas.md) for the failures you will likely hit (Xcode license, `$HOME`, git-lfs) and the one-line fixes.

> **Sampling note.** Upstream `litert_lm_main` decodes **greedy** only. `build.sh` applies [`patches/0001-litert_lm_main-sampler-flags.patch`](patches/) (a ~15-line patch setting `SessionConfig::GetMutableSamplerParams()`) to add `--sampler_type`/`--top_k`/`--top_p`/`--temperature` — this is also what the prebuilt Release binary contains. Set `APPLY_PATCHES=0` to build pristine upstream instead. Note the CPU/EdgeTPU sampler factory in this tree only implements **TOP_P** (TOP_K and explicit GREEDY return `UNIMPLEMENTED`); `TopPSampler` takes both `k` and `p`, so route a top-k request through TOP_P. Sampling does **not** rescue garbage output — corrupted logits produce garbage under greedy *and* sampling identically.

---

## Run (`run.sh`)

```bash
./run.sh /path/to/your_model_tensor_g5.litertlm "your prompt"
```

It pushes `litert_lm_main`, `libLiteRtDispatch_GoogleTensor.so`, `prebuilt/android_arm64/*.so`, and your model to `/data/local/tmp/litert-npu`, then runs with an **absolute** `--model_path` (required for dispatch — see the TL;DR warning):

```bash
adb shell "cd /data/local/tmp/litert-npu && \
  LD_LIBRARY_PATH=/data/local/tmp/litert-npu ./litert_lm_main \
  --backend=npu --model_path=/data/local/tmp/litert-npu/model.litertlm \
  --input_prompt='your prompt'"
```

Benchmarking (tok/s, TTFT) is on by default and printed at the end.

**Memory:** the EdgeTPU maps the model weights into a large dma-buf (~1.4 GB for a 2.8 GB int4 model). On a 12 GB device that needs most of RAM free, or you get `Could not map dma-buf ... No space left on device`. Reboot the phone and run immediately (`run.sh --reboot`) to get maximum free RAM (we saw `MemAvailable` go from ~3 GB to ~8–12 GB after a reboot).

---

## Measured results

Device: Pixel 10 / Pixel 10 Pro (Tensor G5). EdgeTPU southbound runtime `0.14`; `edgetpu_performance_mode` is **off** (requires southbound `>=0.18`, not in any public firmware as of mid-2026), so NPU decode is un-optimized.

| Backend | Model (quant) | Output | Decode tok/s | Prefill tok/s | TTFT | Notes |
|---|---|---|---|---|---|---|
| CPU (XNNPACK) | custom int8 (5.0 GB) | ✅ clean | 6.0 | 109 | 1.1 s | bigger weights → slower decode |
| CPU (XNNPACK) | custom int4 "b32" (2.9 GB) | ✅ clean | 13.0 | — | — | ~2× faster than int8 (bandwidth-bound) |
| NPU (Tensor G5) | **official `wNa8o8`** | ✅ clean | 14.7 | 91 | 0.30 s | Google-quantized; the one clean NPU path |
| NPU (Tensor G5) | custom int4 / b32 / QAT-b32 | ❌ garbage | ~10–11 | 386–605 | 0.29 s | runs at full speed but logits corrupted |
| NPU (Tensor G5) | custom weight-only int4 | ❌ error | — | — | — | `Unsupported table element type` at decode |

Takeaways:
- **Decode is memory-bandwidth bound** → smaller weights decode faster (int4 ≈ 2× int8 on CPU).
- **NPU decode is only modestly faster than CPU** here (14.7 vs 13.0) because `performance_mode` is locked off by firmware. NPU's real advantage on this firmware is **prefill/TTFT** (hundreds of tok/s).
- For a **custom model**, CPU int4 is the shippable choice today: clean, ~13 tok/s, no quantizer gating.

---

## Known issues & red herrings

### `edgetpu_performance_mode unsupported (got 0.14, requires >=0.18)` — red herring
This warning appears on **every** model, including the official one that runs clean. It only means the EdgeTPU performance optimization is skipped (you lose some speed); it does **not** affect correctness and is **not** the cause of garbage. `0.18` ships in the device's vendor partition via system OTA; as of mid-2026 the latest public Pixel 10 firmware is still `0.14`, so it can't be enabled.

### `contradictory buffer requirements ... 5124 vs 5184` (16-alignment) — red herring
The Beta compiler pads the per-step logits buffer to a multiple of 16 (`ceil(1281/16)*16 = 1296`, `5184 = 1296×4`) while the open runtime expects `1281` (`5124`). This **looks** like it would misalign logits, and we initially suspected it. It is **not** the cause of garbage: the official clean model emits the same warning. (Recompiling with `cache_length=1279` so `cache_length+1` is a multiple of 16 removes the warning but does **not** change garbage output.) The real cause is the activation quantization scheme — see [The quantization wall](#the-quantization-wall).

### Garbage output on a custom model — expected, see the wall
If your model runs but emits multilingual token-soup, it's the quantization wall, not a bug in this runtime. There is no public fix today. Use CPU.

### Short shelf-life
The built binaries are pinned to one nightly `@litert` commit. They only match models compiled against that same framework. Nightlies move fast; rebuild from the tag matching your model. If Google ships official prebuilt Google Tensor dispatch runtimes, prefer those.

### Access / hardware gating
- The AOT **compiler** requires Tensor SDK Beta access (separate signup). This repo does **not** redistribute the compiler or any model weights — only the open-source runtime + dispatch shim built from public LiteRT sources.
- Google Tensor NPU is currently Tensor G5 only (Pixel 10 family).

---

## What's in this repo

```
build.sh            # clone + apply patches + build litert_lm_main + dispatch_api_so
run.sh              # push to device + run on NPU (absolute model_path)
package-release.sh  # bundle built artifacts into a versioned release tarball
patches/            # optional source patches build.sh applies (sampler flags)
docs/gotchas.md     # the build/run failures you'll hit, with fixes
LICENSE             # Apache-2.0 (this repo's scripts/docs)
NOTICE              # attribution for LiteRT / LiteRT-LM
```

This repo contains **no model weights and no AOT compiler**. Bring your own `.litertlm`.

---

## Attribution

Built on Google's open-source [LiteRT](https://github.com/google-ai-edge/LiteRT) and [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM) (Apache-2.0). `libLiteRtDispatch_GoogleTensor.so` and the runtime libs are compiled/redistributed unmodified from those sources; `litert_lm_main` is built from LiteRT-LM **with the sampler-flags patch in `patches/`** applied (`APPLY_PATCHES=0` builds it unmodified). Some bundled runtime libs wrap third-party components (e.g. `libwebgpu_dawn.so` is BSD-3-Clause). This repo redistributes **no model weights, no AOT compiler, and not the device's proprietary EdgeTPU runtime** (it is loaded from the device, never bundled). Full per-artifact attribution and modification notices are in [`NOTICE`](NOTICE); the scripts/patches/docs here are Apache-2.0 (`LICENSE`).

Not affiliated with or endorsed by Google.
