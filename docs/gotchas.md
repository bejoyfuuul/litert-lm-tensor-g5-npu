# Gotchas

The build and run paths fail in a handful of predictable places. Each one below
is something this repo hit on a clean macOS (Apple Silicon) + Pixel 10 setup,
with the one-line fix.

## Build

### 1. `android_sdk_repository requires that at least one Android SDK Platform is installed`

The legacy `android_sdk_repository` rule scans `$ANDROID_HOME/platforms/android-<N>`
and parses `<N>` as an integer. A platform named `android-36.1` (extension
version) does **not** parse, so it reports "no platform installed" even though
one is there.

```bash
"$ANDROID_HOME/cmdline-tools/latest/bin/sdkmanager" "platforms;android-36"
```

Install any plain-numbered platform.

### 2. `You have not agreed to the Xcode license agreements` (macOS)

Bazel's Apple host toolchain uses the full Xcode at `/Applications/Xcode.app`
even if `xcode-select` points at the Command Line Tools. The build's host-tool
step then fails on the unaccepted license.

```bash
sudo xcode-select -s /Applications/Xcode.app/Contents/Developer
sudo xcodebuild -license accept
# optional: switch back afterwards
# sudo xcode-select -s /Library/Developer/CommandLineTools
```

### 3. `error loading config: $HOME is not defined` (XNNPACK genrule)

Bazel runs genrule actions with a sanitized environment, and the XNNPACK
`generate_build_identifier` genrule reads `$HOME`. Pass it through:

```bash
bazelisk build --config=android_arm64 --action_env=HOME="$HOME" //runtime/engine:litert_lm_main
```

(`build.sh` already does this.)

### 4. `unknown directive: version  >>> version https://git-lfs.github.com/spec/v1` (final link)

The `prebuilt/android_arm64/*.so` (e.g. `libGemmaModelConstraintProvider.so`)
are tracked with git-LFS. A `--depth 1` clone without LFS leaves them as
~133-byte pointer text files; the linker then tries to link the pointer text as
a shared object.

```bash
git lfs install
git lfs pull
```

(`build.sh` already does this.)

## Run

### 5. `DISPATCH_OP unresolved` / `You should provide the DispatchLibraryDir option to use NPU`

The NPU dispatch-library directory is derived from the **parent directory of the
model file path**. If you pass a relative `--model_path=model.litertlm`, its
parent path is empty, so the dispatch shim is never loaded and the EdgeTPU
custom op (`DISPATCH_OP`) stays unresolved. CPU runs don't care (no dispatch
needed), so this only bites on `--backend=npu`.

```bash
# wrong (relative): dispatch shim not found
./litert_lm_main --backend=npu --model_path=model.litertlm ...
# right (absolute): dispatch dir = /data/local/tmp/litert-npu
./litert_lm_main --backend=npu --model_path=/data/local/tmp/litert-npu/model.litertlm ...
```

(`run.sh` already uses an absolute path.)

### 6. `CANNOT LINK EXECUTABLE: library "libGemmaModelConstraintProvider.so" not found`

`litert_lm_main` dlopens the prebuilt runtime libs at startup. Push all of
`prebuilt/android_arm64/*.so` next to the binary and set `LD_LIBRARY_PATH` to
that directory. (`run.sh` does this.)

### 7. `Could not map dma-buf ... errno=No space left on device` (size ~1.4 GB)

Not disk — this is **memory**. The EdgeTPU maps the model weights into a large
dma-buf (~1.4 GB for a 2.8 GB int4 model). It needs that much *immediately free*
RAM; `MemAvailable` including reclaimable cache is not enough. On a 12 GB device,
reboot and run immediately:

```bash
./run.sh model.litertlm "prompt" --reboot
```

After a fresh boot `MemAvailable` is ~8 GB and the import succeeds.

### 8. Garbled output (token soup) on a custom-quantized model

This is the **quantization wall**, not a runtime bug. EdgeTPU requires static
int8 activations (`wNa8o8`), and public quantization tools can't produce them —
so a custom fine-tune runs on the NPU but emits garbage. See
[The quantization wall](../README.md#the-quantization-wall) for the full matrix.
There is no public fix today; ship on CPU.

Two things that **look** like the cause but are **not** (both appear on Google's
official model that runs clean on the same device):

- **16-alignment logits padding** (`contradictory buffer requirements 5124 vs
  5184`): the Beta compiler pads the logits buffer to a multiple of 16. We
  suspected this initially. Recompiling with `cache_length = 1279` (so
  `cache_length + 1` is a multiple of 16) removes the warning but does **not**
  change the garbage. Red herring.
- **Prompt template**: `litert_lm_main` sends a structured `{"role":"user", ...}`
  message, which the runtime templates correctly. A template mismatch would
  produce coherent-but-wrong text, not token soup. Not the cause.

Also note: sampling does not help. Corrupted logits produce identical garbage
under greedy and TOP_P sampling.
