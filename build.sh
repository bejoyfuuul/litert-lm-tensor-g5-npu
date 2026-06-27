#!/usr/bin/env bash
#
# Build a version-matched LiteRT-LM runtime + Google Tensor NPU dispatch shim
# from source, for running AOT-compiled .litertlm models on the Pixel 10
# Tensor G5 NPU (EdgeTPU).
#
# See README.md for the "why" and docs/gotchas.md for the failures this script
# pre-empts.
set -euo pipefail

# --- config -------------------------------------------------------------------
# LiteRT-LM tag whose WORKSPACE @litert pin matches your model's compile
# framework. v0.14.0-alpha.0 pins @litert to a 2.2.0.dev tree. If you compiled
# with a different nightly, change this to the matching tag.
LITERTLM_TAG="${LITERTLM_TAG:-v0.14.0-alpha.0}"
SRC_DIR="${SRC_DIR:-$(pwd)/litert-lm-src}"
# Apply the optional sampler-flags patch (adds --sampler_type/--top_k/--top_p/
# --temperature to litert_lm_main). This is what the prebuilt Release binary is
# built from. Set APPLY_PATCHES=0 to build pristine upstream instead.
APPLY_PATCHES="${APPLY_PATCHES:-1}"
PATCH_DIR="${PATCH_DIR:-$(pwd)/patches}"

# --- host prerequisites -------------------------------------------------------
: "${ANDROID_NDK_HOME:?set ANDROID_NDK_HOME to an NDK r28b+ (e.g. \$HOME/Library/Android/sdk/ndk/<ver>)}"
: "${ANDROID_HOME:?set ANDROID_HOME to your Android SDK (needs a plain-numbered platform, e.g. platforms;android-36)}"
export ANDROID_NDK_HOME ANDROID_HOME

command -v bazelisk >/dev/null || { echo "bazelisk not found (brew install bazelisk)"; exit 1; }
command -v git-lfs  >/dev/null || { echo "git-lfs not found (brew install git-lfs)";  exit 1; }

echo ">> NDK = $ANDROID_NDK_HOME"
echo ">> SDK = $ANDROID_HOME"
echo ">> tag = $LITERTLM_TAG"

# --- clone --------------------------------------------------------------------
if [ ! -d "$SRC_DIR" ]; then
  git clone --depth 1 --branch "$LITERTLM_TAG" \
    https://github.com/google-ai-edge/LiteRT-LM.git "$SRC_DIR"
fi
cd "$SRC_DIR"

# prebuilt/*.so are git-LFS files; without this they are 133-byte pointers and
# the final link fails with: "unknown directive: version".
git lfs install
git lfs pull

# --- patch (optional) ---------------------------------------------------------
# git apply is idempotent here via --reverse --check: skip if already applied.
if [ "$APPLY_PATCHES" = "1" ] && [ -d "$PATCH_DIR" ]; then
  for p in "$PATCH_DIR"/*.patch; do
    [ -e "$p" ] || continue
    if git apply --reverse --check "$p" 2>/dev/null; then
      echo ">> patch already applied: $(basename "$p")"
    else
      echo ">> applying patch: $(basename "$p")"
      git apply "$p"
    fi
  done
fi

# --- build --------------------------------------------------------------------
# --action_env=HOME: an XNNPACK build-identifier genrule reads $HOME and fails
# with "error loading config: $HOME is not defined" otherwise.
COMMON_FLAGS=(--config=android_arm64 --action_env=HOME="$HOME")

echo ">> building dispatch shim (libLiteRtDispatch_GoogleTensor.so)"
bazelisk build "${COMMON_FLAGS[@]}" \
  @litert//litert/vendors/google_tensor/dispatch:dispatch_api_so

echo ">> building litert_lm_main (arm64 CLI)"
bazelisk build "${COMMON_FLAGS[@]}" //runtime/engine:litert_lm_main

# --- report -------------------------------------------------------------------
DISPATCH="$SRC_DIR/bazel-bin/external/litert/litert/vendors/google_tensor/dispatch/libLiteRtDispatch_GoogleTensor.so"
MAIN="$SRC_DIR/bazel-bin/runtime/engine/litert_lm_main"
echo
echo ">> done."
echo "   binary   : $MAIN"
echo "   dispatch : $DISPATCH"
echo "   prebuilt : $SRC_DIR/prebuilt/android_arm64/*.so"
echo
echo "Next: ./run.sh /path/to/your_model_tensor_g5.litertlm \"your prompt\""
