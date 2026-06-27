#!/usr/bin/env bash
#
# Bundle the built runtime + dispatch shim + prebuilt libs into a single
# release tarball, named after the exact upstream version it was built from so
# compatibility is obvious at a glance.
#
# The release tag should mirror the LiteRT-LM tag, e.g.  litert-lm-v0.14.0-alpha.0
# so a user can match it to the framework their model was compiled with.
set -euo pipefail

SRC_DIR="${SRC_DIR:-$(pwd)/litert-lm-src}"
OUT_DIR="${OUT_DIR:-$(pwd)/dist}"

cd "$SRC_DIR"

# --- read the exact versions we built from ------------------------------------
LITERTLM_TAG="$(git describe --tags --always 2>/dev/null || echo unknown)"
LITERTLM_COMMIT="$(git rev-parse HEAD)"
LITERT_REF="$(grep -E '^LITERT_REF' WORKSPACE | sed -E 's/.*"([0-9a-f]+)".*/\1/')"
BAZEL_VER="$(cat .bazelversion 2>/dev/null || echo unknown)"
NDK_VER="$(basename "${ANDROID_NDK_HOME:-unknown}")"

MAIN="bazel-bin/runtime/engine/litert_lm_main"
DISPATCH="bazel-bin/external/litert/litert/vendors/google_tensor/dispatch/libLiteRtDispatch_GoogleTensor.so"
PREBUILT="prebuilt/android_arm64"

[ -f "$MAIN" ]     || { echo "missing $MAIN (run ./build.sh first)"; exit 1; }
[ -f "$DISPATCH" ] || { echo "missing $DISPATCH (run ./build.sh first)"; exit 1; }

# --- stage --------------------------------------------------------------------
NAME="litert-g5-npu-runtime-${LITERTLM_TAG}-android-arm64"
STAGE="$OUT_DIR/$NAME"
rm -rf "$STAGE"; mkdir -p "$STAGE/lib"

cp "$MAIN" "$STAGE/"
cp "$DISPATCH" "$STAGE/lib/"
cp "$PREBUILT"/*.so "$STAGE/lib/" 2>/dev/null || true

cat > "$STAGE/VERSIONS.txt" <<EOF
Built from upstream:
  LiteRT-LM tag    : $LITERTLM_TAG
  LiteRT-LM commit : $LITERTLM_COMMIT
  @litert pin      : $LITERT_REF
  Bazel            : $BAZEL_VER
  Android NDK      : $NDK_VER
  Target           : android_arm64 (arm64-v8a)

Compatibility:
  Matches .litertlm models AOT-compiled on the framework this @litert pin
  corresponds to (2.2.0.dev tree). Models compiled with a different nightly
  may mismatch (see README "Known issues" / version matching).

Run (NPU needs an ABSOLUTE --model_path; dispatch dir = model file's parent):
  adb push litert_lm_main lib/*.so <your_model.litertlm> /data/local/tmp/litert-npu/
  adb shell "cd /data/local/tmp/litert-npu && LD_LIBRARY_PATH=. \\
    ./litert_lm_main --backend=npu \\
    --model_path=/data/local/tmp/litert-npu/<your_model>.litertlm --input_prompt='...'"
EOF

# --- pack ---------------------------------------------------------------------
cd "$OUT_DIR"
tar -czf "$NAME.tar.gz" "$NAME"
shasum -a 256 "$NAME.tar.gz" > "$NAME.tar.gz.sha256"

echo ">> packaged:"
echo "   $OUT_DIR/$NAME.tar.gz"
echo "   $OUT_DIR/$NAME.tar.gz.sha256"
echo
echo ">> suggested GitHub release tag: ${LITERTLM_TAG}   (mirrors upstream LiteRT-LM)"
echo "   gh release create ${LITERTLM_TAG} $OUT_DIR/$NAME.tar.gz $OUT_DIR/$NAME.tar.gz.sha256 \\"
echo "     --title '${LITERTLM_TAG} (Tensor G5 NPU runtime)' --notes-file <notes.md>"
