#!/usr/bin/env bash
#
# Push the built runtime + dispatch shim + your model to a Pixel 10 and run
# inference on the Tensor G5 NPU.
#
#   ./run.sh /path/to/your_model_tensor_g5.litertlm "your prompt" [--reboot]
#
# --reboot reboots the phone first to free RAM (the EdgeTPU needs a ~1.4 GB
# dma-buf; on a 12 GB device a fresh boot is the reliable way to have it free).
set -euo pipefail

MODEL="${1:?usage: ./run.sh <model.litertlm> <prompt> [--reboot]}"
PROMPT="${2:-What is the tallest building in the world?}"
REBOOT="${3:-}"

SRC_DIR="${SRC_DIR:-$(pwd)/litert-lm-src}"
DEV=/data/local/tmp/litert-npu
ADB="${ADB:-adb}"

MAIN="$SRC_DIR/bazel-bin/runtime/engine/litert_lm_main"
DISPATCH="$SRC_DIR/bazel-bin/external/litert/litert/vendors/google_tensor/dispatch/libLiteRtDispatch_GoogleTensor.so"
PREBUILT="$SRC_DIR/prebuilt/android_arm64"

[ -f "$MAIN" ]     || { echo "missing $MAIN (run ./build.sh first)"; exit 1; }
[ -f "$DISPATCH" ] || { echo "missing $DISPATCH (run ./build.sh first)"; exit 1; }
[ -f "$MODEL" ]    || { echo "model not found: $MODEL"; exit 1; }

"$ADB" shell "mkdir -p $DEV"

echo ">> pushing binary + dispatch shim + prebuilt libs"
"$ADB" push "$MAIN" "$DEV/" >/dev/null
"$ADB" push "$DISPATCH" "$DEV/" >/dev/null
for so in "$PREBUILT"/*.so; do "$ADB" push "$so" "$DEV/" >/dev/null; done
"$ADB" shell "chmod 755 $DEV/litert_lm_main"

echo ">> pushing model ($(basename "$MODEL"))"
"$ADB" push "$MODEL" "$DEV/model.litertlm" >/dev/null

if [ "$REBOOT" = "--reboot" ]; then
  echo ">> rebooting device to free RAM"
  "$ADB" reboot
  "$ADB" wait-for-device
  until [ "$("$ADB" shell getprop sys.boot_completed 2>/dev/null | tr -d '\r')" = "1" ]; do sleep 3; done
fi

echo ">> running on NPU"
"$ADB" shell "cd $DEV && LD_LIBRARY_PATH=$DEV ./litert_lm_main \
  --backend=npu \
  --model_path=$DEV/model.litertlm \
  --input_prompt='$PROMPT'"
