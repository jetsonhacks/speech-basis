#!/usr/bin/env bash
# Fetch or check the Silero VAD model. One ONNX file, which the library runs on ONNX Runtime (CPU);
# there is no server.
#
#   setups/silero.sh setup     one time: the pinned model into $SPEECH_BASIS_MODELS_DIR/silero-vad/model
#   setups/silero.sh status
#
# The release and checksum here match the library's VAD, which refuses any other file.
set -euo pipefail

MODELS="${SPEECH_BASIS_MODELS_DIR:-$HOME/.cache/speech-basis}"  # never part of the repository
MODEL_DIR="$MODELS/silero-vad/model"
MODEL="$MODEL_DIR/silero_vad.onnx"

SILERO_RELEASE=v6.2.1
SILERO_COMMIT=7e30209a3e901f9842f81b225f3e93d8199902b1
SILERO_SHA256=1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3
SILERO_URL="https://raw.githubusercontent.com/snakers4/silero-vad/$SILERO_COMMIT/src/silero_vad/data/silero_vad.onnx"

say() { printf '%s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }
verified() { [[ -f "$MODEL" ]] && echo "$SILERO_SHA256  $MODEL" | sha256sum --check --status; }

cmd_setup() {
  if verified; then say "Silero VAD $SILERO_RELEASE already in $MODEL_DIR"; return; fi
  command -v curl >/dev/null || die "curl is required"
  mkdir -p "$MODEL_DIR"
  say "Fetching Silero VAD $SILERO_RELEASE ($SILERO_COMMIT)"
  curl -fsSL -o "$MODEL.part" "$SILERO_URL" || die "download failed"
  echo "$SILERO_SHA256  $MODEL.part" | sha256sum --check --status || { rm -f "$MODEL.part"; die "checksum mismatch"; }
  mv "$MODEL.part" "$MODEL"
  say "Silero VAD set up in $MODEL_DIR"
}

cmd_status() {
  if verified; then say "Silero VAD $SILERO_RELEASE at $MODEL"; else say "Silero VAD is not set up: run setups/silero.sh setup"; exit 1; fi
}

case "${1:-}" in
  setup) cmd_setup ;;
  status) cmd_status ;;
  *) sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
