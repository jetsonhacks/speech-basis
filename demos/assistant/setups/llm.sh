#!/usr/bin/env bash
# Set up, start, stop, or check the assistant's language model, on llama.cpp built here (no container),
# answering the OpenAI Chat Completions API at http://127.0.0.1:$LLM_PORT/v1. Which model depends on memory:
#   more than 12 GiB (Orin NX 16 GB, AGX Orin, AGX Thor): NVIDIA Nemotron 3.5 Bolt E4B, Gemma 4 E4B
#     post-trained by NVIDIA for local voice assistants; Q4_K_M, the only GGUF NVIDIA publishes (6.2 GB)
#   less (Orin Nano 8 GB, Orin NX 8 GB): Google's Gemma 4 E2B, Q4_0 (2.8 GB), the smallest that fits beside the
#     speech servers
# Both are open models. Their build, weights and logs live under $SPEECH_BASIS_MODELS_DIR/llama-cpp (by default
# ~/.cache/speech-basis), outside the repository.
#
#   setups/llm.sh setup    one time: build llama-server with CUDA (git, cmake, ninja, CUDA), fetch the GGUF
#   setups/llm.sh start
#   setups/llm.sh stop
#   setups/llm.sh status
#
# Environment: ASSISTANT_LLM (nemotron or gemma: the choice above, made by hand), LLM_PORT (default 8740),
# LLM_CTX (context tokens, default 8192); the build's own are in llama-cpp-build.sh.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROCESS="$HERE/../../../setups/server_process.py"  # the speech servers' own: stops only what these scripts started
MODELS="${SPEECH_BASIS_MODELS_DIR:-$HOME/.cache/speech-basis}"  # never part of the repository
LC="$(realpath -m "$MODELS/llama-cpp")"
BIN="$LC/src/build/bin/llama-server"
RUN="$LC/run"
PORT="${LLM_PORT:-8740}"
URL="http://127.0.0.1:$PORT"

GIB=$(( $(awk '/^MemTotal:/ {print $2}' /proc/meminfo) / 1048576 ))
CHOICE="${ASSISTANT_LLM:-$( (( GIB > 12 )) && echo nemotron || echo gemma )}"
case "$CHOICE" in
  nemotron)
    LABEL="Nemotron 3.5 Bolt E4B (Q4_K_M)"
    ALIAS=nemotron-3.5-bolt-e4b
    FILE=Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf
    WEIGHTS_REPO=nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB
    WEIGHTS_REV=1db54d5b12533ff1bcaa8e42cf4c667988a1f1be
    SHA256=c8af2b8aea10a690a1d9491db744a9446660173cb38fc489612b556615a69612 ;;
  gemma)
    LABEL="Gemma 4 E2B (Q4_0)"
    ALIAS=gemma-4-E2B-it
    FILE=gemma-4-E2B-it-Q4_0.gguf
    WEIGHTS_REPO=ggml-org/gemma-4-E2B-it-GGUF  # llama.cpp's own conversions
    WEIGHTS_REV=2a8538c2e2d4687953a86c422c7c623cfd022880
    SHA256=8e30dff3ac4c8434c49a7036fa15564bdbb6044e42bf04550bf1a096ad7e6a52 ;;
  *) printf 'error: ASSISTANT_LLM is nemotron or gemma, not %s\n' "$CHOICE" >&2; exit 1 ;;
esac
MODEL="$LC/model/$FILE"

say() { printf '%s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }
healthy() { curl -fs -m 2 "$URL/health" >/dev/null 2>&1; }
alive() { [[ -f "$RUN/llm.pid" ]] && kill -0 "$(cut -d " " -f 1 "$RUN/llm.pid")" 2>/dev/null; }
verified() { [[ -f "$MODEL" ]] && echo "$SHA256  $MODEL" | sha256sum --check --status; }

cmd_setup() {
  "$HERE/llama-cpp-build.sh"
  mkdir -p "$LC/model"
  if verified; then say "$LABEL already in $LC/model"; else
    say "Fetching $FILE ($WEIGHTS_REPO $WEIGHTS_REV)"
    curl -fL --retry 3 -o "$MODEL.part" "https://huggingface.co/$WEIGHTS_REPO/resolve/$WEIGHTS_REV/$FILE"
    echo "$SHA256  $MODEL.part" | sha256sum --check --status || { rm -f "$MODEL.part"; die "checksum mismatch"; }
    mv "$MODEL.part" "$MODEL"
  fi
  say "$LABEL set up. Start it with: setups/llm.sh start"
}

cmd_start() {
  [[ -x "$BIN" && -f "$MODEL" ]] || die "$LABEL is not set up: run setups/llm.sh setup"
  if healthy; then say "A model is already running at $URL."; return; fi
  mkdir -p "$RUN"
  # One slot (one conversation), flash attention, no reasoning (a spoken reply cannot wait for thinking), the
  # GGUF's own chat template, and no image input. --lazy-mode on: Gemma 4's per-layer embeddings (both models
  # are Gemma 4) stay in the mapped file and only the rows of tokens used are read; otherwise they are copied
  # into memory, since a Jetson's integrated GPU turns mapping off (E4B: about 4.6 GiB instead of 7.7).
  local args=(--model "$MODEL" --alias "$ALIAS" --host 127.0.0.1 --port "$PORT"
    --n-gpu-layers 999 --parallel 1 --ctx-size "${LLM_CTX:-8192}" --flash-attn on --reasoning off --jinja
    --no-mmproj --lazy-mode on)
  printf '%s\n' "command: $BIN ${args[*]}" >"$RUN/llm-command.txt"
  say "Starting $LABEL"
  setsid nohup "$BIN" "${args[@]}" >"$RUN/llm.log" 2>&1 &
  python3 "$PROCESS" record "$RUN/llm.pid" "$!"
  local start=$SECONDS
  while (( SECONDS - start < 180 )); do
    if healthy; then say "$LABEL ready in $((SECONDS - start)) s at $URL"; warm; return; fi
    alive || die "llama-server stopped; see $RUN/llm.log"
    sleep 1
  done
  die "$LABEL did not become ready within 180 s; see $RUN/llm.log"
}

# The first request pays CUDA warm-up; take it here so the first reply is fast.
warm() {
  curl -fs -m 120 "$URL/v1/chat/completions" -H "Content-Type: application/json" \
    -d "{\"model\": \"$ALIAS\", \"messages\": [{\"role\": \"user\", \"content\": \"Hello.\"}], \"max_tokens\": 8}" \
    >/dev/null || true
}

cmd_stop() {
  if ! alive; then
    say "No model was started by this script."
    rm -f "$RUN/llm.pid"
    return
  fi
  if python3 "$PROCESS" stop "$RUN/llm.pid" "$BIN"; then
    say "The model stopped."
  fi
}

cmd_status() {
  if healthy; then curl -fs -m 2 "$URL/health"; echo; else say "No model is running at $URL."; exit 1; fi
}

case "${1:-}" in
  setup) cmd_setup ;;
  start) cmd_start ;;
  stop) cmd_stop ;;
  status) cmd_status ;;
  *) sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
