#!/usr/bin/env bash
# Set up, start, stop, or check the Parakeet server that turns speech into text.
# NVIDIA parakeet-tdt-0.6b-v2 as a GGUF on parakeet.cpp (GGML, CUDA; no NeMo or PyTorch).
# Its build, weights and logs live under $SPEECH_BASIS_MODELS_DIR/parakeet-cpp, outside the repository.
#
#   setups/parakeet.sh setup    one time: build parakeet.cpp with CUDA (git, cmake, ninja, CUDA), fetch the GGUF
#   setups/parakeet.sh start
#   setups/parakeet.sh stop
#   setups/parakeet.sh status
#
# SPEECH_BASIS_LISTEN_HOST: listen address (default 127.0.0.1; 0.0.0.0 for a trusted network).
# Environment: PARAKEET_PORT (default 8734), PARAKEET_BACKEND_PORT (parakeet.cpp's own server, local only; 8750),
# PARAKEET_QUANT (by memory: q8_0 above 12 GiB, q4_k on an 8 GB board; or f16), PARAKEET_DEVICE (cpu),
# PARAKEET_THREADS (default 4), PARAKEET_MIN_LEVEL_DB (default -38; quieter is silence).
# CUDA_ARCH overrides the build's GPU list (default: Orin sm_87 and Thor sm_110 cubins, plus PTX).
# PARAKEET_BUILD_JOBS: compile jobs at once (default: one per core but one, so 5 on an Orin Nano).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS="${SPEECH_BASIS_MODELS_DIR:-$HOME/.cache/speech-basis}"  # never part of the repository
PC="$(realpath -m "$MODELS/parakeet-cpp")"  # the physical path, so a linked directory shares one CMake build
FRONT="$HERE/parakeet_server.py"
PATCH="$HERE/parakeet-mel-kernel.patch"
SRC="$PC/src"
BIN="$SRC/build/examples/server/parakeet-server"
WEIGHTS="$PC/model"
RUN="$PC/run"
PORT="${PARAKEET_PORT:-8734}"
BACKEND_PORT="${PARAKEET_BACKEND_PORT:-8750}"
# By memory, as setups/llm.sh chooses the language model (docs/models.md). More than 12 GiB (Orin NX 16 GB,
# AGX Orin, AGX Thor): q8_0, 0.9 GB of weights; f16 (1.4 GB) was no different in use. An 8 GB board (Orin Nano,
# Orin NX 8 GB): q4_k, 0.64 GB, so a language model fits beside the speech servers.
GIB=$(( $(awk '/^MemTotal:/ {print $2}' /proc/meminfo) / 1048576 ))
QUANT="${PARAKEET_QUANT:-$( (( GIB > 12 )) && echo q8_0 || echo q4_k )}"
MODEL="$WEIGHTS/tdt-0.6b-v2-$QUANT.gguf"
URL="http://127.0.0.1:$PORT"
LISTEN="${SPEECH_BASIS_LISTEN_HOST:-127.0.0.1}"

# The ref and GGUF revision GoBrrr-ai's voice-containers benchmarked on Thor; the patch is theirs too.
PARAKEET_CPP_REPO=https://github.com/mudler/parakeet.cpp
PARAKEET_CPP_REV=2eac2e77d9c7ef8899f7a86a46e693ac5ac1a5cd
WEIGHTS_REPO=mudler/parakeet-cpp-gguf
WEIGHTS_REV=07a08a3a405d20c5434b9a1442f6e6cf571f57ad

say() { printf '%s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }
healthy() { curl -fs -m 2 "$URL/health" >/dev/null 2>&1; }
alive() { [[ -f "$RUN/parakeet.pid" ]] && kill -0 "$(cut -d " " -f 1 "$RUN/parakeet.pid")" 2>/dev/null; }

# One compile job per core but one, so the machine stays usable while it builds; at least one.
build_jobs() {
  local jobs=$(( $(nproc) - 1 ))
  (( jobs < 1 )) && jobs=1
  echo "$jobs"
}

cmd_setup() {
  mkdir -p "$PC"
  if [[ ! -d "$SRC/.git" ]]; then
    say "Fetching parakeet.cpp"
    git clone -q "$PARAKEET_CPP_REPO" "$SRC"
  fi
  git -C "$SRC" checkout -q "$PARAKEET_CPP_REV" 2>/dev/null || die "$SRC cannot check out $PARAKEET_CPP_REV"
  git -C "$SRC" submodule update --init --recursive -q
  # The GPU mel kernel reads a tensor pointer after weight realization may have moved it (a crash
  # in GPU streaming); the patch reads the length from the copied window instead.
  if git -C "$SRC" apply --check "$PATCH" 2>/dev/null; then
    git -C "$SRC" apply "$PATCH"
  elif ! git -C "$SRC" apply --reverse --check "$PATCH" 2>/dev/null; then
    die "parakeet-mel-kernel.patch neither applies nor is applied in $SRC"
  fi
  say "Building parakeet-server with CUDA (several minutes the first time)"
  PATH="/usr/local/cuda/bin:$PATH" cmake -S "$SRC" -B "$SRC/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DPARAKEET_GGML_CUDA=ON -DGGML_NATIVE=OFF -DPARAKEET_BUILD_CLI=ON \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:-87-real;110a-real;110-virtual}" >"$PC/build.log" 2>&1 \
    || die "cmake failed; see $PC/build.log"
  local jobs="${PARAKEET_BUILD_JOBS:-$(build_jobs)}"
  say "Building with $jobs jobs at once (PARAKEET_BUILD_JOBS)"
  PATH="/usr/local/cuda/bin:$PATH" cmake --build "$SRC/build" -j "$jobs" --target parakeet-server \
    >>"$PC/build.log" 2>&1 || die "build failed; see $PC/build.log"
  mkdir -p "$WEIGHTS"
  local file="tdt-0.6b-v2-$QUANT.gguf"
  if [[ ! -f "$WEIGHTS/$file" ]]; then
    say "Fetching $file"
    curl -fL --retry 3 -o "$WEIGHTS/$file.part" "https://huggingface.co/$WEIGHTS_REPO/resolve/$WEIGHTS_REV/$file"
    mv "$WEIGHTS/$file.part" "$WEIGHTS/$file"
  fi
  say "Parakeet set up. Start it with: setups/parakeet.sh start"
}

cmd_start() {
  [[ -x "$BIN" ]] || die "not set up: run setups/parakeet.sh setup"
  [[ -f "$MODEL" ]] || die "no $QUANT weights: run PARAKEET_QUANT=$QUANT setups/parakeet.sh setup"
  if healthy; then say "Parakeet is already running at $URL."; return; fi
  mkdir -p "$RUN"
  say "Starting Parakeet on parakeet.cpp ($QUANT${PARAKEET_DEVICE:+, $PARAKEET_DEVICE})"
  setsid nohup python3 "$FRONT" \
    --binary "$BIN" --model "$MODEL" --host "$LISTEN" --port "$PORT" --backend-port "$BACKEND_PORT" \
    --threads "${PARAKEET_THREADS:-4}" --device "${PARAKEET_DEVICE:-cuda}" \
    --min-level-db "${PARAKEET_MIN_LEVEL_DB:--38}" >"$RUN/parakeet.log" 2>&1 &
  python3 "$HERE/server_process.py" record "$RUN/parakeet.pid" "$!"
  local start=$SECONDS
  while (( SECONDS - start < 120 )); do
    if healthy; then say "Parakeet ready in $((SECONDS - start)) s at $URL"; warm; return; fi
    alive || die "Parakeet stopped; see $RUN/parakeet.log"
    sleep 1
  done
  die "Parakeet did not become ready within 120 s; see $RUN/parakeet.log"
}

# A loud second of noise gets past the silence gate, so the first spoken line pays no warm-up cost.
warm() {
  URL="$URL" python3 - <<'PY' || true
import io, os, random, urllib.request, wave
buffer = io.BytesIO()
with wave.open(buffer, "wb") as wav:
    wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(16000)
    wav.writeframes(b"".join(random.randint(-3000, 3000).to_bytes(2, "little", signed=True) for _ in range(16000)))
req = urllib.request.Request(os.environ["URL"] + "/v1/transcribe", buffer.getvalue(), {"Content-Type": "audio/wav"})
urllib.request.urlopen(req, timeout=300).read()
PY
}

cmd_stop() {
  if ! alive; then
    say "Parakeet was not started by this script."
    rm -f "$RUN/parakeet.pid"
    return
  fi
  if python3 "$HERE/server_process.py" stop "$RUN/parakeet.pid" "$FRONT"; then
    say "Parakeet stopped."
  fi
}

cmd_status() {
  if healthy; then curl -fs -m 2 "$URL/health"; echo; else say "Parakeet is not running at $URL."; exit 1; fi
}

case "${1:-}" in
  setup) cmd_setup ;;
  start) cmd_start ;;
  stop) cmd_stop ;;
  status) cmd_status ;;
  *) sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
