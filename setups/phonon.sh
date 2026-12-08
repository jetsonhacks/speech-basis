#!/usr/bin/env bash
# Set up, start, stop, or check the Phonon server that turns text into speech.
# Gradium's phonon-31m-en (Apache 2.0, English only) with the English voices of gradium/phonon-voices
# (Apache 2.0), on the CPU. Its environment, weights and logs live under $SPEECH_BASIS_MODELS_DIR/phonon,
# outside the repository.
#
#   setups/phonon.sh setup    one time: a Python 3.12 environment, the weights and the English voices
#   setups/phonon.sh start
#   setups/phonon.sh stop
#   setups/phonon.sh status
#
# SPEECH_BASIS_LISTEN_HOST: listen address (default 127.0.0.1; 0.0.0.0 for a trusted network).
# Environment: PHONON_PORT (default 8747), PHONON_THREADS (default 8), PHONON_QUANT (default q8).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS="${SPEECH_BASIS_MODELS_DIR:-$HOME/.cache/speech-basis}"  # never part of the repository
PH="$MODELS/phonon"
VENV="$PH/venv"
PY="$VENV/bin/python"
FRONT="$HERE/phonon_server.py"
MODEL_NAME=phonon-31m-en
MODEL="$PH/$MODEL_NAME"  # named for the model, so changing models fetches new weights
CATALOG="$PH/catalog"
RUN="$PH/run"
PORT="${PHONON_PORT:-8747}"
THREADS="${PHONON_THREADS:-8}"
QUANT="${PHONON_QUANT:-q8}"
URL="http://127.0.0.1:$PORT"
LISTEN="${SPEECH_BASIS_LISTEN_HOST:-127.0.0.1}"

PHONON_REPO=gradium/$MODEL_NAME
PHONON_REV=8f7a37c94a4c58b04c8287300c53f11d2e208eae
VOICES_REPO=gradium/phonon-voices
VOICES_REV=0ee17205f254b5abc43b266c8a0f215565c352f7

say() { printf '%s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }
healthy() { curl -fs -m 2 "$URL/health" >/dev/null 2>&1; }
alive() { [[ -f "$RUN/phonon.pid" ]] && kill -0 "$(cut -d " " -f 1 "$RUN/phonon.pid")" 2>/dev/null; }

cmd_setup() {
  command -v uv >/dev/null || die "uv is required"
  if ! "$PY" -c 'import ptts, fastapi, huggingface_hub' 2>/dev/null; then
    say "Creating Python 3.12 environment in $VENV"
    uv venv --python 3.12 --allow-existing "$VENV" >/dev/null
    uv pip install --python "$PY" -r "$HERE/phonon-requirements.txt"
  fi
  if [[ -f "$MODEL/model.q8.gguf" && -f "$CATALOG/voices.jsonl" ]]; then
    say "Phonon weights and voices already in $PH"
  else
    say "Fetching $PHONON_REPO $PHONON_REV and the English voices of $VOICES_REPO"
    mkdir -p "$MODEL" "$CATALOG"
    PHONON_REPO="$PHONON_REPO" PHONON_REV="$PHONON_REV" VOICES_REPO="$VOICES_REPO" VOICES_REV="$VOICES_REV" \
      MODEL="$MODEL" CATALOG="$CATALOG" HF_HUB_DISABLE_PROGRESS_BARS=1 "$PY" - <<'PY' \
      || die "download failed: could not fetch $PHONON_REPO or $VOICES_REPO from Hugging Face"
import json, os
from huggingface_hub import hf_hub_download, snapshot_download
snapshot_download(os.environ["PHONON_REPO"], revision=os.environ["PHONON_REV"], local_dir=os.environ["MODEL"])
index = hf_hub_download(os.environ["VOICES_REPO"], "voices.jsonl", revision=os.environ["VOICES_REV"], local_dir=os.environ["CATALOG"])
english = [row["filename"] for row in map(json.loads, open(index)) if row["language"] == "en"]
snapshot_download(os.environ["VOICES_REPO"], revision=os.environ["VOICES_REV"], local_dir=os.environ["CATALOG"], allow_patterns=english)
PY
  fi
  say "Phonon set up. Start it with: setups/phonon.sh start"
}

cmd_start() {
  [[ -x "$PY" && -f "$MODEL/model.q8.gguf" ]] || die "not set up: run setups/phonon.sh setup"
  if healthy; then say "Phonon is already running at $URL."; return; fi
  mkdir -p "$RUN"
  say "Starting Phonon"
  HF_HUB_OFFLINE=1 setsid nohup "$PY" "$FRONT" --model "$MODEL" --model-name "$MODEL_NAME" --catalog "$CATALOG" \
    --host "$LISTEN" --port "$PORT" --threads "$THREADS" --quant "$QUANT" \
    >"$RUN/phonon.log" 2>&1 &
  python3 "$HERE/server_process.py" record "$RUN/phonon.pid" "$!"
  local start=$SECONDS
  while (( SECONDS - start < 60 )); do
    if healthy; then say "Phonon ready in $((SECONDS - start)) s at $URL"; return; fi
    alive || die "Phonon stopped; see $RUN/phonon.log"
    sleep 1
  done
  die "Phonon did not become ready within 60 s; see $RUN/phonon.log"
}

cmd_stop() {
  if ! alive; then
    say "Phonon was not started by this script."
    rm -f "$RUN/phonon.pid"
    return
  fi
  if python3 "$HERE/server_process.py" stop "$RUN/phonon.pid" "$FRONT"; then
    say "Phonon stopped."
  fi
}

cmd_status() {
  if healthy; then curl -fs -m 2 "$URL/health"; echo; else say "Phonon is not running at $URL."; exit 1; fi
}

case "${1:-}" in
  setup) cmd_setup ;;
  start) cmd_start ;;
  stop) cmd_stop ;;
  status) cmd_status ;;
  *) sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
