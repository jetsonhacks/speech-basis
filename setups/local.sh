#!/usr/bin/env bash
# The speech models on this machine (a Jetson AGX Thor, AGX Orin, Orin NX or Orin Nano, or Linux with CUDA):
#
#   speech to text   Parakeet     http://127.0.0.1:8734   setups/parakeet.sh
#   text to speech   Phonon       http://127.0.0.1:8747   setups/phonon.sh
#   voice detection  Silero VAD   a file the library loads  setups/silero.sh
#
#   setups/local.sh setup     one time: each server's build, environment and weights (large downloads)
#   setups/local.sh start     start whichever is not running
#   setups/local.sh status    which answer
#   setups/local.sh stop      stop the ones these scripts started
#
# The models are a choice, not part of the library: any server that answers the same requests can stand in
# for one of these, here or on another machine. Weights, builds, environments and logs go under
# ~/.cache/speech-basis, or the directory SPEECH_BASIS_MODELS_DIR names; never in the repository.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVERS=(parakeet phonon)

case "${1:-}" in
  setup)
    for name in "${SERVERS[@]}"; do bash "$HERE/$name.sh" setup || exit 1; done
    bash "$HERE/silero.sh" setup
    ;;
  start)
    status=0
    for name in "${SERVERS[@]}"; do bash "$HERE/$name.sh" start || status=1; done
    exit "$status"
    ;;
  status)
    status=0
    for name in "${SERVERS[@]}"; do bash "$HERE/$name.sh" status || status=1; done
    bash "$HERE/silero.sh" status || status=1
    exit "$status"
    ;;
  stop)
    status=0
    for name in "${SERVERS[@]}"; do bash "$HERE/$name.sh" stop || status=1; done  # one failure stops no other
    exit "$status"
    ;;
  *) sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
