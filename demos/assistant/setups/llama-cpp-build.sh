#!/usr/bin/env bash
# Build llama.cpp's llama-server with CUDA, for the assistant's language model (llm.sh).
# Run by llm.sh setup; safe to run again (CMake rebuilds only what changed). The source and build live under
# $SPEECH_BASIS_MODELS_DIR/llama-cpp (by default ~/.cache/speech-basis/llama-cpp), outside the repository.
#
#   setups/llama-cpp-build.sh
#
# Environment: LLAMA_BUILD_JOBS (compile jobs at once; default one per core but one).
# CUDA_ARCH overrides the GPUs built for (default: Orin sm_87 and Thor sm_110 cubins, plus PTX).
set -euo pipefail

MODELS="${SPEECH_BASIS_MODELS_DIR:-$HOME/.cache/speech-basis}"  # never part of the repository
LC="$(realpath -m "$MODELS/llama-cpp")"  # the physical path, so a linked directory shares one CMake build
SRC="$LC/src"

LLAMA_CPP_REPO=https://github.com/ggml-org/llama.cpp
LLAMA_CPP_TAG=b12242  # 2026-11-09; runs Gemma 4
LLAMA_CPP_REV=3b4d6ab3f79651935fba1dd93732f29022a7f5f5

say() { printf '%s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

# One compile job per core but one, so the machine stays usable while it builds; at least one.
build_jobs() {
  local jobs=$(( $(nproc) - 1 ))
  (( jobs < 1 )) && jobs=1
  echo "$jobs"
}

mkdir -p "$LC"
if [[ ! -d "$SRC/.git" ]]; then
  say "Fetching llama.cpp $LLAMA_CPP_TAG"
  git clone -q --depth 1 --branch "$LLAMA_CPP_TAG" "$LLAMA_CPP_REPO" "$SRC"
fi
[[ "$(git -C "$SRC" rev-parse HEAD)" == "$LLAMA_CPP_REV" ]] || die "$SRC is not at $LLAMA_CPP_REV"
jobs="${LLAMA_BUILD_JOBS:-$(build_jobs)}"
say "Building llama-server with CUDA, $jobs jobs at once (several minutes the first time)"
# FORCE_CUBLAS: quantized weights' long prompts go through cuBLAS rather than llama.cpp's own kernels, which
# have no fast path for Thor (sm_110): prompts over ~200 tokens are faster, shorter ones a little slower.
# PREBUILT_UI=OFF: no web UI; its download no longer exists and fails the build.
PATH="/usr/local/cuda/bin:$PATH" cmake -S "$SRC" -B "$SRC/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF \
  -DGGML_CUDA_FORCE_CUBLAS=ON -DLLAMA_USE_PREBUILT_UI=OFF \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:-87-real;110a-real;110-virtual}" >"$LC/build.log" 2>&1 \
  || die "cmake failed; see $LC/build.log"
PATH="/usr/local/cuda/bin:$PATH" cmake --build "$SRC/build" -j "$jobs" --target llama-server \
  >>"$LC/build.log" 2>&1 || die "build failed; see $LC/build.log"
say "llama-server built in $SRC/build/bin"
