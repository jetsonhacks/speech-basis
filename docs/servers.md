# The servers: what the library needs, and ways to provide them

Speech Basis is a library for developers, and how its models are run is the developer's choice. This
describes what the library needs from each server, so that any way of providing it will do. The scripts
in `setups/` are one way: they build everything from source on the machine. Containers, such as those from
Jetson AI Lab, or a server on another machine, are others.

The last section is for an agent setting this up for someone.

## What runs where

| Part | Runs as | Started by |
|---|---|---|
| Silero VAD (voice activity) | a model file the library loads itself, on the CPU | the library, when hearing opens |
| Parakeet (speech to text) | an HTTP server, `http://127.0.0.1:8734` by default | something outside the library |
| Phonon (text to speech) | an HTTP server, `http://127.0.0.1:8747` by default | something outside the library |
| A language model (the demonstration only) | an OpenAI-compatible server, `http://127.0.0.1:8740/v1` | something outside the library |

The library never starts a server. When one doesn't answer, it says so, and names the command that starts
it with the setup scripts.

A server can be anywhere the program can reach. In code, pass its address:

```python
from speech_basis.servers import Server

asr = ParakeetASR(Server("Parakeet", "http://192.168.1.20:8734", start="start Parakeet on the server"))
```

The `start` text is what the error message tells the person to do.

## What the library needs from each server

This is the whole contract. A server that answers these requests works, whatever it runs inside.

**Every server: `GET /health`** answers JSON with `"status": "ok"` once it is ready. Anything else it adds,
such as `"model"`, is shown to the person, so name the model and its quantization there.

**Speech to text: `POST /v1/transcribe`.**
- The body is a WAV file: 16 kHz, 16-bit, mono. The header is `Content-Type: audio/wav`.
- The answer is JSON with `"text"`, the words heard, and optionally `"model"`, `"ms"` (the model's own time)
  and `"level_db"` (the recording's level).
- Silence and noise should come back as `"text": ""`, not as words. Speech recognition models write words
  for noise, and repeat themselves on long silence. The front end in `setups/parakeet_server.py` does this
  with a level gate (`--min-level-db`) and a repetition check. A different server needs an equivalent, or
  the application will hear things nobody said.

**Text to speech: `POST /v1/stream/speak`**, which is where speed comes from.
- The body is JSON: `{"text": "One sentence.", "voice": "<a voice name>", "id": "<request id>"}`.
- The answer is a stream of JSON lines, one per event, sent as the audio is made, not when it is all done:
  - `{"type": "audio", "pcm": "<base64>"}`: 16-bit mono PCM at 24 kHz, little-endian;
  - then `{"type": "done"}`;
  - or `{"type": "error", "detail": "what went wrong"}` instead.
- `POST /v1/cancel` with `{"id": "<request id>"}` must stop that request's speech promptly. Closing the
  stream early must stop it too. This is how barge-in stops the application mid-sentence; a server that
  finishes the sentence anyway makes the next one wait.
- `GET /v1/voices` answers `{"voices": ["<name>", ...]}`.

Several speaking numbers were tuned on Phonon's output: its level, the quiet at each sentence's edges, and
its 80 ms frames. Another speech model works through the same contract, but those numbers need checking
again (see [choosing the models](models.md)).

**The language model** is the demonstration's, not the library's. It needs the OpenAI Chat Completions API,
streaming, with tool calls. llama.cpp's `llama-server` and vLLM both answer it.

## Ways to provide them

### The setup scripts: build everything here

`setups/local.sh setup` builds and fetches everything into `~/.cache/speech-basis`, at pinned revisions.
`demos/assistant/setups/llm.sh setup` does the same for the language model. They are a reference for how
each server is put together, as much as a way to run one:

| Server | What the script does | Time, and disk |
|---|---|---|
| Parakeet | clones parakeet.cpp, applies a one-line patch, builds `parakeet-server` with CUDA, fetches the model; `parakeet_server.py` (standard library only) runs in front of it | several minutes to build; 1.4 GB |
| Phonon | makes a Python 3.12 environment with uv, installs the `ptts` runtime from PyPI (CPU only, no PyTorch), fetches the model and English voices; `phonon_server.py` (FastAPI) serves it | a few minutes, mostly downloading; 0.4 GB |
| Silero VAD | fetches one file and checks its checksum | seconds; 2 MB |
| Language model | clones llama.cpp, builds `llama-server` with CUDA, fetches the model, checks its checksum | several minutes to build; 3-7 GB |

What they need, beyond what [setup](setup.md) lists for the library itself:

- **A C and C++ compiler** (Ubuntu's `build-essential`), **CMake 3.18 or newer**, **Ninja** and **git**:
  for parakeet.cpp and llama.cpp.
- **The CUDA toolkit**, with `nvcc` at `/usr/local/cuda/bin`. JetPack 7.2 has CUDA 13 on Orin and Thor
  alike. One build serves both: by default it targets Orin (`sm_87`) and Thor (`sm_110`), and Thor's needs
  CUDA 13. With an older CUDA, build for Orin alone (`CUDA_ARCH=87-real setups/local.sh setup`; not tested).
  A desktop GPU needs its own architecture, for example `CUDA_ARCH=89-real` for an RTX 40-series.
- **uv**, which fetches Python 3.12 for Phonon's environment, and the system's **python3** for
  Parakeet's front end.
- **curl**, **sha256sum** and **setpriv** (util-linux), which a standard Ubuntu has.
- **Network access** to GitHub (the sources), Hugging Face (the models and voices) and PyPI (Phonon's
  runtime).
- **Disk**: about 2 GB for the speech servers, and 4-7 GB more for the demonstration's language model and
  its build.
- **Memory**: with an example hearing and speaking (the servers, Silero and ONNX Runtime together), about
  2.0 GB, measured on the AGX Thor with Parakeet at q8_0 (`uv run python -m tools.memory`). On an 8 GB
  board, that leaves room for a small language model (see [choosing the models](models.md)).

Built and run on a Jetson AGX Thor and a Jetson Orin Nano Super, both on JetPack 7.2 (CUDA 13, GCC 13,
CMake 3.28).

### Containers

A container that runs the same server is just as good. The language model is the easy case: a llama.cpp or
vLLM container from Jetson AI Lab already answers the OpenAI API. The demonstration looks for it at
`http://127.0.0.1:8740/v1`, and chooses its sampling by the name the server gives the model. So serve it on
port 8740 under the name `llm.sh` uses (`nemotron-3.5-bolt-e4b` or `gemma-4-E2B-it`). Under any other name,
it runs with the server's own sampling.

Parakeet and Phonon are different, because the contract above is this library's own. A container with
parakeet.cpp, or with Phonon's `ptts` runtime, also needs the matching front end from `setups/`:
`parakeet_server.py` beside `parakeet-server`, or `phonon_server.py` with its requirements. Both are single
files, made to be copied. A container with a different speech model needs a small adapter that answers the
contract; the two front ends show what one looks like.

Inside a container, the GPU must be visible (on a Jetson, `--runtime nvidia`), and the ports reachable from
the program using the library.

### Another machine

A server can run on a bigger machine, with the library on a small one. Start it so that it listens beyond
`127.0.0.1` (`SPEECH_BASIS_LISTEN_HOST=0.0.0.0 setups/parakeet.sh start`, and likewise
`setups/phonon.sh start` with the same variable), and pass its address to `ParakeetASR` or `PhononTTS` (above).
Speech to text sends each utterance as a whole, so the network adds one round trip per line. Text to
speech streams, so the network adds its delay before the first sound and very little after.

The listen host defaults to `127.0.0.1`; the health check still uses the local address. Stop a running
server before changing its listen host. The servers have no authentication: expose them only on a trusted
network. The Parakeet backend stays on loopback; only the HTTP front end listens on the chosen host.

## For an agent setting this up

The aim is servers that answer the contract above, chosen with the person, not a particular build.

1. **Look before acting.**
   - The machine: `cat /proc/device-tree/model`, memory in `/proc/meminfo`, the JetPack and CUDA versions
     (`dpkg -l nvidia-jetpack`, `nvcc --version`), free disk.
   - What is already there: `setups/local.sh status`, anything listening on ports 8734, 8747 and 8740
     (`ss -ltnp`), and running containers (`docker ps`). Another program's server on one of those ports is
     not yours to stop.
2. **Ask how they want the servers run**: built here by the scripts, from containers they already use, or
   on another machine. Ask which models suit the application too, using [choosing the models](models.md).
3. **Check what the chosen way needs**, from the list above, and say what is missing. Installing system
   packages needs `sudo`: give the command and let the person run it, or ask first.
4. **Build or start the servers.** With the scripts, a build takes several minutes; its log is in each
   server's folder under `~/.cache/speech-basis`. If a build fails, read the log before changing anything.
   The usual causes are a missing tool, or a GPU architecture this CUDA can't target (`CUDA_ARCH`).
5. **Check them the way the library will use them:**
   - `setups/local.sh status`, or `curl -s <url>/health` for each server;
   - `uv run pytest -m models`, real speech through the real servers;
   - `uv run examples/speak.py "Hello."` and `uv run examples/transcribe.py`, so the person hears and sees
     them work.
6. **Report** what runs where, with each server's model and quantization as its `/health` gives them, what
   was checked, and anything left undone.
