# Setup: the speech models, the devices, and echo cancellation

Speech Basis runs on Linux with PipeWire. It is tested on a Jetson AGX Thor and a Jetson Orin Nano Super, both
on JetPack 7.2; any Linux machine with an NVIDIA GPU and CUDA should do, with the same steps.

## What you need first

- uv (`curl -LsSf https://astral.sh/uv/install.sh | sh`), and Python 3.12 or newer (uv can fetch it).
- PipeWire and its command-line tools: `pw-record`, `pw-play`, `pw-cli`, `pw-dump` (Ubuntu's `pipewire-bin`).
  `pactl` (`pulseaudio-utils`) lets the library tell a muted microphone from a stalled one; without it,
  that is reported as unknown.
- For building the servers with the setup scripts: a C and C++ compiler (`build-essential`), CMake 3.18 or
  newer, Ninja, git, curl and the CUDA toolkit (`/usr/local/cuda/bin/nvcc`; JetPack 7.2 has CUDA 13).
  [The servers](servers.md) lists everything, and describes other ways to run them: containers, or
  another machine.

## The speech models

```sh
setups/local.sh setup      # one time
setups/local.sh start      # start whichever is not running
setups/local.sh status     # which answer, and with which model
setups/local.sh stop       # stop the ones these scripts started
```

`setup` does three things, each in its own script (`setups/parakeet.sh`, `phonon.sh`, `silero.sh`), and each
pinned to an exact revision so that it fetches the same files every time:

| Model | What setup does | On disk | Runs as |
|---|---|---|---|
| Parakeet (speech recognition) | builds parakeet.cpp with CUDA (several minutes the first time), fetches the model | 1.4 GB (1.1 GB on an 8 GB board) | a server at `http://127.0.0.1:8734`, on the GPU |
| Phonon (speech synthesis) | makes a Python 3.12 environment, fetches the model and its English voices | 0.4 GB | a server at `http://127.0.0.1:8747`, on the CPU |
| Silero VAD (voice activity) | fetches one model file and checks its checksum | 2 MB | inside your program, on the CPU |

Everything goes into `~/.cache/speech-basis`, or the directory `SPEECH_BASIS_MODELS_DIR` names; nothing goes
into the checkout. Each server's log is in its `run/` folder there. Starting both servers takes a few
seconds; Parakeet is warmed up as it starts, so the first line heard is as quick as the rest.

Which quantization Parakeet uses depends on the machine's memory. A Jetson with more than 8 GB uses q8_0
(0.90 GB of weights). An 8 GB Orin Nano or Orin NX uses q4_k (0.64 GB), so a language model fits as well.
`PARAKEET_QUANT` chooses by hand (`q4_k`, `q8_0` or `f16`); set it for `setup` and for `start`.
[models.md](models.md) has every model, its quantization and license, and what to choose for an
application. Other settings,
each read by its script: `PARAKEET_PORT`, `PARAKEET_DEVICE=cpu`, `PARAKEET_THREADS`, `PARAKEET_MIN_LEVEL_DB`
(the silence gate, -38 by default), `PARAKEET_BUILD_JOBS`, `PHONON_PORT`, `PHONON_THREADS`, `PHONON_QUANT`.

When a server is not running, the library says so, with the command that starts it. Any server that answers
the same requests can stand in for one of these, on this machine or another.

To remove everything: `setups/local.sh stop`, then `rm -rf ~/.cache/speech-basis`.

## Choosing the microphone and speaker

By default the library uses PipeWire's default input and output: the ones your desktop's sound settings
choose. `wpctl status` lists every device, and the default is starred.

The examples that use the microphone and speaker take `--microphone` and `--speaker`, matched by any part of
a device's name, in any case:

```sh
uv run examples/barge_in.py --microphone shure --speaker displayport
```

In code, `EchoCancellation(microphone="shure", speaker="displayport")` does the same. A name that matches
nothing is an error; the library never picks some other device instead.

## Echo cancellation

With loudspeakers, use `EchoCancellation` (example `echo_problem` shows why). While it is open:

- PipeWire's echo-cancel module runs in a `pw-cli` process of the library's own, with the WebRTC canceller,
  joined to exactly the chosen microphone and speaker.
- Four virtual devices exist, named `speech_basis.aec.<process id>.*`: a processed microphone (`.source`)
  and a speaker (`.sink`) for the library, and two streams joining them to the real devices. They appear in
  `wpctl status` while it runs.
- If they do not come up linked within 8 seconds, it raises an error that says what is missing. It never
  falls back to the raw microphone.

Closing it ends the `pw-cli` process, and the four devices go with it. If the program crashes, the kernel
ends `pw-cli` too. Nothing is written to PipeWire's configuration, and the default devices are never
changed, so there is nothing to undo.

A headset needs no echo cancellation: its microphone cannot hear its earpiece. `echo_problem` notices a
headset and says so. On a microphone that barely hears the speaker, the echo may be too quiet for speech
recognition but still loud enough for voice activity detection to call speech; `echo_problem` shows both.

## Tuning the wake word

Speech recognition writes what it hears as the words it knows. A common name comes back as itself; an
unusual one is often written as a more common word that sounds like it, and differently from one voice to
the next. The first time a name you chose never wakes anything, this is usually why. It belongs to the
speech recognition model, not the name, so tuning is per model: if you change the ASR model, or how it is
quantized, tune again.

`tools/wake_names.py` shows how Parakeet writes candidate names. Phonon says each name in four phrases and
several voices, Parakeet writes them down, and it reports how often `WakeWord` caught each, and the
spellings that would catch the rest:

```sh
uv run python -m tools.wake_names Juniper Xyla Kaito
```

```text
Xyla: caught 2 of 16 lines
  written as               times  caught
  sila                         8  no
  xyla                         2  yes
  ...
  to catch them:  WakeWord('Xyla', spellings=['sela', 'sila', 'zila', 'zilla', 'zoy', 'zyla'])
```

Then try the one you prefer in your own voice: `uv run python -m tools.wake_names Juniper --listen`.

Pass what it finds as `WakeWord(name, spellings=[...])`. Besides those, a near spelling counts: a word at
least 80% alike (`similarity=0.8`) that ends as the name ends. Two cautions. A spelling that is an ordinary
word ("sila", "cato") wakes the application whenever a line begins with that word, so prefer a name the
model mostly writes as itself. And a name Phonon says is not a name a person says: check it with `--listen`.
On this machine, "Juniper", "Rosemary", "Atlas", "Nova" and "Pixel" were written as themselves almost
every time.

## When something is wrong

| You see | What it means |
|---|---|
| `Parakeet is not running at http://127.0.0.1:8734. Start it with: setups/local.sh start` | The server is not running, or not yet ready. `setups/local.sh status` says which. |
| `No Silero VAD model at ...` | `setups/local.sh setup` has not been run, or `SPEECH_BASIS_MODELS_DIR` points elsewhere. |
| `[microphone muted: exact zeros ...; PipeWire: muted]` | The microphone is muted, or its volume is at zero, in PipeWire. Nothing is changed for you. |
| `[microphone zeros: suspected stall ...; reopening the stream]` | The microphone sent only exact zeros, which real silence never does. It is reopened once. |
| `[microphone zeros: stalled ...]` | It stalled again right after reopening: the device itself. Unplug it and plug it in again. |
| `[microphone no data ...; reopening the stream]` | The microphone delivered nothing, or its stream ended (unplugged, say). It is reopened, at most twice in ten minutes. |
| `MicrophoneStopped: The recording from ... stopped` | Its stream ended and reopening did not bring it back. Check that it is connected, then start again. |
| `The echo canceller did not come up within 8 s: ...` | PipeWire's echo-cancel module or its WebRTC canceller is missing, or a device was unplugged. |
| It hears itself | Echo cancellation is not in use, or the speaker is not the one it was set up with. |
