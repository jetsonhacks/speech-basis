# Choosing the models: a guide for suggesting a configuration

This is for an agent, or a person, helping someone set up Speech Basis on a particular machine for a
particular application. It lists the models the library uses, what each choice costs, what can be changed
today and how, and which choices have to change together. The defaults are a good start on every Jetson
listed below; change one only for a reason the person has given.

Two terms used throughout:

- **Quantization**: storing a model's weights with fewer bits, such as `q4_k` (about 4 bits) or `q8_0`
  (8 bits) instead of `f16` (16 bits). The model needs less memory and usually runs faster, at the cost of
  following the original a little less closely.
- **License**: the terms each model is published under. They differ between versions of the same model, so
  check the license whenever you suggest a different model, not only when you suggest a different family.

## How to suggest a configuration

1. **See the machine and what is running** (below). Don't guess the memory: another program may already be
   using half of it.
2. **Ask what the defaults can't tell you**: the languages, commercial use or not, and what else must fit in
   memory.
3. **Start from the machine's defaults** (the table under "The defaults, by machine").
4. **Change only what an answer calls for**, using the choices below. Make every paired change too
   ("Choices that go together").
5. **Say what was measured and what wasn't.** Several combinations below have never been run; say so, and
   say which command would measure them.

### See the machine

```sh
cat /proc/device-tree/model; echo                  # which Jetson
awk '/^MemTotal:/ {print $2 / 1048576 " GiB"}' /proc/meminfo
nproc                                              # CPU cores
free -g; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
setups/local.sh status                             # the speech servers, and the model each one runs
```

Each server's `/health` names the model it is serving, including its quantization:

```sh
curl -s http://127.0.0.1:8734/health   # Parakeet: "parakeet-tdt-0.6b-v2-q8_0 (parakeet.cpp)"
curl -s http://127.0.0.1:8747/health   # Phonon: model, quant, threads, lang
```

On a Jetson, the CPU and GPU share one memory, so a server's GPU memory and its process memory add up.

### Ask

- **Which languages will people speak, and which should it answer in?** English only is the default, and
  the best-tested choice.
- **Will the application be used commercially?** This rules out some text-to-speech models (see Phonon).
- **What else runs on the machine?** A language model, a vision model, a camera pipeline: whatever the
  application needs beside hearing and speaking.
- **What matters more: memory, accuracy, or speed?** The defaults lean towards memory, so that an 8 GB Orin
  Nano can run a language model as well.
- **Loudspeakers or a headset?** It changes nothing about the models, but loudspeakers need echo
  cancellation (`docs/setup.md`).

## The models

| Stage | Model | Quantization | Runs on | Parts of its memory (Thor) | License | Commercial use |
|---|---|---|---|---|---|---|
| Voice detection | Silero VAD v6.2.1, ONNX | none (f32) | CPU, inside the program | 2.3 MB file | MIT | allowed; keep the notice |
| Speech to text | NVIDIA parakeet-tdt-0.6b-v2, on parakeet.cpp | q8_0; q4_k on an 8 GB board | GPU | q8_0: 0.65 GB process, 1.08 GB GPU; q4_k: 0.76 GB, 0.83 GB | CC-BY-4.0 | allowed; credit NVIDIA |
| Text to speech | Gradium phonon-31m-en, English voices | q8 | CPU, 8 threads | 0.6 GB process | Apache 2.0 | allowed; keep the notice |

**With an example hearing and speaking, the three take about 2.0 GB of memory**, counting the program
that uses them (Silero and ONNX Runtime). That is measured on the AGX Thor with Parakeet at q8_0, in two
runs on virtual devices (1.94 and 2.04 GB); `uv run python -m tools.memory` measures it. With Parakeet at
f16 it was about 3.1 GB. Plan with the total. The column above shows only the memory each process reports
as its own, measured on the Thor. Parakeet's GPU memory isn't in those figures. On a Jetson the CPU and
GPU share one memory, which `tools/memory.py` measures as a whole.

The demonstration assistant adds a language model (`demos/assistant/setups/llm.sh`). That model belongs to
the demonstration, not to the library. An application brings its own, or none.

| Model | Quantization | Memory (Thor, measured) | License | Commercial use |
|---|---|---|---|---|
| NVIDIA Nemotron 3.5 Bolt E4B (Gemma 4 E4B, post-trained for voice assistants) | Q4_K_M, 6.2 GB file | 1.3 GB process, 3.4 GB GPU | OpenMDW-1.1 | allowed; keep the license and notices |
| Google Gemma 4 E2B | Q4_0, 2.8 GB file | 1.2 GB process, 1.8 GB GPU | Apache 2.0 | allowed; keep the notice |

Every default above may be used commercially. What each license asks in return:

- **CC-BY-4.0** (Parakeet): credit NVIDIA, link to the license, and say the model was changed. Our GGUFs
  are converted and quantized, so they count as changed. "Built with NVIDIA's parakeet-tdt-0.6b-v2,
  converted and quantized; CC-BY-4.0" in the application's credits covers it.
- **Apache 2.0, MIT, OpenMDW-1.1**: when distributing the model, include its license and notices.
  OpenMDW-1.1 puts no limit on what the model's output is used for.
- **CC-BY-NC-4.0** (NC: non-commercial): no commercial use at all. Among the alternatives below, every
  Phonon 40m model has this license.

Licenses are as the models' Hugging Face pages state them, and the OpenMDW-1.1 text was read (checked
2026-11-28). This is a summary, not legal advice: for a product, read each license itself.

Every model is pinned to a revision in its setup script, and Silero and the language models also to a
checksum. Changing a model means changing that pin, not only a name.

## The defaults, by machine

| | AGX Thor | AGX Orin, Orin NX 16 GB | Orin Nano 8 GB, Orin NX 8 GB |
|---|---|---|---|
| Parakeet | v2, q8_0 | v2, q8_0 | v2, q4_k |
| Phonon | 31m-en, q8, 8 threads | 31m-en, q8, 8 threads | 31m-en, q8, 8 threads |
| Language model (demonstration) | Nemotron Q4_K_M | Nemotron Q4_K_M | Gemma 4 E2B Q4_0 |
| Compile jobs for the servers | one per core but one | one per core but one | one per core but one (5) |
| Measured | yes | no | runs; delays not yet measured |

The line is drawn at 8 GB. **A Jetson with more memory than 8 GB uses at least 8-bit quantization (q8).**
Only an 8 GB board (Orin Nano, Orin NX 8 GB) goes down to 4 bits, so that a language model fits beside the
speech servers. During development, which quantization ran on which Jetson was easy to lose track of; the
setup scripts now choose by memory, and `/health` names what was chosen. There is one exception: the
demonstration's Nemotron stays at NVIDIA's Q4_K_M on every machine, for the reasons given under "The
language model".

Three things change from one machine to another:

- `parakeet.sh` picks Parakeet's quantization: q8_0 above 12 GiB, q4_k otherwise.
- `llm.sh` picks the language model, at the same line: Nemotron above 12 GiB, Gemma 4 E2B otherwise.
- The build uses one compile job per core but one.

Both scripts test for more than 12 GiB rather than 8, because an 8 GB board reports a little under 8 GiB
and a 16 GB board about 15, so 12 sits safely between them. Phonon is q8 everywhere, the Orin Nano
included: it is small, and it runs on the CPU.

## The choices

Each choice lists how to make it today. "A script edit" means the setup script names that model directly,
and there is no setting for it yet.

### Speech to text: Parakeet

| Choice | Default | Alternatives | How |
|---|---|---|---|
| Version | tdt-0.6b-v2 | **tdt-0.6b-v3**; also tdt-1.1b, rnnt, ctc and tdt_ctc variants | a script edit: `setups/parakeet.sh` names `tdt-0.6b-v2` |
| Quantization | q8_0 above 8 GB, q4_k on an 8 GB board | q4_k, q5_k, q6_k, q8_0, f16 | `PARAKEET_QUANT=f16`, for both `setup` and `start` |
| Device | the GPU | the CPU | `PARAKEET_DEVICE=cpu` |
| Silence gate | -38 dB: anything quieter is not transcribed | any level | `PARAKEET_MIN_LEVEL_DB` |

- **v2 or v3.** v2 is English only and transcribes English slightly better. v3 understands 25 European
  languages. Both are CC-BY-4.0, so both may be used commercially, with credit to NVIDIA. Suggest v3
  only when people will speak a language other than English. Then also make the language changes listed
  under "Choices that go together". v3 hasn't been run with this library, so it is not known whether the
  pinned parakeet.cpp revision runs it.
- **Quantization.** q8_0 is 0.90 GB of weights, q4_k 0.64 GB, f16 1.4 GB. Parakeet ran on f16 during
  development, and in use it was no different from q8_0, so q8_0 is the default wherever there is memory
  for it. On a Thor all three hear equally quickly (a line ready 610-620 ms after speech ends, at 500 ms of
  end silence) and pass the same model tests. Suggest f16 only for a reason measured on the application's
  own speech. Suggest q4_k only on an 8 GB board, or where memory is short. Nobody has measured how well
  the quantizations recognize speech here, only how they sound in use and that they pass the tests.
- **The silence gate.** A quiet room or a distant microphone may need a lower (quieter) level. A noisy room
  may need a higher one, so that noise isn't sent to be transcribed.

### Text to speech: Phonon

| Choice | Default | Alternatives | How |
|---|---|---|---|
| Model | phonon-31m-en | phonon-40m-multilingual (en, fr, de, es, pt), phonon-40m-en, one 40m model per language | a script edit: `setups/phonon.sh` names `phonon-31m-en` |
| Quantization | q8 | q4k, f32 | `PHONON_QUANT` |
| Threads | 8 | any number | `PHONON_THREADS` |
| Voices | the English half of gradium/phonon-voices | the French, German, Spanish and Portuguese voices | a script edit: `setups/phonon.sh` downloads English voices only |
| Voice | "Zoey" | any voice the library reads from the catalog (`speaking/voices.py`, `uv run examples/voices.py`) | `PhononTTS(voice=...)`, by its catalog name |
| Its own text normalization | English (`--lang en`) | `none` | `phonon_server.py --lang`, a script edit to `phonon.sh` |

- **Licensing decides the model before quality does.** phonon-31m-en is Apache 2.0, which allows
  commercial use. Every 40m model, multilingual or one language (English included), is CC-BY-NC-4.0, which
  forbids commercial use. For a commercial application that must speak a language other than English, no
  Phonon model fits, and the person needs to choose another text-to-speech engine. That is a larger change
  (see "Changing a model's family").
- **Threads.** 8 was the fastest on the Thor's 14 cores. The Orin Nano has 6 cores, and 8 threads there
  hasn't been measured. Suggest trying 4 or 5, and measure with `uv run python -m tools.latency`
  (speaking's delay). Phonon runs on the CPU, so its threads compete with anything else the application
  runs there.

### Voice detection: Silero

There is one model, and nothing to choose. How it decides where speech begins and ends is the application's
choice, set in code through `SileroProfile` (`hearing/vad.py`):

| Setting | Default | Trade-off |
|---|---|---|
| `end_silence_ms` | 500 | how quickly a line is finished, against cutting off someone who pauses mid-sentence; 300 ms makes a line ready about 190 ms sooner |
| `threshold` | 0.5 | how sure Silero must be that a window is speech |
| `pre_roll_ms` | 300 | kept from before speech starts, so the first word isn't clipped |
| `min_speech_ms` | 250 | shorter sounds are not utterances |
| `max_ms` | 12000 | a longer utterance is cut here |
| `barge_in` | `BargeIn()` | who may talk over the application; `None` turns barge-in off |

Two more, outside the profile:

- `Hearing(wait_for_rest_ms=800)`: how long a line that doesn't sound finished waits for the rest. 0 turns
  it off.
- `BargeIn` (`hearing/barge_in.py`): how loud the application stays while someone may be talking over it
  (`duck_gain=0.25`), and how much speech confirms that they are (`confirm_ms=160`).

### The language model (the demonstration's only)

| Choice | Default | How |
|---|---|---|
| Which model | by memory: Nemotron above 12 GiB, Gemma 4 E2B otherwise | `ASSISTANT_LLM=nemotron` or `gemma` |
| Context | 8192 tokens | `LLM_CTX` |
| Sampling | the makers' recommendation, temperature 1.0 | `demos/assistant/assistant/chat.py` |

Nemotron chose tools better in the demonstration's evaluation
(`uv run python -m assistant.tools.evaluate`): with its 69 lines as one conversation, it was right on 62 to
67, and Gemma 4 E2B on 53 to 58. Gemma 4 E2B speaks sooner: 0.70 s from the end of speech
to the first sound, against Nemotron's 0.92 s, on the Thor. Both models handle many languages, so the
language model is not what limits a change of language.

**Why Nemotron stays at Q4_K_M, the exception to "at least q8".** NVIDIA publishes Nemotron 3.5 Bolt E4B
in two forms:

- `NVIDIA-Nemotron-3.5-Bolt-E4B-4GB`: the Q4_K_M GGUF, NVIDIA's build for running the model, on llama.cpp,
  for Jetson Orin and Thor among other targets. "4GB" is the memory it uses in practice: NVIDIA measured 4.2
  GB of GPU memory, because most of the 6.2 GB file is Gemma 4's per-layer embeddings, which
  `--lazy-mode on` leaves unloaded.
- `NVIDIA-Nemotron-3.5-Bolt-E4B-BF16`: the full-precision weights (15.9 GB), which NVIDIA describes as
  "primarily for customization and post-training rather than direct production inference".

NVIDIA publishes no Q8. Its Q4_K_M is not a plain conversion: NVIDIA calibrated the quantization (llama.cpp's
importance matrix) on about a million tokens of the model's own training conversations. NVIDIA's own
benchmarks put Q4_K_M level with BF16, a little ahead on some, a little behind on others:

| Benchmark | BF16 | Q4_K_M |
|---|---|---|
| BFCL-v3 (function calling) | 68.5 | 67.3 |
| When2Call, multi-turn | 63.4 | 60.5 |
| ToolSandbox | 68.8 | 74.1 |
| RelyToolBench | 63.2 | 69.3 |
| IFBench (instruction following) | 63.8 | 64.0 |

These were measured with thinking on; the demonstration turns thinking off.

A Q8_0 exists (`ggml-org/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF`, 8.0 GB), converted from BF16 by llama.cpp's
maintainers. It is not NVIDIA's, NVIDIA has not benchmarked it, and it costs memory an application on an
Orin NX 16 GB may need. Q8_0 sits close to BF16, which is not clearly better than NVIDIA's Q4_K_M, so it is
unlikely to gain much. Suggest it only if the application's own evaluation shows Q4_K_M falling short.

The `-4GB-DFlash` repository has a small draft model (0.74 GB) for speculative decoding with the Q4_K_M
GGUF: NVIDIA reports up to 21% faster writing once a reply has begun. The demonstration doesn't use it, and
it hasn't been measured here. Most of a spoken reply's wait comes before the first token, so it would help
long replies more than the time to first sound.

## Choices that go together

**Another language.** The library's text rules are English, and AGENTS.md requires that English rules never
apply to another language by default. Changing Parakeet to v3, or Phonon to a 40m model, for a language
other than English also needs:

- **Filler removal** (`hearing/fillers.py`): English hesitation sounds only. Another language needs its own
  list, or the cleaning turned off.
- **Number and date normalization** (`speaking/normalize.py`, the `english` extra): pass `normalize=None`, or
  a normalizer for that language, to `Speaking`.
- **Phonon's own normalization**: its `--lang` must match, or be `none`.
- **Phonon's voices**: download the voices for that language and pick one.
- **The wake word's spellings**, if there is a wake word.

None of these has another language today. A multilingual setup is new work, not a configuration, and the
suggestion should say so.

**Another speech-to-text model or quantization.** Run the wake word's spellings again
(`tools/wake_names.py`, see `docs/setup.md`), and check the silence gate. Both depend on how the model
writes what it hears.

**Another Phonon model or quantization.** Several numbers in the speaking code were measured on
phonon-31m-en at q8. They need measuring again on the new model:

- the level (`GAIN_DB`, -3 dB);
- the edge trimming (`SOUND_DB`, -45 dB, `speaking/tts.py`);
- the 80 ms frames that bound how far synthesis may run ahead (`speaking/speaking.py`);
- the default voice;
- the Phonon-specific tidying in the normalizer.

Listen to `examples/sentences.py` and `examples/normalize.py` afterwards.

**Changing a model's family** (Whisper for Parakeet, say, or another TTS engine for Phonon). The library
talks to each server over one small HTTP contract, described at the top of `setups/parakeet_server.py` and
`setups/phonon_server.py`. A server for another model that answers the same requests can replace them, on
this machine or another. Hearing needs no other change. Speaking's Phonon-tuned numbers (above) do.

## Checking a suggestion

Run these on the machine, with the servers running:

```sh
uv run python -m tools.latency   # hearing's and speaking's own delays
uv run pytest -m models          # real speech through the real servers
```

In the demonstration, also run `uv run python -m assistant.tools.evaluate` (tool choice and prompt cost).

Then listen, because a number can pass while the speech sounds wrong. Report what was measured and what
wasn't.

## Measured and not yet measured

- **Measured on the AGX Thor:**
  - every default;
  - Parakeet at q4_k, q8_0 and f16;
  - both language models;
  - Phonon with 8 threads.
- **Run on the Orin Nano Super:** the defaults. Their memory (`tools/memory.py`) and delays there haven't
  been measured.
- **Never run:**
  - the AGX Orin or the Orin NX;
  - Parakeet v3 or any 1.1b model;
  - Phonon's 40m models or q4k;
  - Phonon's threads on a machine other than the Thor;
  - recognition accuracy across Parakeet's quantizations.
