# Speech Basis

Hearing and speaking for spoken applications, as a small asyncio library for Linux.

```text
HEARING   microphone -> echo cancellation -> voice activity -> speech recognition -> filled pauses removed
                                                                                               |
THINKING  your application decides what to say <-----------------------------------------------+
          |
SPEAKING  +-> sentences, cut as the text arrives -> normalization -> speech synthesis -> speaker
```

Each step is simple on its own. What is rarely shown is the whole of it, and that is where most of the
practical problems are solved. "Um, what time is it?" is easy to clean up as text, right after it is heard,
and hard to deal with anywhere later. "$3.50 at 10:30" is easy to rewrite as words right before it is
spoken, and comes out wrong if a speech model is left to guess. Speaking the first sentence while the rest
is still being written is what makes a reply feel quick. And a loudspeaker's own voice in the microphone is
taken out before anything listens to it.

The models: Silero VAD finds speech, Parakeet recognizes it, Phonon speaks. PipeWire carries the audio and
cancels the speaker's echo. What happens between hearing and speaking belongs to the application: a language
model, a few rules, a script, or nothing at all.

## Try it

It needs Linux with PipeWire, uv and an NVIDIA GPU with CUDA. It is tested on a Jetson AGX Thor and a Jetson
Orin Nano Super, both on JetPack 7.2.

```sh
git clone <this repository> speech-basis && cd speech-basis
uv sync
setups/local.sh setup      # one time: builds Parakeet, fetches the models (about 2 GB on disk)
setups/local.sh start      # the speech servers: Parakeet and Phonon
uv run examples/repeat.py  # say something; it says it back
```

With an example hearing and speaking, it all takes about 2.0 GB of memory (measured on the Thor with
`tools/memory.py`). `setups/local.sh stop` stops the servers. Everything the setup fetches goes into
`~/.cache/speech-basis`, not the checkout. [Setup](docs/setup.md) says what each step does, and how to
choose a microphone and speaker.

The setup scripts build the servers from source, which is one way to run them. [The servers](docs/servers.md)
describes what the library needs from each, so they can come from containers (Jetson AI Lab's, say) or
another machine instead. It lists everything a build needs, and has instructions for an agent doing the
setup.

## The examples, in order

Each shows one idea, and each runs with `uv run examples/<name>.py`. Together they walk through the whole
pipeline, from the microphone to the speaker. [The examples' README](examples/README.md) says what to do in
each and what to notice.

| | Example | What it shows |
|---|---|---|
| 1 | `listen` | Where speech begins and ends, as voice activity detection hears it. |
| 2 | `transcribe` | Each utterance as speech recognition writes it down, "uh"s and all. |
| 3 | `fillers` | Filled pauses taken out of the text, before and after. `--listen` to say your own. |
| 4 | `unfinished` | "Turn on the lights in the..." (a pause) "...kitchen": heard as one line, not two. |
| 5 | `normalize` | "$3.50 at 10:30 on 11/26/2026", stage by stage. `--speak` to hear before and after. |
| 6 | `speak` | Typed text spoken, and how long until its first sound. |
| 7 | `sentences` | Speaking text as it arrives, against waiting for all of it. |
| 8 | `stretch` | Lines said one after another with no gap, against each waiting for the last. |
| 9 | `sounds` | A chime before the words, and pulses while the answer is worked out, never over a word. |
| 10 | `echo_problem` | A loudspeaker heard by its own microphone, and echo cancellation taking it out. |
| 11 | `repeat` | The whole loop: it hears you and says it back. |
| 12 | `respond` | The same loop with a few rules in the middle: only the application changes. |
| 13 | `barge_in` | Talk over it: it stops, hears you, and knows how much of its reply you heard. |
| 14 | `wake_word` | Answering only when called by name, with no keyword model. `--listen` to call it. |

In a conversation, what you said is in cyan and what is said back in green, each sentence shown as its
first sound plays; notes are dim. `NO_COLOR=1` turns the colors off.

`fillers`, `normalize` and `wake_word` need nothing more than `uv sync` for their built-in lines; with
`--listen` or `--speak` they need the servers too. `listen` needs the Silero model from the setup; the rest
need the servers (`setups/local.sh start`). The examples that use echo cancellation (`echo_problem`,
`repeat`, `respond`, `barge_in`) take `--microphone` and `--speaker`, matched by part of a device's name
(`--speaker displayport`); without them, and in the other examples, PipeWire's defaults are used.

## Using it

```python
async with (
    EchoCancellation() as aec,
    Hearing(aec.microphone(), SileroVAD(), ParakeetASR()) as hearing,
    Speaking(aec.speaker(), PhononTTS(), hearing=hearing) as speaking,
):
    async for heard in hearing:  # heard.raw as recognized, heard.text cleaned
        reply = respond(heard.text)  # your application: a string, or an async iterator of text
        spoken = await speaking.say(reply, barge_in=True)
        remember(spoken.heard_text)  # what the person actually heard, if they talked over it
```

[demos/assistant](demos/assistant/README.md) is a whole application built this way: a spoken assistant with
a local language model as the middle: NVIDIA's Nemotron 3.5 Bolt E4B, or Gemma 4 E2B on an 8 GB Orin Nano
Super. It shows what an application adds: a model client, a conversation's memory that keeps only what the
person heard, and a prompt.

Hearing and speaking also work alone: speaking for announcements, hearing for dictation. Each step is its
own module and can be used without the others: `hearing.fillers`, `hearing.wake`, `speaking.sentences`,
`speaking.normalize`, `hearing.vad`. [The pipeline](docs/pipeline.md) explains each step: what it does, why
it is where it is, and what it costs in time.

The library itself depends on NumPy and httpx. Its extras add what some parts need: `speech-basis[vad]`
(ONNX Runtime, for Silero) and `speech-basis[english]` (normt2s, for normalization). In a checkout, `uv sync`
installs both. Importing the library opens no device, loads no model and starts no server.

## For contributors

```sh
uv sync
git config core.hooksPath .githooks
uv run pytest                  # fast tests: no models, devices or network
uv run pytest -m models        # with the real models: starts the servers if they are not running
uv run pytest -m device        # with this machine's PipeWire
uv run ruff check . && uv run ruff format --check .
```

[AGENTS.md](AGENTS.md) says how the work is done.
