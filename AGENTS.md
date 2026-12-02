# Working on Speech Basis

These rules are for anyone working here, person or agent. Jim decides what is built and how it is judged.

Speech Basis is the hearing and speaking of a spoken application, as a small asyncio library. A person
speaks; the library hears it as clean text; the application decides what, if anything, to say; the library
speaks that text as it arrives. The point is to show the whole pipeline: each step is simple, but people
rarely see them together, and so miss that filled pauses are easy to remove from a transcript and numbers are
easy to normalize before synthesis, while both are hard to fix anywhere else.

## Before anything else

- **Setting up the servers for someone, rather than developing the library?** Follow
  [the servers](docs/servers.md) instead of the rest of this file.
- **Turn the hooks on**, once per checkout: `git config core.hooksPath .githooks`. The pre-commit hook refuses
  a commit that stages a secret, leaves Python unformatted or failing ruff, or breaks the size rules below.
  Do not skip it with `--no-verify`.

## What it is built from

- Silero VAD, Parakeet ASR, Phonon TTS, and PipeWire audio with its software echo cancellation (AEC).
- **Speed is part of the behavior.** Speaking starts the first sentence while the rest of the text is still
  being produced. A change that waits for all of the text has broken it, however correct the result.
- **Name components by what they do.** Keep required copyright and license notices.

## How it is shaped

- **The middle belongs to the application.** The library provides hearing and speaking and never assumes
  what comes between: a language model, rules, a script, or nothing. There is no "reply" in the library, and
  no model client. Examples use simple stand-ins; a model-backed assistant is a separate demonstration
  application in `demos/`, which uses the library as any outside program would.
- **asyncio throughout the public API.** Hearing is an async iterator of what was heard; speaking takes an
  async iterator of text. Blocking work (ONNX inference, device reads) runs off the event loop.
- **The package follows the pipeline**: `hearing/`, `speaking/`, and the audio, server and device modules
  they share. A reader should find "where are filled pauses removed?" by looking at the package, not by
  searching. Types and errors live in the module that uses them.
- **Streaming is the design, not an option.** There is no second, synchronous design. A short script may
  wrap the async API with `asyncio.run`; it uses the same code.
- **Interrupting is cancelling.** When the person speaks over the application (barge-in), the speaking task
  is cancelled, and the cancellation reaches the HTTP stream and the speaker: nothing from the old text plays
  afterwards. Speaking reports what was actually said, so the application knows what the person heard.
  Barge-in is a library mechanism the application opts into; it does not make the library own the loop.
- **Keep the text stages apart**: what was heard, the cleaned line, the application's text as given, and
  each sentence as spoken. Language is explicit; English rules never apply to another language by default.
- **Imports open nothing.** No devices, models, servers or downloads until the caller asks.
- **Validate where outside data comes in** (HTTP responses, device streams, command lines), and bound what
  can grow (buffers, utterance length, response size). Trust code inside the library. Checks a reader has to
  wade through to find the intent do not belong in teaching code.

## Size

- **Modules stay under 500 lines and functions under 100**, counting comments and blank lines. Split along a
  line of responsibility when a module would pass 500. Never squeeze code to fit.
- **Fewer, readable modules beat many small ones.** A new file needs a reason a reader would recognize ("this
  is how the microphone works"), not a rule. The whole library is about 3,000 lines; keep it near that.
- Exceptions go in `tools/size-exceptions.toml` with the reason, and only come down.

## Examples are the teaching

- **Each example shows one idea**, named for the idea (`fillers`, `sentences`, `barge_in`), with a visible
  before and after. It should make sense as one segment of a video explanation.
- **One command runs it.** Devices are chosen automatically; a missing server says the one command that
  starts it. Overrides exist but are not the first thing a reader sees.
- **Plain words.** Explain each term the first time it appears. PipeWire node names, model file names and
  tuning flags belong in setup docs and overrides, not in the walkthrough.
- **An example's demonstration is its acceptance**: Jim runs it and judges what he sees and hears.

## Dependencies

- Core: NumPy and httpx. Optional extras: `vad` (ONNX Runtime), `english` (normt2s). Server-side packages
  belong to the server setups, not the library. No GUI, model SDK or agent framework. A demonstration
  application has its own dependencies and its own `pyproject.toml`; they never become the library's.
- Use Python 3.12 or newer and uv: `uv sync --locked`, `uv run`, `uv build`. Ruff, 110-character lines.
- Models, voices, recordings and runtimes live outside the checkout and the distribution.

## Tests

- **Fast tests** (`uv run pytest`): text processing, sentence cutting, VAD segmentation from injected
  probabilities, cancellation with fake servers. No models, devices or network.
- **Model tests** (`uv run pytest -m models`) start the real servers with the setup scripts and use real
  audio, for example Phonon speech fed to Parakeet. An item that touches hearing or speaking is not done until
  they pass on this machine; if the servers cannot run, say so rather than skip silently.
- **Device tests** (`-m device`) need a microphone and speaker. Jim runs them.
- Test what a user would notice. Do not write a test for every defensive branch.
- Run `uv run pytest`, `uv run ruff check .`, `uv run ruff format --check .` and `uv run pyright` for every
  change; in `demos/assistant`, its own `uv run pytest` and `uv run pyright` too.

## When something is finished

- One piece of work per commit when Jim asks for commits. Do not push or publish unless asked.
- Report what changed, how it was checked, and what was not checked.
- List what the work left behind (probes, temporary checkers, superseded reports, tests that only pinned the
  change) and propose removing it. Jim decides what goes.
