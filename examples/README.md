# The examples

Sixteen short programs, each showing one idea of a spoken application, with a before and an after you can
see or hear. Taken in order, they follow the pipeline from the microphone to the speaker:

```text
HEARING   microphone -> echo cancellation -> voice activity -> speech recognition -> filled pauses removed
                                                                                               |
THINKING  your application decides what to say <-----------------------------------------------+
          |
SPEAKING  +-> sentences, cut as the text arrives -> normalization -> speech synthesis -> speaker
```

Each one runs with one command, `uv run examples/<name>.py`, and is read in a few minutes. None of them uses
a language model: where an application would decide what to say, they use a stand-in a few lines long.

## Before you start

From the top of the checkout:

```sh
uv sync                    # the library and what the examples need
setups/local.sh setup      # one time: the speech models (see docs/setup.md)
setups/local.sh start      # the speech servers, before the examples that need them
```

What each example needs:

| Needs | Examples |
|---|---|
| Nothing more than `uv sync` | `fillers`, `normalize` and `wake_word`, on their built-in lines |
| The speech models (from `setup`) | `voices`; to hear them, the speech servers running and a speaker |
| The voice activity model (from `setup`) and a microphone | `listen` |
| The speech servers running and a microphone | `transcribe`, `unfinished`, `as_you_speak`, and `fillers --listen`, `wake_word --listen` |
| The speech servers running and a speaker | `speak`, `sentences`, `stretch`, `sounds`, `normalize --speak` |
| The speech servers, a microphone and a speaker | `echo_problem` (a loudspeaker), `repeat`, `respond`, `barge_in` |

If a server isn't running, the example says so, with the one command that starts it.

## Hearing: from sound to a clean line of text

**1. `listen`: where speech begins and ends.** Voice activity detection (Silero VAD) hears each 32 ms of
audio and judges how likely it is to be speech. That is how a continuous stream is cut into utterances,
one for each thing said. Speak, pause, and speak again: each utterance appears as it begins and ends. A
cough or a click is too short to count.

**2. `transcribe`: each utterance as speech recognition writes it.** Each utterance is sent to Parakeet,
the speech recognition model, which returns its text and how long recognition took. Notice that it writes
down every "uh" and "um".

**3. `fillers`: filled pauses taken out.** Real transcripts before and after the "uh"s and "um"s are
removed, right where the line is heard, so nothing later has to deal with them. The line as heard is kept
beside the clean one. Try your own: `uv run examples/fillers.py "Um, so, uh, what time is it?"`, or say
them with `--listen`.

**4. `unfinished`: a pause mid-sentence, heard as one line.** Say "Turn on the lights in the..." then pause,
as if thinking, then "...kitchen and the hallway." The first half has no closing punctuation, so it waits
800 ms for the rest and is recognized again as one line. Run it with `--no-wait` and say the same thing to
hear it split in two.

**5. `as_you_speak`: the words as you say them.** A line is recognized only once you stop, so a screen of
lines shows nothing while you talk. With partials on, what you have said so far is recognized every 400 ms
of speech and shown growing in place; when you stop, the whole utterance is recognized afresh, and that is
the line. Pause mid-sentence, and the partials of what follows show the two halves joined.

## Speaking: from text to sound

**6. `normalize`: text rewritten as it is said.** "$3.50 at 10:30 on 11/26/2026" is easy to read and hard
for a speech model to say. Normalization rewrites it in words, stage by stage, and shows what each stage
changed. The last part adds a stage of the application's own, for the names of a Jetson's power tools. Add
`--speak` to hear each sentence as written and then normalized, or give your own text in quotes.

**7. `speak`: typed text, spoken.** Type a line and hear it, through every step of speaking: cut into
sentences, normalized, made into speech by Phonon, and played as it is made. Each line shows how long it
took from the sentence to its first sound.

**8. `voices`: what a speech model can speak in.** A speech model's catalog says what each of its voices
is: an accent, a gender, an age, a few words on how it sounds. The library reads it into voices of one
shape, whatever the model, and this lists Phonon's, grouped as an application might show them. Give names
to hear each one (`uv run examples/voices.py Zoey Alfie`): a voice is asked for by its name.

**9. `sentences`: speaking text while it is still being written.** The same text arrives twice, a few words
at a time, at about the pace of a small language model. Once it is spoken sentence by sentence as it
arrives, once only after all of it has arrived. Notice how much sooner the first sound comes the first
time.

**10. `stretch`: lines said one after another, with no gap.** Three steps of a recipe, each its own line, said
twice. Once each on its own: every line waits until the one before has been heard, and the room is quiet
between them while the next is made. Once as one stretch: each line follows the one before on the speaker,
and the whole is heard sooner.

**11. `sounds`: a chime before the words, and pulses while it thinks.** A question asked twice, with an
answer that takes five seconds to work out. Once plainly: silence while it waits. Once with a chime before
the words, which are made while it plays and follow it, and a soft pulse whenever it is waiting for the rest
of its text and everything said so far has been heard. Notice that no pulse lands on a word.

## Hearing and speaking together

**12. `echo_problem`: the application hearing itself.** With a loudspeaker, the microphone hears the
application's own voice, and nothing in the sound says it isn't a person. This plays a sentence while
recording, first without echo cancellation, then with PipeWire's echo canceller, and shows what voice
activity detection and speech recognition made of each. Stay quiet while it runs. It needs a loudspeaker,
since a headset's microphone can't hear its earpiece.

**13. `repeat`: the whole loop.** Say something, and it says it back. The application is the simplest there
is, and everything else is the library. After each line it shows the two delays the library adds: hearing
(from the end of your speech to the line) and speaking (from the sentence to its first sound).

**14. `respond`: the same loop, a different application.** Ask it the time, the date, or how it is. Only the
few lines that decide what to say differ from `repeat`. Its answers are written as people write them ("It's
10:30 a.m.") and spoken as people say them, because speaking normalizes every sentence.

**15. `barge_in`: talk over it.** It reads a long passage; interrupt whenever you like. While you might be
speaking it lowers its voice, and once you clearly are it stops at once and hears what you said from your
first word. It also shows how much of its passage you actually heard, which a conversation's history
needs. With `--observe` it only watches: it reads on whatever you say, and shows when it would have lowered
its voice and stopped, to judge a room before barge-in is turned on.

**16. `wake_word`: answering only when called by name.** Built-in lines, with and without the name
"Juniper", show which are addressed and what the request is. With `--listen`, it answers only lines that
begin with the name. `--name` chooses another. Speech recognition doesn't always write a name as you would,
so try a new one first with `tools/wake_names.py` (see docs/setup.md).

## Options

- `--microphone` and `--speaker` choose devices by part of their name, in any case:
  `uv run examples/repeat.py --microphone shure --speaker displayport`. Without them, PipeWire's defaults are
  used, the ones your desktop's sound settings choose. `wpctl status` lists every device. These options
  exist on the examples that use echo cancellation: `echo_problem`, `repeat`, `respond` and `barge_in`.
- `--record FILE` records the conversation, to show it later or put under a video: `repeat`, `respond` and
  `barge_in` have it. The file is a stereo WAV: you on the left, as the microphone heard you after echo
  cancellation, and what was said back on the right, as the speaker played it, cut off where you talked over
  it. A video editor can split the two sides and set each one's level.
- In a conversation, what you said is shown in cyan and what is said back in green, each sentence as its
  first sound plays; notes are dim. `NO_COLOR=1` turns the colors off.

`_terminal.py` isn't an example: it is how the conversation examples print what you said and what is said
back.

## Where next

- [The pipeline](../docs/pipeline.md) explains each step: what it does, why it is where it is, and what it
  costs in time.
- [The assistant](../demos/assistant/README.md) is a whole application built on the library, with a local
  language model deciding what to say.
- [Setup](../docs/setup.md) covers the servers, choosing devices and echo cancellation, and
  [choosing the models](../docs/models.md) covers which models suit a machine.
