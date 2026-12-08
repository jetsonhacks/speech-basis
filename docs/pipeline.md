# The pipeline, step by step

A spoken application does three things: it hears a person, decides what to say, and says it. Speech Basis
does the first and the last. This page goes through every step in order: what it does, why it is where it
is, and what it costs. The examples named here show each step on its own.

```text
HEARING   microphone -> echo cancellation -> voice activity -> speech recognition -> filled pauses removed
                                                                                               |
THINKING  your application decides what to say <-----------------------------------------------+
          |
SPEAKING  +-> sentences, cut as the text arrives -> normalization -> speech synthesis -> speaker
```

Hearing starts at the microphone. Audio is read through PipeWire, Linux's audio server, as 16-bit samples at
16,000 a second: what both voice activity detection and speech recognition expect.

## Echo cancellation: hear the room, not the speaker

`echo_cancel.py` · example `echo_problem`

With a loudspeaker, the microphone hears everything the speaker plays, and nothing in the audio says it is
not a person. An application would hear itself, and could never be talked over. An acoustic echo canceller
(AEC) knows what was played, because the speaker's audio passes through it, and subtracts its echo from what
the microphone hears. `EchoCancellation` sets up PipeWire's own canceller between one microphone and one
speaker for as long as it is open, and removes it afterwards.

The echo does not have to be loud to matter. On the machine this was built on, a monitor's echo reached a
directional microphone at -47 dBFS: too quiet for speech recognition to make out words, but voice activity
detection still called it speech, which is enough to start an utterance or to interrupt a reply. Through the
canceller it was -74.5 dBFS, and no longer speech. A headset needs no canceller: its microphone cannot hear
its earpiece.

## Voice activity detection: one utterance for each thing said

`hearing/vad.py` · example `listen`

Speech recognition wants one utterance at a time, from just before the first word to just after the last.
Silero VAD, a small neural network, says how likely each 32 ms of audio is to be speech. Speech begins at the
first likely window and ends after a stretch of silence (500 ms by default; 300 ms is quicker, and splits
more sentences at a pause). The 300 ms before the first word are kept, so a soft first sound is not cut off,
and anything with less than a quarter of a second of speech (a cough, a click) is let go.

The end-of-utterance silence is the largest delay in hearing, and it is a trade: a shorter one answers
sooner, and cuts people off when they pause to think.

## Speech recognition: the utterance as text

`hearing/asr.py` · example `transcribe`

Each utterance is sent whole to Parakeet, NVIDIA's speech recognition model, running as a local server. It
answers in about a tenth of a second. The server also turns away recordings too quiet to be speech, and the
repeated nonsense a speech model can make of noise. The text comes back exactly as Parakeet wrote it, and is
kept as it was (`heard.raw`): what follows works on a copy.

## Filled pauses: "uh" and "um" out of the text

`hearing/fillers.py` · example `fillers`

Speech recognition is faithful, so its text keeps every hesitation. Left in, each one reaches whatever reads
the line next: a command matcher misses "uh, stop", and a language model has to be told to ignore them.
Taking them out of the text once, right where the line is heard, is a few lines of code, and nothing after
needs to know. Words that look like pauses but mean something stay: "uh-huh" and "mm-hmm" mean yes, and "so"
and "okay" carry meaning. A line of nothing but hesitation is not a line.

## Unfinished lines: a pause mid-sentence

`hearing/unfinished.py` · example `unfinished`

People stop to think mid-sentence, and voice activity detection only hears the pause. Parakeet's punctuation
tells the halves apart: it ends a whole sentence with ".", "?" or "!", and leaves a trailing-off one open.
An open line waits 800 ms from its last word for the rest; if the person goes on, the two utterances are
recognized again as one line. A finished line never waits, so the cost is only for open ones, at most the
full wait. `Hearing(..., wait_for_rest_ms=0)` turns it off.

## Partials: the words as they are said

`hearing/partials.py` · example `as_you_speak`

A line is recognized once its end-of-utterance silence has passed, so a screen that shows only lines shows
nothing while someone talks. With `SileroProfile(partial_every_ms=400)`, the segmenter cuts the utterance so
far every 400 ms of speech, once it has 250 ms of it and never in silence, and hearing sends each cut to
Parakeet: one at a time, a cut that comes while another is out skipped, and a result whose utterance has
ended let go. Each `Partial` goes to `Hearing(..., on_partial=...)` with its text as written and cleaned, the
utterance it is part of and the seconds heard; while an unfinished line waits for its rest, it also says the
two joined. A partial decides nothing: the whole utterance is recognized afresh, and only it is a line. Off by
default. Every 400 ms is about one recognition in three of Parakeet's 60-80 ms, and since none is cut in
silence, one is over before the end silence is and never holds up the line.

`Hearing(..., on_speech=...)` is told when speech begins and ends, as the segmenter sees it: before a word is
recognized, for an application that does something while someone talks (pauses a sound of its own, shows that
it is listening).

## The wake word: called by name

`hearing/wake.py` · example `wake_word` · tool `tools/wake_names.py`

An application that should answer only when called needs a wake word. There is no keyword model for it:
speech recognition already writes down everything said, so finding a name is a text stage, like taking out
filled pauses, and it runs on the cleaned line. `Hearing(..., wake=WakeWord("Juniper"))` marks each line
`addressed` or not, with its `prompt`: what follows the name ("" for the name alone).

The name must come among the first four words of the line, with nothing before it but lead-ins ("so",
"hey", "okay", "well", ...) or the end of a sentence. Words are what spaces separate, so in "Okay, so, hey,
Juniper, dance." the name is the fourth word and the line is addressed; one more lead-in and it is not.
"I told Juniper about it" and "Where is Juniper?" are not addressed: the name is there, but not said to it.
A sentence before the name is allowed ("Thank you. Juniper, ..."), because recognition often writes a sound
in the room as a short sentence of its own. The lead-ins are English.

Hearing never drops a line that was not addressed: whether one must be is the application's, and so are
waiting for the name, and when to wait for it again. While it must, the application sets
`hearing.wake_required`, so a line that was not addressed is never held as unfinished, and "Juniper, ..."
always begins a line of its own. The match is forgiving about spelling; [setup](setup.md#tuning-the-wake-word)
explains why that matters, and how to find the spellings a speech recognition model uses.

Everything so far is `Hearing`: an async iterator of lines, each with its raw and clean text and its timings.
It also watches the microphone, and reports one that is muted, or reopens one that has stopped delivering
or whose stream has ended (unplugged, say); one that does not come back ends hearing with `MicrophoneStopped`.

## The application

What to say is the application's: a language model, a few rules (example `respond`), a script, or the line
itself (example `repeat`). Speech Basis has no opinion about it, and no model client. The application can
write as people write ("It's 10:30 a.m."): making that sayable is speaking's job.

## Sentences: the unit of speaking

`speaking/sentences.py` · example `sentences`

An application's text often arrives a few words at a time, as a language model writes it. Waiting for all of
it means silence for as long as the writing takes. Speaking cuts the text into sentences as it arrives and
speaks each as soon as it is whole. The sentence is the right unit for three reasons: it is the smallest
piece that can be spoken naturally, the normalizer needs a whole one for context ("4" + "2°C" is one
number), and the speech model makes one at a time. A full stop does not always end a sentence: "3.5",
"e.g.", "Dr." and "U.S." do not. Text that runs on for 300 characters with no ending is not held back until
it ends: it is cut at a comma, or else a space, and said in parts.

## Normalization: written as it is said

`speaking/normalize.py`, `context.py`, `numbers.py` · example `normalize`

A speech model says words well and symbols badly. Normalizing rewrites each sentence the way it is said
before the model sees it: "$3.50 at 10:30 on 11/26/2026" becomes "three dollars and fifty cents at ten thirty
on November twenty sixth, twenty twenty six". It runs in named stages, in an order that matters: first the
rewrites a rule-based normalizer would misread (phone numbers, addresses, versions, "24.6 W"), then normt2s
for numbers, dates, times, money and units, then tidying for what Phonon says badly (it garbles
"twenty-ninth", and mumbles "a m"). `Pipeline.trace` shows what each stage changed. An application adds the
names and terms of its own subject as a stage of its own (`phonon(words=[...])`). Only what is sent to the
speech model changes; the text as written is kept, and shown. Text already written to be said, a script's recitation say, is
sent as written for that call alone: `say(text, as_written=True)`, still cut into sentences.

## Voices

`speaking/voices.py` · example `voices`

A speech model speaks in one of its voices, and its catalog says what each is: Phonon's gives each an accent,
a gender, an age and a few words on how it sounds. The library reads the catalog into `Voice`s of one shape,
whatever the model, each field empty where the catalog says nothing (a storybook character has no accent or
gender: its description says what it is), and with them the model's name, for anything that keeps what the
model made. An application lists them, shows them as it likes, and chooses one by what a person asks for,
without knowing how one model names its voices; a voice is asked for by its name ("Zoey").

## Speech synthesis and the speaker

`speaking/tts.py`, `speaker.py`, `speaking.py` · examples `speak`, `repeat`

Phonon, a small speech model running on the CPU, makes speech 80 ms at a time and sends each piece as it is
made, so a sentence's first sound plays long before its last is made. Phonon starts on the next sentence as
soon as the one before it is made, so it stays ahead of the speaker. The speaker writes only a quarter of a
second ahead of the clock, so it can stop almost at once. The speaker is anything that plays 16-bit mono audio at 24 kHz as
written, lowers its level, stops, and says how much has been heard (`Speaker`): PipeWire's is the library's
own (`PipeWireSpeaker`), and an application with another way to play (a robot's own audio pipeline) brings
its own. An output that knows it adds a delay after the clock counts it, so what was heard on an
interruption is what reached the room. The speech model is likewise anything that streams a sentence's
audio as it is made (`TTS`): Phonon's client is the library's (`PhononTTS`), and an application can put
one of its own in front of it, one that answers a sentence it kept from before, without the library knowing.

Each sentence Phonon makes begins with a click (its decoder starting) and a moment of quiet, and ends with
two thirds of a second of silence. Played as made, a reply pops at its start and pauses most of a second
between sentences. So the Phonon client trims each sentence's edges: the quiet before the first sound goes,
click and all, but for 50 ms, and a fifth of a second of the silence after the last is kept, about the pause
a person makes. It also gathers 200 ms of sound before any plays, so the speaker does not run dry between
Phonon's first two pieces. Changes of level, when barge-in lowers the voice, are a 10 ms ramp: a step is a
click.

`Speaking.say` puts these together and returns a `Spoken`: each sentence as given and as spoken, and when.
It returns once the last sound has been heard, so the next `say` begins after a pause: the last one's tail,
then the next one's first synthesis. Lines meant to run on (a recipe's steps, each its own `say`) are said
inside `Speaking.stretch`, where a `say` returns once its audio is written and the next follows on the
speaker without a gap; leaving the stretch waits until all of it is heard (example `stretch`). An application's own sounds go into
the same stream (example `sounds`): `Speaking.sound` plays one before what follows (a chime, or silence for a
pause), returning as it begins so the next words are made while it plays; `Speaking.sound_in_gap` plays one
only while `say` waits for the application's text and all that was said has been heard (a pulse while a
reply is worked out), and is refused otherwise. Either returns as the sound begins, and what comes next
follows the sound, not over it.

## Barge-in: talking over it

`hearing/barge_in.py` · example `barge_in`

People interrupt. With `say(text, barge_in=ACT)`, hearing listens while the application speaks. When
someone may be talking, the application lowers its voice; once they clearly are (160 ms of speech), it stops,
and what they said, from just before their first word, is hearing's next line. A cough or a stray word that
falls quiet within 64 ms lets the voice come back up. `Spoken` says how much of each sentence was heard
(`heard_text`): a conversation's history should keep what the person heard, not what was planned. It also
says when the speaker was silenced (`stopped_at`) and when the room is estimated to have gone quiet
(`quiet_at`: that, plus what the output still held, PipeWire's 30 ms buffer and the output's own latency). Barge-in
needs echo cancellation, or the application's own voice would interrupt it.

`barge_in` is `OFF`, `OBSERVE` or `ACT` (True is `ACT`). With `OBSERVE`, the same detector runs and nothing
changes: no lower voice, no stop, and what was said over the application is let go, as with no barge-in. Either
way, `Spoken.overlaps` lists each stage seen (candidate, confirmed, lapsed, kept), when what brought it about
began and when it was decided, so a room's barge-in can be judged before it is turned on (`barge_in
--observe`).

What counts as being talked over can be the application's: `say(..., barge_in=ACT, on_overlap=hook)`
(`speaking/overlapping.py`). Then Silero's confirmation no longer stops speaking by itself. The voice is
lowered as ever, and the hook hears each partial of what is said over it (marked `over_speaking`) and its whole
line when it ends, and answers `STOP` (the line is the next one heard), `CARRY_ON` (full voice again, and what
was said is let go, never a line) or `DUCK` (stay lowered). An "okay" said in passing need not cut a sentence
off. Speech Basis ships no rule for which is which: that is the application's.

An application may also stop speaking itself, by a barge-in of its own or a Stop button:
`speaking.interrupt()` stops it as someone talking over it would, and `say` returns what was said, interrupted,
with how much of each sentence was heard. Cancelling the task awaiting `say` stops it too, but raises, and what
was heard is lost.

## Recording a conversation

`recording.py` · option `--record` on `repeat`, `respond`, `barge_in` and the assistant

To show a conversation later, `Recording(path, microphone, speaker)` writes it to a stereo WAV as it
happens: the person on the left, as hearing received them (after echo cancellation, so the application's
voice is not there a second time), and the application on the right, as the speaker played it, quieter
where it ducked and cut off where it was interrupted. It records at the devices, from the same audio
hearing and speaking use, so it adds no stream of its own, and it writes as it goes, so a long recording
holds little in memory and Ctrl-C still leaves a whole file.

## What it costs in time

Measured on a Jetson AGX Thor with `tools/latency.py` (medians):

| From | To | Time |
|---|---|---|
| The end of speech | the line is ready, at a 300 ms end silence | 419 ms |
| The end of speech | the line is ready, at a 500 ms end silence | 611 ms |
| A whole sentence ready | its first speech | 129 ms |

Speaking's time is Phonon making its first 200 ms of speech. Before the edges were trimmed, the first audio
went out in 35-41 ms, but it was the quiet before the speech, which came 0.1-0.2 s later. Most of hearing's
time is the end-of-utterance silence; recognition is about a tenth of a second. Whatever
the application takes comes between the two. Speaking the first sentence while the rest is still written is
what keeps a long reply from feeling slow: in example `sentences`, the first sound comes after 1.4 s instead
of 5.2 s.
