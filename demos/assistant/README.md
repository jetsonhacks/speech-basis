# A spoken assistant

A small assistant you can talk to, built on Speech Basis the way any application would be. The library hears
and speaks; this folder is the application: a client for the language model, the conversation's memory, and
a system prompt. The model runs locally on llama.cpp, and which one depends on the machine's memory:

| Machine | Model | Memory |
|---|---|---|
| Orin NX 16 GB, AGX Orin, AGX Thor | NVIDIA Nemotron 3.5 Bolt E4B (Q4_K_M): Gemma 4 E4B, post-trained by NVIDIA for local voice assistants | about 4.7 GB |
| Orin Nano 8 GB, Orin NX 8 GB | Google's Gemma 4 E2B (Q4_0), the smallest that fits beside the speech servers | about 3.0 GB |

`setups/llm.sh` chooses by memory (more than 12 GiB: Nemotron); `ASSISTANT_LLM=gemma` or `nemotron` chooses
by hand. The assistant asks the server which model it is serving, and asks it as its makers recommend.

```text
you speak -> Hearing -> a line -> the model, with the conversation so far -> its reply, as it is written
          -> Speaking, sentence by sentence, while it is still being written -> the speaker
```

## Run it

From the repository's root, the speech servers; then, from this folder, the model and the assistant:

```sh
setups/local.sh setup && setups/local.sh start     # in the repository's root, once
cd demos/assistant
setups/llm.sh setup                                # one time: builds llama.cpp, fetches the model
setups/llm.sh start
uv run python -m assistant                         # talk to it; talk over it
```

What you said is shown in cyan and the reply in green, each sentence as it begins to sound; timings are
dim. `NO_COLOR=1` turns the colors off.

`--microphone` and `--speaker` choose devices by part of their name (`--speaker displayport`). It listens
and speaks through echo cancellation, so a loudspeaker works as well as a headset.

`--record demo.wav` records the conversation, for a demonstration or a video, as steps one and two run: a
stereo WAV with you on the left, as the microphone heard you, and the assistant on the right, as the
speaker played it, cut off where you talked over it.

## What it shows

- **The reply is spoken while it is written.** The model's text streams in a few words at a time; speaking
  cuts it into sentences and says the first while the model is still writing the rest. After each reply, the
  assistant shows how long it took from the end of your speech to its first sound, and where that time went.
- **Talking over it stops it.** The reply's stream is closed, so the model stops writing too.
- **The conversation remembers what you heard.** If you cut a reply short, only the sentences you heard
  are kept in the history sent with the next request, because the rest was never said, as far as you know.

## Step two: tools

`uv run python -m assistant.tools --location "Pasadena, California"` is the same assistant, able to look
things up or work things out before it answers: the date and time, and the date of any day said; the weather
(Open-Meteo: free, no key); a calculator; unit conversion; and this Jetson, through NVIDIA's
jetson-device-skills (its model, its health, its memory). `--location` is where "here" is.

```text
a line -> the model, offered the tools -> its reply, spoken as it is written         (as in step one)
                                       -> a tool call -> the tool -> the model, given what it returned
                                                                  -> its reply, spoken as it is written
```

Only three things change from step one: the prompt, the reply (`assistant/tools/reply.py`, which runs the
tools the model asks for), and what each turn shows. Hearing, speaking, barge-in and the conversation's
memory are as they were. What step two shows:

- **A tool returns data; the model words it; speaking says it.** The clock returns "10:30 p.m.", the weather
  "61" in °F, the Jetson "105.9" GB: the model makes a sentence, and normalization makes it sayable.
- **A model should not do its own arithmetic.** Asked "What's seventeen times twenty-four?" without using
  the calculator, Gemma 4 E2B once said 408, once "four hundred zero", and once "four hundred thousand
  three hundred twenty"; it put 2.3 kilograms at 85.36 ounces (81.13). The calculator reads the sum as the
  model writes it, in words or symbols, and works it out exactly, refusing what it cannot read rather than
  guessing; the converter keeps Pint from guessing what a unit's name means ("C" is coulombs to Pint). A
  model still answers easy sums itself, and how it is told matters. Of six sums asked four times each,
  Nemotron used the calculator 12 times in 24 and was wrong 6 times; told in the tool's description to use
  it "however easy", 7 times, wrong 11. Told in the prompt to use its tools for "all arithmetic, even easy
  sums", 20 times, never wrong (Gemma 4 E2B: wrong 2 times, then 1).
- **A tool turn costs time.** The model must write its call, and the tool run, before the answer can begin.
  For a slow tool, the reply says "Let me check." at once. Measured on the Thor, from the end of the question
  to the first sound (median of 6 turns):

  | Turn | Nemotron 3.5 Bolt E4B | Gemma 4 E2B |
  |---|---|---|
  | no tool ("Why is the sky blue?") | 0.93 s | 0.71 s |
  | a quick tool (the time, the Jetson's model) | 1.70 s | 1.20 s |
  | a slow tool (the weather, the Jetson's health): "Let me check." | 0.97 s | 0.70 s |
  | then the answer | 2.88 s | 2.25 s |

- **The tools cost little in the prompt, if its start never changes.** Their seven definitions add about 470
  tokens. llama.cpp keeps the start of the last prompt, so while the system prompt and the tools stay the
  same, in the same order, each turn reads only its own new words: about 50 ms more than without tools the
  first time on the Thor (25 ms with Gemma 4 E2B), nothing after. Anything that changes per turn at the
  start (the time in the system prompt, a different set of tools) would make every turn pay in full.
- **A small model needs a short prompt.** With step one's whole prompt and the tools, Gemma 4 E2B chose the
  right tool for only 22 to 28 of the first 44 lines in `evals/tools.jsonl`, often offering to look instead
  of looking. With step two's shorter prompt it chose 37 to 41; Nemotron chose 43 or 44 with either.
- **The history keeps the tools, or the model stops using them.** Step one keeps only what was heard of each
  reply. Kept that way here, the history shows the model answering the time and the Jetson's memory with no
  tool behind the answer, and it copies itself: in a ten-line conversation it used the tools it should have
  3 times in 10, and made up the Jetson's memory. Keeping each turn's tool calls and results between the
  line and the reply, 9 in 10. The evaluation's test that matters is therefore a whole conversation, not a
  line at a time: with its 69 lines as one conversation, Nemotron was right on 62 to 67 and Gemma 4 E2B on
  53 to 58, counting an answer from a result already in the history as right.
- **Tools can make a model forget what it can do without them.** Told to use its tools and answer the rest
  "from what you know", after a few tool turns both models refused what is not a fact: "I cannot write a
  poem for you. I can check the weather in Pasadena." (Nemotron, 3 times in 16). The prompt now names the
  rest: "Answer everything else yourself: questions, stories, jokes, ideas and conversation." Neither model
  refused a story, poem or joke after that. The evaluation's lines marked `"answer": true` check for it.
- **A rule about the reply can stop a tool being used.** Asked the date, a model added the time ("It is
  currently 2:16 p.m."). "Say only what was asked: no time, date, weather or place unless asked" stopped
  that, and also stopped the model using its tools for the time, the date and the weather: tool choice fell
  from 62 lines of 65 to 49. Even unnamed ("add nothing that was not asked for"), 54. Said of a tool's
  result instead, "from what a tool returns, say only the part that was asked", it stopped the extra time
  and cost nothing. The prompt also asks for no closing offers, and says that what it hears was
  transcribed, so a word that seems wrong may be one that sounds like it ("How hot is the Judson?"): in 25
  tries at misheard lines, Nemotron chose the right tool 23 times rather than 20, Gemma 4 E2B 18 rather than 16.
- **Counting days is arithmetic too.** Told today is Saturday 28 November and asked "What date is next
  Wednesday?", Nemotron said December 10; asked how many days until Christmas, Gemma 4 E2B said 56. Of five
  such questions, Nemotron was right 13 times in 25, Gemma 11. The clock now takes a day in words ("next
  Wednesday", "December 25", "in 10 days", "last Monday") and works out its date, weekday and the days
  until it, in code: 35 in 35 on both, with seven questions. Two things mattered: the description says to use
  it "to count days", or "how many days until Christmas" was answered without asking; and the answer is
  the day alone, with today beside it, since given today's date first the model read that out instead.
- **Where it is belongs in the prompt.** Told where "here" is only in the weather tool's description,
  Nemotron used it 3 times in 20; told in the system prompt, 20 in 20. Told only that, after a few
  forecasts for here it sometimes said "I can only check the weather for Pasadena"; the prompt now adds
  that the weather tool knows every other place too.

`uv run python -m assistant.tools.evaluate` asks the model each of the 69 lines alone, then all of them as
one conversation with the tools running, and reports the ones it got wrong; then the prompt's size and the
time to read it, from scratch and cached. Run it after changing the prompt, a tool's description, or the
model.

## The parts

| File | What it is |
|---|---|
| `assistant/__main__.py` | The loop: hear a line, ask the model, speak its reply, remember the exchange. |
| `assistant/chat.py` | A client for any OpenAI-compatible chat server, streaming the reply. |
| `assistant/conversation.py` | The system prompt and the last few exchanges, as they were heard. |
| `assistant/tools/__main__.py` | Step two's loop, with its prompt. |
| `assistant/tools/reply.py` | A reply that runs the tools the model asks for, and answers from their results. |
| `assistant/tools/__init__.py` | The tools: their definitions, the checks on what the model asks, the time each may take. |
| `assistant/tools/clock.py`, `weather.py`, `calculator.py`, `units.py`, `jetson.py` | The tools themselves. |
| `assistant/tools/evaluate.py`, `evals/tools.jsonl` | How well the model chooses tools, and what offering them costs. |
| `setups/llm.sh` | Set up, start, stop, check the model on llama.cpp (`ASSISTANT_LLM`: nemotron or gemma). |
| `setups/llama-cpp-build.sh` | Builds llama.cpp's server with CUDA. |

Any server that answers OpenAI-compatible chat requests can take the model's place: change `ChatSettings` in
`chat.py` (its `base_url` and `model`). `uv run pytest` runs this folder's tests.
