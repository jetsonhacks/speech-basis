"""Speaking overlaps its steps: sentences are spoken while the text still arrives, synthesis runs ahead of the
speaker, and a failure or a cancel silences the speaker at once."""

import asyncio
import time

import pytest

from speech_basis.speaking.speaker import BYTES_PER_SECOND, PipeWireSpeaker
from speech_basis.speaking.speaking import Speaking
from speech_basis.speaking.tts import TTSError


class FakeTTS:
    """Each sentence's audio is two pieces of 0.1 s, made ``delay`` seconds apart."""

    def __init__(self, delay: float = 0.0, fail_on: str | None = None) -> None:
        self.delay, self.fail_on = delay, fail_on
        self.sent: list[str] = []
        self.started: dict[str, float] = {}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        pass

    async def stream(self, text: str):
        self.sent.append(text)
        self.started[text] = time.monotonic()
        for _ in range(2):
            await asyncio.sleep(self.delay)
            if text == self.fail_on:
                raise TTSError("Phonon failed.")
            yield bytes(round(0.1 * BYTES_PER_SECOND))


class FakeSpeaker:
    """Takes ``pace`` seconds of real time for each piece written, and ``tail`` for `finish`."""

    def __init__(self, pace: float = 0.0, tail: float = 0.0) -> None:
        self.pace, self.written, self.stopped, self.underruns = pace, [], 0, 0
        self.tail, self.finished = tail, 0  # finishes waited out
        self.first_write: float | None = None
        self.gain, self.gains = 1.0, []  # the level of each piece written

    async def open(self):
        pass

    @property
    def written_seconds(self) -> float:
        return sum(self.written) / BYTES_PER_SECOND

    @property
    def played_seconds(self) -> float:  # a piece has played once its write returns
        return self.written_seconds

    async def write(self, pcm: bytes):
        self.first_write = self.first_write or time.monotonic()
        self.gains.append(self.gain)
        await asyncio.sleep(self.pace)
        self.written.append(len(pcm))

    async def finish(self):
        await asyncio.sleep(self.tail)
        self.finished += 1

    async def stop(self):
        self.stopped += 1

    async def close(self):
        pass


def speaking(tts=None, speaker=None, normalize=None) -> Speaking:
    return Speaking(speaker or FakeSpeaker(), tts or FakeTTS(), normalize=normalize)


async def arriving(*pieces: str, gap: float):
    for piece in pieces:
        yield piece
        await asyncio.sleep(gap)


async def test_each_sentence_is_kept_as_given_and_as_sent_to_be_spoken():
    tts = FakeTTS()
    spoken = await speaking(tts, normalize=str.upper).say("It is 3 pm. See you then.")
    assert [(s.text, s.said) for s in spoken.sentences] == [
        ("It is 3 pm.", "IT IS 3 PM."),
        ("See you then.", "SEE YOU THEN."),
    ]
    assert tts.sent == ["IT IS 3 PM.", "SEE YOU THEN."]
    assert spoken.text == "It is 3 pm. See you then."
    assert [round(s.seconds, 2) for s in spoken.sentences] == [0.2, 0.2]


async def test_the_first_sentence_is_heard_while_the_rest_is_still_arriving():
    speaker = FakeSpeaker()
    started = time.monotonic()
    spoken = await speaking(speaker=speaker).say(arriving("Hello there. ", "How are ", "you today?", gap=0.3))
    assert speaker.first_write - started < 0.2  # not after the last piece, 0.9 s later
    assert spoken.first_sound_seconds < 0.1
    assert [s.text for s in spoken.sentences] == ["Hello there.", "How are you today?"]


async def test_each_sentence_is_announced_as_its_first_sound_goes_to_the_speaker():
    speaker, heard = FakeSpeaker(pace=0.1), []
    await speaking(speaker=speaker).say(
        "One. Two.", on_sentence=lambda s: heard.append((s.text, len(speaker.written)))
    )
    assert heard == [("One.", 0), ("Two.", 2)]  # "Two." begins after both of "One."'s pieces


async def test_synthesis_runs_ahead_of_the_speaker():
    tts, speaker = FakeTTS(), FakeSpeaker(pace=0.2)  # each 0.1 s piece takes 0.2 s to play
    await speaking(tts, speaker).say("One. Two. Three.")
    first_sound = speaker.first_write
    assert tts.started["Two."] - first_sound < 0.1  # begun while "One." still plays
    assert tts.started["Three."] - first_sound < 0.1


async def test_a_failing_normalizer_speaks_the_sentence_as_written():
    def broken(text):
        raise ValueError("boom")

    spoken = await speaking(normalize=broken).say("It is 42°C.")
    assert spoken.sentences[0].said == "It is 42°C."


async def test_a_synthesis_failure_silences_the_speaker_and_says_why():
    speaker = FakeSpeaker()
    with pytest.raises(TTSError, match="Phonon failed"):
        await speaking(FakeTTS(fail_on="Two."), speaker).say("One. Two. Three.")
    assert speaker.stopped == 1


async def test_cancelling_say_silences_the_speaker():
    speaker = FakeSpeaker(pace=0.2)
    saying = asyncio.create_task(speaking(speaker=speaker).say("One. Two. Three. Four."))
    await asyncio.sleep(0.3)
    saying.cancel()
    with pytest.raises(asyncio.CancelledError):
        await saying
    assert speaker.stopped == 1
    assert len(speaker.written) < 8


async def test_interrupting_say_silences_the_speaker_and_returns_what_was_heard():
    speaker = FakeSpeaker(pace=0.2)  # each 0.1 s piece is written, and heard, 0.2 s after the last
    talk = speaking(speaker=speaker)
    saying = asyncio.create_task(talk.say("One. Two. Three. Four."))
    await asyncio.sleep(0.5)  # two pieces heard, "One." whole, the third under way
    assert talk.interrupt() is True
    spoken = await saying
    assert spoken.interrupted
    assert speaker.stopped == 1
    assert [round(s.heard_seconds, 2) for s in spoken.sentences[:2]] == [0.2, 0.0]
    assert spoken.heard_text == "One."
    assert not any(s.heard_seconds for s in spoken.sentences[2:])
    assert talk.interrupt() is False  # nothing is being said now


class LongPieceTTS(FakeTTS):
    """Each sentence's audio is one piece of a second, as a speech model may give it."""

    async def stream(self, text: str):
        self.sent.append(text)
        yield bytes(BYTES_PER_SECOND)


class PlayingSpeaker(FakeSpeaker):
    """Writes a piece over ``pace`` seconds, as a paced speaker does, and says what has played as it goes."""

    def __init__(self, pace: float) -> None:
        super().__init__(pace)
        self.writing_since: float | None = None

    @property
    def played_seconds(self) -> float:
        playing = time.monotonic() - self.writing_since if self.writing_since is not None else 0.0
        return self.written_seconds + playing

    async def write(self, pcm: bytes):
        self.writing_since = time.monotonic()
        await super().write(pcm)
        self.writing_since = None


async def test_a_sentence_interrupted_while_its_piece_is_written_was_heard_in_part():
    speaker = PlayingSpeaker(pace=1.0)
    talk = speaking(LongPieceTTS(), speaker)
    saying = asyncio.create_task(talk.say("One. Two."))
    await asyncio.sleep(0.3)  # "One." is a third heard, its write still under way
    talk.interrupt()
    spoken = await saying
    assert spoken.heard_text == "One."
    assert 0.2 < spoken.sentences[0].heard_seconds < 0.5


async def test_interrupt_changes_nothing_when_nothing_is_said():
    talk = speaking()
    assert talk.interrupt() is False
    spoken = await talk.say("One. Two.")
    assert not spoken.interrupted
    assert talk.interrupt() is False
    assert [round(s.heard_seconds, 2) for s in spoken.sentences] == [0.2, 0.2]


class SlowToStopTTS(FakeTTS):
    """Takes 0.3 s to clean up when it is stopped, as asking Phonon to stop can."""

    async def stream(self, text: str):
        try:
            for _ in range(100):
                await asyncio.sleep(0.01)
                yield bytes(round(0.1 * BYTES_PER_SECOND))
        finally:
            await asyncio.sleep(0.3)


async def test_a_slow_cleanup_does_not_keep_the_old_speech_playing():
    speaker, stopped_at = FakeSpeaker(), []
    speaker.stop = lambda: stopped_at.append(time.monotonic()) or asyncio.sleep(0)
    saying = asyncio.create_task(speaking(SlowToStopTTS(), speaker).say("A long sentence."))
    await asyncio.sleep(0.1)
    cancelled_at = time.monotonic()
    saying.cancel()
    with pytest.raises(asyncio.CancelledError):
        await saying
    assert stopped_at[0] - cancelled_at < 0.1  # silenced at once, not after the 0.3 s cleanup


async def test_english_normalization_is_the_default():
    spoken = await Speaking(FakeSpeaker(), FakeTTS()).say("It costs $3.50.")
    assert spoken.sentences[0].said == "It costs three dollars and fifty cents."


async def test_a_line_said_as_written_reaches_the_speech_model_unnormalized_in_its_sentences():
    tts = FakeTTS()
    talk = speaking(tts, normalize=str.upper)
    spoken = await talk.say("It is 3 pm. See you then.", as_written=True)
    assert tts.sent == ["It is 3 pm.", "See you then."]  # cut into sentences, each sent as written
    assert [sentence.said for sentence in spoken.sentences] == tts.sent
    await talk.say("Back to normal.")
    assert tts.sent[-1] == "BACK TO NORMAL."  # in that call only


class Kept:
    """An application's TTS in front of another: a sentence it has kept is answered from what it kept."""

    def __init__(self, tts, kept: dict[str, bytes]) -> None:
        self.tts, self.kept, self.answered = tts, kept, []

    async def __aenter__(self):
        await self.tts.__aenter__()
        return self

    async def __aexit__(self, *_):
        await self.tts.__aexit__(None, None, None)

    async def stream(self, text: str):
        if text in self.kept:
            self.answered.append(text)
            yield self.kept[text]
            return
        async for pcm in self.tts.stream(text):
            yield pcm


async def test_speaking_takes_a_tts_of_the_application_s_own_in_front_of_the_speech_model():
    phonon = FakeTTS()
    kept = Kept(phonon, {"Once upon a time.": bytes(round(0.5 * BYTES_PER_SECOND))})
    spoken = await speaking(kept).say("Once upon a time. The end.", as_written=True)
    assert kept.answered == ["Once upon a time."] and phonon.sent == ["The end."]
    assert [round(sentence.seconds, 2) for sentence in spoken.sentences] == [0.5, 0.2]


async def test_lines_said_in_a_stretch_follow_each_other_with_no_gap(tmp_path):
    speaker = PipeWireSpeaker(command=["sh", "-c", f"cat > {tmp_path / 'out'}"])
    async with Speaking(speaker, FakeTTS(), normalize=None) as talk:
        apart = [await talk.say("One."), await talk.say("Two.")]
        started = time.monotonic()
        async with talk.stretch():
            together = [await talk.say("One.")]
            assert speaker.played_seconds < 0.2  # returned once written, before it was heard
            together.append(await talk.say("Two."))
        heard_out = time.monotonic() - started
    assert apart[1].sentences[0].starts_at == 0.0  # each line a stretch of its own, after the other's end
    assert together[1].sentences[0].starts_at == 0.2  # straight after the first, in one stretch of audio
    assert speaker.underruns == 0 and heard_out >= 0.39  # leaving it waited until both were heard


async def test_an_interruption_in_a_stretch_ends_only_the_say_under_way():
    speaker = FakeSpeaker(pace=0.05)
    talk = speaking(speaker=speaker)
    async with talk.stretch():
        first = await talk.say("One.")
        saying = asyncio.create_task(talk.say("Two. Three. Four."))
        await asyncio.sleep(0.12)
        talk.interrupt()
        second = await saying
        third = await talk.say("Five.")  # the application chose to go on
    assert [first.interrupted, second.interrupted, third.interrupted] == [False, True, False]
    assert speaker.stopped == 1 and speaker.finished == 1  # one stop, and one wait: the stretch's end


async def test_leaving_a_stretch_waits_until_all_is_heard_even_when_cancelled_or_failing():
    speaker = FakeSpeaker(tail=0.1)
    talk = speaking(speaker=speaker)

    async def lines():
        async with talk.stretch():
            await talk.say("One.")
            await asyncio.sleep(10)

    task = asyncio.create_task(lines())
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert speaker.finished == 1
    with pytest.raises(RuntimeError):
        async with talk.stretch():
            await talk.say("Two.")
            raise RuntimeError("a step failed")
    assert speaker.finished == 2
    await talk.say("Three.")  # outside a stretch, say waits to be heard again
    assert speaker.finished == 3


async def test_an_interrupted_say_says_when_the_speaker_was_silenced_and_the_room_went_quiet(tmp_path):
    speaker = PipeWireSpeaker(command=["sh", "-c", f"cat > {tmp_path / 'out'}"], output_latency=0.1)
    async with Speaking(speaker, FakeTTS(), normalize=None) as talk:
        heard_out = await talk.say("One.")
        saying = asyncio.create_task(talk.say(arriving("Two. ", "Three.", gap=1.0)))
        await asyncio.sleep(0.1)
        asked = time.monotonic()
        talk.interrupt()
        stopped = await saying
    assert heard_out.stopped_at is None and heard_out.quiet_at is None  # nothing was stopped
    assert stopped.stopped_at is not None and asked <= stopped.stopped_at < asked + 0.1
    assert stopped.quiet_at == pytest.approx(stopped.stopped_at + 0.03 + 0.1)  # buffer, latency


async def test_a_speaker_that_does_not_say_when_it_goes_quiet_is_quiet_as_it_stops():
    talk = speaking(speaker=FakeSpeaker(pace=0.05))
    saying = asyncio.create_task(talk.say("One. Two. Three."))
    await asyncio.sleep(0.07)
    talk.interrupt()
    stopped = await saying
    assert stopped.quiet_at == stopped.stopped_at is not None
