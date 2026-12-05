"""Silero VAD cuts a stream into utterances: on a model that hears loudness, or one with scripted
probabilities, so every position can be checked to the sample."""

import math
import random
from array import array

import numpy as np
import pytest

from speech_basis.hearing.barge_in import Interruption
from speech_basis.hearing.vad import (
    SAMPLE_RATE,
    WINDOW,
    SileroModel,
    SileroProfile,
    SileroSegmenter,
    Utterance,
    VadUnavailable,
)

MS = SAMPLE_RATE // 1000


def samples(n, level=0.0, seed=1):
    """``n`` samples of noise at ``level`` (RMS, full scale 1), as 16-bit PCM."""
    rng = random.Random(seed)
    return array("h", (int(max(-1, min(1, rng.gauss(0, level))) * 32767) for _ in range(n))).tobytes()


def tone(n, level=0.1, at=0):
    return array(
        "h", (int(level * 32767 * math.sin(2 * math.pi * 220 * (i + at) / SAMPLE_RATE)) for i in range(n))
    ).tobytes()


def numbered(n):
    """Every sample a different value (an odd multiplier is a bijection mod 2^16), so a dropped or doubled
    one shows."""
    return array("h", ((i * 7919) % 65536 - 32768 for i in range(n))).tobytes()


class FakeModel:
    """Speech wherever a window is louder than ``loud`` RMS; probabilities can also be scripted."""

    version = "fake"

    def __init__(self, loud=0.02, script=None):
        self.loud, self.script = loud, list(script or ())
        self.resets = 0
        self.windows = 0

    def reset(self):
        self.resets += 1

    def __call__(self, window):
        assert window.shape == (WINDOW,) and window.dtype == np.float32
        self.windows += 1
        if self.script:
            return self.script.pop(0)
        return 0.9 if float(np.sqrt(np.mean(window**2))) > self.loud else 0.05


def feed_in(segmenter, pcm, piece=1234):
    """In pieces of no particular size, as pw-record hands them on."""
    events = []
    for at in range(0, len(pcm), piece):
        events += segmenter.feed(pcm[at : at + piece])
    return events


# Silero, on a model that hears loudness


def test_an_utterance_is_the_streams_own_samples_with_300_ms_before_its_first_speech_window():
    quiet, loud, after = 50 * WINDOW, 40 * WINDOW, 40 * WINDOW
    stream = samples(quiet, 0.001) + tone(loud) + samples(after, 0.001, seed=2)
    segmenter = SileroSegmenter(FakeModel())
    (end,) = feed_in(segmenter, stream)
    cut = end
    assert cut.onset == quiet and cut.onset - cut.start == 300 * MS  # the pre-roll, to the sample
    assert end.pcm == stream[2 * cut.start : 2 * cut.end]  # nothing lost, nothing twice
    assert cut.last_speech == quiet + loud
    assert cut.end - cut.last_speech == segmenter.end_silence_samples


def test_no_sample_is_lost_or_doubled_whatever_the_piece_sizes():
    stream = numbered(95 * WINDOW)
    script = [0.05] * 30 + [0.9] * 25 + [0.05] * 40  # speech in windows 30 to 54, whatever the samples
    for piece in (1, 2, 479 * 2, 480 * 2, 511 * 2, 512 * 2, 513 * 2, 4097):
        segmenter = SileroSegmenter(FakeModel(script=script))
        (end,) = feed_in(segmenter, stream, piece)
        cut = end
        assert (cut.start, cut.onset, cut.last_speech) == (30 * WINDOW - 300 * MS, 30 * WINDOW, 55 * WINDOW)
        assert end.pcm == stream[2 * cut.start : 2 * cut.end], piece


def test_the_pre_roll_is_all_there_was_when_speech_comes_at_once():
    stream = samples(3 * WINDOW, 0.001) + tone(30 * WINDOW) + samples(40 * WINDOW, 0.001)
    segmenter = SileroSegmenter(FakeModel())
    (end,) = feed_in(segmenter, stream)
    cut = end
    assert cut.start == 0 and cut.onset == 3 * WINDOW and end.pcm == stream[: 2 * cut.end]


@pytest.mark.parametrize(("ms", "windows"), [(300, 10), (500, 16), (750, 24), (800, 25)])
def test_the_end_of_utterance_silence_is_counted_in_whole_windows(ms, windows):
    segmenter = SileroSegmenter(FakeModel(), SileroProfile(end_silence_ms=ms))
    assert segmenter.end_silence_samples == windows * WINDOW
    events = feed_in(segmenter, samples(20 * WINDOW, 0.001) + tone(20 * WINDOW))
    assert events == [] and segmenter.speaking
    events = feed_in(segmenter, samples((windows - 1) * WINDOW, 0.001))
    assert events == [] and segmenter.speaking  # one window short
    assert len(feed_in(segmenter, samples(WINDOW, 0.001))) == 1 and not segmenter.speaking


def test_a_momentary_drop_in_probability_does_not_end_the_utterance():
    # Speech, a dip shorter than the silence, speech again: one utterance.
    probabilities = [0.05] * 5 + [0.9] * 10 + [0.1] * 8 + [0.9] * 10 + [0.05] * 30
    segmenter = SileroSegmenter(FakeModel(script=probabilities), SileroProfile(end_silence_ms=500))
    (end,) = feed_in(segmenter, samples(len(probabilities) * WINDOW, 0.001))
    cut = end
    assert cut.onset == 5 * WINDOW and cut.last_speech == 33 * WINDOW


def test_silence_begins_only_below_the_off_threshold():
    # 0.4 is under the threshold (0.5) but above its hysteresis (0.35): not yet silence.
    probabilities = [0.9] * 10 + [0.4] * 30 + [0.05] * 15 + [0.05] * 2
    segmenter = SileroSegmenter(FakeModel(script=probabilities), SileroProfile(end_silence_ms=500))
    events = segmenter.feed(samples(len(probabilities) * WINDOW))
    (end,) = events
    assert end.end == (40 + 16) * WINDOW


def test_silence_and_non_speech_give_no_utterance():
    segmenter = SileroSegmenter(FakeModel())
    assert feed_in(segmenter, samples(200 * WINDOW, 0.005)) == [] and not segmenter.speaking


def test_too_little_speech_is_not_an_utterance():
    # Four speech windows (128 ms) is under Silero's 250 ms minimum: a knock.
    stream = samples(20 * WINDOW, 0.001) + tone(4 * WINDOW) + samples(30 * WINDOW, 0.001)
    assert feed_in(SileroSegmenter(FakeModel()), stream) == []


def test_a_long_utterance_is_cut_at_its_limit():
    segmenter = SileroSegmenter(FakeModel(), SileroProfile(max_ms=2000))
    first, *_ = feed_in(segmenter, samples(10 * WINDOW, 0.001) + tone(5 * SAMPLE_RATE))
    # Pre-roll included; the speech goes on, so another begins.
    assert 2000 * MS <= len(first.pcm) // 2 <= 2000 * MS + WINDOW


def test_a_model_file_that_is_not_the_pinned_release_is_refused(tmp_path):
    wrong = tmp_path / "silero_vad.onnx"
    wrong.write_bytes(b"not a model")
    with pytest.raises(VadUnavailable, match="not Silero"):
        SileroModel(wrong)
    with pytest.raises(VadUnavailable, match="setups/local.sh setup"):
        SileroModel(tmp_path / "missing.onnx")


# Barge-in, while held: talking over the application

QUIET, SURE = 0.05, 0.95
COOLDOWN = 300 * MS // WINDOW  # windows that end within 300 ms of the hold: none is a candidate
ENABLED = SileroProfile()  # barge-in is the profile's default


def interruptions(events):
    return [(e.stage, e.sample, e.utterance, e.decided) for e in events if isinstance(e, Interruption)]


def only_ends(events):
    return [event for event in events if isinstance(event, Utterance)]


def test_an_interruption_confirmed_while_held_is_the_next_utterance_from_its_pre_roll():
    before = 20  # windows heard before the application speaks
    script = [QUIET] * before + [QUIET] * 30 + [SURE] * 25 + [QUIET] * 40
    stream = numbered(len(script) * WINDOW)
    segmenter = SileroSegmenter(FakeModel(script=script), ENABLED)
    segmenter.feed(stream[: 2 * before * WINDOW])
    segmenter.hold()
    events = feed_in(segmenter, stream[2 * before * WINDOW :])
    onset = (before + 30) * WINDOW  # its first speech window, well past the cooldown
    confirm = onset + 5 * WINDOW  # 160 ms of speech
    (end,) = only_ends(events)
    assert interruptions(events) == [
        ("candidate", onset, 1, onset + WINDOW),
        ("confirmed", onset, 1, confirm),
    ]
    assert not segmenter.held  # it heard on, and the utterance ended as any other does
    cut = end
    assert (cut.start, cut.onset, cut.last_speech) == (onset - 300 * MS, onset, onset + 25 * WINDOW)
    assert end.pcm == stream[2 * cut.start : 2 * cut.end]  # its first word, and its pre-roll, to the sample
    assert end.number == 1


def test_no_sample_of_an_interruption_is_lost_whatever_the_piece_sizes():
    script = [QUIET] * 30 + [SURE] * 25 + [QUIET] * 40
    stream = numbered(len(script) * WINDOW)
    for piece in (2, 479 * 2, 512 * 2, 513 * 2, 4097):
        segmenter = SileroSegmenter(FakeModel(script=script), ENABLED)
        segmenter.hold()
        (end,) = only_ends(feed_in(segmenter, stream, piece))
        cut = end
        assert end.pcm == stream[2 * cut.start : 2 * cut.end] and cut.onset == 30 * WINDOW, piece


def test_a_candidate_that_falls_quiet_lapses_and_nothing_of_it_is_kept():
    script = [QUIET] * 20 + [SURE, SURE] + [QUIET] * 2 + [QUIET] * 40  # a knock: two windows, then quiet
    segmenter = SileroSegmenter(FakeModel(script=script), ENABLED)
    segmenter.hold()
    events = feed_in(segmenter, samples(len(script) * WINDOW))
    start = 20 * WINDOW
    assert interruptions(events) == [
        ("candidate", start, 1, start + WINDOW),
        ("lapsed", start, 1, start + 4 * WINDOW),  # 64 ms below the hold threshold
    ]
    assert segmenter.held and not segmenter.speaking and only_ends(events) == []
    assert segmenter.release() == []  # nothing under way to keep


def test_a_candidate_goes_on_through_a_dip_while_it_stays_above_the_hold_threshold():
    script = [QUIET] * 20 + [SURE, 0.5, 0.5, 0.5, 0.5, SURE, QUIET, SURE, SURE, SURE] + [QUIET] * 40
    segmenter = SileroSegmenter(FakeModel(script=script), ENABLED)
    segmenter.hold()
    events = feed_in(segmenter, samples(len(script) * WINDOW))
    # 0.5 keeps it going (at or above 0.45) but is no speech toward the 160 ms that confirms it; one quiet
    # window (32 ms) is not the 64 ms that lapses it.
    assert [stage for stage, *_ in interruptions(events)] == ["candidate", "confirmed"]
    assert interruptions(events)[1][3] == 30 * WINDOW


def test_nothing_within_the_cooldown_begins_a_candidate():
    script = [SURE] * COOLDOWN + [QUIET] * 40
    segmenter = SileroSegmenter(FakeModel(script=script), ENABLED)
    segmenter.hold()
    assert interruptions(feed_in(segmenter, samples(len(script) * WINDOW))) == []
    # Speech that goes on past the cooldown is counted from where it ends.
    script = [SURE] * (COOLDOWN + 5) + [QUIET] * 40
    segmenter = SileroSegmenter(FakeModel(script=script), ENABLED)
    segmenter.hold()
    events = interruptions(feed_in(segmenter, samples(len(script) * WINDOW)))
    assert [stage for stage, *_ in events] == ["candidate", "confirmed"]
    assert events[0][1] == COOLDOWN * WINDOW


def test_observing_the_same_stages_are_reported_and_nothing_is_taken_over():
    script = [QUIET] * 50 + [SURE] * 25 + [QUIET] * 4 + [SURE] * 8 + [QUIET] * 40
    acting = SileroSegmenter(FakeModel(script=script), ENABLED)
    acting.hold()
    acted = interruptions(feed_in(acting, samples(len(script) * WINDOW)))
    observing = SileroSegmenter(FakeModel(script=script), ENABLED)
    observing.hold(observe=True)
    events = feed_in(observing, samples(len(script) * WINDOW))
    onset, again = 50 * WINDOW, 79 * WINDOW
    assert (
        interruptions(events)[:2]
        == acted[:2]
        == [
            ("candidate", onset, 1, onset + WINDOW),
            ("confirmed", onset, 1, onset + 5 * WINDOW),
        ]
    )
    # Not taken over, it goes on until it falls quiet; then someone may talk over it again.
    assert interruptions(events)[2:] == [
        ("lapsed", onset, 1, onset + 27 * WINDOW),
        ("candidate", again, 1, again + WINDOW),
        ("confirmed", again, 1, again + 5 * WINDOW),
        ("lapsed", again, 1, again + 10 * WINDOW),
    ]
    assert observing.held and not observing.speaking and only_ends(events) == []


def test_observing_a_candidate_under_way_at_the_release_is_let_go():
    script = [QUIET] * 20 + [SURE] * 3 + [QUIET] * 40
    segmenter = SileroSegmenter(FakeModel(script=script), ENABLED)
    segmenter.hold(observe=True)
    assert [s for s, *_ in interruptions(feed_in(segmenter, samples(23 * WINDOW)))] == ["candidate"]
    assert segmenter.release() == [] and not segmenter.speaking and not segmenter.held
    assert only_ends(feed_in(segmenter, samples(40 * WINDOW))) == []


def test_released_during_a_candidate_it_is_kept_as_the_next_utterance():
    script = [QUIET] * 20 + [SURE, SURE] + [SURE] * 20 + [QUIET] * 40
    stream = numbered(len(script) * WINDOW)
    segmenter = SileroSegmenter(FakeModel(script=script), ENABLED)
    segmenter.hold()
    candidate = interruptions(feed_in(segmenter, stream[: 2 * 22 * WINDOW]))
    assert candidate == [("candidate", 20 * WINDOW, 1, 21 * WINDOW)]
    (kept,) = interruptions(segmenter.release())  # speaking ended, or was stopped, before it was confirmed
    assert kept == ("kept", 20 * WINDOW, 1, 22 * WINDOW) and segmenter.speaking and not segmenter.held
    (end,) = only_ends(feed_in(segmenter, stream[2 * 22 * WINDOW :]))
    cut = end
    assert cut.onset == 20 * WINDOW and end.pcm == stream[2 * cut.start : 2 * cut.end]


def test_an_interruption_is_handed_on_however_short():
    script = [QUIET] * 20 + [SURE] * 5 + [QUIET] * 40  # 160 ms: confirmed, but under the 250 ms minimum
    segmenter = SileroSegmenter(FakeModel(script=script), ENABLED)
    segmenter.hold()
    (end,) = only_ends(feed_in(segmenter, samples(len(script) * WINDOW)))
    assert end.number == 1
    unheld = SileroSegmenter(FakeModel(script=[QUIET] * 20 + [SURE] * 5 + [QUIET] * 40), ENABLED)
    assert only_ends(feed_in(unheld, samples(65 * WINDOW))) == []  # not held: too short, as ever


def test_held_again_an_interruption_under_way_is_carried_as_a_candidate():
    script = [QUIET] * 20 + [SURE] * 10 + [SURE] * 30
    segmenter = SileroSegmenter(FakeModel(script=script), ENABLED)
    segmenter.hold()
    feed_in(segmenter, samples(30 * WINDOW))
    assert segmenter.speaking  # confirmed: the utterance is under way
    segmenter.hold()
    assert not segmenter.speaking
    events = feed_in(segmenter, samples(30 * WINDOW))
    assert [stage for stage, *_ in interruptions(events)] == ["candidate", "confirmed"]
    assert only_ends(events) == [] and segmenter.speaking  # one line, still going on


def test_a_line_begun_before_the_application_speaks_is_carried_from_its_onset():
    """Said while the reply was being made: the hold keeps it as a candidate, not its last few words."""
    before = 20  # quiet windows, then speech, then the application speaks while it goes on
    script = [QUIET] * before + [SURE] * 10 + [SURE] * 10 + [QUIET] * 40
    stream = numbered(len(script) * WINDOW)
    segmenter = SileroSegmenter(FakeModel(script=script), ENABLED)
    held_at = 2 * (before + 10) * WINDOW
    segmenter.feed(stream[:held_at])
    assert segmenter.speaking and segmenter.hold() == []
    events = feed_in(segmenter, stream[held_at:])
    onset, hold = before * WINDOW, (before + 10) * WINDOW
    assert interruptions(events) == [
        ("candidate", onset, 1, hold + WINDOW),  # announced with the first window held
        ("confirmed", onset, 1, hold + 5 * WINDOW),  # by 160 ms of speech after the hold, not before it
    ]
    (end,) = only_ends(events)
    cut = end
    assert end.number == 1 and (cut.start, cut.onset) == (onset - 300 * MS, onset)
    assert end.pcm == stream[2 * cut.start : 2 * cut.end]  # every word, pre-roll and all


def test_a_line_that_ends_as_the_application_speaks_lapses_and_is_let_go():
    script = [QUIET] * 20 + [SURE] * 10 + [QUIET] * 40
    segmenter = SileroSegmenter(FakeModel(script=script), ENABLED)
    segmenter.feed(samples(30 * WINDOW))
    segmenter.hold()
    events = feed_in(segmenter, samples(40 * WINDOW))
    assert [stage for stage, *_ in interruptions(events)] == ["candidate", "lapsed"]
    assert only_ends(events) == [] and segmenter.held


def test_without_barge_in_a_hold_still_drops_the_line_under_way():
    script = [QUIET] * 20 + [SURE] * 40
    segmenter = SileroSegmenter(FakeModel(script=script), SileroProfile(barge_in=None))
    segmenter.feed(samples(30 * WINDOW))
    segmenter.hold()
    events = feed_in(segmenter, samples(30 * WINDOW))
    assert interruptions(events) == [] and only_ends(events) == [] and not segmenter.speaking
