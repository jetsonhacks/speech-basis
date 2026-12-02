"""SentenceBuffer: streamed text, cut into whole sentences as they are written."""

import pytest

from speech_basis.speaking.sentences import MAX_CHARS, SentenceBuffer


def stream(text, size=3):
    """``text`` cut into pieces of ``size`` characters, as a model's tokens might come."""
    buffer, sentences = SentenceBuffer(), []
    for start in range(0, len(text), size):
        sentences += buffer.add(text[start : start + size])
    return sentences, buffer.flush()


def test_a_sentence_is_handed_back_once_whitespace_follows_its_ending():
    buffer = SentenceBuffer()
    assert buffer.add("Hello there.") == []  # it may yet be "there.com"
    assert buffer.add(" How") == ["Hello there."]
    assert buffer.add(" are you?") == []
    assert buffer.flush() == "How are you?" and buffer.flush() == ""


@pytest.mark.parametrize("size", [1, 2, 5, 100])
def test_sentences_come_in_order_however_the_text_is_cut(size):
    text = 'Wow! Is it 3.5 meters? She said "yes." Then… we left. The end'
    assert stream(text, size) == (
        ["Wow!", "Is it 3.5 meters?", 'She said "yes."', "Then…", "we left."],
        "The end",
    )


def test_abbreviations_initials_and_dotted_words_do_not_end_a_sentence():
    text = "Dr. Smith met J. R. R. Tolkien in the U.S. once, e.g. on Tuesday. Really?! Yes. "
    assert stream(text) == (
        ["Dr. Smith met J. R. R. Tolkien in the U.S. once, e.g. on Tuesday.", "Really?!", "Yes."],
        "",
    )


def test_a_line_break_ends_a_sentence_and_punctuation_alone_is_not_one():
    assert stream("First line\nSecond line\n\n... ** Third. ") == (
        ["First line", "Second line", "... ** Third."],
        "",
    )


def test_text_with_no_ending_is_all_in_the_flush():
    assert stream("just a few words") == ([], "just a few words")


@pytest.mark.parametrize(
    "ending",
    ["87.5%.", "13.0.", "61.2°C.", "24.6 W.", "5 L.", "850 ms.", "v2.0.1.", "Python 3.12.", "3.14159."],
)
def test_a_sentence_ending_in_a_number_or_its_unit_is_handed_back_at_once(ending):
    buffer = SentenceBuffer()
    assert buffer.add(f"The reading is {ending}") == []
    assert buffer.add(" Next") == [f"The reading is {ending}"]  # not held until the next sentence ends


def test_initials_and_dotted_words_still_wait_after_the_number_rule():
    text = "Version 2 of J. Smith's U.S. tool is out. Done. "
    assert stream(text) == (["Version 2 of J. Smith's U.S. tool is out.", "Done."], "")


def test_an_address_or_a_date_is_not_cut_at_its_abbreviations():
    text = "Our office is at 1600 Elm St., Apt. 12B. It opened on Jan. 3, ext. 12. "
    assert stream(text) == (["Our office is at 1600 Elm St., Apt. 12B.", "It opened on Jan. 3, ext. 12."], "")


def test_text_that_runs_on_is_said_in_parts_cut_at_a_comma_else_a_space():
    clause = "and then the long road went on past the river and the hills, "
    sentences, rest = stream(clause * 12 + "until the end.", size=4)
    assert sentences and all(len(sentence) <= MAX_CHARS for sentence in sentences)
    assert all(sentence.endswith(",") for sentence in sentences)
    assert " ".join([*sentences, rest]) == (clause * 12).strip() + " until the end."
    words = "word " * 200
    sentences, rest = stream(words, size=7)
    assert all(len(sentence) <= MAX_CHARS and not sentence.endswith("wor") for sentence in sentences)
    assert " ".join([*sentences, rest]).split() == words.split()
