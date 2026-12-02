"""Text normalization for speech: the stages on their own, their order, and the whole Phonon pipeline."""

import pytest

from speech_basis.speaking.context import addresses, dates, identifiers, network, quantities
from speech_basis.speaking.normalize import Pipeline, Stage, lowercase_units, phonon, spell_digits
from speech_basis.speaking.sentences import SentenceBuffer


@pytest.fixture(scope="module")
def pipeline():
    return phonon()


# --- stages, each on its own ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("Call 555-123-4567.", "Call five five five, one two three, four five six seven."),
        ("Call (626) 555-0142 now.", "Call six two six, five five five, zero one four two now."),
        ("It is 1-800-555-0199.", "It is one eight hundred, five five five, zero one nine nine."),
        ("Dial +1 555 123 4567.", "Dial plus one, five five five, one two three, four five six seven."),
        ("The ZIP code is 91101.", "The ZIP code is nine one one zero one."),
        ("Pasadena, CA 91101.", "Pasadena, CA nine one one zero one."),
        ("Use 91101-2034.", "Use nine one one zero one, two zero three four."),
        ("Dial ext. 4021.", "Dial extension four zero two one."),
        ("We shipped 91101 units.", "We shipped 91101 units."),  # five digits alone are a number
    ],
)
def test_addresses_are_said_digit_by_digit(text, said):
    assert addresses(text) == said


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("Email support@example.com now.", "Email support at example dot com now."),
        ("Visit docs.example.com/jetson today.", "Visit docs dot example dot com slash jetson today."),
        ("It is 192.168.1.100.", "It is one ninety-two dot one sixty-eight dot one dot one hundred."),
        (
            "Open http://10.0.0.5:8080/status now.",
            "Open ten dot zero dot zero dot five, port eighty eighty, slash status now.",
        ),
        ("Version 3.14.159 is out.", "Version 3.14.159 is out."),  # three dots is not an address
    ],
)
def test_network_addresses_are_read_as_people_read_them(text, said):
    assert network(text) == said


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("Build v2.0.1-rc3 is out.", "Build version 2.0.1 R C 3 is out."),
        ("Commit a1b2c3d fixed it.", "Commit A one B two C three D fixed it."),
        ("VDD_GPU_SOC is high.", "V D D G P U S O C is high."),
        ("The model is Qwen3.5-4B.", "The model is Qwen 3.5, 4B."),
        ("Error E43 again.", "Error E 43 again."),
        ("The SOC012 zone.", "The S O C zero one two zone."),
        ("It runs python3 now.", "It runs python 3 now."),
        ("The a1b2c3d value.", "The a1b2c3d value."),  # a hash only after the word that names it
    ],
)
def test_identifiers_are_split_into_what_is_said(text, said):
    assert identifiers(text) == said


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("The model has 4B parameters.", "The model has 4 billion parameters."),
        ("The 7B model.", "The 7B model."),  # a model's size is said "seven B"
        ("Drawing 24.6 W.", "Drawing 24.6 watts."),
        ("Swap is 0 B of 16 GB.", "Swap is 0 bytes of 16 GB."),
        ("It holds 1 L.", "It holds 1 liter."),
        ("The score was 2 1/2 points.", "The score was 2 and 1/2 points."),
        ("The ratio is 16:9.", "The ratio is 16 to 9."),
        ("The final score was 3-2.", "The final score was 3 to 2."),
        ("Pages 10-20 and 16:9 video.", "Pages 10-20 and 16:9 video."),  # no context, no change
    ],
)
def test_quantities_read_in_context(text, said):
    assert quantities(text) == said


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("On 10/24/2026.", "On October 24, 2026."),
        ("On 13/24/2026.", "On 13/24/2026."),  # no month 13: left alone
        ("At 2026-10-24T15:42:31.", "At 2026-10-24, at 15:42 and 31 seconds."),
        ("It took 1:23:15.", "It took 1 hour, 23 minutes, and 15 seconds."),
        ("Ran on Jan 3.", "Ran on January 3."),
        ("Jan Smith ran.", "Jan Smith ran."),  # a name, not a month
    ],
)
def test_dates_and_times_normt2s_does_not_read(text, said):
    assert dates(text) == said


def test_unit_words_lose_a_capital_mid_sentence_but_celsius_keeps_its_own():
    assert lowercase_units("It has sixteen Gigabytes and two Megahertz.") == (
        "It has sixteen gigabytes and two megahertz."
    )
    assert (
        lowercase_units("Gigabytes first. Forty degrees Celsius.")
        == "Gigabytes first. Forty degrees Celsius."
    )


def test_leftover_digits_are_spelled_and_words_are_untouched():
    assert spell_digits("Zone SOC012 and 42 more.") == "Zone SOC zero one two and forty-two more."
    assert spell_digits("No digits here.") == "No digits here."


# --- order: why each stage runs where it does ---------------------------------------------------------


def test_billions_are_read_before_spaced_bytes(pipeline):
    said = pipeline("The model has 4B parameters and 0 B of swap.")
    assert said == "The model has four billion parameters and zero bytes of swap."


def test_a_spelled_hash_is_never_read_as_bytes(pipeline):
    assert pipeline("Commit a1b2c3d fixed it.") == "Commit A one B two C three D fixed it."


def test_a_phone_number_is_read_before_normt2s_can_make_it_negative(pipeline):
    said = pipeline("Call 555-123-4567.")
    assert "minus" not in said and "negative" not in said


def test_an_application_s_own_words_run_first_and_leave_numbers_to_normt2s():
    own = Stage("power modes", lambda text: text.replace("MAXN_SUPER", "max N super"))
    said = phonon(words=[own])
    assert said("Switch to MAXN_SUPER at 25 W.") == "Switch to max N super at twenty five watts."
    assert said.trace("Switch to MAXN_SUPER.")[0] == ("power modes", "Switch to max N super.")
    # Without the stage, the mode is spelled as any other code is.
    assert phonon()("Switch to MAXN_SUPER.") == "Switch to M A X N S U P E R."


def test_a_pipeline_applies_its_stages_in_order():
    pipeline = Pipeline("test", [Stage("a", lambda text: text + "a"), Stage("b", lambda text: text + "b")])
    assert pipeline("x") == "xab" and pipeline.trace("x") == [("a", "xa"), ("b", "xab")]


# --- Phonon's pipeline ------------------------------------------------------------------------------


def test_ordinary_text_is_never_changed(pipeline):
    for text in (
        "Please restart the robot when you are ready.",
        "The robot can see you.",
        "Plan B is ready.",
    ):
        assert pipeline(text) == text


# --- streaming: whole sentences, as SentenceBuffer cuts them ----------------------------------------


def test_text_normalized_by_sentence_says_what_the_whole_text_says(pipeline):
    text = "The GPU is at 42°C. Memory is 6,432 MB. CPU use is 87.5%. The fan runs at 3,000 RPM."
    buffer, said = SentenceBuffer(), []
    for start in range(0, len(text), 2):  # two characters at a time, as tokens might come
        said += [pipeline(sentence) for sentence in buffer.add(text[start : start + 2])]
    said.append(pipeline(buffer.flush()))
    assert " ".join(said) == pipeline(text)


def test_phonon_joins_an_ip_address_and_a_host_with_dot(pipeline):
    assert (
        pipeline("The IP address is 192.168.1.100.")
        == "The IP address is one ninety two dot one sixty eight dot one dot one hundred."
    )
    assert pipeline("Visit docs.example.com today.") == "Visit docs dot example dot com today."


def test_phonon_is_sent_number_words_without_hyphens():
    """Phonon garbles "twenty-ninth"; "twenty ninth" it says correctly. Other hyphens stay."""
    said = phonon()
    assert said("The date is October 29, 2026.") == "The date is October twenty ninth, twenty twenty six."
    assert said("It is 42°C.") == "It is forty two degrees Celsius."
    assert said("A well-known fix, 21st in line.") == "A well-known fix, twenty first in line."


def test_phonon_is_sent_am_and_pm_with_periods():
    """Phonon mumbles normt2s's "a m", and says "AM" as the word "am"; "A.M." was chosen by ear."""
    said = phonon()
    assert said("It's 12:45 AM.") == "It's twelve forty five A.M."
    assert said("Meet me at 3:30 p.m. today.") == "Meet me at three thirty P.M. today."
    assert said("Wake me at 7 o'clock a.m.") == "Wake me at seven o'clock A.M."
    assert said("I am here, buy a m&m.") == "I am here, buy a m&m."


def test_phonon_is_sent_a_decimals_digits_one_by_one():
    """Run together, Phonon's digits after a point are heard as "five hundred twenty eight three"; hyphenated,
    digit by digit, without the long pause commas made (heard in three voices, 45 of 45). A lone digit, and
    "point" in words, stay as they were."""
    said = phonon()
    assert said("It is 0.5283 gallons.") == "It is zero point five-two-eight-three gallons."
    assert said("It is 160.93 kilometers.") == "It is one hundred sixty point nine-three kilometers."
    assert said("It is 3.5 miles.") == "It is three point five miles."
    assert said("The point one two of it.") == "The point one two of it."


@pytest.mark.parametrize(
    "text, said",
    [
        ("Built between 1936 and 1937.", "Built between nineteen thirty-six and nineteen thirty-seven."),
        ("From 1936 to 1937.", "From nineteen thirty-six to nineteen thirty-seven."),
        (
            "In 1936, 1937, and 1938.",
            "In nineteen thirty-six, nineteen thirty-seven, and nineteen thirty-eight.",
        ),
        ("It ran 1936–1937.", "It ran nineteen thirty-six to nineteen thirty-seven."),
        (
            "To host the 1939 Golden Gate Exposition.",
            "To host the nineteen thirty-nine Golden Gate Exposition.",
        ),
        ("In late 1938.", "In late nineteen thirty-eight."),
        ("In the summer of 1939.", "In the summer of nineteen thirty-nine."),
        # counts, quantities and identifiers stay as written for normt2s
        ("There were 1937 votes.", "There were 1937 votes."),
        ("Between 1500 and 1950 meters.", "Between 1500 and 1950 meters."),
        ("Between 1200 and 1900 W.", "Between 1200 and 1900 W."),
        ("It ran 1937–1936.", "It ran 1937–1936."),  # not a span: the later year first
        ("The ZIP+4 code is 91101-2034.", "The ZIP+4 code is 91101-2034."),
        ("The kernel is 6.8.12-1021-tegra.", "The kernel is 6.8.12-1021-tegra."),
        ("It costs $1999 or 1,937 points.", "It costs $1999 or 1,937 points."),
    ],
)
def test_years_normt2s_reads_as_counts_are_said_as_years(text, said):
    """normt2s reads a year only right after "in", "between" and the like: "between 1936 and 1937" ended
    "one thousand nine hundred thirty-seven", and "the 1939 … Exposition" too."""
    assert dates(text) == said


def test_phonon_says_each_year_of_a_sentence_as_a_year():
    text = (
        "Treasure Island was constructed between 1936 and 1937. The artificial island was built by the Army "
        "Corps of Engineers out of dredged bay mud to host the 1939 Golden Gate International Exposition."
    )
    assert phonon()(text) == (
        "Treasure Island was constructed between nineteen thirty six and nineteen thirty seven. The "
        "artificial island was built by the Army Corps of Engineers out of dredged bay mud to host the "
        "nineteen thirty nine Golden Gate International Exposition."
    )
