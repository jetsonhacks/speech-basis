"""A speech model's voices, read from its catalog into one shape."""

import json

import pytest

from speech_basis.servers import PHONON_MODEL, phonon_catalog
from speech_basis.speaking.voices import Voice, phonon_voices


def row(name, language, locale, gender=None, file="", **more):
    """A catalog line, as Phonon's ``voices.jsonl`` has it."""
    file = f"voices/{file or name}.safetensors"
    return {"filename": file, "name": name, "language": language, "locale": locale, "gender": gender, **more}


ROWS = [
    row("Zoey", "en", "en-us", "female", age="Adult", description="Playful, upbeat. "),
    row("Ruby", "fr", "fr-fr", "female"),
    row("Easton", "en", "en-gb", "male"),
    row("Captain Silas Blackwater", "en", "characters", age=None, description="An old pirate captain."),
    row("Gone", "en", "en-us", file="missing"),
]


@pytest.fixture
def catalog(tmp_path):
    folder = tmp_path / "catalog"
    (folder / "voices").mkdir(parents=True)
    for line in ROWS:
        if "missing" not in line["filename"]:
            (folder / line["filename"]).write_bytes(b"")
    lines = "".join(json.dumps(line) + "\n" for line in ROWS)
    (folder / "voices.jsonl").write_text(lines, encoding="utf-8")
    return folder


def test_each_installed_voice_of_the_language_is_read_in_the_catalog_s_order(catalog):
    voices = phonon_voices(catalog)
    assert [voice.id for voice in voices] == ["Zoey", "Easton", "Captain Silas Blackwater"]
    assert voices.model == PHONON_MODEL == "phonon-31m-en" and len(voices) == 3


def test_a_voice_says_what_the_catalog_says_of_it_and_nothing_more(catalog):
    zoey, easton, captain = phonon_voices(catalog)
    assert zoey == Voice("Zoey", "Zoey", "American", "female", "Adult", "Playful, upbeat.")
    assert easton == Voice("Easton", "Easton", "British", "male")
    assert captain == Voice(
        "Captain Silas Blackwater", "Captain Silas Blackwater", description="An old pirate captain."
    )  # a character: no accent, no gender, none guessed


def test_another_language_s_voices_are_read_when_asked_for(catalog):
    assert [voice.id for voice in phonon_voices(catalog, language="fr")] == ["Ruby"]


def test_a_voice_is_found_by_its_id(catalog):
    voices = phonon_voices(catalog)
    assert voices.get("Easton").accent == "British" and voices.get("Zoey — American female") is None


def test_the_catalog_is_where_the_setup_puts_it_and_says_how_to_set_it_up_if_not(monkeypatch, tmp_path):
    monkeypatch.setenv("SPEECH_BASIS_MODELS_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="setups/local.sh setup"):
        phonon_voices()
    folder = tmp_path / "phonon" / "catalog"
    folder.mkdir(parents=True)
    (folder / "voices.jsonl").write_text("")
    assert phonon_catalog() == folder and len(phonon_voices()) == 0


def test_the_model_named_is_the_one_the_setup_installs():
    from pathlib import Path

    setup = (Path(__file__).resolve().parents[1] / "setups" / "phonon.sh").read_text()
    assert f"MODEL_NAME={PHONON_MODEL}\n" in setup
