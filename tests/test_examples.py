"""The text-only examples run with one command and show what they promise."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(example: str, *lines: str, env: dict | None = None) -> str:
    result = subprocess.run(
        [sys.executable, str(ROOT / "examples" / example), *lines],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_fillers_shows_each_line_as_heard_and_clean():
    shown = run("fillers.py")
    assert "heard  Okay, uh, stop.\n  clean  Okay, stop." in shown
    assert "(nothing was said)" in shown
    assert "heard  Uh-huh.\n  clean  (unchanged)" in shown


def test_fillers_takes_your_own_lines():
    assert "clean  So, what time is it?" in run("fillers.py", "Um, so, uh, what time is it?")


def test_normalize_shows_the_stages_that_changed_each_sentence():
    shown = run("normalize.py")
    assert "written  It costs $3.50 at 10:30 on 11/26/2026." in shown
    assert "said     It costs three dollars and fifty cents at ten thirty on November twenty sixth" in shown
    assert "said     (unchanged)" in shown  # ordinary text
    assert "said     Run N V P model to choose max N super, then watch tegra stats." in shown  # its own words


def test_normalize_takes_your_own_text():
    shown = run("normalize.py", "The meeting is at 2:15 p.m.")
    assert "meridiem" in shown and "two fifteen P.M." in shown


def test_respond_s_application_writes_as_people_write(monkeypatch):
    import importlib.util

    monkeypatch.syspath_prepend(str(ROOT / "examples"))  # as running it does: its helpers sit beside it

    spec = importlib.util.spec_from_file_location("respond", ROOT / "examples" / "respond.py")
    respond = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(respond)
    assert respond.respond("What time is it?").endswith(("a.m.", "p.m."))
    assert respond.respond("What's the date?").startswith("Today is ")
    assert "41°C" in respond.respond("How are you?")
    assert respond.respond("Sing.").startswith('I heard "Sing."')


def test_wake_word_shows_which_lines_are_addressed_and_their_prompts():
    shown = run("wake_word.py")
    assert "heard   Hey Juniper! Turn on the lights.\n  prompt  Turn on the lights." in shown
    assert "heard   I told Juniper about it.\n  prompt  (not addressed)" in shown
    assert "prompt  (the name alone)" in shown


def test_wake_word_takes_another_name():
    assert "prompt  stop." in run("wake_word.py", "--name", "Rosemary", "Hey Rosemarie, stop.")


def test_captions_show_each_sentence_under_its_label_and_color_only_a_terminal(capsys, monkeypatch):
    import importlib.util

    from speech_basis.speaking.speaking import Sentence

    spec = importlib.util.spec_from_file_location("_terminal", ROOT / "examples" / "_terminal.py")
    terminal = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(terminal)
    show = terminal.captions("  said   ", said_as=True)
    show(Sentence("It's 10:30.", "It's ten thirty."))
    show(Sentence("Goodbye.", "Goodbye."))
    assert (
        capsys.readouterr().out
        == "  said   It's 10:30.\n         said as It's ten thirty.\n         Goodbye.\n"
    )
    monkeypatch.setattr(terminal, "COLOR", True)
    terminal.you("  heard  Hello.")
    assert capsys.readouterr().out == "\033[1;36m  heard  Hello.\033[0m\n"


def test_voices_lists_each_voice_by_its_kind_with_what_the_catalog_says(tmp_path):
    import json
    import os

    catalog = tmp_path / "phonon" / "catalog"
    (catalog / "voices").mkdir(parents=True)
    rows = [
        {"name": "Zoey", "locale": "en-us", "gender": "female", "age": "Adult", "description": "Playful."},
        {"name": "Alfie", "locale": "en-gb", "gender": "male", "age": "Young", "description": "Punchy."},
        {"name": "Old Mortlake", "locale": "characters", "gender": None, "description": "A sea dog."},
    ]
    for row in rows:
        row.update(language="en", filename=f"voices/{row['name']}.safetensors")
        (catalog / row["filename"]).write_bytes(b"")
    (catalog / "voices.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    shown = run("voices.py", env={**os.environ, "SPEECH_BASIS_MODELS_DIR": str(tmp_path)})
    assert shown.startswith("3 voices for phonon-31m-en:")
    assert "American female\n  Zoey" in shown and "Adult. Playful." in shown
    assert "British male\n  Alfie" in shown and "Character\n  Old Mortlake" in shown
