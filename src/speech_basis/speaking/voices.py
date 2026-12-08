"""The voices a speech model can speak in, read from its catalog: the same shape, whatever the model.

A speech model comes with a catalog of its voices. Phonon's is a file, ``voices.jsonl``, installed beside
the model by setups/phonon.sh: one line a voice, with its name, its locale ("en-us", "en-gb", or
"characters" for the storybook voices), its gender, an age and a description in the catalog's own words
("Playful, upbeat and Gen Z energy voice..."). It holds voices of several languages; the ones read are
those of the language asked for, whose voice files are installed.

Each is read into a `Voice`: what the model is asked to speak in (its catalog name), and what a person, or
an application choosing a voice, would want to know of it, each field empty where the catalog says nothing
(a character has no accent or gender: its description says what it is). How a voice is shown, "Zoey,
American female" or otherwise, is the application's to decide. Another speech model would add a reader of
its own catalog here, giving the same `Voices`, so nothing that chooses a voice needs to change.
"""

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from ..servers import PHONON_MODEL, phonon_catalog

ACCENTS = {"en-us": "American", "en-gb": "British"}  # Phonon's locales, as a person would say them


@dataclass(frozen=True)
class Voice:
    """One voice: ``id`` is what the speech model is asked to speak in; the rest describe it."""

    id: str
    name: str
    accent: str = ""  # "American", "British"
    gender: str = ""  # "female", "male"
    age: str = ""  # "Young Adult", "Middle-age", as the catalog says it
    description: str = ""


@dataclass(frozen=True)
class Voices:
    """A speech model's voices, in its catalog's order, and the model they are for (``model``): what a
    cache of its speech would be keyed on."""

    model: str
    voices: tuple[Voice, ...]

    def __iter__(self) -> Iterator[Voice]:
        return iter(self.voices)

    def __len__(self) -> int:
        return len(self.voices)

    def get(self, id: str) -> Voice | None:
        """The voice ``id`` names; None if the model has none of that name."""
        return next((voice for voice in self.voices if voice.id == id), None)


def phonon_voices(catalog: Path | None = None, language: str = "en", model: str = PHONON_MODEL) -> Voices:
    """Phonon's voices of ``language``, from its catalog (where setups/phonon.sh installs it, unless given).

    Raises FileNotFoundError, naming the setup command, if the catalog is not there.
    """
    catalog = catalog or phonon_catalog()
    voices = []
    for line in (catalog / "voices.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line) if line.strip() else {}
        name = str(row.get("name") or "").strip()
        if not name or row.get("language") != language or not (catalog / str(row.get("filename"))).is_file():
            continue  # another language's, or one whose voice is not installed
        voices.append(
            Voice(
                id=name,
                name=name,
                accent=ACCENTS.get(str(row.get("locale")), ""),
                gender=str(row.get("gender") or ""),
                age=str(row.get("age") or ""),
                description=str(row.get("description") or "").strip(),
            )
        )
    return Voices(model, tuple(voices))
