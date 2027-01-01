"""The trained models. A generation is a folder in data/models with everything that was trained together:

    tracker.pt          follows the soloist, in the way of its kind (see [tracker.kinds])
    without-<group>.pt  trackers that did not hear some of the pieces, for testing and for training the tempo model
    tempo.pt            hears how fast the soloist plays, for kinds with a separate tempo model
    metadata.json       how it was made
    scores.json         how well it does, see [tracker.benchmark]

data/models/current.txt names the generation that the accompanist uses. Nothing here ever deletes a
generation: that is done by hand.

    python -m tracker.generations               compare all generations
    python -m tracker.generations use <name>    let the accompanist use this one"""

import argparse
import json
from pathlib import Path

from tracker.data import ROOT

MODELS_FOLDER = ROOT / "data" / "models"
CURRENT = MODELS_FOLDER / "current.txt"


def folder_of(name: str) -> Path:
    return MODELS_FOLDER / name


def read(name: str, file: str) -> dict:
    path = folder_of(name) / file
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else {}


def write(name: str, file: str, content: dict):
    path = folder_of(name) / file
    unfinished = path.with_suffix(".new")
    unfinished.write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    unfinished.replace(path)


def names() -> list[str]:
    """Oldest first."""
    found = [path.parent.name for path in MODELS_FOLDER.glob("*/metadata.json")]
    return sorted(found, key=lambda name: read(name, "metadata.json")["started"])


def current() -> str:
    if not CURRENT.exists():
        raise SystemExit("No model is chosen yet. Train one, then: python -m tracker.generations use <name>")
    return CURRENT.read_text(encoding="utf8").strip()


def load(name: str | None = None, tracker: str = "tracker.pt"):
    """The model of a generation, the current one if none is given: see [tracker.kinds.Model]."""
    from tracker.kinds import kind

    name = name or current()
    return kind(read(name, "metadata.json").get("kind", "dtw-tempo")).load(folder_of(name), tracker)


def use(name: str):
    if not read(name, "metadata.json").get("finished"):
        raise SystemExit(f"{name} is not a finished generation. There are: {', '.join(names())}")
    unfinished = CURRENT.with_suffix(".new")
    unfinished.write_text(name + "\n", encoding="utf8")
    unfinished.replace(CURRENT)


def overview() -> str:
    from tracker.benchmark import SUITES, VERSION, row

    chosen = CURRENT.exists() and current()
    lines = []
    for suite, meaning in SUITES.items():
        lines += ["", f"{suite}: {meaning}", row("", None)]
        for name in names():
            scores = read(name, "scores.json")
            label = ("* " if name == chosen else "  ") + name
            if scores.get("benchmark") != VERSION or suite not in scores["suites"]:
                lines.append(f"{label}: not measured" + (" with this version of the benchmark" if scores else ""))
            else:
                lines.append(row(label, scores["suites"][suite]["average"]))
    lines += ["", "* is used by the accompanist. How each was made:"]
    for name in names():
        made = read(name, "metadata.json")
        state = "" if made.get("finished") else " (not finished)"
        lines.append(f"  {name}{state}: {made.get('kind', 'dtw-tempo')}, {made['approach']}, seed {made['seed']}, {made['updates']} updates, {', '.join(made['pieces'])}")
    return "\n".join(lines[1:])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", nargs="?", choices=["list", "use"], default="list")
    parser.add_argument("name", nargs="?")
    options = parser.parse_args()
    if options.action == "use":
        if not options.name:
            parser.error("use needs the name of a generation")
        use(options.name)
        print(f"The accompanist now uses {options.name}")
    else:
        print(overview())


if __name__ == "__main__":
    main()
