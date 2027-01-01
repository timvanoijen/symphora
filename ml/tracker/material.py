"""What a generation is trained on, whatever its kind: annotated pairs, variants of single recordings, or both."""

import contextlib
import functools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from tracker import generations, perturb
from tracker.data import ANNOTATED, PERTURBED, ROOT, Pair, load_piece

APPROACHES = {"annotated": ["annotated"], "perturbed": ["perturbed"], "hybrid": ["annotated", "perturbed"]}


def folders(place: Path) -> set[str]:
    return {folder.name for folder in place.iterdir() if folder.is_dir()} if place.exists() else set()


def available(kind: str) -> set[str]:
    """The pieces with this kind of training data."""
    if kind == "annotated":
        return {piece for piece in folders(ANNOTATED) if (ROOT / "annotations" / f"{piece}.json").exists()}
    return {piece for piece in folders(PERTURBED) if perturb.sources(piece)}


def pairs_of(kind: str, piece: str, variants: int) -> list:
    """All combinations of two different recordings, or of two different variants of one recording."""
    if kind == "annotated":
        recordings = load_piece(piece)
        return [Pair(a, b) for a in recordings for b in recordings if a is not b]
    return [[functools.partial(Pair.of_variants, a, b) for a in of_one for b in of_one if a is not b]
            for of_one in perturb.load_variants(piece, variants)]


def of(made: dict, pieces: list[str]) -> list:
    """Every kind of training data of [pieces] equally often, and in it every piece."""
    kinds = [[pairs_of(kind, piece, made["variants"]) for piece in pieces if piece in available(kind)] for kind in APPROACHES[made["approach"]]]
    kinds = [[piece for piece in kind if piece] for kind in kinds]
    return [kind for kind in kinds if kind]


@contextlib.contextmanager
def working_on(made: dict, file: str, updates: int | None = None):
    """Gives the path of a tracker to train, or None if that is done already. What is printed goes to its log."""
    folder = generations.folder_of(made["name"])
    path = folder / file
    if path.exists() and torch.load(path, weights_only=False)["update"] >= (updates or made["updates"]):
        yield None
        return
    torch.set_num_threads(made["threads"])
    torch.manual_seed(made["seed"])
    with open(folder / f"{path.stem}.log", "a", encoding="utf8") as log, contextlib.redirect_stdout(log):
        yield path


def train_trackers(made: dict, run):
    """Calls run(made, file, pieces) for the tracker on all pieces and those that miss some, at the same time."""
    with ProcessPoolExecutor(3) as pool:
        for done in [pool.submit(run, made, file, pieces) for file, pieces in made["trackers"].items()]:
            done.result()
