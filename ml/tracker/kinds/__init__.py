"""The kinds of models that can follow a soloist. Everything else (live use, the conductor, the benchmark, the
generations) works with any of them, through the two interfaces below.

A kind is a module in this folder with:

    FILES                    which files it needs besides tracker.pt
    train(made, say)         trains a generation, described by its metadata, and writes its files
    load(folder, tracker)    gives a [Model]. [tracker] is another file than tracker.pt when testing on music
                             that this tracker did not hear; parts that did hear it must then be left out

Each kind decides itself how it is trained. What it is trained on is chosen apart from that: see [tracker.data]
and [tracker.perturb]."""

import importlib
from types import ModuleType
from typing import Protocol

import torch

KINDS = {
    "dtw-tempo": "fingerprints learned through an LSTM, followed by live DTW and a tempo model",
    "soft-dtw": "the same, but the fingerprints and costs are learned through soft DTW itself",
    "place-speed": "one model that follows place and relative speed together",
}


def kind(name: str) -> ModuleType:
    return importlib.import_module("tracker.kinds." + name.replace("-", "_"))


class Following(Protocol):
    """One performance that is being followed. Each step of 1 / RATE s calls [listen], then maybe [move] and [judge]."""

    place: float
    """Where the soloist is, in reference steps of 1 / RATE s."""

    def listen(self, sound: torch.Tensor):
        """The spectrum of this step: 2 x NOTES, all zero while the soloist rests."""

    def move(self, playing: bool):
        """Updates [place]. Not called while the soloist has stopped in the middle of a passage."""

    def judge(self) -> tuple[float, float, float]:
        """Only while playing: the place, the speed over the next half second, and how alike the sound is, up to 1."""

    def enter(self):
        """The soloist starts to play after a silence: how fast they played before does not count any more."""

    def expect(self, place: float):
        """The music goes on at [place], whatever was heard before."""


class Model(Protocol):
    finer: int
    """The reference has this many times RATE steps per second."""

    control: "Settings"
    """How the conductor uses its answers, see [tracker.controller]."""

    def begin(self, known, start: float) -> Following:
        """[known]: from [know]."""

    def know(self, sound: torch.Tensor, resting: torch.Tensor):
        """Prepares a reference: its spectra (finer steps x 2 x NOTES), and at which steps of 1 / RATE s it rests."""

    def follow(self, live: torch.Tensor, reference: torch.Tensor, start: float) -> tuple[torch.Tensor, torch.Tensor]:
        """A whole recording without rests at once, with the same result as step by step. Spectra: steps x 2 x NOTES.
        Returns places and speeds."""


def follow_steps(model: Model, live: torch.Tensor, reference: torch.Tensor, start: float):
    """[Model.follow] for kinds that have no faster way."""
    known = model.know(reference, torch.zeros(len(reference) // model.finer, dtype=torch.bool))
    following, found = model.begin(known, start), []
    for sound in live:
        following.listen(sound)
        following.move(True)
        found.append(following.judge()[:2])
    places, speeds = torch.tensor(found).T
    return places, speeds
