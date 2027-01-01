"""The first kind: live DTW on learned fingerprints, with a tempo model on top of it.

The fingerprints are learned inside [tracker.model.Comparing], of which only that part is used afterwards. The tempo
model (see [tracker.tempo]) learns from what the tracker does with pieces that it did not hear."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from tracker import dtw, generations, material, tempo
from tracker.controller import CHOSEN
from tracker.data import RATE
from tracker.dtw import FASTEST, speed_of
from tracker.evaluate import LEARNED_COSTS, concert, load as load_tracker
from tracker.model import MODELS
from tracker.tempo import AFTER, BEFORE, SPANS, _around, _slopes
from tracker.tracker_training import train_tracker

FILES = ["tempo.pt"]

# What a step costs in DTW when at least one side is silent. Different sounds cost about 1.
SILENT_REFERENCE = 1.0
SILENT_SOLOIST = 0.5
MOVING_IN_REST = 0.01


@dataclass
class Known:
    prints: torch.Tensor
    resting: torch.Tensor
    strength: torch.Tensor
    """How strongly notes are struck at every step..."""
    struck: torch.Tensor
    """...and which."""


class DtwTempo:
    finer = 1

    def __init__(self, tracker, tempo_model, costs: dtw.Costs = LEARNED_COSTS):
        self.tracker, self.tempo, self.costs = tracker, tempo_model, costs
        self.control = CHOSEN["tempo" if tempo_model else "dtw"]

    def prints(self, sound):
        return self.tracker.encode(sound)

    def path(self, heard, known, start: float) -> torch.Tensor:
        """The places of a whole recording, from fingerprints of batches of one."""
        return dtw.follow(heard, known, torch.tensor([start]).float(), self.costs)[0]

    def on_time(self, places: torch.Tensor) -> torch.Tensor:
        """Without the tempo model, which learns this correction too."""
        return dtw.on_time(places[None])[0]

    @torch.no_grad()
    def know(self, sound, resting):
        struck = sound[:, 1]
        return Known(self.prints(sound[None])[0], resting, struck.mean(dim=1),
                     torch.nn.functional.normalize(struck, dim=-1, eps=0.1))

    def begin(self, known, start):
        return DtwFollowing(self, known, start)

    @torch.no_grad()
    def follow(self, live, reference, start):
        positions, seen = tempo.listen(self, live[None], reference[None], start)
        if self.tempo:
            return tempo.refine(self.tempo, positions, seen.half())
        return self.on_time(positions), speed_of(positions[None])[0]


class DtwFollowing:
    """Live DTW with rests, and the tempo model on top of it, one step at a time."""

    def __init__(self, model: DtwTempo, known: Known, start: float):
        self.model, self.known = model, known
        self.near(start, 2 * RATE)
        if model.costs:
            # A rest can be passed at any speed.
            self.waiting = torch.where(known.resting, MOVING_IN_REST, model.costs.waiting)
            self.hurrying = torch.where(known.resting, MOVING_IN_REST, model.costs.hurrying)
        self.lately = torch.zeros(model.tracker.context, 64)
        self.place = start
        self.enter()

    def near(self, place: float, steps: float):
        """Only places within [steps] of [place] are possible."""
        places = torch.arange(len(self.known.prints))
        self.total = torch.where((places - place).abs() <= steps, 0.0, torch.inf)

    def expect(self, place):
        self.near(place, RATE)
        self.place = place
        self.enter()

    def enter(self):
        """As if everything before went at normal speed."""
        history = SPANS[-1] + 1
        self.positions = self.place - torch.arange(history, 0, -1).float()
        self.alike = torch.zeros(history, len(self.known.prints))
        self.memory = None

    @torch.no_grad()
    def listen(self, sound):
        tracker = self.model.tracker
        self.sound = sound
        self.lately = torch.cat([self.lately[1:], tracker.listen(sound.reshape(1, -1))])
        print_now = torch.nn.functional.normalize(tracker.remember(self.lately.T[None])[0, :, 0], dim=0, eps=1e-3)
        self.now = self.known.prints @ print_now

    def move(self, playing):
        resting = self.known.resting
        if playing:
            cost = torch.where(resting, SILENT_REFERENCE, 1 - self.now)
        else:
            cost = torch.where(resting, 0.0, SILENT_SOLOIST)
        best = self.total + self.waiting
        for moved in range(1, FASTEST + 1):
            before = torch.nn.functional.pad(self.total, (moved, 0), value=torch.inf)[: len(cost)]
            best = torch.minimum(best, before + (moved - 1) * self.hurrying)
        total = best + cost
        self.total = total - total.min()
        # Between steps: weigh the close neighbours of the best place.
        near = self.total.argmin() + torch.arange(-2, 3)
        near = near[(near >= 0) & (near < len(cost))]
        weights = (-5 * self.total[near]).softmax(dim=0)
        self.place = float((weights * near).sum())

    @torch.no_grad()
    def judge(self):
        self.positions = torch.cat([self.positions[1:], torch.tensor([self.place])])
        self.alike = torch.cat([self.alike[1:], self.now[None]])
        correction, log_speed, self.memory = self.model.tempo(self.clues()[None], self.memory)
        fit = float(self.now[min(round(self.place), len(self.now) - 1)])
        return self.place + correction.item() * RATE, float(log_speed.exp()), fit

    def clues(self) -> torch.Tensor:
        """The last row of [tempo.clues]."""
        positions, now = self.positions, self.positions[-1:]
        moved = (positions[-1:] - positions[-2:-1]).clamp(0, 3) - 1
        path = [moved] + [speed_of(positions[None], s)[0, -1:].clamp(0.2, 5).log() for s in (0.5, 1, 2, 4)]
        struck = self.sound[1]
        unit = torch.nn.functional.normalize(struck, dim=0, eps=0.1)
        return torch.cat([
            torch.stack(path, -1),
            _around(self.alike[-1:], now, BEFORE, BEFORE),
            struck.mean().reshape(1, 1),
            _around(self.known.strength[None], now, BEFORE, AFTER),
            _around((self.known.struck @ unit)[None], now, BEFORE, BEFORE),
            _slopes(self.alike, positions, first=len(positions) - 1),
        ], dim=1)


def load(folder: Path, tracker: str = "tracker.pt") -> DtwTempo:
    # The tempo model heard all pieces, so it is no part of a test on music that [tracker] did not hear.
    return DtwTempo(load_tracker(folder / tracker)[0], tempo.load_tempo(folder / "tempo.pt") if tracker == "tracker.pt" else None)


def run_tracker(made: dict, file: str, pieces: list[str]):
    with material.working_on(made, file) as path:
        if path:
            about = {"model": "comparing", "trained_on": pieces}
            train_tracker(MODELS["comparing"](), material.of(made, pieces), path, about, made["seed"], made["updates"])


def train(made: dict, say):
    material.train_trackers(made, run_tracker)
    train_tempo(made, say, load)


STUDIED = 4
"""Of every recording that is perturbed, the tempo model learns from this many pairs of variants."""


def study_some(made: dict, load_model, kind: str, piece: str, file: str, share: int, shares: int) -> list[dict]:
    """What the tempo model learns from: every [shares]th pair, as it is and with another tempo, key and sound."""
    torch.set_num_threads(1)
    model = load_model(generations.folder_of(made["name"]), file)
    pairs = material.pairs_of(kind, piece, made["variants"])
    random = np.random.default_rng([made["seed"], 1])
    if kind == "perturbed":
        pairs = [of_one[i] for of_one in pairs for i in random.choice(len(of_one), min(STUDIED, len(of_one)), replace=False)]
    studied = []
    for i in range(share, len(pairs), shares):
        pair = pairs[i]() if callable(pairs[i]) else pairs[i]
        studied.append(tempo.study(model, *concert(pair)))
        # A seed per pair, so that the result does not depend on how the work is divided.
        studied.append(tempo.study(model, *tempo.warped(pair, np.random.default_rng([made["seed"], i]))))
    return studied


def train_tempo(made: dict, say, load_model, workers: int = 4):
    """Every piece is followed by a tracker that did not hear it."""
    path = generations.folder_of(made["name"]) / "tempo.pt"
    if path.exists():
        return
    say("Training the tempo model")
    if not made["unseen_by"]:
        print("Note: with one piece the tempo model learns from a tracker that knows it, and will trust it too much")
    shares, unseen_by = 4, made["unseen_by"] or {piece: "tracker.pt" for piece in made["pieces"]}
    with ProcessPoolExecutor(workers) as pool:
        kinds = [[pool.submit(study_some, made, load_model, kind, piece, file, share, shares)
                  for piece, file in unseen_by.items() if piece in material.available(kind) for share in range(shares)]
                 for kind in material.APPROACHES[made["approach"]]]
        studied = [[one for part in kind for one in part.result()] for kind in kinds if kind]
    torch.manual_seed(made["seed"])
    model = tempo.Tempo()
    tempo.train(model, studied, made["tempo_updates"], made["seed"])
    torch.save({"weights": model.state_dict(), "uses": model.uses}, path.with_suffix(".new"))
    path.with_suffix(".new").replace(path)
