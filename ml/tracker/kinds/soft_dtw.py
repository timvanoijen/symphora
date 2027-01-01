"""As [tracker.kinds.dtw_tempo], but the tracker is trained as it is used: by following, with soft DTW."""

from pathlib import Path

import torch

from tracker import material, tempo
from tracker.data import RATE
from tracker.kinds import dtw_tempo
from tracker.kinds.dtw_tempo import SILENT_SOLOIST, DtwFollowing, DtwTempo
from tracker.kinds.learning import learn
from tracker.kinds.soft_path import SoftPath, place_of

FILES = ["tempo.pt"]


class SoftDtw(DtwTempo):
    def __init__(self, tracker: SoftPath, tempo_model):
        super().__init__(tracker, tempo_model, costs=None)

    def prints(self, sound):
        return self.tracker.listener(sound)

    @torch.no_grad()
    def path(self, heard, known, start):
        likely = ((torch.arange(known.shape[1]) - start).abs() <= 2 * RATE).float()[None]
        places = []
        for now in heard[0]:
            likely = self.tracker.step(likely, (known[0] @ now)[None])
            places.append(place_of(likely[0]))
        return torch.stack(places)

    def on_time(self, places):
        return places  # It has learned to be.

    def begin(self, known, start):
        return SoftFollowing(self, known, start)


class SoftFollowing(DtwFollowing):
    def near(self, place, steps):
        self.likely = ((torch.arange(len(self.known.prints)) - place).abs() <= steps).float()[None]

    @torch.no_grad()
    def listen(self, sound):
        listener = self.model.tracker.listener
        self.sound = sound
        self.lately = torch.cat([self.lately[1:], listener.listen(sound.reshape(1, -1))])
        print_now = torch.nn.functional.normalize(listener.remember(self.lately.T[None])[0, :, 0], dim=0, eps=1e-3)
        self.now = self.known.prints @ print_now

    @torch.no_grad()
    def move(self, playing):
        resting = self.known.resting
        alike = torch.where(resting, 0.0, self.now) if playing else torch.where(resting, 1.0, 1 - SILENT_SOLOIST)
        self.likely = self.model.tracker.step(self.likely, alike[None], resting)
        self.place = float(place_of(self.likely[0]))


def load(folder: Path, tracker: str = "tracker.pt") -> SoftDtw:
    model = SoftPath()
    model.load_state_dict(torch.load(folder / tracker, weights_only=False)["weights"])
    return SoftDtw(model.eval(), tempo.load_tempo(folder / "tempo.pt") if tracker == "tracker.pt" else None)


def run_tracker(made: dict, file: str, pieces: list[str]):
    with material.working_on(made, file) as path:
        if path:
            learn(SoftPath(), material.of(made, pieces), path, {"trained_on": pieces}, made["seed"], made["updates"], size=16, steps=300)


def train(made: dict, say):
    material.train_trackers(made, run_tracker)
    dtw_tempo.train_tempo(made, say, load)
