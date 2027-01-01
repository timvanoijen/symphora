"""Follows place and relative speed together: how likely is each combination, given all sound so far?

A soloist at some place, playing at some speed, will be a known distance further at the next step. So a wrong
speed soon ends up at a wrong place and becomes unlikely. Speed is not computed afterwards but is part of what is
followed, and how it usually changes is learned. Everything is differentiable and trained as one."""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from tracker import generations, material
from tracker.controller import CHOSEN
from tracker.data import RATE
from tracker.kinds import follow_steps
from tracker.kinds.learning import learn
from tracker.kinds.listening import CONTEXT, Listener
from tracker.kinds.soft_path import SoftPath, path_loss, place_of

FILES = []

FINER = 3
"""Places per step of the live sound at normal speed: a place is 1/60 s."""
SPEEDS = torch.cat([torch.zeros(1), torch.logspace(-1.2, 1.2, 17, base=2)])
"""Reference seconds per live second. The first is standing still."""
LOGS = SPEEDS.clamp(min=0.3).log()
LEAST = 1e-30


POSSIBLE = 1e-15
"""Places that are less likely than this are not worked out, which saves nearly all the work."""
USUAL = torch.exp(-0.5 * (SPEEDS.clamp(min=0.2).log() / 0.3) ** 2)
"""How likely each speed is when nothing is known yet."""
AS_IF_SILENT = 0.5
"""How alike silence and a place with notes are, when 1 is the same."""


class PlaceSpeed(nn.Module):
    finer = FINER
    control = CHOSEN["tempo"]

    def __init__(self):
        super().__init__()
        self.listener = Listener()
        self.sharpness = nn.Parameter(torch.tensor(2.0))
        # How likely each speed follows each other one.
        apart = (torch.arange(len(SPEEDS))[:, None] - torch.arange(len(SPEEDS))).abs().float()
        begin = torch.where(apart == 0, 0.0, torch.where(apart == 1, -2.5, -6.0 - 0.1 * apart))
        self.changes = nn.Parameter(begin)
        # What the speed will be, given how it was: now, and compared with 1 and 3 seconds ago.
        self.trend = nn.Parameter(torch.zeros(2))
        moved = SPEEDS * FINER
        self.register_buffer("whole", moved.floor().long(), persistent=False)
        self.register_buffer("part", moved - moved.floor(), persistent=False)

    def spread(self, places: int, start: torch.Tensor, error: float) -> torch.Tensor:
        near = ((torch.arange(places) - start[:, None]).abs() <= error).float()
        likely = near[..., None] * USUAL
        return likely / likely.sum(dim=(1, 2), keepdim=True)

    def step(self, likely: torch.Tensor, alike: torch.Tensor, resting: torch.Tensor | None = None) -> torch.Tensor:
        """likely: batch x places x speeds. alike: batch x places. Places that are [resting] can be passed at any speed."""
        before = likely
        likely = likely @ self.changes.softmax(1)
        index = torch.arange(likely.shape[1])[:, None] - self.whole
        near, far = (likely.gather(1, i.clamp(min=0).expand(len(likely), -1, -1)) * (i >= 0) for i in (index, index - 1))
        fits = (self.sharpness.exp() * (alike - alike.amax(dim=1, keepdim=True))).exp()
        arrived = near * (1 - self.part) + far * self.part
        if resting is not None and resting.any():
            most = int(self.whole.max()) + 1
            reached = nn.functional.max_pool1d(nn.functional.pad(before.sum(2), (most, 0)), most + 1, 1)
            arrived = torch.where(resting[:, None], reached[..., None] * (USUAL / USUAL.sum()), arrived)
        likely = (arrived + LEAST) * fits[..., None]
        return likely / likely.sum(dim=(1, 2), keepdim=True)

    def answer(self, places: torch.Tensor, speeds: torch.Tensor):
        """batch x steps, from the beginning. The place in steps of the live sound, and the coming speed."""
        speed = speeds.clamp(0.2, 4).log()
        padded = nn.functional.pad(speed, (3 * RATE, 0))
        before = [padded[:, 3 * RATE - ago : padded.shape[1] - ago] for ago in (RATE // 2, 3 * RATE)]
        coming = speed + self.trend[0] * (speed - before[0]) + self.trend[1] * (speed - before[1])
        return places / FINER, coming.exp()

    def forward(self, live, reference, start, error: float = 2 * 60):
        """[reference] has FINER times as many steps per second, and [start] is in its steps.
        Returns how likely each place is (batch x steps x places) and the mean speed (batch x steps)."""
        heard, known = self.listener(live), self.listener(reference, FINER)
        likely = self.spread(reference.shape[1], start, error)
        places, speeds = [], []
        for step in range(live.shape[1]):
            likely = self.step(likely, (heard[:, step, None] @ known.transpose(1, 2))[:, 0])
            places.append(likely.sum(2))
            speeds.append((likely.sum(1) @ LOGS).exp())
        return torch.stack(places, 1), torch.stack(speeds, 1)

    def loss(self, live, reference, position, speed, trusted, start):
        places, speeds = self(live, reference, start * FINER)
        coming = self.answer(torch.zeros_like(speeds), speeds)[1]
        # The first one and a half seconds are for finding the speed.
        counts = trusted.clone()
        counts[:, : 3 * RATE // 2] = False
        wrong = (coming.clamp(0.2, 5).log() - speed.clamp(0.2, 5).log()).abs()
        return path_loss(places, position * FINER, trusted, blur=1.5) + 3 * (wrong * counts).sum() / counts.sum().clamp(min=1)

    @torch.no_grad()
    def know(self, sound, resting):
        return Known(self.listener(sound[None], FINER)[0], resting.repeat_interleave(FINER))

    def begin(self, known, start):
        return PlaceSpeedFollowing(self, known, start)

    def follow(self, live, reference, start):
        return follow_steps(self, live, reference, start)


@dataclass
class Known:
    prints: torch.Tensor
    resting: torch.Tensor


class PlaceSpeedFollowing:
    """Only works out the places from [first] on that are possible at all."""

    def __init__(self, model: PlaceSpeed, known: Known, start: float):
        self.model, self.known = model, known
        self.lately = torch.zeros(CONTEXT, 64)
        self.near(start, 2 * RATE)

    def near(self, place: float, steps: float):
        self.first = max(0, round((place - steps) * FINER))
        last = min(len(self.known.prints), round((place + steps) * FINER) + 1)
        self.likely = (USUAL / USUAL.sum() / (last - self.first)).expand(1, last - self.first, -1)
        self.place = place
        self.speeds = [1.0] * (3 * RATE + 1)

    def expect(self, place):
        self.near(place, RATE)

    def enter(self):
        self.likely = self.likely.sum(2, keepdim=True) * USUAL / USUAL.sum()
        self.speeds = [1.0] * len(self.speeds)

    @torch.no_grad()
    def listen(self, sound):
        listener = self.model.listener
        self.lately = torch.cat([self.lately[1:], listener.listen(sound.reshape(1, -1))])
        self.print_now = nn.functional.normalize(listener.remember(self.lately.T[None])[0, :, 0], dim=0, eps=1e-3)

    @torch.no_grad()
    def move(self, playing):
        possible = (self.likely[0].sum(1) > POSSIBLE).nonzero()[:, 0]
        begin, end = int(possible[0]), int(possible[-1]) + 1
        reach = int(self.model.whole.max()) + 1
        last = min(self.first + end + reach, len(self.known.prints))
        self.likely = nn.functional.pad(self.likely[:, begin:end], (0, 0, 0, last - self.first - end))
        self.first += begin
        resting = self.known.resting[self.first : last]
        if playing:
            alike = torch.where(resting, 0.0, self.known.prints[self.first : last] @ self.print_now)
        else:
            alike = torch.where(resting, 1.0, AS_IF_SILENT)
        self.likely = self.model.step(self.likely, alike[None], resting)
        self.place = float(place_of(self.likely[0].sum(1), 4) + self.first) / FINER

    @torch.no_grad()
    def judge(self):
        self.speeds = self.speeds[1:] + [float((self.likely[0].sum(0) @ LOGS).exp())]
        places, coming = self.model.answer(torch.tensor([[self.place * FINER]]), torch.tensor([self.speeds]))
        fit = float(self.known.prints[min(round(self.place * FINER), len(self.known.prints) - 1)] @ self.print_now)
        return float(places[0, -1]), float(coming[0, -1]), fit


def load(folder: Path, tracker: str = "tracker.pt") -> PlaceSpeed:
    model = PlaceSpeed()
    model.load_state_dict(torch.load(folder / tracker, weights_only=False)["weights"])
    return model.eval()


def run_tracker(made: dict, file: str, pieces: list[str]):
    """First the listener learns with soft DTW, which is much faster, and then everything together."""
    first = Path(file).stem + "-first.pt"
    for name, model, updates, size, steps, rate in ((first, SoftPath(), made["updates"] // 2, 16, 300, 3e-3),
                                                    (file, PlaceSpeed(), made["updates"] // 4, 8, 200, 1e-3)):
        with material.working_on(made, name, updates) as path:
            if path is None:
                continue
            if name == file:
                begun = torch.load(generations.folder_of(made["name"]) / first, weights_only=False)["weights"]
                model.listener.load_state_dict({key.removeprefix("listener."): value for key, value in begun.items() if key.startswith("listener.")})
            learn(model, material.of(made, pieces), path, {"trained_on": pieces}, made["seed"], updates, size, steps, rate)


def train(made: dict, say):
    material.train_trackers(made, run_tracker)
