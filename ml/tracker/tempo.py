"""Learns how fast the soloist is playing, and corrects the position, on top of live DTW.

At every live step the model gets clues about the tempo, all from the past of the live sound and from
the reference around the position that DTW found. It answers with a correction of that position, and
with the speed over the next half second: that is what the orchestra has to play.

It is trained by [tracker.train], on recordings followed by a tracker that never heard that piece, so
that DTW makes the same mistakes as on unknown music."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from tracker.data import HALF, MOST_TRANSPOSED, RATE, Pair, other_sound, pick, smooth_noise, take
from tracker.dtw import speed_of
from tracker.evaluate import LEAD

AHEAD = RATE // 2
"""The speed to predict is the average over this many coming steps."""
BEFORE, AFTER = RATE, 2 * RATE
SLOPES = torch.logspace(-1, 1, 17, base=2)
SPANS = (RATE, 2 * RATE, 4 * RATE)

CLUES = {
    "path": 5,
    "curve": 2 * BEFORE + 1,
    "notes": 1 + BEFORE + AFTER + 1 + 2 * BEFORE + 1,
    "slopes": len(SLOPES) * len(SPANS),
}
"""path: how DTW's position moved. curve: how much each place around it sounds like the live sound now.
notes: how strongly notes are struck, live now and in the reference around the position, also in the
music still to come, and how much the struck notes are alike.
slopes: how well the last 1, 2 and 4 seconds fit the reference, if played at each of 17 speeds."""


def _around(values: torch.Tensor, positions: torch.Tensor, before: int, after: int) -> torch.Tensor:
    """values: steps x places. Each step's values from [before] to [after] its position, zero outside."""
    index = positions.round().long()[:, None] + torch.arange(-before, after + 1)
    inside = (index >= 0) & (index < values.shape[1])
    return values.gather(1, index.clamp(0, values.shape[1] - 1)) * inside


def _slopes(alike: torch.Tensor, positions: torch.Tensor, first: int = 0) -> torch.Tensor:
    """For the steps from [first] on."""
    steps, places = alike.shape
    ago = torch.arange(0, SPANS[-1], 4)
    shift = torch.tensor([-4, -2, 0, 2, 4])
    row = torch.arange(first, steps)[:, None] - ago
    positions = positions[first:]
    # steps x slopes x shifts x moments
    column = (positions[:, None, None, None] + shift[:, None] - ago * SLOPES[:, None, None]).round().long()
    inside = (row >= 0)[:, None, None] & (column >= 0) & (column < places)
    found = alike[row.clamp(min=0)[:, None, None], column.clamp(0, places - 1)] * inside
    fits = [found[..., : int((ago < span).sum())].mean(dim=-1).amax(dim=-1) for span in SPANS]
    return torch.stack(fits, -1).flatten(1)


@torch.no_grad()
def clues(live, reference, live_prints, reference_prints, positions) -> torch.Tensor:
    """For one recording: the sound (steps x 2 x NOTES), the fingerprints (steps x size), and DTW's
    positions, uncorrected. Shape of the result: steps x the sum of CLUES."""
    alike = live_prints @ reference_prints.T
    moved = torch.diff(positions, prepend=positions[:1] - 1).clamp(0, 3) - 1
    path = [moved] + [speed_of(positions[None], s)[0].clamp(0.2, 5).log() for s in (0.5, 1, 2, 4)]
    struck, known = live[:, 1], reference[:, 1]
    known_strength = known.mean(dim=1)[None].expand(len(live), -1)
    unit = lambda sound: nn.functional.normalize(sound, dim=-1, eps=0.1)
    return torch.cat([
        torch.stack(path, -1),
        _around(alike, positions, BEFORE, BEFORE),
        struck.mean(dim=1, keepdim=True),
        _around(known_strength, positions, BEFORE, AFTER),
        _around(unit(struck) @ unit(known).T, positions, BEFORE, BEFORE),
        _slopes(alike, positions),
    ], dim=1)


class Tempo(nn.Module):
    def __init__(self, uses=tuple(CLUES), hidden: int = 96):
        super().__init__()
        self.uses = tuple(uses)
        self.register_buffer("chosen", torch.cat([torch.full((size,), name in uses) for name, size in CLUES.items()]))
        inputs = int(self.chosen.sum())
        self.register_buffer("middle", torch.zeros(inputs))
        self.register_buffer("spread", torch.ones(inputs))
        self.look = nn.Sequential(nn.Linear(inputs, 64), nn.ReLU(), nn.Dropout(0.2))
        self.lstm = nn.LSTM(64, hidden, batch_first=True)
        self.answer = nn.Linear(hidden, 2)

    def forward(self, seen: torch.Tensor, state=None):
        """seen: batch x steps x clues. Returns the correction in seconds, the logarithm of the speed
        and the memory, to continue with later."""
        seen = (seen[..., self.chosen] - self.middle) / self.spread
        memory, state = self.lstm(self.look(seen), state)
        answer = self.answer(memory)
        return answer[..., 0], answer[..., 1], state


def warped(pair: Pair, random: np.random.Generator):
    """Like [concert], but both players get a different tempo, key and sound."""
    steps = int((pair.x[-1] - pair.x[0]) * RATE * 2.5)
    tempo = np.exp(random.uniform(-0.3, 0.3) + 0.25 * smooth_noise(random, steps, random.uniform(1, 5)))
    times = pair.x[0] + np.cumsum(tempo) / RATE
    times = times[times < pair.x[-1]]
    reference_tempo = np.exp(random.uniform(-0.2, 0.2))
    origin = pair.y[0] - LEAD / RATE * reference_tempo
    reference_steps = int((pair.y[-1] - origin) * RATE / reference_tempo) + 2 * HALF
    transposed = int(random.integers(-MOST_TRANSPOSED, MOST_TRANSPOSED + 1))
    live = take(pair.live, times, transposed)
    reference = take(pair.reference, origin + np.arange(reference_steps) / RATE * reference_tempo, transposed)
    truth = (pair.position(times) - origin) / reference_tempo * RATE
    return other_sound(live, random)[None], other_sound(reference, random)[None], truth, pair.trusted(times)


@torch.no_grad()
def listen(model, live, reference, start: float):
    """One whole recording, with a model whose [path] finds the places: those, and the clues."""
    prints = model.prints(live), model.prints(reference)
    positions = model.path(*prints, start)
    return positions, clues(live[0], reference[0], prints[0][0], prints[1][0], positions)


def coming_speed(truth: np.ndarray) -> np.ndarray:
    """The average speed over the next AHEAD steps, or what is left of them."""
    now = np.arange(len(truth))
    later = np.minimum(now + AHEAD, len(truth) - 1)
    return (truth[later] - truth) / np.maximum(later - now, 1)


def study(model, live, reference, truth, trusted) -> dict:
    """Everything about one recording that training and testing need."""
    positions, seen = listen(model, live, reference, truth[0])
    trusted = trusted.copy()
    trusted[-AHEAD:] = False
    return {
        "clues": seen.half(), "positions": positions, "truth": torch.from_numpy(truth).float(),
        "speed": torch.from_numpy(coming_speed(truth)).float().clamp(0.2, 5).log(), "trusted": torch.from_numpy(trusted),
    }


@torch.no_grad()
def refine(model: Tempo, positions: torch.Tensor, seen: torch.Tensor):
    """Corrected positions and speeds, for the controller."""
    correction, log_speed, _ = model(seen.float()[None])
    return positions + correction[0] * RATE, log_speed[0].exp()


def train(model: Tempo, studied: list[list[dict]], updates: int, seed: int, length: int = 400, size: int = 16):
    """[studied]: for every kind of training data some recordings. Each kind is used equally often."""
    random = np.random.default_rng(seed)
    some = torch.cat([one["clues"][::20].float() for kind in studied for one in kind])[:, model.chosen]
    model.middle.copy_(some.mean(0))
    model.spread.copy_(some.std(0) + 1e-2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 2e-3, total_steps=updates, pct_start=0.1)
    for update in range(1, updates + 1):
        parts = []
        for _ in range(size):
            one = pick(studied, random)
            first = random.integers(len(one["positions"]) - length)
            parts.append([one[k][first : first + length].float() for k in ("clues", "positions", "truth", "speed", "trusted")])
        seen, positions, truth, speed, counts = (torch.stack(part) for part in zip(*parts))
        correction, log_speed, _ = model(seen)
        wanted = (truth - positions) / RATE
        # A lost tracker cannot be corrected here, and the first two seconds are for finding the tempo.
        counts = counts * (wanted.abs() < 1)
        counts[:, : 2 * RATE] = 0
        value = ((2 * (correction - wanted).abs() + (log_speed - speed).abs()) * counts).sum() / counts.sum().clamp(min=1)
        optimizer.zero_grad()
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        if update % 50 == 0:
            print(f"update {update}, loss {value.item():.3f}", flush=True)


def load_tempo(path: Path) -> Tempo:
    saved = torch.load(path, weights_only=False)
    model = Tempo(saved["uses"])
    model.load_state_dict(saved["weights"])
    return model.eval()
