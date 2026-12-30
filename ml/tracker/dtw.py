"""Live dynamic time warping: the opponent that the LSTM has to beat."""

from dataclasses import dataclass

import torch

from tracker.data import RATE
from tracker.model import FASTEST

BLOCK = 200

DELAY = 0.166
"""The features describe the sound of this many seconds ago, on average. Measured on the nocturne and
the Fantaisie-Impromptu, as how much the error depends on the speed."""


@dataclass
class Costs:
    """What a step costs besides the difference in sound, which is 0 to 2."""
    waiting: float
    """For staying at the same place in the reference."""
    hurrying: float
    """For every reference step more than one."""


def summary(sound: torch.Tensor, context: int = 8) -> torch.Tensor:
    """The plain spectra and onsets of the last [context] steps, without any learning."""
    padded = torch.nn.functional.pad(sound.flatten(2).transpose(1, 2), (context - 1, 0))
    return torch.nn.functional.normalize(padded.unfold(2, context, 1).permute(0, 2, 1, 3).flatten(2), dim=-1)


def speed_of(positions: torch.Tensor, seconds: float = 2.0) -> torch.Tensor:
    """For trackers that only give a position: its slope over the last [seconds]. Steps per step."""
    steps = int(seconds * RATE)
    early = positions[:, :1] - torch.arange(steps, 0, -1)
    padded = torch.cat([early, positions], dim=1).unfold(1, steps + 1, 1)
    time = torch.arange(steps + 1) - steps / 2
    return (padded * time).sum(dim=-1) / (time * time).sum()


def on_time(positions: torch.Tensor) -> torch.Tensor:
    """Corrects for the delay of the features. It cancels out while both play at the same speed, but
    a slower soloist has played less music in that time than the reference, so the match is too far ahead."""
    return positions - DELAY * RATE * (1 - speed_of(positions).clamp(0.3, 2))


@torch.no_grad()
def follow(live: torch.Tensor, reference: torch.Tensor, start: torch.Tensor, costs: Costs):
    """The end of the cheapest path so far, at every live step.

    live, reference: batch x steps x size, of length 1. Paths begin within two seconds of [start].
    They never go back, and go forward at most FASTEST steps at a time, like the window of the LSTM."""
    places = torch.arange(reference.shape[1])
    total = torch.where((places - start[:, None]).abs() <= 40, 0.0, torch.inf)
    positions = []
    for step in range(live.shape[1]):
        if step % BLOCK == 0:  # All at once would not fit in memory.
            alike = live[:, step : step + BLOCK] @ reference.transpose(1, 2)
        if step > 0:
            options = [total + costs.waiting]
            for moved in range(1, FASTEST + 1):
                before = torch.nn.functional.pad(total, (moved, 0), value=torch.inf)[:, : len(places)]
                options.append(before + (moved - 1) * costs.hurrying)
            total = torch.stack(options).amin(dim=0)
        total = total + 1 - alike[:, step % BLOCK]
        total = total - total.amin(dim=1, keepdim=True)
        # Between steps, like the LSTM's answer: weigh the close neighbours of the best place.
        near = total.argmin(dim=1, keepdim=True) + torch.arange(-2, 3)
        outside = (near < 0) | (near >= len(places))
        weights = (-5 * total.gather(1, near.clamp(0, len(places) - 1))).masked_fill(outside, -torch.inf).softmax(dim=1)
        positions.append((weights * near).sum(dim=1))
    return torch.stack(positions, 1)
