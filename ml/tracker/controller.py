"""Turns the tracker's estimates into the speed at which the orchestra plays."""

from dataclasses import dataclass

import torch

from tracker.data import RATE


@dataclass
class Settings:
    """Numbers, or tensors of settings x 1 to try many at once."""
    kp: float | torch.Tensor
    """Extra speed per second of error."""
    kd: float | torch.Tensor
    """Extra speed for every second per second that the error grows."""
    calm: float | torch.Tensor
    """Seconds over which the estimated speed is averaged."""


PATIENCE = 9
"""The error is the middle one of this many steps, so a short slip of the tracker is ignored."""
SLOWEST, FASTEST = 0.2, 2.5
MOST_CHANGE = 2.0
"""The speed changes at most this much per second."""

CHOSEN = {"lstm": Settings(1.5, 0.0, 0.25), "dtw": Settings(1.5, 0.0, 0.25), "tempo": Settings(1.0, 0.0, 0.05)}
"""Out of 45 combinations (tempo: 12), on the nocturne and the Fantaisie-Impromptu. A higher kp or a kd above 0
follows slightly more closely, but changes speed much more."""


def conduct(positions: torch.Tensor, speeds: torch.Tensor, settings: Settings):
    """Plays along with a tracker's estimates (pairs x steps), both in reference steps.

    Returns where the orchestra is at each step and how fast it plays, using only the past."""
    shape = torch.broadcast_shapes(torch.as_tensor(settings.kp).shape, positions[:, 0].shape)
    orchestra = positions[:, 0].expand(shape).clone()
    speed = torch.ones(shape)
    smooth = torch.ones(shape)
    recent = torch.zeros(PATIENCE, *shape)
    before = torch.zeros(shape)
    share = 1 / (1 + torch.as_tensor(settings.calm) * RATE)
    where, how_fast = [], []
    for step in range(positions.shape[1]):
        where.append(orchestra)
        recent = torch.cat([recent[1:], ((positions[:, step] - orchestra) / RATE)[None].expand(1, *shape)])
        error = recent.median(dim=0).values
        smooth = smooth + share * (speeds[:, step].clamp(SLOWEST, FASTEST) - smooth)
        wanted = smooth + settings.kp * error + settings.kd * (error - before) * RATE
        before = error
        most = MOST_CHANGE / RATE
        speed = (speed + (wanted - speed).clamp(-most, most)).clamp(SLOWEST, FASTEST)
        how_fast.append(speed)
        orchestra = orchestra + speed
    return torch.stack(where, -1), torch.stack(how_fast, -1)


def roughness(speeds: torch.Tensor) -> torch.Tensor:
    """How much the speed changes per second on average, in the last dimension."""
    return speeds.diff(dim=-1).abs().mean(dim=-1) * RATE
