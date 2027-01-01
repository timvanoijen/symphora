"""Turns the tracker's estimates into the speed at which the orchestra plays."""

from dataclasses import dataclass

import numpy as np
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
    # In numpy, as torch is fifty times slower at very many very small steps.
    kp, kd, calm = (np.asarray(value, dtype=np.float32) for value in (settings.kp, settings.kd, settings.calm))
    positions, speeds = positions.numpy(), speeds.numpy().clip(SLOWEST, FASTEST)
    shape = np.broadcast_shapes(kp.shape, positions[:, 0].shape)
    orchestra = np.broadcast_to(positions[:, 0], shape)
    speed = smooth = np.ones(shape, np.float32)
    recent = np.zeros((PATIENCE, *shape), np.float32)
    before = np.zeros(shape, np.float32)
    share = 1 / (1 + calm * RATE)
    most = MOST_CHANGE / RATE
    where = np.empty((positions.shape[1], *shape), np.float32)
    how_fast = np.empty_like(where)
    for step in range(positions.shape[1]):
        where[step] = orchestra
        recent[step % PATIENCE] = (positions[:, step] - orchestra) / RATE
        error = np.sort(recent, axis=0)[PATIENCE // 2]
        smooth = smooth + share * (speeds[:, step] - smooth)
        wanted = smooth + kp * error + kd * (error - before) * RATE
        before = error
        speed = np.minimum(np.maximum(speed + np.minimum(np.maximum(wanted - speed, -most), most), SLOWEST), FASTEST)
        how_fast[step] = speed
        orchestra = orchestra + speed
    return torch.from_numpy(np.moveaxis(where, 0, -1).copy()), torch.from_numpy(np.moveaxis(how_fast, 0, -1).copy())


def roughness(speeds: torch.Tensor) -> torch.Tensor:
    """How much the speed changes per second on average, in the last dimension."""
    return speeds.diff(dim=-1).abs().mean(dim=-1) * RATE
