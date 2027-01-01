"""The part that all kinds of models share: it turns the latest sound into a fingerprint."""

import torch
from torch import nn

from tracker.data import NOTES, RATE

CONTEXT = 8
"""Steps of sound that a fingerprint describes, so that a sequence of notes counts and not just one chord."""


class Listener(nn.Module):
    def __init__(self, size: int = 32):
        super().__init__()
        self.listen = nn.Sequential(nn.Linear(2 * NOTES, 64), nn.ReLU())
        self.remember = nn.Conv1d(64, size, CONTEXT)

    def forward(self, sound: torch.Tensor, finer: int = 1) -> torch.Tensor:
        """sound: batch x steps x 2 x NOTES, with [finer] * RATE steps per second. Fingerprints have length 1."""
        heard = self.listen(sound.flatten(2)).transpose(1, 2)
        padded = nn.functional.pad(heard, (finer * (CONTEXT - 1), 0))
        prints = nn.functional.conv1d(padded, self.remember.weight, self.remember.bias, dilation=finer)
        return nn.functional.normalize(prints.transpose(1, 2), dim=-1, eps=1e-3)
