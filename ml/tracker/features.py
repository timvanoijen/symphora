"""Turns audio into a constant-Q spectrum that never looks ahead.

For every moment t, each semitone is measured with a window that ends at t. Low notes need a long
window; it is capped at LONGEST, which blurs neighbouring semitones below about 170 Hz but keeps the
delay small. The live side has to work like this. The reference is treated the same way, so that
both sides have the same delay and the same colouring.
"""

import math
import wave
from pathlib import Path

import numpy as np
import torch

FINE_RATE = 100
"""Spectra per second as stored. The model takes every fifth one, after any change of tempo."""

LOWEST_NOTE = 15
"""MIDI number of the first bin: a piano's lowest note is 21, the rest is room for transposing."""

BINS = 100
LONGEST = 0.25
SHORTEST = 0.06
CYCLES = 1 / (2 ** (1 / 12) - 1)
ONSET_STEPS = 5
"""An onset is the rise since this many fine steps ago."""


def read_wav(path: Path) -> tuple[torch.Tensor, int]:
    """A 16-bit WAV as mono."""
    with wave.open(str(path), "rb") as file:
        assert file.getsampwidth() == 2, f"{path} is not 16-bit"
        data = np.frombuffer(file.readframes(file.getnframes()), dtype="<i2")
        samples = data.reshape(-1, file.getnchannels()).astype(np.float32).mean(axis=1) / 32768
        return torch.from_numpy(samples), file.getframerate()


def _kernels(rate: int) -> torch.Tensor:
    """Cosine and sine for every bin, all ending at the last sample."""
    size = int(LONGEST * rate)
    kernels = torch.zeros(2 * BINS, size)
    for bin in range(BINS):
        frequency = 440 * 2 ** ((LOWEST_NOTE + bin - 69) / 12)
        length = int(min(max(CYCLES / frequency, SHORTEST), LONGEST) * rate)
        time = torch.arange(length) / rate
        window = torch.hann_window(length)
        window = window / window.sum()
        kernels[bin, size - length:] = window * torch.cos(2 * math.pi * frequency * time)
        kernels[BINS + bin, size - length:] = window * torch.sin(2 * math.pi * frequency * time)
    return kernels


def magnitudes(samples: torch.Tensor, rate: int) -> torch.Tensor:
    """Frame i covers the audio up to i / FINE_RATE seconds. Shape: frames x BINS."""
    kernels = _kernels(rate)
    size = kernels.shape[1]
    hop = rate // FINE_RATE
    assert hop * FINE_RATE == rate, "The sample rate must be a multiple of the frame rate"
    frames = torch.nn.functional.pad(samples, (size, 0)).unfold(0, size, hop)
    parts = [chunk @ kernels.T for chunk in frames.split(1000)]
    both = torch.cat(parts)
    return torch.hypot(both[:, :BINS], both[:, BINS:])


class Ear:
    """The same as [features], for sound that comes in bit by bit."""

    def __init__(self, rate: int):
        self.kernels = _kernels(rate).T
        self.hop = rate // FINE_RATE
        self.heard = torch.zeros(self.kernels.shape[0])
        self.level = 1e-3
        self.before = torch.zeros(ONSET_STEPS, BINS)
        self.tones = torch.zeros(BINS)
        """How loud every note is now, not relative to anything."""

    def hear(self, samples: torch.Tensor) -> torch.Tensor:
        """[samples]: a whole number of fine steps. Shape of the result: 2 x fine steps x BINS."""
        sound = torch.cat([self.heard, samples])
        self.heard = sound[len(samples):]
        both = sound[self.hop:].unfold(0, len(self.heard), self.hop) @ self.kernels
        loudness = torch.hypot(both[:, :BINS], both[:, BINS:])
        self.tones = loudness[-1]
        loudness, self.level = compress(loudness, self.level)
        known = torch.cat([self.before, loudness])
        self.before = known[-ONSET_STEPS:]
        return torch.stack([loudness, (loudness - known[: len(loudness)]).clamp(min=0)])


def compress(magnitudes: torch.Tensor, level: float = 1e-3) -> tuple[torch.Tensor, float]:
    """Loudness on a logarithmic scale of 0 to 1, relative to the loudest recent sound, of which
    [level] is what came before. Also returns the new level."""
    fade = 0.5 ** (1 / (10 * FINE_RATE))
    peaks = magnitudes.max(dim=1).values.tolist()
    levels = []
    for peak in peaks:
        level = max(peak, level * fade, 1e-3)
        levels.append(level)
    relative = magnitudes / torch.tensor(levels)[:, None]
    return torch.log1p(100 * relative) / math.log(101), level


def features(samples: torch.Tensor, rate: int) -> torch.Tensor:
    """Shape: 2 x frames x BINS, the loudness of each note and how much it just rose."""
    loudness, _ = compress(magnitudes(samples, rate))
    before = torch.nn.functional.pad(loudness, (0, 0, ONSET_STEPS, 0))[: len(loudness)]
    return torch.stack([loudness, (loudness - before).clamp(min=0)])
