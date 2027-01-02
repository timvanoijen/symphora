"""Measures how a recording is tuned: how many cents (hundredths of a semitone) above A = 440 Hz.

Run as a program, it prints the tuning of a recording, for the desktop app."""

import argparse
import math
from pathlib import Path

import soundfile
import torch

SIZE = 16384
"""Samples per spectrum: 0.37 s, long enough to tell close pitches apart."""
LOWEST, HIGHEST = 200.0, 2000.0
"""In hertz. Lower tones are too close together; the high ones of a piano are tuned sharp on purpose."""
PEAKS = 12
CERTAIN = 0.4
"""The least [Tuning.agreement] at which the answer can be used. The known pianos have 0.7 to 0.84."""


class Tuning:
    """Listens bit by bit. Every loud partial tells how far it is from the nearest semitone; the answer is
    their average. Averaged on a circle, because 49 cents too high and 51 too low are nearly the same."""

    def __init__(self, rate: int = 44100):
        self.rate = rate
        self.window = torch.hann_window(SIZE)
        self.first, self.last = int(LOWEST * SIZE / rate), int(HIGHEST * SIZE / rate)
        self.x = self.y = self.weight = 0.0

    def add(self, sound: torch.Tensor):
        """One spectrum of SIZE samples, or a batch of them."""
        loud = torch.fft.rfft(sound.reshape(-1, SIZE) * self.window).abs()
        inside = loud[:, self.first : self.last]
        before, after = loud[:, self.first - 1 : self.last - 1], loud[:, self.first + 1 : self.last + 1]
        peaks = inside * ((inside > before) & (inside >= after))
        strength, index = peaks.topk(PEAKS, dim=1)
        # Between the frequencies of the spectrum: the top of a parabola through three points.
        a, b, c = (torch.log(part.gather(1, index) + 1e-9) for part in (before, inside, after))
        frequency = (index + self.first + 0.5 * (a - c) / (a - 2 * b + c - 1e-9)) * self.rate / SIZE
        # Where there are fewer peaks, the rest is not a number. It has no weight, but would spoil the sum.
        angle = 2 * math.pi * 12 * torch.log2(frequency / 440).nan_to_num(0, 0, 0)
        # Square root: otherwise a few loud notes decide everything.
        weight = strength.sqrt() * (strength > 0.05 * strength[:, :1]) * (strength > 1e-3 * SIZE / 4)
        self.x += float((weight * angle.cos()).sum())
        self.y += float((weight * angle.sin()).sum())
        self.weight += float(weight.sum())

    @property
    def cents(self) -> float:
        """Between -50 and 50."""
        return math.atan2(self.y, self.x) / (2 * math.pi) * 100

    @property
    def agreement(self) -> float:
        """1 if all partials say the same, 0 if they contradict each other."""
        return math.hypot(self.x, self.y) / self.weight if self.weight else 0.0


def tuning_of(sound: torch.Tensor, rate: int = 44100) -> Tuning:
    tuning = Tuning(rate)
    for part in sound[: len(sound) // SIZE * SIZE].reshape(-1, SIZE).split(200):
        tuning.add(part)
    return tuning


def difference(cents: float, other: float) -> float:
    """From [other] to [cents], the short way around."""
    return (cents - other + 50) % 100 - 50


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    options = parser.parse_args()
    torch.set_num_threads(2)
    sound, rate = soundfile.read(options.recording, dtype="float32", always_2d=True)
    tuning = tuning_of(torch.from_numpy(sound.mean(axis=1)), rate)
    print(f"{tuning.cents:.2f}" if tuning.agreement >= CERTAIN else "unknown")


if __name__ == "__main__":
    main()
