"""Reads annotated pieces and makes training examples from pairs of recordings."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from tracker.features import BINS, FINE_RATE, LOWEST_NOTE, features, read_wav

ROOT = Path(__file__).resolve().parents[2]
ANNOTATED = ROOT / "data" / "training" / "annotated"
"""Several recordings of each piece, with marks in annotations/ that tell which moments belong together."""
PERTURBED = ROOT / "data" / "training" / "perturbed"
"""Single recordings, of which [tracker.perturb] makes variants."""

RATE = 20
"""Steps per second of the model."""

HALF = 4 * RATE
"""Steps in the reference window before and after its centre."""

WINDOW = 2 * HALF + 1
NOTES = 88
MOST_TRANSPOSED = 5
PIANO = 21 - LOWEST_NOTE


@dataclass
class Recording:
    id: str
    features: torch.Tensor
    marks: dict[str, float]
    """Seconds of each mark that can be trusted."""
    parts: list[tuple[float, float]]
    """Parts whose alignment is not to be trusted."""


def _recording(track: dict, order: list[str]) -> Recording:
    path = ROOT / track["audio"]
    cache = ROOT / "data" / "features" / path.parent.name / (path.stem + ".pt")
    sources = max(path.stat().st_mtime, Path(__file__).with_name("features.py").stat().st_mtime)
    if cache.exists() and cache.stat().st_mtime > sources:
        found = torch.load(cache)
    else:
        found = features(*read_wav(path))
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(found, cache)
    doubtful = set(track.get("doubtful", []))
    marks = {id: track["times"][id] for id in order if id in track["times"] and id not in doubtful}
    parts = [(part["from"], part["to"]) for part in track.get("unmatched", [])]
    trusted = list(marks.values())
    for id in doubtful:
        time = track["times"][id]
        parts.append((max(t for t in trusted if t < time), min(t for t in trusted if t > time)))
    return Recording(track["id"], found, marks, parts)


def load_piece(name: str) -> list[Recording]:
    piece = json.loads((ROOT / "annotations" / f"{name}.json").read_text(encoding="utf8"))
    order = [mark["id"] for mark in piece["marks"]]
    return [_recording(track, order) for track in piece["tracks"] if {"start", "end"} <= track["times"].keys()]


class Pair:
    """A live recording and a reference, with the reference's time for every moment of the live one."""

    def __init__(self, live: Recording, reference: Recording):
        self.live, self.reference = live, reference
        shared = [id for id in live.marks if id in reference.marks]
        self.x = np.array([live.marks[id] for id in shared])
        self.y = np.array([reference.marks[id] for id in shared])

    @classmethod
    def of_variants(cls, live, reference):
        """Two variants of one recording (see [tracker.perturb]), which are known to belong together everywhere."""
        pair = cls.__new__(cls)
        pair.live, pair.reference = live, reference
        pair.x = np.arange(len(live.source)) / 100
        # Where the reference pauses, one moment of the recording lasts long: its end counts, as the next note is there.
        rising = reference.source + np.arange(len(reference.source)) * 1e-9
        pair.y = np.interp(live.source, rising, np.arange(len(rising)) / 100)
        inside = (live.source >= live.music[0]) & (live.source <= live.music[1])
        pair.x, pair.y = pair.x[inside], pair.y[inside]
        return pair

    def position(self, time: np.ndarray) -> np.ndarray:
        return np.interp(time, self.x, self.y)

    def trusted(self, time: np.ndarray) -> np.ndarray:
        there = self.position(time)
        result = (time >= self.x[0]) & (time <= self.x[-1])
        for start, end in self.live.parts:
            result &= (time <= start) | (time >= end)
        for start, end in self.reference.parts:
            result &= (there <= start) | (there >= end)
        return result


def take(recording: Recording, times: np.ndarray, transposed: int = 0) -> torch.Tensor:
    """The features at [times], silent outside the recording. Shape: len(times) x 2 x NOTES."""
    # The tiny extra keeps 0.29 * 100 from becoming frame 28.
    index = torch.from_numpy(np.floor(times * FINE_RATE + 1e-6).astype(np.int64))
    inside = (index >= 0) & (index < recording.features.shape[1])
    first = PIANO - transposed
    assert 0 <= first and first + NOTES <= BINS
    found = recording.features[:, index.clamp(0, recording.features.shape[1] - 1), first:first + NOTES]
    return found.permute(1, 0, 2) * inside[:, None, None]


@dataclass
class Batch:
    live: torch.Tensor
    """batch x steps x 2 x NOTES"""
    reference: torch.Tensor
    """batch x reference steps x 2 x NOTES"""
    position: torch.Tensor
    """The right place in the reference at every live step, in reference steps."""
    speed: torch.Tensor
    """Reference seconds per live second."""
    trusted: torch.Tensor


def smooth_noise(random: np.random.Generator, steps: int, seconds: float) -> np.ndarray:
    """Values that wander between about -1 and 1, changing direction roughly every [seconds]."""
    points = int(steps / RATE / seconds) + 3
    return np.interp(np.arange(steps) / RATE / seconds, np.arange(points) - random.random(), random.uniform(-1, 1, points))


def speeds(position: np.ndarray) -> np.ndarray:
    """How fast [position], in steps, advances around each step, measured over two seconds."""
    index = np.arange(len(position))
    after, before = np.minimum(index + RATE, index[-1]), np.maximum(index - RATE, 0)
    return (position[after] - position[before]) / (after - before)


def random_take(pair: Pair, random: np.random.Generator, steps: int) -> np.ndarray:
    """Which moments of the live recording are heard, when a random passage is played in another, changing tempo."""
    tempo = np.exp(random.uniform(-0.3, 0.3) + 0.2 * smooth_noise(random, steps, random.uniform(1, 5)))
    played = np.cumsum(tempo) / RATE
    return random.uniform(pair.x[0] - 2, pair.x[-1] - 5) + played


def example(pair: Pair, random: np.random.Generator, steps: int, reference_steps: int) -> Batch:
    """A random passage in which both players get a different tempo, key and sound."""
    while True:
        time = random_take(pair, random, steps)
        trusted = pair.trusted(time)
        if trusted.mean() > 0.5:
            break
    reference_tempo = np.exp(random.uniform(-0.2, 0.2))
    origin = pair.position(time[:1])[0] - 2 * HALF / RATE * reference_tempo
    position = (pair.position(time) - origin) / reference_tempo * RATE
    transposed = int(random.integers(-MOST_TRANSPOSED, MOST_TRANSPOSED + 1))
    live = take(pair.live, time, transposed)
    reference = take(pair.reference, origin + np.arange(reference_steps) / RATE * reference_tempo, transposed)
    return Batch(
        other_sound(live, random),
        other_sound(reference, random),
        torch.from_numpy(position).float(),
        torch.from_numpy(speeds(position)).float(),
        torch.from_numpy(trusted & (position < reference_steps - HALF)),
    )


def other_sound(sound: torch.Tensor, random: np.random.Generator) -> torch.Tensor:
    """As if from another piano, microphone or room: some notes louder, some softer, and some noise."""
    colour = np.interp(np.arange(NOTES), np.linspace(0, NOTES - 1, 7), random.uniform(-0.12, 0.12, 7))
    colour = colour + random.normal(0, 0.03, NOTES)
    noise = torch.from_numpy(random.normal(0, random.uniform(0, 0.04), (len(sound), 1, NOTES)))
    return (sound * torch.from_numpy(1 + 2 * colour) + noise).clamp(min=0).float()


def pick(nested, random: np.random.Generator) -> Pair:
    """A pair out of lists of lists: every list gives each of its members the same chance, whatever their size."""
    while isinstance(nested, list):
        nested = nested[random.integers(len(nested))]
    return nested() if callable(nested) else nested


def batch(pairs: list, random: np.random.Generator, size: int, steps: int, reference_steps: int) -> Batch:
    """[pairs]: see [pick]. Instead of a pair there may be a function that makes it."""
    examples = [example(pick(pairs, random), random, steps, reference_steps) for _ in range(size)]
    return Batch(*(torch.stack([getattr(e, name) for e in examples]) for name in Batch.__dataclass_fields__))
