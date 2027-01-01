"""Plays whole recordings to a tracker as if live, and reports how far off it is."""

import argparse
from pathlib import Path

import numpy as np
import torch

from tracker import dtw
from tracker.data import HALF, RATE, Pair, load_piece, speeds, take
from tracker.model import MODELS, Tracker, advance, offsets, windows

LEAD = HALF

# The best of nine combinations each, on the nocturne and the Fantaisie-Impromptu.
PLAIN_COSTS = dtw.Costs(waiting=0.0, hurrying=0.0)
LEARNED_COSTS = dtw.Costs(waiting=0.15, hurrying=0.15)


def concert(pair: Pair, finer: int = 1):
    """The live recording from start to end, the whole reference, and the truth in reference steps.
    The reference has [finer] times as many steps per second, but the truth stays in steps of 1 / RATE s."""
    times = np.arange(pair.x[0], pair.x[-1], 1 / RATE)
    origin = pair.y[0] - LEAD / RATE
    reference_steps = int((pair.y[-1] - origin) * RATE) + 2 * HALF
    live = take(pair.live, times)[None].float()
    reference = take(pair.reference, origin + np.arange(reference_steps * finer) / (RATE * finer))[None].float()
    return live, reference, (pair.position(times) - origin) * RATE, pair.trusted(times)


class Concerts:
    """Several pairs that are followed at the same time, padded with silence to the same length."""

    def __init__(self, pairs: list[Pair]):
        self.pairs = pairs
        lives, references, self.truths, self.trusted = zip(*map(concert, pairs))
        self.live, self.reference = _together(lives), _together(references)
        self.start = torch.tensor([truth[0] for truth in self.truths]).float()

    def measure(self, positions: torch.Tensor) -> list[dict]:
        return [
            measure(positions[i, : len(truth)].numpy(), truth, trusted) | {"live": pair.live.id, "reference": pair.reference.id}
            for i, (pair, truth, trusted) in enumerate(zip(self.pairs, self.truths, self.trusted))
        ]


def _together(sounds) -> torch.Tensor:
    longest = max(sound.shape[1] for sound in sounds)
    return torch.cat([torch.nn.functional.pad(s, (0, 0, 0, 0, 0, longest - s.shape[1])) for s in sounds])


def measure(positions: np.ndarray, truth: np.ndarray, trusted: np.ndarray) -> dict:
    ahead = (positions - truth)[trusted] / RATE
    error = np.abs(ahead)
    return {
        "median": float(np.median(error)), "p95": float(np.quantile(error, 0.95)),
        "within_100ms": float((error < 0.1).mean()), "within_300ms": float((error < 0.3).mean()),
        "early": float((ahead > 0.3).mean()), "late": float((ahead < -0.3).mean()),
        "lost": float((error > 2).mean()),
    }


def in_groups(follow):
    """Follows a few pairs at a time: the plain spectra of many pairs together do not fit in memory."""
    def grouped(live, reference, start, size: int = 3):
        return torch.cat([follow(*part) for part in zip(live.split(size), reference.split(size), start.split(size))])
    return grouped


def do_nothing(live, reference, start):
    """Always answers offset 0 and speed 1."""
    return start[:, None] + torch.arange(live.shape[1])


@in_groups
def highest_peak(live, reference, start):
    """Goes to the place in the window that sounds most like the last second, without any learning."""
    heard, known = dtw.summary(live, 20), dtw.summary(reference, 20)
    centre, positions = start.round().long(), []
    for step in range(live.shape[1]):
        scores = (windows(known, centre[:, None])[:, 0] @ heard[:, step, :, None])[..., 0]
        position = centre + offsets(20 * scores)
        positions.append(position)
        centre = advance(centre, position + 1).clamp(max=reference.shape[1] - 1)
    return torch.stack(positions, 1)


@in_groups
def live_dtw(live, reference, start):
    return dtw.on_time(dtw.follow(dtw.summary(live), dtw.summary(reference), start, PLAIN_COSTS))


def fingerprint_dtw(model: Tracker, live, reference, start):
    """Live DTW on what the model has learned to listen to, without its LSTM."""
    with torch.no_grad():
        return dtw.on_time(dtw.follow(*model.fingerprints(model.prepare(live, reference)), start, LEARNED_COSTS))


HEADER = f"{'':34}{'median':>8}{'95%':>8}{'<100ms':>8}{'<300ms':>8}{'early':>7}{'late':>7}{'>2s':>8}"


def line(name: str, result: dict) -> str:
    return (f"{name[:33]:34}{result['median']:7.3f}s{result['p95']:7.2f}s{result['within_100ms']:8.0%}"
            f"{result['within_300ms']:8.0%}{result['early']:7.1%}{result['late']:7.1%}{result['lost']:8.1%}")


def average(results: list[dict]) -> dict:
    """Of all pairs; for the typical error the middle pair, as one lost pair would hide the others."""
    mean = {key: float(np.mean([r[key] for r in results])) for key in results[0] if key not in ("live", "reference")}
    return mean | {"median": float(np.median([r["median"] for r in results]))}


def load(path: Path) -> tuple[Tracker, dict]:
    saved = torch.load(path, weights_only=False)
    model = MODELS[saved["model"]]()
    model.load_state_dict(saved["weights"])
    return model.eval(), saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("piece")
    parser.add_argument("models", nargs="*", type=Path)
    parser.add_argument("--live", help="follow only the recording with this in its id, instead of all")
    parser.add_argument("--without", nargs="*", default=[], help="recordings to leave out entirely")
    parser.add_argument("--start-error", type=float, default=0, help="begin this many seconds too far ahead")
    parser.add_argument("--pairs", action="store_true", help="also show every pair")
    options = parser.parse_args()
    recordings = [r for r in load_piece(options.piece) if not any(w in r.id for w in options.without)]
    pairs = [Pair(a, b) for a in recordings for b in recordings if a is not b and (options.live or "") in a.id]
    concerts = Concerts(pairs)
    followers = {"do nothing": do_nothing, "highest peak": highest_peak, "raw CQT, DTW": live_dtw}
    for path in options.models:
        model, saved = load(path)
        if any(pair.live.id in saved["trained_on"] for pair in pairs):
            print(f"Note: {path.stem} was trained on recordings it follows here")
        followers[path.stem] = lambda *sound, model=model: model.follow(*sound)[0]
        if hasattr(model, "encode"):
            followers[path.stem + ", DTW"] = lambda *sound, model=model: fingerprint_dtw(model, *sound)
    print(f"{len(pairs)} pairs")
    print(HEADER)
    for name, follow in followers.items():
        results = concerts.measure(follow(concerts.live, concerts.reference, concerts.start + options.start_error * RATE))
        print(line(name, average(results)), flush=True)
        for result in results if options.pairs else []:
            print(line(f"   {result['live'][:14]} > {result['reference'][:14]}", result))


if __name__ == "__main__":
    main()
