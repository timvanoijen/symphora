"""Plays whole recordings to a tracker as if live, and reports how far off it is."""

import argparse
from pathlib import Path

import numpy as np
import torch

from tracker.data import HALF, RATE, Pair, load_piece, speeds, take
from tracker.model import MODELS, Tracker, offsets, windows

LEAD = HALF


def concert(pair: Pair):
    """The live recording from start to end, the whole reference, and the truth in reference steps."""
    times = np.arange(pair.x[0], pair.x[-1], 1 / RATE)
    origin = pair.y[0] - LEAD / RATE
    reference_steps = int((pair.y[-1] - origin) * RATE) + 2 * HALF
    live = take(pair.live, times)[None].float()
    reference = take(pair.reference, origin + np.arange(reference_steps) / RATE)[None].float()
    return live, reference, (pair.position(times) - origin) * RATE, pair.trusted(times)


def do_nothing(live, reference, start):
    """Always answers offset 0 and speed 1."""
    positions = start[:, None] + torch.arange(live.shape[1])
    return positions, torch.ones_like(positions)


def highest_peak(live, reference, start, context: int = 20):
    """Goes to the place in the window that sounds most like the last second, without any learning."""
    def summary(sound):
        padded = torch.nn.functional.pad(sound.flatten(2).transpose(1, 2), (context - 1, 0))
        return padded.unfold(2, context, 1).permute(0, 2, 1, 3).flatten(2)[0]

    heard, known = (torch.nn.functional.normalize(summary(sound), dim=-1) for sound in (live, reference))
    alike = heard @ known.T
    centre, positions = start.round().long(), []
    for step in range(live.shape[1]):
        scores = windows(alike[step][None], centre[:, None])[:, 0]
        position = centre + offsets(20 * scores)
        positions.append(position)
        centre = (position + 1).round().long().clamp(0, reference.shape[1] - 1)
    positions = torch.stack(positions, 1)
    return positions, torch.ones_like(positions)


def measure(follow, pair: Pair, start_error: float = 0) -> dict:
    """[start_error]: how many seconds ahead of the right place the tracker is told to begin."""
    live, reference, truth, trusted = concert(pair)
    positions, speed = follow(live, reference, torch.tensor([truth[0] + start_error * RATE]).float())[:2]
    error = np.abs(positions[0].numpy() - truth)[trusted] / RATE
    return {
        "live": pair.live.id, "reference": pair.reference.id,
        "median": float(np.median(error)), "p95": float(np.quantile(error, 0.95)), "worst": float(error.max()),
        "within_100ms": float((error < 0.1).mean()), "within_300ms": float((error < 0.3).mean()),
        "lost": float((error > 2).mean()),
        "speed": float(np.abs(speed[0].numpy() - speeds(truth))[trusted].mean()),
        "scored": float(trusted.mean()),
    }


HEADER = f"{'':34}{'median':>8}{'95%':>8}{'worst':>8}{'<100ms':>8}{'<300ms':>8}{'>2s':>7}{'speed':>7}"


def line(name: str, result: dict) -> str:
    return (f"{name[:33]:34}{result['median']:7.3f}s{result['p95']:7.2f}s{result['worst']:7.2f}s"
            f"{result['within_100ms']:8.0%}{result['within_300ms']:8.0%}{result['lost']:7.0%}{result['speed']:7.2f}")


def average(results: list[dict]) -> dict:
    return {key: float(np.mean([r[key] for r in results])) for key in results[0] if key not in ("live", "reference")}


def load(path: Path) -> tuple[Tracker, dict]:
    saved = torch.load(path, weights_only=False)
    model = MODELS[saved["model"]]()
    model.load_state_dict(saved["weights"])
    return model.eval(), saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("piece")
    parser.add_argument("--live", required=True, help="part of the id of the recording to follow")
    parser.add_argument("--without", nargs="*", default=[], help="recordings not to use as reference")
    parser.add_argument("--start-error", type=float, default=0, help="begin this many seconds too far ahead")
    parser.add_argument("models", nargs="*", type=Path)
    options = parser.parse_args()
    recordings = load_piece(options.piece)
    live = next(r for r in recordings if options.live in r.id)
    pairs = [Pair(live, r) for r in recordings if r is not live and not any(w in r.id for w in options.without)]
    followers = {"do nothing": do_nothing, "highest peak": highest_peak}
    for path in options.models:
        model, saved = load(path)
        if live.id in saved["trained_on"]:
            print(f"Note: {path.stem} was trained on this recording")
        followers[path.stem] = model.follow
    print(HEADER)
    for name, follow in followers.items():
        results = [measure(follow, pair, options.start_error) for pair in pairs]
        print(line(name, average(results)))
        for result in results:
            print(line("   " + result["reference"], result))


if __name__ == "__main__":
    main()
