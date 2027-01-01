"""Measures a generation of models in always the same way, on music that none of them was trained on.

The pieces in ml/benchmark.json are only for this: [tracker.train] refuses them. Everything random has a
fixed seed, so a second run gives the same numbers. Raise the version in that file when the benchmark
changes; older generations can then be measured again.

    python -m tracker.benchmark <generation> ..."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from tracker import generations, perturb
from tracker.controller import conduct, roughness
from tracker.data import ANNOTATED, Pair, Recording, load_piece
from tracker.evaluate import average, concert, measure
from tracker.perturb import load_variant, make_variant
from tracker.tempo import AHEAD, coming_speed

SETTINGS = json.loads(Path(__file__).resolve().parents[1].joinpath("benchmark.json").read_text(encoding="utf8"))
PIECES = SETTINGS["pieces"]
VERSION = f"{SETTINGS['version']}.{perturb.VERSION}"

SUITES = {
    "played": "pianists following each other on an unknown piece. The most important one",
    "stressed": "the same, but the soloist also plays much more freely, with pauses, in another room",
    "exact": "a recording following a variant of itself: easier, but the truth is known exactly",
    "unseen": "pianists following each other on the training pieces, with trackers that never heard that piece. Kinds with a separate tempo model do without it here",
}


def stressed(live: Recording, variant, reference: Recording) -> Pair:
    """A variant of [live] with another pianist as its reference."""
    between, pair = Pair.of_variants(variant, variant), Pair(live, reference)
    inside = (variant.source >= pair.x[0]) & (variant.source <= pair.x[-1])
    between.reference = reference
    between.x = (np.arange(len(variant.source)) / perturb.MAP_RATE)[inside]
    between.y = pair.position(variant.source[inside])
    # Left out: what cannot be trusted in the original pair.
    wrong = np.flatnonzero(np.diff(np.concatenate([[0], ~pair.trusted(variant.source), [0]])))
    between.live = Recording(variant.id, variant.features, {}, [(a / perturb.MAP_RATE, b / perturb.MAP_RATE) for a, b in wrong.reshape(-1, 2)])
    return between


def pairs_of(suite: str, piece: str) -> list[Pair]:
    recordings = load_piece(piece)
    others = [(a, b) for a in recordings for b in recordings if a is not b]
    if suite in ("played", "unseen"):
        return [Pair(a, b) for a, b in others]
    variants = {r.id: [load_variant(piece, ANNOTATED / piece / f"{r.id}.wav", n) for n in (0, 1, 2)] for r in recordings}
    if suite == "stressed":
        return [stressed(a, variants[a.id][1], b) for a, b in others]
    return [Pair.of_variants(variants[r.id][n], variants[r.id][0]) for r in recordings for n in (1, 2)]


def prepare():
    """Makes the variants of the benchmark pieces, if they do not exist yet."""
    jobs = [(piece, path, n) for piece in PIECES for path in sorted((ANNOTATED / piece).glob("*.wav")) for n in (0, 1, 2)]
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(make_variant, *zip(*jobs)))


def judge(model, pair: Pair) -> dict:
    """Follows a recording. Positions are of the tracker, the rest is of the orchestra that plays along with it."""
    live, reference, truth, trusted = concert(pair, model.finer)
    positions, speeds = model.follow(live[0], reference[0], truth[0])
    trusted = trusted.copy()
    trusted[-AHEAD:] = False
    orchestra, played = conduct(positions[None], speeds[None], model.control)
    right = torch.from_numpy(coming_speed(truth)).float().clamp(0.2, 5).log()
    wrong = (speeds.clamp(0.2, 5).log() - right).abs()[torch.from_numpy(trusted)]
    found = {f"tracker_{k}": v for k, v in measure(positions.numpy(), truth, trusted).items()}
    return found | measure(orchestra[0].numpy(), truth, trusted) | {
        "speed": float(wrong.median()), "roughness": float(roughness(played[0])),
    }


def measure_some(name: str, suite: str, piece: str, tracker: str, share: int, shares: int) -> list[dict]:
    """Every [shares]th pair."""
    torch.set_num_threads(1)
    model = generations.load(name, tracker)
    return [
        {"piece": piece, "live": pair.live.id, "reference": pair.reference.id} | judge(model, pair)
        for pair in pairs_of(suite, piece)[share::shares]
    ]


def average_of(results: list[dict]) -> dict:
    return average([{k: v for k, v in result.items() if k != "piece"} for result in results])


def run(name: str, workers: int = 4) -> dict:
    """Measures a generation and stores the result with it."""
    prepare()
    made = generations.read(name, "metadata.json")
    jobs = [(suite, piece, "tracker.pt") for suite in ("played", "stressed", "exact") for piece in PIECES]
    jobs += [("unseen", piece, tracker) for piece, tracker in made["unseen_by"].items() if (ANNOTATED / piece).exists()]
    shares, suites = 4, {}
    with ProcessPoolExecutor(workers) as pool:
        parts = [(job[0], pool.submit(measure_some, name, *job, share, shares)) for job in jobs for share in range(shares)]
        for suite, part in parts:
            suites.setdefault(suite, []).extend(part.result())
    scores = {
        "benchmark": VERSION, "measured": time.strftime("%Y-%m-%d %H:%M"),
        "suites": {suite: {"average": average_of(results), "pairs": results} for suite, results in suites.items()},
    }
    generations.write(name, "scores.json", scores)
    return scores


def row(label: str, result: dict | None) -> str:
    """A line of the table, or its header."""
    if result is None:
        return (f"{'':44}{'-------- tracker ---------':>28}{'------------- orchestra -------------':>40}\n"
                f"{label:44}{'typical':>10}{'<300ms':>9}{'>2s':>9}{'typical':>12}{'<100ms':>8}{'<300ms':>8}{'speed':>7}{'rough':>7}")
    r = result
    return (f"{label[:43]:44}{r['tracker_median']:9.3f}s{r['tracker_within_300ms']:9.1%}{r['tracker_lost']:9.1%}"
            f"{r['median']:11.3f}s{r['within_100ms']:8.0%}{r['within_300ms']:8.1%}{r['speed']:7.1%}{r['roughness']:7.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("generation", nargs="+")
    for name in parser.parse_args().generation:
        began = time.time()
        scores = run(name)
        print(f"{name}, in {time.time() - began:.0f} s")
        print(row("", None))
        for suite, result in scores["suites"].items():
            print(row("  " + suite, result["average"]), flush=True)


if __name__ == "__main__":
    main()
