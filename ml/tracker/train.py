"""Trains a new generation of models. Two things are chosen apart from each other:

    --kind        what the model is and how it learns, see [tracker.kinds]
    --approach    what it learns from:
        annotated   pairs of pianists who play the same piece, with marks from the annotation tool
        perturbed   variants of single recordings, which need no marks (see [tracker.perturb])
        hybrid      both, each half of the time

    python -m tracker.train <name> --kind place-speed --approach hybrid

It trains a tracker on all pieces, and two more that each miss half of the pieces, to test on music that they
never heard. Then it measures the result. The same command again continues where it stopped. See README.md."""

import argparse
import subprocess
import time

from tracker import benchmark, generations, kinds, material, perturb
from tracker.data import ROOT, load_piece
from tracker.kinds import KINDS


def version_of_code() -> str:
    def git(*command):
        return subprocess.run(["git", *command], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return git("rev-parse", "--short", "HEAD") + (" with changes" if git("status", "--porcelain", "ml/tracker") else "")


def plan(options: argparse.Namespace) -> dict:
    """The metadata of a new generation."""
    parts = material.APPROACHES[options.approach]
    known = set().union(*(material.available(kind) for kind in parts))
    pieces = sorted(options.pieces or known - set(benchmark.PIECES))
    for piece in pieces:
        if piece in benchmark.PIECES:
            raise SystemExit(f"{piece} is for the benchmark (ml/benchmark.json) and must not be trained on")
        if piece not in known:
            raise SystemExit(f"No training data for {piece} with this approach. There are: {', '.join(sorted(known))}")
    if not pieces:
        raise SystemExit("There is no training data for this approach")
    # Two trackers that each miss half of the pieces, so that every piece has one that did not hear it.
    groups = [pieces[0::2], pieces[1::2]] if len(pieces) > 1 else []
    trackers = {"tracker.pt": pieces} | {f"without-{i + 1}.pt": [p for p in pieces if p not in group] for i, group in enumerate(groups)}
    recordings = {}
    for kind in parts:
        for piece in [p for p in pieces if p in material.available(kind)]:
            found = [r.id for r in load_piece(piece)] if kind == "annotated" else [path.stem for path in perturb.sources(piece)]
            recordings.setdefault(kind, {})[piece] = found
    return {
        "name": options.name, "kind": options.kind, "approach": options.approach, "pieces": pieces, "seed": options.seed,
        "updates": options.updates, "tempo_updates": options.tempo_updates, "variants": options.variants, "perturb_version": perturb.VERSION,
        "recordings": recordings, "trackers": trackers,
        "unseen_by": {p: f"without-{i + 1}.pt" for i, group in enumerate(groups) for p in group},
        "note": options.note,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", help="of the new generation, such as 2027-01-hybrid")
    parser.add_argument("--kind", choices=KINDS, required=True, help="; ".join(f"{name}: {what}" for name, what in KINDS.items()))
    parser.add_argument("--approach", choices=material.APPROACHES, required=True, help="what to train on")
    parser.add_argument("--pieces", nargs="*", help="train on these only; otherwise on all except those of the benchmark")
    parser.add_argument("--variants", type=int, default=perturb.VARIANTS, help="of every recording that is perturbed")
    parser.add_argument("--updates", type=int, default=600)
    parser.add_argument("--tempo-updates", type=int, default=250)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2, help="for each of the three trackers that are trained at the same time")
    parser.add_argument("--note", default="", help="anything to remember about it")
    options = parser.parse_args()

    made, before = plan(options), generations.read(options.name, "metadata.json")
    if before.get("finished"):
        raise SystemExit(f"{options.name} exists already. Choose another name, or delete its folder by hand")
    if before and any(before.get(key) != made[key] for key in made):
        changed = [key for key in made if before.get(key) != made[key]]
        raise SystemExit(f"{options.name} was begun with other settings ({', '.join(changed)}). Choose another name")
    folder = generations.folder_of(options.name)
    folder.mkdir(parents=True, exist_ok=True)
    made |= {"started": before.get("started") or time.strftime("%Y-%m-%d %H:%M"), "code": version_of_code(), "threads": options.threads, "finished": None}
    generations.write(options.name, "metadata.json", made)

    began = time.time()
    say = lambda text: print(f"{time.time() - began:5.0f} s  {text}", flush=True)
    if "perturbed" in material.APPROACHES[options.approach]:
        say("Making the variants that do not exist yet")
        for piece in made["pieces"]:
            if piece in material.available("perturbed"):
                perturb.make_all(piece, options.variants)
    say(f"Training {len(made['trackers'])} trackers; progress is in the .log files in {folder}")
    kinds.kind(options.kind).train(made, say)
    say("Measuring")
    scores = benchmark.run(options.name)
    generations.write(options.name, "metadata.json", made | {"finished": time.strftime("%Y-%m-%d %H:%M"), "seconds": round(time.time() - began)})
    say("Done")
    print(benchmark.row("", None))
    for suite, result in scores["suites"].items():
        print(benchmark.row("  " + suite, result["average"]))
    print(f"To use it in the accompanist: python -m tracker.generations use {options.name}")


if __name__ == "__main__":
    main()
