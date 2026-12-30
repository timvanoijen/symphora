"""Trains a tracker and saves it in data/models at every report. The same command again continues where it stopped."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from tracker.data import HALF, RATE, ROOT, Batch, Pair, batch, load_piece, smooth_noise
from tracker.evaluate import HEADER, Concerts, average, line
from tracker.model import MODELS, Tracker, advance, loss

STEPS = 400
REFERENCE_STEPS = 1000


def wrong_centres(made: Batch, random: np.random.Generator) -> torch.Tensor:
    """Windows that wander around the right place, up to three seconds off, moving as they do when following."""
    size, steps = made.position.shape
    error = np.stack([
        random.uniform(-1.5, 1.5) + random.uniform(0, 1.5) * smooth_noise(random, steps, random.uniform(0.5, 5))
        for _ in range(size)
    ]) * RATE
    wanted = made.position + torch.from_numpy(error).float()
    centres = [wanted[:, 0].round().long()]
    for step in range(1, steps):
        centres.append(advance(centres[-1], wanted[:, step]))
    return torch.stack(centres, 1)


def own_centres(model: Tracker, made: Batch, random: np.random.Generator) -> torch.Tensor:
    """Windows where the tracker itself puts them, after a start that is up to 1.5 seconds off.

    Without jumps, because in training the windows of a passage have to follow each other."""
    error = torch.from_numpy(random.uniform(-1.5, 1.5, len(made.position)) * RATE).float()
    return model.follow(made.live, made.reference, made.position[:, 0] + error, refind=False)[2]


def train(model: Tracker, pairs: list[Pair], checks: list[Pair], options: argparse.Namespace, path: Path, about: dict):
    updates, every, size = options.updates, options.every, options.size
    random = np.random.default_rng(options.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=options.rate, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=options.rate, total_steps=updates, pct_start=0.1)
    done, before = 0, 0.0
    if path.exists():
        saved = torch.load(path, weights_only=False)
        if saved["options"] != about["options"] or saved["trained_on"] != about["trained_on"]:
            raise SystemExit(f"{path} was made with other settings; choose another name")
        model.load_state_dict(saved["weights"])
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        random.bit_generator.state = saved["random"]
        done, before = saved["update"], saved["seconds"]
        print(f"Continuing after update {done}")
    concerts = Concerts(checks) if checks else None
    recent, began = [], time.time() - before
    for update in range(done + 1, updates + 1):
        made = batch(pairs, random, size, STEPS, REFERENCE_STEPS)
        # First windows that are wrong at random; from a third on, half of them as the tracker would place them.
        own = update > updates / 3 and random.random() < 0.5
        centres = own_centres(model, made, random) if own else wrong_centres(made, random)
        value = loss(*model(made, centres), made, centres)
        optimizer.zero_grad()
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        recent.append(value.item())
        if update % every == 0 or update == updates:
            print(f"update {update}, {time.time() - began:.0f} s, loss {np.mean(recent):.3f}", flush=True)
            recent = []
            path.parent.mkdir(parents=True, exist_ok=True)
            unfinished = path.with_suffix(".new")
            torch.save(about | {
                "weights": model.state_dict(), "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(),
                "random": random.bit_generator.state, "update": update, "seconds": time.time() - began,
            }, unfinished)
            unfinished.replace(path)
            if concerts:
                print(line("   check", average(concerts.measure(model.follow(concerts.live, concerts.reference, concerts.start)[0]))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("piece", nargs="+")
    parser.add_argument("--model", choices=MODELS, default="comparing")
    parser.add_argument("--name", required=True)
    parser.add_argument("--only", nargs="*", help="train on these recordings only (parts of ids)")
    parser.add_argument("--without", nargs="*", default=[], help="keep these recordings out of training")
    parser.add_argument("--check", help="also report on following this recording while training")
    parser.add_argument("--updates", type=int, default=1000)
    parser.add_argument("--rate", type=float, default=2e-3, help="highest learning rate")
    parser.add_argument("--size", type=int, default=16)
    parser.add_argument("--every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    options = parser.parse_args()
    torch.set_num_threads(options.threads)
    torch.manual_seed(options.seed)

    pairs, checks, used = [], [], []
    for piece in options.piece:
        recordings = load_piece(piece)
        learned = [r for r in recordings if not any(w in r.id for w in options.without)
                   and (options.only is None or any(o in r.id for o in options.only))]
        used += [r.id for r in learned]
        pairs += [Pair(a, b) for a in learned for b in learned if a is not b]
        checks += [Pair(r, b) for r in recordings if options.check and options.check in r.id for b in learned if b is not r]
    print(f"{len(used)} recordings, {len(pairs)} pairs")
    print(HEADER)
    model = MODELS[options.model]()
    path = ROOT / "data" / "models" / f"{options.name}.pt"
    about = {"model": options.model, "trained_on": used, "options": {k: v for k, v in vars(options).items() if k != "threads"}}
    train(model, pairs, checks, options, path, about)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
