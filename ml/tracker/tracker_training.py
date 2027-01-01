"""How the tracker with an LSTM is trained (see [tracker.model]): on windows of the reference around the right place."""

import time
from pathlib import Path

import numpy as np
import torch

from tracker.data import HALF, RATE, Batch, batch, smooth_noise
from tracker.model import Tracker, advance, loss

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


def train_tracker(model: Tracker, pairs: list, path: Path, about: dict, seed: int, updates: int, rate: float = 2e-3, size: int = 16, every: int = 50):
    """Saves at every report, and continues from there when it is called again. [pairs]: see [tracker.data.pick]."""
    random = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=rate, total_steps=updates, pct_start=0.1)
    done, before = 0, 0.0
    if path.exists():
        saved = torch.load(path, weights_only=False)
        model.load_state_dict(saved["weights"])
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        random.bit_generator.state = saved["random"]
        done, before = saved["update"], saved["seconds"]
        print(f"Continuing after update {done}")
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
