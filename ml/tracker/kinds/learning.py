"""How kinds learn that are trained as they are used: they follow random passages, from about the right place."""

import time
from pathlib import Path

import numpy as np
import torch

from tracker.data import HALF, RATE, Pair, other_sound, pick, random_take, MOST_TRANSPOSED, take, smooth_noise
from tracker.tempo import coming_speed

LEAD = 4 * RATE
"""Steps of the reference before the place where a passage begins."""


def passage(pair: Pair, random: np.random.Generator, steps: int, finer: int):
    """Live sound, reference with [finer] times as many steps, right places, coming speeds, and which of those to trust."""
    while True:
        time = random_take(pair, random, steps)
        trusted = pair.trusted(time)
        if trusted.mean() > 0.5:
            break
    tempo = np.exp(random.uniform(-0.2, 0.2))
    origin = pair.position(time[:1])[0] - LEAD / RATE * tempo
    position = (pair.position(time) - origin) / tempo * RATE
    length = int(steps * 1.7) + 2 * LEAD
    transposed = int(random.integers(-MOST_TRANSPOSED, MOST_TRANSPOSED + 1))
    live = take(pair.live, time, transposed)
    reference = take(pair.reference, origin + np.arange(length * finer) / (RATE * finer) * tempo, transposed)
    return (other_sound(live, random), other_sound(reference, random), torch.from_numpy(position).float(),
            torch.from_numpy(coming_speed(position)).float(), torch.from_numpy(trusted & (position < length - RATE)))


def learn(model, pairs: list, path: Path, about: dict, seed: int, updates: int, size: int, steps: int, listening_rate: float = 3e-3, every: int = 50):
    """Saves at every report, and continues from there when it is called again. [pairs]: see [tracker.data.pick].

    The listener has thousands of weights that each change a little. The few others are quantities with a
    meaning, such as how likely it is to wait, and have to change much more."""
    random = np.random.default_rng(seed)
    few = [value for name, value in model.named_parameters() if not name.startswith("listener.")]
    rates = [listening_rate, 3e-2]
    optimizer = torch.optim.AdamW([{"params": model.listener.parameters()}, {"params": few, "weight_decay": 0.0}], lr=rates[0], weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, rates, total_steps=updates, pct_start=0.1)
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
        made = [torch.stack(part) for part in zip(*[passage(pick(pairs, random), random, steps, model.finer) for _ in range(size)])]
        start = made[2][:, 0] + torch.from_numpy(random.uniform(-1.5, 1.5, size)).float() * RATE
        value = model.loss(*made, start)
        optimizer.zero_grad()
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        recent.append(value.item())
        if update % every == 0 or update == updates:
            print(f"update {update}, {time.time() - began:.0f} s, loss {np.mean(recent):.3f}", flush=True)
            recent = []
            unfinished = path.with_suffix(".new")
            torch.save(about | {
                "weights": model.state_dict(), "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(),
                "random": random.bit_generator.state, "update": update, "seconds": time.time() - began,
            }, unfinished)
            unfinished.replace(path)
