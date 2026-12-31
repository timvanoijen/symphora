import numpy as np
import torch

from tracker.data import NOTES, RATE
from tracker.tempo import AHEAD, CLUES, SLOPES, SPANS, Tempo, clues, coming_speed


def sounds(steps: int, speed: float):
    """Random music, and the same music played at another speed. Positions are exact."""
    make = torch.Generator().manual_seed(0)
    reference = torch.rand(600, 2, NOTES, generator=make)
    prints = torch.nn.functional.normalize(torch.randn(600, 32, generator=make), dim=-1)
    positions = 100 + speed * torch.arange(float(steps))
    index = positions.round().long()
    return reference[index], reference, prints[index], prints, positions


def test_the_right_slope_fits_best():
    seen = clues(*sounds(200, 1.5))
    assert seen.shape == (200, sum(CLUES.values()))
    slopes = seen[150, -CLUES["slopes"] :].reshape(len(SLOPES), len(SPANS))
    assert abs(SLOPES[slopes[:, -1].argmax()].item() - 1.5) < 0.1


def test_clues_never_look_ahead_in_the_live_sound():
    live, reference, live_prints, prints, positions = sounds(200, 1.0)
    before = clues(live, reference, live_prints, prints, positions)
    live, live_prints, positions = live.clone(), live_prints.clone(), positions.clone()
    live[120:], live_prints[120:], positions[120:] = 0, 0, 500
    after = clues(live, reference, live_prints, prints, positions)
    assert torch.equal(before[:120], after[:120])
    assert not torch.equal(before[120:], after[120:])


def test_a_model_sees_only_the_clues_it_uses():
    model = Tempo(["path"]).eval()
    seen = torch.randn(1, 50, sum(CLUES.values()))
    changed = seen.clone()
    changed[..., CLUES["path"] :] = 0
    assert torch.equal(model(seen)[0], model(changed)[0])


def test_the_coming_speed_is_that_of_the_next_half_second():
    truth = np.concatenate([np.arange(50.0), 50 + 2 * np.arange(50.0)])
    speed = coming_speed(truth)
    assert AHEAD == RATE // 2
    assert speed[10] == 1 and speed[50] == 2 and speed[45] == 1.5
