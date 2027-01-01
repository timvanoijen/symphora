import numpy as np
import pytest
import torch

from tracker.data import NOTES, RATE
from tracker.kinds import KINDS, follow_steps, kind
from tracker.kinds.place_speed import FINER, LOGS, PlaceSpeed
from tracker.kinds.soft_dtw import SoftDtw
from tracker.kinds.soft_path import SoftPath, path_loss, place_of


def prints(steps: int, seed: int = 0) -> torch.Tensor:
    return torch.nn.functional.normalize(torch.randn(1, steps, 32, generator=torch.Generator().manual_seed(seed)), dim=-1)


@pytest.mark.parametrize("name", KINDS)
def test_every_kind_has_its_parts(name):
    assert callable(kind(name).train) and callable(kind(name).load) and isinstance(kind(name).FILES, list)


def test_soft_dtw_follows_a_changing_tempo():
    known = prints(600)
    truth = torch.cat([torch.arange(100, 200), torch.arange(200, 300, 2), torch.arange(300, 350).repeat_interleave(2)])
    places = SoftDtw(SoftPath(), None).path(known[:, truth], known, 100.0)
    assert (places - truth).abs().max() < 1.5


@pytest.mark.parametrize("speed", [0.6, 1.0, 1.5])
def test_place_and_speed_are_found_together(speed):
    """Sound that changes smoothly, played at another speed."""
    places = 2400
    smooth = torch.nn.functional.avg_pool1d(prints(places + 8)[0].T[None], 9, 1)[0].T
    known = torch.nn.functional.normalize(smooth, dim=-1)
    model = PlaceSpeed()
    likely = model.spread(places, torch.tensor([300.0]), 60)
    truth = 300 + speed * FINER * torch.arange(200)
    for place in truth:
        likely = model.step(likely, (known @ known[int(place.round())])[None])
    assert abs(place_of(likely[0].sum(1), 4).item() - truth[-1]) < 3
    assert (likely[0].sum(0) @ LOGS).exp().item() == pytest.approx(speed, rel=0.1)


def test_training_and_following_place_and_speed_are_the_same():
    torch.manual_seed(0)
    model = PlaceSpeed().eval()
    reference, live = torch.rand(1, 1500, 2, NOTES), torch.rand(1, 60, 2, NOTES)
    with torch.no_grad():
        likely, speeds = model(live, reference, torch.tensor([300.0]))
        together = model.answer(place_of(likely, 4), speeds)[1][0]
        places, steps = follow_steps(model, live[0], reference[0], 100.0)
    assert torch.allclose(places, place_of(likely, 4)[0] / FINER, atol=0.02)
    # The history of the speed begins differently, so compare from when it is filled.
    assert torch.allclose(steps, together, rtol=0.02)


@pytest.mark.parametrize("model", [SoftPath(), PlaceSpeed()])
def test_no_sound_after_a_moment_changes_what_was_found_before(model):
    reference, live = torch.rand(1, 900, 2, NOTES), torch.rand(1, 40, 2, NOTES)
    other = live.clone()
    other[:, 20:] = torch.rand(1, 20, 2, NOTES)
    first, second = (model(sound, reference, torch.tensor([200.0])) for sound in (live, other))
    first, second = (found[0] if isinstance(found, tuple) else found for found in (first, second))
    assert torch.equal(first[:, :20], second[:, :20]) and not torch.equal(first[:, 20:], second[:, 20:])


def test_the_loss_is_lowest_at_the_right_place():
    likely = torch.full((1, 1, 50), 1e-3)
    likely[0, 0, 20] = 1
    trusted = torch.ones(1, 1, dtype=torch.bool)
    losses = [path_loss(likely, torch.tensor([[place]]), trusted).item() for place in (20.0, 21.0, 25.0, 40.0)]
    assert losses == sorted(losses) and losses[0] < 0.1
