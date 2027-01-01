import math

import numpy as np
import pytest
import torch

from tracker import data, dtw
from tracker.data import HALF, NOTES, RATE, Batch, Pair, Recording
from tracker.features import FINE_RATE, LOWEST_NOTE, features
from tracker.model import FASTEST, MODELS, advance, best_place, offsets, windows
from tracker.tracker_training import wrong_centres

SOUND_RATE = 44100


def tone(note: int, seconds: float) -> torch.Tensor:
    time = torch.arange(int(seconds * SOUND_RATE)) / SOUND_RATE
    return 0.3 * torch.sin(2 * math.pi * 440 * 2 ** ((note - 69) / 12) * time)


@pytest.mark.parametrize("note", [57, 69, 96])
def test_a_tone_is_loudest_at_its_own_note(note):
    loudness = features(tone(note, 1.0), SOUND_RATE)[0]
    assert loudness[-1].argmax() == note - LOWEST_NOTE


def test_features_never_look_ahead():
    sound = tone(60, 2.0) + 0.05 * torch.randn(2 * SOUND_RATE, generator=torch.Generator().manual_seed(1))
    other = sound.clone()
    other[SOUND_RATE:] = tone(75, 1.0) * 3
    a, b = features(sound, SOUND_RATE), features(other, SOUND_RATE)
    assert torch.equal(a[:, : FINE_RATE + 1], b[:, : FINE_RATE + 1])
    assert not torch.allclose(a[:, FINE_RATE + 10], b[:, FINE_RATE + 10])


def recording(marks, parts=(), seconds=100) -> Recording:
    sound = torch.rand(2, seconds * FINE_RATE, 100, generator=torch.Generator().manual_seed(len(marks)))
    return Recording("r", sound, marks, list(parts))


def test_a_mark_that_one_track_lacks_is_ignored():
    live = recording({"start": 0.0, "m1": 10.0, "m2": 30.0, "end": 50.0})
    reference = recording({"start": 0.0, "m2": 60.0, "end": 80.0})
    pair = Pair(live, reference)
    assert pair.position(np.array([10.0, 30.0, 40.0])).tolist() == [20.0, 60.0, 70.0]


def test_untrusted_parts_of_both_tracks_are_left_out():
    live = recording({"start": 0.0, "end": 50.0}, [(5.0, 6.0)])
    reference = recording({"start": 0.0, "end": 100.0}, [(40.0, 42.0)])
    times = np.array([-1.0, 1.0, 5.5, 7.0, 20.5, 22.0, 51.0])
    assert Pair(live, reference).trusted(times).tolist() == [False, True, False, True, False, True, False]


def test_an_example_points_at_the_same_sound():
    """With a recording as its own reference, the right place must hold the very same spectrum."""
    same = recording({"start": 0.0, "end": 99.0})
    random = np.random.default_rng(3)
    untouched, data.other_sound = data.other_sound, lambda sound, random: sound
    # A smooth pattern, since live and reference steps do not fall on exactly the same moments.
    time = torch.arange(same.features.shape[1]) / FINE_RATE
    same.features = torch.sin(time[:, None] * torch.linspace(0.5, 2, 100)).expand(2, -1, -1)
    try:
        for _ in range(5):
            made = data.example(Pair(same, same), random, 200, 900)
            place = made.position.round().long()
            step = torch.arange(200)[made.trusted]
            assert (made.live[step] - made.reference[place[step]]).abs().max() < 0.15
    finally:
        data.other_sound = untouched


def test_windows_are_silent_beyond_the_ends():
    values = torch.arange(1.0, 301.0)[None, :, None]
    cut = windows(values, torch.tensor([[0, 150, 299]]))[0, :, :, 0]
    assert cut[0, HALF] == 1 and cut[0, : HALF].eq(0).all()
    assert cut[1, 0] == 151 - HALF and cut[1, -1] == 151 + HALF
    assert cut[2, HALF] == 300 and cut[2, HALF + 1:].eq(0).all()


def test_offsets_fall_between_steps():
    scores = torch.full((1, 2 * HALF + 1), -20.0)
    scores[0, HALF + 10] = scores[0, HALF + 11] = 5.0
    assert offsets(scores).item() == pytest.approx(10.5, abs=1e-3)


def test_the_window_never_moves_back_or_too_fast():
    centre = torch.tensor([100, 100, 100, 100])
    assert advance(centre, torch.tensor([40.0, 100.4, 102.0, 170.0])).tolist() == [100, 100, 102, 100 + FASTEST]

    torch.manual_seed(0)
    model = MODELS["comparing"](hidden=16)
    live, reference = torch.rand(2, 60, 2, NOTES), torch.rand(2, 400, 2, NOTES)
    moves = model.follow(live, reference, torch.tensor([100.0, 200.0]), refind=False)[2].diff(dim=1)
    assert moves.min() >= 0 and moves.max() <= FASTEST


def test_the_best_place_is_where_the_same_sound_was_played_at_another_tempo():
    sound = torch.nn.functional.normalize(torch.randn(1, 2000, 32, generator=torch.Generator().manual_seed(2)), dim=-1)
    ago = torch.arange(0, 160, 4)
    heard = sound[:, 900 - (ago * 1.6).round().long()]
    place, alike = best_place(heard, sound, torch.tensor([600]))
    assert place.item() == 900 and alike.item() == pytest.approx(1, abs=0.01)
    assert best_place(heard, sound, torch.tensor([1500]))[1].item() < 0.5


def test_a_lost_tracker_jumps_to_the_right_place():
    """The reference is played from a place 15 s ahead of where the tracker is told to begin."""
    torch.manual_seed(0)
    model = MODELS["comparing"](hidden=16)
    # An untrained network makes everything alike, so use the sound itself as fingerprint.
    model.encode = lambda sound: torch.nn.functional.normalize(sound[:, :, 0, :32] - 0.5, dim=-1)
    reference = torch.rand(1, 1500, 2, NOTES)
    live = reference[:, 600:900]
    truth = 600 + torch.arange(300)
    lost, found = (model.follow(live, reference, torch.tensor([300.0]), refind=refind)[2][0] for refind in (False, True))
    jumps = found.diff()
    assert (lost.diff() <= FASTEST).all()
    first = int((jumps > FASTEST).nonzero()[0])
    assert abs(found[first + 1] - truth[first + 1]) <= 2


def test_training_windows_move_like_real_ones_and_stay_near():
    position = torch.arange(400.0).repeat(8, 1) + 100
    nothing = torch.zeros(8, 400)
    made = Batch(nothing, nothing, position, nothing, nothing.bool())
    centres = wrong_centres(made, np.random.default_rng(0))
    assert centres.diff(dim=1).min() >= 0 and centres.diff(dim=1).max() <= FASTEST
    assert (centres - position).abs().max() <= 3 * RATE + FASTEST


@pytest.mark.parametrize("name", MODELS)
def test_following_and_training_see_the_same_and_only_the_past(name):
    torch.manual_seed(0)
    model = MODELS[name](hidden=16)
    live, reference = torch.rand(2, 40, 2, NOTES), torch.rand(2, 400, 2, NOTES)
    start = torch.tensor([100.0, 200.0])
    positions, speeds, centres = model.follow(live, reference, start, refind=False)
    nothing = torch.zeros(2, 40)
    scores, log_speed = model(Batch(live, reference, nothing, nothing, nothing.bool()), centres)
    assert torch.allclose(centres + offsets(scores), positions, atol=1e-2)
    assert torch.allclose(log_speed.exp(), speeds, atol=1e-3)

    changed = live.clone()
    changed[:, 20:] = torch.rand(2, 20, 2, NOTES)
    assert torch.allclose(model.follow(changed, reference, start)[0][:, :20], positions[:, :20], atol=1e-3)


def test_live_dtw_follows_a_changing_tempo_and_never_looks_ahead():
    sound = torch.nn.functional.normalize(torch.randn(1, 600, 32, generator=torch.Generator().manual_seed(4)), dim=-1)
    truth = torch.cat([torch.arange(100, 200), torch.arange(200, 300, 2), torch.arange(300, 350).repeat_interleave(2)])
    live = sound[:, truth]
    positions = dtw.follow(live, sound, torch.tensor([100.0]), dtw.Costs(0.1, 0.1))
    assert (positions[0] - truth).abs().max() < 1
    changed = live.clone()
    changed[:, 120:] = 0
    assert torch.equal(dtw.follow(changed, sound, torch.tensor([100.0]), dtw.Costs(0.1, 0.1))[:, :120], positions[:, :120])
