import numpy as np
import pytest
import torch

from tracker.data import FINE_RATE, Pair
from tracker.features import features
from tracker.perturb import HOP, MAP_RATE, SOUND_RATE, Timing, Variant, onsets, perturbed, play, random_timing


def notes(seconds: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Fading notes at irregular moments, and those moments."""
    random = np.random.default_rng(seed)
    starts = np.cumsum(random.uniform(0.25, 0.6, int(seconds * 2)))
    starts = starts[starts < seconds - 1]
    sound = np.zeros(int(seconds * SOUND_RATE), np.float32)
    for start in starts:
        at = int(start * SOUND_RATE)
        time = np.arange(min(SOUND_RATE, len(sound) - at)) / SOUND_RATE
        pitch = 440 * 2 ** ((random.integers(45, 80) - 69) / 12)
        sound[at : at + len(time)] += 0.2 * sum(np.sin(2 * np.pi * pitch * k * time) / k for k in (1, 2, 3)) * np.exp(-5 * time)
    return sound, starts


def test_struck_notes_are_found():
    sound, starts = notes(20)
    found, _ = onsets(sound)
    nearest = np.abs(found[:, None] - starts).min(axis=0)
    assert np.mean(nearest < 0.02) > 0.95


@pytest.mark.parametrize("seed", range(4))
def test_notes_are_heard_where_the_timing_says(seed):
    sound, starts = notes(40, seed)
    made, timing = perturbed(sound, np.random.default_rng(seed), freedom=1.0)
    expected = np.interp(starts, timing.source + np.arange(len(timing.source)) * 1e-9, np.arange(len(timing.source)) / MAP_RATE)
    found, _ = onsets(made)
    wrong = (found[:, None] - expected)[np.abs(found[:, None] - expected).argmin(axis=0), np.arange(len(expected))]
    assert np.median(np.abs(wrong)) < 0.025
    assert np.mean(np.abs(wrong) < 0.06) > 0.8


def test_playing_at_normal_speed_changes_nothing():
    sound, starts = notes(5)
    same = play(sound, np.arange(len(sound) // HOP) * HOP, starts * SOUND_RATE)
    assert np.abs(same[HOP:] - sound[HOP : len(same)]).max() < 0.01


def test_a_timing_only_goes_forward_and_pauses():
    timing = random_timing(np.random.default_rng(1), 300, np.arange(1, 299, 0.5), 1.0)
    assert np.diff(timing.source).min() >= 0
    assert timing.source[0] == 0 and timing.source[-1] == pytest.approx(300, abs=0.05)
    assert timing.pauses
    for start, end in timing.pauses:
        assert timing.at(np.array([end]))[0] - timing.at(np.array([start]))[0] < 0.02


def variant(source: np.ndarray) -> Variant:
    return Variant("v", torch.zeros(2, len(source), 100), {}, [], source, (1.0, 9.0))


def test_two_variants_belong_together_through_their_recording():
    twice = variant(np.arange(0, 10, 2 / MAP_RATE))
    half = variant(np.arange(0, 10, 0.5 / MAP_RATE))
    pair = Pair.of_variants(twice, half)
    assert pair.position(np.array([1.0, 2.0, 4.0])) == pytest.approx([4, 8, 16], abs=0.02)
    assert pair.trusted(np.array([0.2, 2.0, 4.9])).tolist() == [False, True, False]


def test_a_pause_of_the_reference_is_skipped_at_once():
    steady = variant(np.arange(0, 10, 1 / MAP_RATE))
    pausing = variant(np.concatenate([np.arange(0, 5, 1 / MAP_RATE), np.full(2 * MAP_RATE, 5.0), np.arange(5, 10, 1 / MAP_RATE)]))
    there = Pair.of_variants(steady, pausing).position(np.array([4.9, 5.1]))
    assert there == pytest.approx([4.9, 7.1], abs=0.02)
    # And while the soloist pauses, the place in the reference stays the same.
    assert Pair.of_variants(pausing, steady).position(np.array([5.5, 6.5])) == pytest.approx([5, 5], abs=0.02)
