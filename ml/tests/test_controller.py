import numpy as np
import pytest
import torch

from tracker.controller import CHOSEN, FASTEST, SLOWEST, conduct
from tracker.dtw import DELAY, on_time, speed_of
from tracker import stretch
from tracker.render import HOP, play

RATE = 44100


def test_the_orchestra_catches_up_with_another_tempo():
    soloist = 100 + 1.25 * torch.arange(400.0)[None]
    where, speed = conduct(soloist, speed_of(soloist), CHOSEN["dtw"])
    assert (where - soloist)[0, 200:].abs().max() < 0.5
    assert abs(speed[0, -1] - 1.25) < 0.01


def test_the_delay_of_the_features_is_corrected():
    truth = 100 + 0.7 * torch.arange(400.0)[None]
    # What matching sounds that are DELAY old gives: too far ahead with a slow soloist.
    matched = truth + DELAY * 20 * (1 - 0.7)
    assert (on_time(matched) - truth)[0, 60:].abs().max() < 0.01


def test_a_short_slip_of_the_tracker_is_ignored():
    steady = torch.arange(400.0)[None]
    slip = steady.clone()
    slip[0, 200:204] += 60
    where, _ = conduct(slip, torch.ones_like(slip), CHOSEN["lstm"])
    assert (where - steady).abs().max() < 0.5


def test_the_speed_stays_within_its_limits():
    wild = torch.randn(1, 400, generator=torch.Generator().manual_seed(0)).cumsum(1) * 30
    speed = conduct(wild, speed_of(wild), CHOSEN["dtw"])[1]
    assert speed.min() >= SLOWEST and speed.max() <= FASTEST


@pytest.mark.parametrize("play", [play, stretch.stretch])
def test_stretched_sound_keeps_its_pitch_and_is_on_time(play):
    time = np.arange(6 * RATE) / RATE
    sound = np.sin(2 * np.pi * 440 * time) * (time > 3)
    where = np.arange(0, 4 * RATE, HOP) * 1.5
    stretched = play(sound, where)
    # The tone that begins at 3 s is heard at 2 s when played 1.5 times as fast.
    begins = np.argmax(np.abs(stretched) > 0.5) / RATE
    assert abs(begins - 2) < 0.03
    part = stretched[int(2.5 * RATE) : int(3.5 * RATE)]
    assert abs(np.abs(np.fft.rfft(part)).argmax() - 440) <= 2
