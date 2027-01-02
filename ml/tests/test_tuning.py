import math

import pytest
import torch

from tracker.live import RATE, SOUND_RATE, STEP_SAMPLES, Performance, Score
from tracker.kinds.dtw_tempo import DtwTempo
from tracker.model import Comparing
from tracker.tempo import Tempo
from tracker.tuning import difference, tuning_of


def chords(seconds: float, cents: float) -> torch.Tensor:
    time = torch.arange(int(seconds * SOUND_RATE)) / SOUND_RATE
    pitches = [-5, 0, 4, 7]
    return sum(0.05 * torch.sin(2 * math.pi * 440 * 2 ** ((p + cents / 100) / 12) * time) for p in pitches)


@pytest.mark.parametrize("cents", [-30, 0, 17, 45])
def test_the_tuning_is_measured(cents):
    assert abs(tuning_of(chords(4, cents)).cents - cents) < 0.5


def test_the_difference_goes_the_short_way_around():
    assert difference(-45, 45) == 10 and difference(3, -28) == 31


def test_the_soloists_tuning_becomes_known_while_playing():
    torch.manual_seed(0)
    model = DtwTempo(Comparing().eval(), Tempo().eval())
    performance = Performance(Score(chords(10, 0), model), model, 0.0)
    live = chords(8, 20)
    decisions = [performance.play(b) for b in live[: len(live) // STEP_SAMPLES * STEP_SAMPLES].reshape(-1, STEP_SAMPLES)]
    assert decisions[2 * RATE].tuning == 0
    assert abs(decisions[-1].tuning - 20) < 1


def test_a_sound_with_very_few_partials_has_a_tuning():
    time = torch.arange(20 * 16384) / 44100
    assert abs(tuning_of(torch.sin(2 * torch.pi * 440 * time)).cents) < 1
    assert tuning_of(torch.sin(2 * torch.pi * 440 * time) * torch.exp(-6 * (time % 0.25))).cents == pytest.approx(0, abs=5)
