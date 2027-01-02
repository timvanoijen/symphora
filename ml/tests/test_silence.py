import pytest
import torch

from tracker.data import NOTES, PIANO, RATE
from tracker.features import Ear
from tracker.live import SOUND_RATE, STEP_SAMPLES, loudness
from tracker.silence import Silence
from tests.test_live import melody


def heard(sound: torch.Tensor, threshold: float | None = None) -> list[bool]:
    ear, silence = Ear(SOUND_RATE), Silence(threshold)
    levels = loudness(sound)[1:]
    result = []
    for block, level in zip(sound[: len(sound) // STEP_SAMPLES * STEP_SAMPLES].reshape(-1, STEP_SAMPLES), levels):
        ear.hear(block)
        result.append(silence.sounds(ear.tones[PIANO : PIANO + NOTES], float(level)))
    return result


def room(seconds: int, decibels: float, hum: bool) -> torch.Tensor:
    time = torch.arange(seconds * SOUND_RATE) / SOUND_RATE
    sound = torch.sin(2 * torch.pi * 100 * time) if hum else torch.randn(len(time), generator=torch.Generator().manual_seed(0))
    return sound / sound.square().mean().sqrt() * 10 ** (decibels / 20)


@pytest.mark.parametrize("softer, background, hum", [(0, -95, False), (-35, -95, False), (0, -48, False), (-20, -45, True)])
def test_playing_is_told_from_the_room_however_loud_either_is(softer, background, hum):
    sound = room(16, background, hum)
    sound[6 * SOUND_RATE : 12 * SOUND_RATE] += melody(6) * 10 ** (softer / 20)
    found = heard(sound)
    assert not any(found[: 6 * RATE - 1]) and not any(found[14 * RATE :])
    assert any(found[6 * RATE : 6 * RATE + 4])
    playing = found[6 * RATE : 12 * RATE]
    assert all(any(playing[i : i + RATE]) for i in range(len(playing) - RATE))


def test_a_fixed_limit_is_still_possible():
    sound = melody(4)
    level = loudness(sound)[1:]
    assert heard(sound, -30.0) == [bool(value > -30) for value in level][: 4 * RATE]
