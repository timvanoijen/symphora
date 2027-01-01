import numpy as np

from tracker.accompany import render
from tracker.guided import align, split
from tracker.live import Decision
from tracker.separate import RATE, piano_of


def notes(times, pitches, seconds: float) -> np.ndarray:
    sound = np.zeros(int(seconds * RATE), np.float32)
    for start, pitch in zip(times, pitches):
        first = int(start * RATE)
        time = np.arange(min(RATE, len(sound) - first)) / RATE
        sound[first : first + len(time)] += 0.2 * np.sin(2 * np.pi * 440 * 2 ** ((pitch - 69) / 12) * time) * np.exp(-4 * time)
    return np.stack([sound, sound], axis=1)


def test_another_recording_shows_which_notes_are_the_soloists():
    random = np.random.default_rng(0)
    high, low = random.integers(72, 90, 40), random.integers(45, 62, 40)
    beats = np.arange(40) / 2
    slower = beats * 1.1
    piano, orchestra = notes(beats, high, 21), notes(beats, low, 21)
    solo, second = notes(slower, high, 23), notes(slower, low, 23)
    path = align(piano + orchestra, solo + second)
    inside = path[(path[:, 0] > 1) & (path[:, 0] < 18)]
    assert np.abs(inside[:, 1] - 1.1 * inside[:, 0]).max() < 0.25
    found = split(solo + second, path, piano, orchestra)
    assert ((found - solo) ** 2).sum() < 0.1 * (solo**2).sum()


def test_separating_in_chunks_leaves_no_seams_and_can_be_continued(tmp_path):
    mix = np.random.default_rng(0).normal(0, 0.1, (30 * RATE, 2)).astype(np.float32)
    calls = []

    def half(sound):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return sound[None] / 2

    unfinished = tmp_path / "piano.part"
    try:
        piano_of(mix, half, unfinished)
    except KeyboardInterrupt:
        pass
    piano = piano_of(mix, half, unfinished)
    assert len(calls) == 4
    assert np.abs(piano - mix / 2).max() < 1e-6


def test_a_waiting_orchestra_holds_its_note_until_it_has_died_away():
    decisions = [Decision(min(i, 40) / 20, 1.0 if i < 40 else 0.0, "", 0, 0, 0) for i in range(160)]
    orchestra = np.full((10 * RATE, 2), 0.1)
    sound = render(decisions, np.zeros((10 * RATE, 2)), orchestra)
    assert abs(sound[RATE]).max() > 0.09 and 0.04 < abs(sound[4 * RATE]).max() < 0.06 and abs(sound[round(6.2 * RATE) :]).max() < 1e-6
