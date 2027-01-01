"""Plays a recording at a varying speed, also standing still, without changing its pitch.

A phase vocoder: the sound is taken apart into its partials, and each goes on smoothly however slowly
the music moves. That suits an orchestra, where repeating pieces of the sound, as [tracker.render.play]
does, is heard as a flutter. The app does the same in Sustainer.kt."""

import numpy as np

SIZE = 4096
"""Long enough to tell the partials of a low chord apart."""
HOP = SIZE // 4
ATTACK = 2.0
"""A partial that grows by this factor within a hop is a new note, which starts as it was recorded."""

WINDOW = np.hanning(SIZE + 1)[:-1]


def regions(strength: np.ndarray) -> np.ndarray:
    """For every frequency the peak it belongs to: the nearest one."""
    padded = np.pad(strength, 2, constant_values=-1)
    middle = padded[2:-2]
    peaks = np.flatnonzero((middle > padded[1:-3]) & (middle >= padded[3:-1]) & (middle > padded[:-4]) & (middle >= padded[4:]))
    if not len(peaks):
        return np.arange(len(strength))
    return peaks[np.searchsorted((peaks[1:] + peaks[:-1]) / 2, np.arange(len(strength)))]


def stretch(sound: np.ndarray, where: np.ndarray) -> np.ndarray:
    """[sound] with sample where[i] heard at moment i * HOP. It may have channels in its second dimension."""
    channels = sound.reshape(len(sound), -1)
    margin = SIZE // 2 + HOP
    padded = np.pad(channels, ((margin, margin), (0, 0)))
    result = np.zeros((len(where) * HOP + SIZE, channels.shape[1]))
    spectrum = lambda start: np.fft.rfft(padded[start : start + SIZE] * WINDOW[:, None], axis=0)
    written = None
    for i, place in enumerate(where):
        start = int(np.clip(round(place), 0, len(sound))) + HOP
        now = spectrum(start)
        if written is not None:
            before = spectrum(start - HOP)
            # All channels turn by the same angle, or the orchestra would move around.
            turn = (written * before.conj()).sum(axis=1)
            strength, earlier = np.abs(now).sum(axis=1), np.abs(before).sum(axis=1)
            turn = np.where(strength > ATTACK * earlier, 1, turn / np.maximum(np.abs(turn), 1e-12))
            turn = np.where(turn == 0, 1, turn)
            now = now * turn[regions(strength)][:, None]
        written = now
        result[i * HOP : i * HOP + SIZE] += np.fft.irfft(now, axis=0) * WINDOW[:, None] / 1.5
    return result[SIZE // 2 : SIZE // 2 + len(where) * HOP].reshape((-1,) + sound.shape[1:])
