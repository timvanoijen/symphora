"""Splits a recording in which the orchestra is played on a second piano.

The two sound alike, so [separate] cannot tell them apart. But another recording of the same piece
that is already split shows, for every moment, which notes belong to the soloist and which to the
orchestra. Both recordings are aligned, and each note goes to the part that plays it there. Notes that
both play at once are shared, so this is much less clean than a real separation.

The rests of the soloist are copied from the other recording as well. Following the result in that
same other recording is therefore easier than following a real soloist."""

import argparse
from pathlib import Path

import numpy as np
import torch

from tracker.features import BINS, FINE_RATE, LOWEST_NOTE, features, magnitudes
from tracker.separate import RATE, read_stereo, write

ALIGN_RATE = 10
SIZE, HOP = 4096, 1024


def fingerprint(sound: np.ndarray) -> np.ndarray:
    """Ten times per second, the notes and the notes without their octave."""
    loud, struck = features(torch.from_numpy(sound.mean(axis=1)), RATE)
    each = FINE_RATE // ALIGN_RATE
    notes = (loud + 2 * struck)[: loud.shape[0] // each * each].reshape(-1, each, BINS).mean(dim=1)
    names = torch.stack([notes[:, i::12].sum(dim=1) for i in range(12)], dim=1)
    unit = lambda x: torch.nn.functional.normalize(x, dim=1)
    return unit(torch.cat([unit(notes), 1.5 * unit(names - names.mean(dim=1, keepdim=True))], dim=1)).numpy()


def align(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Moments in seconds of [a] and [b] that sound the same, as rows of two, from start to end."""
    a, b = fingerprint(a), fingerprint(b)
    cost = 1 - a @ b.T
    steps, places = cost.shape
    moves = np.array([[1, 1], [1, 2], [2, 1]])
    came = np.zeros((steps, places), np.uint8)
    shifted = lambda row, by: np.concatenate([np.full(by, np.inf), row[:-by]])
    # Either may begin with up to six seconds of something else.
    free = 6 * ALIGN_RATE
    first = np.where(np.arange(places) < free, cost[0], np.inf)
    before, last = np.full(places, np.inf), first
    for i in range(1, steps):
        options = np.stack([shifted(last, 1) + 2 * cost[i], shifted(last, 2) + 3 * cost[i], shifted(before, 1) + 3 * cost[i]])
        came[i] = options.argmin(axis=0)
        before, last = last, options.min(axis=0)
        if i < free:
            last[0] = min(last[0], cost[i, 0])
    i, j = steps - 1, places - free + int(last[-free:].argmin())
    path = []
    while i > 0 and j > 0:
        path.append((i, j))
        back = moves[came[i, j]]
        i, j = i - back[0], j - back[1]
    return np.array(path[::-1]) / ALIGN_RATE


def notes_of(part: np.ndarray, times: np.ndarray) -> torch.Tensor:
    """How strong every note of [part] is around [times]: the strongest within 0.1 s, as alignment is not exact."""
    strong = magnitudes(torch.from_numpy(part.mean(axis=1)), RATE)
    strong = torch.nn.functional.max_pool1d(strong.T[None], 21, 1, 10)[0].T
    # The spectra describe the sound of up to a quarter of a second before.
    index = torch.from_numpy(np.round((times + 0.08) * FINE_RATE)).long().clamp(0, len(strong) - 1)
    return strong[index]


def split(mix: np.ndarray, path: np.ndarray, piano: np.ndarray, orchestra: np.ndarray) -> np.ndarray:
    """The soloist in [mix]. [path] tells for its moments (second column) those of the other recording."""
    window = torch.hann_window(SIZE)
    spectrum = torch.stft(torch.from_numpy(mix.T.copy()), SIZE, HOP, window=window, return_complex=True)
    times = np.interp(np.arange(spectrum.shape[2]) * HOP / RATE, path[:, 1], path[:, 0])
    solo, rest = notes_of(piano, times) ** 2, notes_of(orchestra, times) ** 2
    share = solo / (solo + rest + 1e-10)
    # From notes to the frequencies of the spectrum.
    frequency = np.fft.rfftfreq(SIZE, 1 / RATE)
    note = np.clip(69 + 12 * np.log2(np.maximum(frequency, 1) / 440) - LOWEST_NOTE, 0, BINS - 1)
    low = torch.from_numpy(np.minimum(note.astype(int), BINS - 2))
    part = torch.from_numpy(note).float() - low
    mask = share[:, low] * (1 - part) + share[:, low + 1] * part
    # Without this, passages where the soloist rests keep a trace of everything.
    mask = mask * (mask > 0.05)
    return torch.istft(spectrum * mask.T, SIZE, HOP, window=window, length=len(mix)).numpy().T


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("guide", type=Path, help="folder of the other recording, already split")
    parser.add_argument("folder", type=Path)
    options = parser.parse_args()
    options.folder.mkdir(parents=True, exist_ok=True)
    mix, guide = read_stereo(options.recording), read_stereo(options.guide / "mix.wav")
    path = align(guide, mix)
    np.savetxt(options.folder / "alignment.txt", path, "%.1f", header=f"seconds in {options.guide.name}, seconds here")
    solo = split(mix, path, read_stereo(options.guide / "piano.wav"), read_stereo(options.guide / "orchestra.wav"))
    write(options.folder / "mix.wav", mix)
    write(options.folder / "orchestra.wav", mix - solo)
    write(options.folder / "piano.wav", solo)


if __name__ == "__main__":
    main()
