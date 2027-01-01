"""Lets the reference recording play along with a live one, and writes both to a stereo file:
the live pianist left, the reference, played by the controller, right."""

import argparse
import wave
from pathlib import Path

import numpy as np
import torch

from tracker import generations
from tracker.controller import conduct
from tracker.data import ANNOTATED, RATE, ROOT, Pair, load_piece
from tracker.evaluate import LEAD, concert
from tracker.features import read_wav

GRAIN = 2048
HOP = GRAIN // 2
SEARCH = 600


def play(sound: np.ndarray, where: np.ndarray) -> np.ndarray:
    """[sound] with sample where[i] heard at moment i * HOP, at unchanged pitch (WSOLA).

    [sound] may have channels in its second dimension; they are shifted together."""
    channels = sound.reshape(len(sound), -1)
    window = np.hanning(GRAIN + 1)[:-1]
    padded = np.pad(channels, ((GRAIN + SEARCH, 2 * GRAIN + SEARCH), (0, 0)))
    mono = padded.sum(axis=1)
    result = np.zeros((len(where) * HOP + GRAIN, channels.shape[1]))
    follows = None
    for i, place in enumerate(where):
        start = int(np.clip(place, 0, len(sound))) + SEARCH + GRAIN - HOP
        if follows is not None:
            around = mono[start - SEARCH : start + SEARCH + GRAIN]
            if len(around) == GRAIN + 2 * SEARCH:
                # The shift at which this grain continues the previous one best.
                spectrum = np.fft.rfft(around, 8192) * np.conj(np.fft.rfft(follows, 8192))
                match = np.fft.irfft(spectrum)[: 2 * SEARCH + 1]
                energy = np.cumsum(np.concatenate([[0], around**2]))
                match = match / np.sqrt(energy[GRAIN:] - energy[:-GRAIN] + 1e-6)
                start += int(match.argmax()) - SEARCH
        grain = padded[start : start + GRAIN]
        if len(grain) < GRAIN:
            break
        result[i * HOP : i * HOP + GRAIN] += grain * window[:, None]
        follows = mono[start + HOP : start + HOP + GRAIN]
        if len(follows) < GRAIN:
            break
    return result[HOP:].reshape((-1,) + sound.shape[1:])


def write(path: Path, left: np.ndarray, right: np.ndarray, rate: int):
    length = min(len(left), len(right))
    both = np.stack([side[:length] / (np.abs(side[:length]).max() + 1e-9) * 0.8 for side in (left, right)], axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as file:
        file.setnchannels(2)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes((both * 32767).astype("<i2").tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("piece")
    parser.add_argument("generation", nargs="?", help="the current one, if none is given")
    parser.add_argument("--live", required=True, help="part of the id of the recording to follow")
    parser.add_argument("--reference", required=True, help="part of the id of the recording that plays along")
    options = parser.parse_args()
    name = options.generation or generations.current()
    recordings = load_piece(options.piece)
    live, reference = (next(r for r in recordings if name in r.id) for name in (options.live, options.reference))
    pair = Pair(live, reference)
    model = generations.load(name)
    heard, known, truth, _ = concert(pair, model.finer)
    positions, speeds = model.follow(heard[0], known[0], truth[0])
    orchestra, _ = conduct(positions[None], speeds[None], model.control)

    folder = ANNOTATED / options.piece
    left, rate = read_wav(folder / f"{live.id}.wav")
    right, other_rate = read_wav(folder / f"{reference.id}.wav")
    assert rate == other_rate
    left = left.numpy()[int(pair.x[0] * rate) :]
    seconds = (orchestra[0].numpy() - LEAD) / RATE + pair.y[0]
    moments = np.arange(0, len(seconds) / RATE, HOP / rate)
    where = np.interp(moments, np.arange(len(seconds)) / RATE, seconds) * rate
    path = ROOT / "data" / "rendered" / options.piece / f"{live.id[:14]} followed by {reference.id[:14]} ({name}).wav"
    write(path, left, play(right.numpy(), where), rate)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
