"""Lets the orchestra of one recording accompany a soloist from another, exactly as it would go live,
and writes the result to data/rendered/. Without --alignment nothing is known about how good it is."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from tracker.data import RATE, ROOT
from tracker import generations
from tracker.live import FOLLOWING, LEADING, Decision, Score, follow_sound, load_score, read_mono
from tracker.separate import RATE as SOUND_RATE
from tracker.separate import read_stereo, resample, write
from tracker.stretch import HOP, stretch
from tracker.tuning import difference, tuning_of

FADE = 0.25
HOLD, SWELL = 4.0, 1.5
"""Seconds in which a held note dies away, and in which it comes back from silence. As in Duet.kt."""
JUMP = 1.0


def volumes(decisions: list[Decision]) -> np.ndarray:
    """Like the app: while the orchestra waits, the note it holds slowly dies away, and it comes back gently."""
    volume, held, before, result = 0.0, False, None, []
    for decision in decisions:
        playing = decision.speed > 0.1
        if not playing and volume > 0:
            held = True
        jumped = before is not None and abs(decision.position - before) > JUMP
        if playing and volume == 1 or decision.state == LEADING or jumped:
            held = False
        before = decision.position
        change = 1 / (SWELL if held else FADE) if playing else -1 / HOLD
        volume = min(max(volume + change / RATE, 0.0), 1.0)
        result.append(volume)
    return np.array(result)


def render(decisions: list[Decision], solo: np.ndarray, orchestra: np.ndarray, cents: float = 0.0) -> np.ndarray:
    """The soloist together with the orchestra, raised by [cents], in stereo."""
    ratio = 2 ** (-cents / 1200)
    orchestra = resample(orchestra, ratio) if cents else orchestra
    # A decision is about the moment at which its block of sound ends.
    times = (np.arange(len(decisions)) + 1) / RATE
    moments = np.arange(0, times[-1], HOP / SOUND_RATE)
    where = np.interp(moments, times, [d.position for d in decisions]) * SOUND_RATE * ratio
    played = stretch(orchestra, where)
    loud = np.interp(np.arange(len(played)) / SOUND_RATE, times, volumes(decisions))
    length = min(len(solo), len(played))
    return solo[:length] + played[:length] * loud[:length, None]


def truth_at(times: np.ndarray, path: np.ndarray, gap: float = 3.0) -> np.ndarray:
    """The place in the recording at [times] of the solo; nan where the [path] has a gap, as in different cadenzas."""
    truth = np.interp(times, path[:, 1], path[:, 0], left=np.nan, right=np.nan)
    for i in np.flatnonzero((np.diff(path, axis=0) > gap).any(axis=1)):
        truth[(times > path[i, 1]) & (times < path[i + 1, 1])] = np.nan
    return truth


def judge(decisions: list[Decision], score: Score, truth: np.ndarray) -> str:
    """[truth]: the right place in the recording for every decision, in seconds, or nan where there is none."""
    known = ~np.isnan(truth)
    decisions, truth = [d for d, k in zip(decisions, known) if k], truth[known]
    position = np.array([d.position for d in decisions])
    following = np.array([d.state == FOLLOWING for d in decisions])
    rests = score.resting.numpy()[np.clip((truth * RATE).astype(int), 0, len(score) - 1)]
    lines = []
    for name, where in (("piano plays", ~rests), ("piano rests", rests)):
        ahead = (position - truth)[where]
        if len(ahead):
            error = np.abs(ahead)
            lines.append(f"{name:12} {where.mean():4.0%} of the time: off by {np.median(error):.2f} s, within 0.1 s {(error < 0.1).mean():.0%}, "
                         f"0.3 s {(error < 0.3).mean():.0%}, 1 s {(error < 1).mean():.0%}; "
                         f"early {(ahead > 0.3).mean():.0%}, late {(ahead < -0.3).mean():.0%}; following {following[where].mean():.0%}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solo", type=Path, help="sound of the soloist")
    parser.add_argument("concert", type=Path, help="folder with the separated recording that accompanies")
    parser.add_argument("--start", type=float, default=0.0, help="where the soloist begins, in seconds of the recording")
    parser.add_argument("--threshold", type=float, help="softer sound is silence, in decibels; found out if left out")
    parser.add_argument("--alignment", type=Path, help="seconds of the recording and of the solo that belong together")
    parser.add_argument("--swap", action="store_true", help="the columns of the alignment are the other way around")
    parser.add_argument("--keep-tuning", action="store_true", help="do not tune the orchestra to the soloist")
    parser.add_argument("--name", required=True)
    parser.add_argument("--threads", type=int, default=2)
    options = parser.parse_args()
    torch.set_num_threads(options.threads)
    model = generations.load()
    score = load_score(options.concert, model)
    print("The piano rests at", ", ".join(f"{a:.0f}-{b:.0f}" for a, b in score.rests()))
    print("Cadenzas:", ", ".join(f"{a / RATE:.0f}-{b / RATE:.0f}" for a, b in score.cadenzas) or "none")
    live = read_mono(options.solo)
    tuning = tuning_of(live).cents
    cents = 0.0 if options.keep_tuning else difference(tuning, score.tuning)
    print(f"Tuning: soloist {tuning:+.0f} cents, recording {score.tuning:+.0f}; the orchestra is changed by {cents:+.0f}")
    decisions = follow_sound(score, model, live, options.start, options.threshold, tuning)
    print("Steps:", dict(Counter(d.state for d in decisions)))
    if options.alignment:
        path = np.loadtxt(options.alignment)[:, ::-1 if options.swap else 1]
        print(judge(decisions, score, truth_at((np.arange(len(decisions)) + 1) / RATE, path)))
    log = ROOT / "data" / "rendered" / "concertos" / f"{options.name}.txt"
    log.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(log, [[(i + 1) / RATE, d.position, d.soloist, d.speed, ("leading", "following", "waiting").index(d.state), d.alike, d.level]
                     for i, d in enumerate(decisions)], "%.3f", header="time, orchestra, soloist, speed, state, alike, level")
    sound = render(decisions, read_stereo(options.solo), read_stereo(options.concert / "orchestra.wav"), cents)
    write(log.with_suffix(".wav"), sound / max(1.0, np.abs(sound).max() / 0.98))
    print(f"Saved {log.with_suffix('.wav')}")


if __name__ == "__main__":
    main()
