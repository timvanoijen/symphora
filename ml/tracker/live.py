"""Follows a soloist live and conducts the orchestra: one small block of sound in, one decision out.

The reference is the piano part of the recording with orchestra. Where the piano rests there is
nothing to follow. So DTW also matches silence with silence: while nobody plays, every place in the
rest stays possible, and the first notes after it decide where the soloist is. Meanwhile the
[Conductor] lets the orchestra lead.

Run as a program it serves the desktop app: it reads blocks of STEP_SAMPLES 16-bit samples from
standard input, and answers each of them with a line of JSON."""

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import soundfile
import torch

from tracker.controller import CHOSEN, FASTEST, MOST_CHANGE, PATIENCE
from tracker.data import NOTES, PIANO, RATE, ROOT
from tracker.dtw import FASTEST as FURTHEST
from tracker.evaluate import LEARNED_COSTS, load
from tracker.features import FINE_RATE, Ear, features
from tracker.dtw import speed_of
from tracker.tempo import AFTER, BEFORE, SPANS, _around, _slopes, load_tempo
from tracker.tuning import CERTAIN, Tuning, difference, tuning_of
from tracker.tuning import SIZE as TUNING_SIZE

SOUND_RATE = 44100
STEP_SAMPLES = SOUND_RATE // RATE

TRACKER = ROOT / "data" / "models" / "two-pieces-0.pt"
TEMPO = ROOT / "data" / "models" / "tempo-two-pieces.pt"

REST = RATE
"""Silence of at least this many steps is a rest; shorter ones belong to the playing."""
QUIET = -42.0
"""A part rests where it is this many decibels below its loud passages."""

CADENZA = 15 * RATE
"""A cadenza takes at least this long, from one rest of the piano to the next..."""
ALONE = -20.0
"""...while the orchestra is softer than this for four fifths of the time, compared with its loud passages.
Not simply silent, as separating leaves traces of the piano. The two known cadenzas have -22 and -47, the
other solos of those concertos at most -18."""
STRANGE = 0.55
"""A cadenza that is less like that of the recording than this is another one."""

# What a step costs in DTW when at least one side is silent. Different sounds cost about 1.
SILENT_REFERENCE = 1.0
SILENT_SOLOIST = 0.5
MOVING_IN_REST = 0.01


def loudness(sound: torch.Tensor) -> torch.Tensor:
    """Decibels below full scale of every step: of the STEP_SAMPLES samples before it."""
    blocks = torch.nn.functional.pad(sound, (STEP_SAMPLES, 0))
    blocks = blocks[: len(blocks) // STEP_SAMPLES * STEP_SAMPLES].reshape(-1, STEP_SAMPLES)
    return 10 * torch.log10(blocks.square().mean(dim=1) + 1e-10)


def without_short(flags: np.ndarray, shortest: int) -> np.ndarray:
    """[flags] with every run of True that is shorter than [shortest] turned off."""
    edges = np.flatnonzero(np.diff(np.concatenate([[False], flags, [False]])))
    result = flags.copy()
    for start, end in edges.reshape(-1, 2):
        if end - start < shortest:
            result[start:end] = False
    return result


def rests_of(part: torch.Tensor, shortest: int) -> np.ndarray:
    """At which steps a part is silent, for at least [shortest] steps."""
    level = loudness(part)
    audible = (level > level.quantile(0.95) + QUIET).numpy()
    # A few loud specks in a rest are leaks from the other part, not notes.
    audible = without_short(audible, RATE // 5)
    resting = without_short(~audible, shortest)
    return ~without_short(~resting, RATE // 2)


class Score:
    """What the follower knows about the piano part: its sound, and where it rests."""

    def __init__(self, piano: torch.Tensor, tracker, orchestra: torch.Tensor | None = None):
        resting = rests_of(piano, REST)
        steps = len(resting)
        self.tuning = tuning_of(piano, SOUND_RATE).cents
        self.resting = torch.from_numpy(resting)
        found = features(piano, SOUND_RATE)[:, :: FINE_RATE // RATE, PIANO : PIANO + NOTES]
        found = torch.nn.functional.pad(found, (0, 0, 0, max(0, steps - found.shape[1])))[:, :steps]
        self.sound = (found.permute(1, 0, 2) * ~self.resting[:, None, None]).float()
        with torch.no_grad():
            self.prints = tracker.encode(self.sound[None])[0]
        struck = self.sound[:, 1]
        self.strength = struck.mean(dim=1)
        self.struck = torch.nn.functional.normalize(struck, dim=-1, eps=0.1)
        # For every step: where the current or next rest begins, and where the last one ended.
        self.next_rest, self.entry = np.full(steps, steps), np.zeros(steps, int)
        for i in range(steps - 1, -1, -1):
            self.next_rest[i] = i if resting[i] else (self.next_rest[i + 1] if i + 1 < steps else steps)
        for i in range(1, steps):
            self.entry[i] = i if resting[i] else self.entry[i - 1]

        self.cadenzas = []
        """First and last step of every cadenza."""
        if orchestra is not None:
            level = loudness(orchestra)
            softest = level.quantile(0.95) + ALONE
            for (_, a), (b, _) in zip(self.rests(), self.rests()[1:]):
                a, b = round(a * RATE), round(b * RATE)
                if b - a >= CADENZA and level[a:b].quantile(0.8) < softest:
                    self.cadenzas.append((a, b))

    def __len__(self):
        return len(self.resting)

    def rests(self) -> list[tuple[float, float]]:
        edges = np.flatnonzero(np.diff(np.concatenate([[False], self.resting.numpy(), [False]])))
        return [(float(a) / RATE, float(b) / RATE) for a, b in edges.reshape(-1, 2)]


@dataclass
class Heard:
    position: float
    """Where the soloist is, in reference steps."""
    speed: float
    playing: bool
    """False once the soloist has been silent for the length of a rest."""
    since: int
    """Steps since the soloist started playing."""
    alike: float
    """How much the live sound is like that place, up to 1."""
    level: float
    """Loudness of the live sound in decibels below full scale."""


class Follower:
    """Live DTW with rests, and the tempo model on top of it, one step at a time."""

    def __init__(self, score: Score, tracker, tempo, start: float, threshold: float = -50.0):
        self.score, self.tracker, self.tempo = score, tracker, tempo
        self.threshold = threshold
        """Live sound softer than this many decibels counts as silence."""
        places = torch.arange(len(score))
        self.total = torch.where((places - start).abs() <= 2 * RATE, 0.0, torch.inf)
        easy = score.resting
        self.waiting = torch.where(easy, MOVING_IN_REST, LEARNED_COSTS.waiting)
        self.hurrying = torch.where(easy, MOVING_IN_REST, LEARNED_COSTS.hurrying)
        self.ear = Ear(SOUND_RATE)
        self.lately = torch.zeros(tracker.context, 64)
        self.silent = REST
        self.since = 0
        self.place = start
        self._forget(start)

    def expect(self, place: float):
        """The music goes on at [place], whatever was heard before."""
        places = torch.arange(len(self.score))
        self.total = torch.where((places - place).abs() <= RATE, 0.0, torch.inf)
        self.place = place
        self.silent = max(self.silent, REST)
        self._forget(place)

    def _forget(self, place: float):
        """A fresh start of the tempo at [place], as if everything before went at normal speed."""
        history = SPANS[-1] + 1
        self.positions = place - torch.arange(history, 0, -1).float()
        self.alike = torch.zeros(history, len(self.score))
        self.memory = None

    @torch.no_grad()
    def hear(self, samples: torch.Tensor) -> Heard:
        """[samples]: the next STEP_SAMPLES samples, mono."""
        level = float(10 * torch.log10(samples.square().mean() + 1e-10))
        sound = self.ear.hear(samples)[:, -1, PIANO : PIANO + NOTES]
        audible = level > self.threshold
        was_playing = self.silent < REST
        self.silent = 0 if audible else self.silent + 1
        playing = self.silent < REST
        self.since = self.since + 1 if playing else 0
        sound = sound * playing
        self.lately = torch.cat([self.lately[1:], self.tracker.listen(sound.reshape(1, -1))])
        print_now = torch.nn.functional.normalize(self.tracker.remember(self.lately.T[None])[0, :, 0], dim=0, eps=1e-3)
        alike = self.score.prints @ print_now

        # A soloist who stops in the middle of a passage: stay there.
        here = min(max(round(self.place), 0), len(self.score) - 1)
        stopped = not playing and not self.score.resting[here] \
            and self.score.next_rest[here] - here > 1.5 * RATE and here - self.score.entry[here] > RATE // 2
        if not stopped:
            self._move(alike, playing)
        if playing and not was_playing:
            self._forget(self.place)
        if not playing:
            return Heard(self.place, 1.0, False, 0, 0.0, level)

        self.positions = torch.cat([self.positions[1:], torch.tensor([self.place])])
        self.alike = torch.cat([self.alike[1:], alike[None]])
        correction, log_speed, self.memory = self.tempo(self._clues(sound)[None], self.memory)
        fit = float(alike[min(round(self.place), len(alike) - 1)])
        return Heard(self.place + correction.item() * RATE, float(log_speed.exp()), True, self.since, fit, level)

    def _move(self, alike: torch.Tensor, playing: bool):
        resting = self.score.resting
        if playing:
            cost = torch.where(resting, SILENT_REFERENCE, 1 - alike)
        else:
            cost = torch.where(resting, 0.0, SILENT_SOLOIST)
        best = self.total + self.waiting
        for moved in range(1, FURTHEST + 1):
            before = torch.nn.functional.pad(self.total, (moved, 0), value=torch.inf)[: len(cost)]
            best = torch.minimum(best, before + (moved - 1) * self.hurrying)
        total = best + cost
        self.total = total - total.min()
        # Between steps: weigh the close neighbours of the best place.
        near = self.total.argmin() + torch.arange(-2, 3)
        near = near[(near >= 0) & (near < len(cost))]
        weights = (-5 * self.total[near]).softmax(dim=0)
        self.place = float((weights * near).sum())

    def _clues(self, sound: torch.Tensor) -> torch.Tensor:
        """The last row of [tempo.clues]."""
        positions, now = self.positions, self.positions[-1:]
        moved = (positions[-1:] - positions[-2:-1]).clamp(0, 3) - 1
        path = [moved] + [speed_of(positions[None], s)[0, -1:].clamp(0.2, 5).log() for s in (0.5, 1, 2, 4)]
        struck = sound[1]
        unit = torch.nn.functional.normalize(struck, dim=0, eps=0.1)
        return torch.cat([
            torch.stack(path, -1),
            _around(self.alike[-1:], now, BEFORE, BEFORE),
            struck.mean().reshape(1, 1),
            _around(self.score.strength[None], now, BEFORE, AFTER),
            _around((self.score.struck @ unit)[None], now, BEFORE, BEFORE),
            _slopes(self.alike, positions, first=len(positions) - 1),
        ], dim=1)


SURE_OF_TUNING = 4.0
"""Seconds of playing after which the measured tuning is used."""

LEADING, FOLLOWING, WAITING = "leading", "following", "waiting"
LATE = RATE // 4
"""The orchestra plays on for this long after an expected entry, then waits for it."""
SETTLING = 2 * RATE
"""Just after an entry the tempo is not known yet: it takes this long to trust it fully."""
JUMP = 2.5 * RATE
"""A larger error than this is not caught up with but jumped over..."""
SURE = RATE // 2
"""...once it has lasted this long."""
BRAKES = 6.0
"""How much the speed may change per second when stopping and starting, far more than while following."""


@dataclass
class Decision:
    position: float
    """Where the orchestra should be now, in seconds of the recording."""
    speed: float
    state: str
    soloist: float
    alike: float
    level: float
    tuning: float = 0.0
    """By how many cents to raise the orchestra, to be in tune with the soloist."""


class Conductor:
    """Decides where the orchestra plays and how fast. While following it works like [conduct]."""

    def __init__(self, score: Score, start: float):
        self.score = score
        self.orchestra = start
        self.speed = 0.0
        self.smooth = 1.0
        self.errors = [0.0] * PATIENCE
        self.far = 0
        self.settings = CHOSEN["tempo"]
        self.state = WAITING

    def jump(self, place: float):
        self.orchestra = place
        self.errors, self.far = [0.0] * PATIENCE, 0
        self.speed = max(self.speed, 1.0)
        self.state = LEADING

    def _choose(self, heard: Heard) -> str:
        if heard.playing:
            return FOLLOWING
        here = min(max(int(self.orchestra), 0), len(self.score) - 1)
        if self.score.resting[here]:
            return LEADING
        near_rest = self.score.next_rest[here] - here < 1.5 * RATE
        just_entered = 0 < here - self.score.entry[here] < LATE and self.score.entry[here] > 0
        # A soloist who falls silent just before a rest is done; the orchestra goes on.
        return LEADING if near_rest and self.state != WAITING or just_entered else WAITING

    def decide(self, heard: Heard, limit: float = float("inf")) -> Decision:
        """The orchestra does not go beyond [limit]."""
        now, state = self.orchestra, self._choose(heard)
        if state != self.state:
            self.errors = [0.0] * PATIENCE
            self.far = 0
        changed_from, self.state = self.state, state
        if state == FOLLOWING:
            if changed_from != FOLLOWING:
                self.smooth = 1.0
            error = heard.position - self.orchestra
            self.far = self.far + 1 if abs(error) > JUMP else 0
            if self.far > SURE:
                self.orchestra = heard.position
                self.errors, self.far, error = [0.0] * PATIENCE, 0, 0.0
            self.errors = self.errors[1:] + [error / RATE]
            trust = min(1.0, heard.since / SETTLING)
            speed = 1 + trust * (min(max(heard.speed, 0.2), FASTEST) - 1)
            self.smooth += (speed - self.smooth) / (1 + self.settings.calm * RATE)
            wanted = self.smooth + self.settings.kp * sorted(self.errors)[PATIENCE // 2]
            most = MOST_CHANGE if self.speed > 0.5 else BRAKES
            wanted = max(wanted, 0.2)
        elif state == LEADING:
            wanted, most = 1.0, MOST_CHANGE / 4 if self.speed > 0.5 else BRAKES
        else:
            wanted, most = 0.0, BRAKES
        change = min(max(wanted - self.speed, -most / RATE), most / RATE)
        self.speed = min(max(self.speed + change, 0.0), FASTEST)
        self.orchestra = min(self.orchestra + self.speed, limit, len(self.score) - 1)
        if self.orchestra == limit:
            self.speed = 0.0
        return Decision(now / RATE, self.speed, state, heard.position / RATE, heard.alike, heard.level)


class Performance:
    """A soloist and an orchestra, from [start] seconds in the recording."""

    def __init__(self, score: Score, models, start: float, threshold: float = -50.0, tuning: float | None = None):
        """[tuning]: that of the soloist in cents, if known before."""
        self.score, self.models = score, models
        self.known_tuning = tuning
        self.tuning = Tuning(SOUND_RATE)
        self.unmeasured = []
        self.measured = 0.0
        self.follower = Follower(score, *models, start * RATE, threshold)
        self.conductor = Conductor(score, start * RATE)
        self.likeness = 1.0

    def play(self, samples: torch.Tensor) -> Decision:
        """The next STEP_SAMPLES samples of the soloist."""
        heard = self.follower.hear(samples)
        self._tune(samples, heard)
        if heard.playing:
            # Averaged over about five seconds.
            self.likeness += (heard.alike - self.likeness) / (5 * RATE)
        elif self.likeness < STRANGE:
            # The soloist played a cadenza of their own, and is done.
            here = self.conductor.orchestra
            if any(a - RATE < here <= b for a, b in self.score.cadenzas):
                self.cue()
        # However long a cadenza takes, the orchestra does not come in before its end.
        ends = [b for a, b in self.score.cadenzas if a < self.conductor.orchestra <= b and heard.playing and heard.position <= b]
        decision = self.conductor.decide(heard, ends[0] if ends else len(self.score) - 1)
        if self.known_tuning is not None:
            decision.tuning = difference(self.known_tuning, self.score.tuning)
        return decision

    def _tune(self, samples: torch.Tensor, heard: Heard):
        """Measures the soloist's tuning while they play. It takes a few seconds to be sure."""
        if not heard.playing or heard.level < self.follower.threshold:
            self.unmeasured = []
            return
        self.unmeasured.append(samples)
        if len(self.unmeasured) * STEP_SAMPLES >= TUNING_SIZE:
            self.tuning.add(torch.cat(self.unmeasured)[-TUNING_SIZE:])
            self.measured += len(self.unmeasured) / RATE
            self.unmeasured = []
            if self.measured >= SURE_OF_TUNING and self.tuning.agreement >= CERTAIN:
                self.known_tuning = self.tuning.cents

    def cue(self):
        """The orchestra comes in now: at the end of this cadenza, or else after the current solo."""
        here = min(max(int(self.conductor.orchestra), 0), len(self.score) - 1)
        ends = [b for a, b in self.score.cadenzas if a - RATE < here <= b]
        self.go_to(ends[0] if ends else int(self.score.next_rest[here]))

    def go_to(self, place: float):
        if place >= len(self.score):
            return
        self.follower.expect(place)
        self.conductor.jump(place)
        self.likeness = 1.0


def load_models(tracker: Path = TRACKER, tempo: Path = TEMPO):
    return load(tracker)[0], load_tempo(tempo)


def read_mono(path: Path) -> torch.Tensor:
    sound, rate = soundfile.read(path, dtype="float32", always_2d=True)
    assert rate == SOUND_RATE, f"{path} has {rate} samples per second"
    return torch.from_numpy(sound.mean(axis=1))


def load_score(concert: Path, models) -> Score:
    """From the folder of a separated recording, or any file in it."""
    concert = concert.parent if concert.is_file() else concert
    return Score(read_mono(concert / "piano.wav"), models[0], read_mono(concert / "orchestra.wav"))


def follow_sound(score: Score, models, live: torch.Tensor, start: float = 0.0, threshold: float = -50.0,
                 tuning: float | None = None) -> list[Decision]:
    """Exactly what would happen live, as fast as the computer can. [start] in seconds."""
    performance = Performance(score, models, start, threshold, tuning)
    blocks = live[: len(live) // STEP_SAMPLES * STEP_SAMPLES].reshape(-1, STEP_SAMPLES)
    return [performance.play(block) for block in blocks]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("concert", type=Path, help="folder with the separated recording that accompanies")
    options = parser.parse_args()
    torch.set_num_threads(2)
    models = load_models()
    score = load_score(options.concert, models)
    say = lambda message: print(json.dumps(message), flush=True)
    say({"ready": True, "rests": score.rests(), "cadenzas": [(a / RATE, b / RATE) for a, b in score.cadenzas], "tuning": score.tuning})
    source = sys.stdin.buffer
    performance = None
    # A block may be preceded by a command: a line of JSON of its own.
    while kind := source.read(1):
        if kind == b"c":
            command = json.loads(source.readline())
            if "start" in command:
                performance = Performance(score, models, command["start"], command["threshold"], command.get("tuning"))
            elif "cue" in command:
                performance.cue()
            elif performance:
                performance.follower.threshold = command["threshold"]
        elif kind == b"s":
            block = source.read(2 * STEP_SAMPLES)
            if len(block) < 2 * STEP_SAMPLES:
                break
            samples = torch.from_numpy(np.frombuffer(block, "<i2").astype(np.float32) / 32768)
            say(asdict(performance.play(samples)))


if __name__ == "__main__":
    main()
