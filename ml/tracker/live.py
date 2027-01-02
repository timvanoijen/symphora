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

from tracker import generations, sessions
from tracker.controller import CHOSEN, FASTEST, MOST_CHANGE, PATIENCE, Settings
from tracker.data import NOTES, PIANO, RATE
from tracker.features import FINE_RATE, Ear, features
from tracker.silence import CLEAR, Silence
from tracker.tuning import CERTAIN, Tuning, difference, tuning_of
from tracker.tuning import SIZE as TUNING_SIZE

SOUND_RATE = 44100
STEP_SAMPLES = SOUND_RATE // RATE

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

ATTACK = 0.3
"""A live note that rises by more than this, on the scale of the features, was struck. Noise stays below 0.2,
and a chord that rings below 0.3."""
FAINT = 3 * RATE
"""For this many steps it is remembered that a note was struck too softly to count."""
CLEAR_ATTACK = 0.4
"""The same in the recording, where traces of the orchestra must not count."""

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

    def __init__(self, piano: torch.Tensor, model, orchestra: torch.Tensor | None = None):
        resting = rests_of(piano, REST)
        steps = len(resting)
        self.tuning = tuning_of(piano, SOUND_RATE).cents
        self.resting = torch.from_numpy(resting)
        finer = model.finer
        found = features(piano, SOUND_RATE)[:, :, PIANO : PIANO + NOTES]
        # As [tracker.data.take]: the tiny extra keeps 0.29 * 100 from becoming frame 28.
        moments = torch.from_numpy(np.floor(np.arange(steps * finer) * FINE_RATE / RATE / finer + 1e-6).astype(np.int64))
        sound = found[:, moments.clamp(max=found.shape[1] - 1)] * (moments < found.shape[1])[:, None]
        sound = (sound.permute(1, 0, 2) * ~self.resting.repeat_interleave(finer)[:, None, None]).float()
        self.sound = sound
        self.known = model.know(sound, self.resting)
        # For every step: where the current or next rest begins, and where the last one ended.
        self.next_rest, self.entry = np.full(steps, steps), np.zeros(steps, int)
        for i in range(steps - 1, -1, -1):
            self.next_rest[i] = i if resting[i] else (self.next_rest[i + 1] if i + 1 < steps else steps)
        for i in range(1, steps):
            self.entry[i] = i if resting[i] else self.entry[i - 1]

        # For every step: when the last note before the next rest is struck, or that rest itself if there is none.
        rises = found[1].amax(dim=1)
        per_step = FINE_RATE // RATE
        rises = torch.nn.functional.pad(rises, (per_step - 1, steps * per_step))[: steps * per_step].reshape(steps, per_step).amax(dim=1)
        struck = (rises > CLEAR_ATTACK).numpy() & ~resting
        self.last_note = self.next_rest.copy()
        for i in range(steps - 2, -1, -1):
            if self.next_rest[i] == self.next_rest[i + 1]:
                self.last_note[i] = self.last_note[i + 1]
            if struck[i] and self.last_note[i] == self.next_rest[i]:
                self.last_note[i] = i
        # Also for the steps after it.
        for i in range(1, steps):
            if self.next_rest[i] == self.next_rest[i - 1]:
                self.last_note[i] = self.last_note[i - 1]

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
    ringing: bool = False
    """The last note before a rest has been struck. It sounds on, or has been released already."""
    faint: bool = False
    """Notes are played, but too softly to count."""


class Follower:
    """Hears the soloist step by step, notices silence, and lets a model of any kind do the following."""

    def __init__(self, score: Score, model, start: float, threshold: float | None = None):
        """[threshold]: softer sound counts as silence, in decibels. Without it, that is found out: see [Silence]."""
        self.score = score
        self.silence = Silence(threshold)
        self.faint = FAINT
        """Steps since a note was struck that was too soft."""
        self.ear = Ear(SOUND_RATE)
        self.silent = REST
        self.since = 0
        self.unstruck = 0
        """Steps since the soloist struck a note."""
        self.ignored: float | None = None
        """While a last note rings on into a rest: the softest it has been. It does not count as playing."""
        self.following = model.begin(score.known, start)

    def expect(self, place: float):
        """The music goes on at [place], whatever was heard before."""
        self.silent = max(self.silent, REST)
        self.following.expect(place)

    def let_ring(self, place: float):
        """The solo is over and the rest at [place] has begun, although the last note still sounds."""
        self.expect(place)
        self.ignored = 0.0

    def hear(self, samples: torch.Tensor) -> Heard:
        """[samples]: the next STEP_SAMPLES samples, mono."""
        following = self.following
        level = float(10 * torch.log10(samples.square().mean() + 1e-10))
        finely = self.ear.hear(samples)[:, :, PIANO : PIANO + NOTES]
        sound = finely[:, -1]
        was_playing = self.silent < REST
        sounds = self.silence.sounds(self.ear.tones[PIANO : PIANO + NOTES], level)
        attack = float(finely[1].max()) > ATTACK
        struck = sounds and attack
        self.faint = 0 if attack and not sounds and self.silence.clear > CLEAR else self.faint + 1
        self.unstruck = 0 if struck else self.unstruck + 1
        if self.ignored is not None:
            self.ignored = min(self.ignored, level)
            # A very soft entry may have no clear attack, but it does grow.
            if struck or sounds and level > self.ignored + 10:
                self.ignored = None
        self.silent = 0 if sounds and self.ignored is None else self.silent + 1
        playing = self.silent < REST
        self.since = self.since + 1 if playing else 0
        following.listen(sound * playing)

        # A soloist who stops in the middle of a passage: stay there.
        here = min(max(round(following.place), 0), len(self.score) - 1)
        stopped = not playing and not self.score.resting[here] \
            and self.score.next_rest[here] - here > 1.5 * RATE and here - self.score.entry[here] > RATE // 2
        if not stopped:
            following.move(playing)
        if playing and not was_playing:
            following.enter()
        if not playing:
            return Heard(following.place, 1.0, False, 0, 0.0, level, self._is_over(following.place), self.faint < FAINT)
        place, speed, alike = following.judge()
        return Heard(place, speed, True, self.since, alike, level, self._is_over(place))

    def _is_over(self, place: float) -> bool:
        """Whether the solo is over: at [place] the last note before the rest has been struck, and no other followed."""
        score, here = self.score, min(max(round(place), 0), len(self.score) - 1)
        # Two steps, as the place is not exact.
        return self.unstruck >= REST and not bool(score.resting[here]) \
            and bool(score.last_note[here] < score.next_rest[here] and place >= score.last_note[here] - 2)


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
    faint: bool = False
    """The soloist seems to play, but too softly to be followed."""


class Conductor:
    """Decides where the orchestra plays and how fast. While following it works like [conduct]."""

    def __init__(self, score: Score, start: float, settings: Settings = CHOSEN["tempo"]):
        self.score, self.settings = score, settings
        self.orchestra = start
        self.speed = 0.0
        self.smooth = 1.0
        self.errors = [0.0] * PATIENCE
        self.far = 0
        self.state = WAITING

    def jump(self, place: float):
        self.orchestra = place
        self.errors, self.far = [0.0] * PATIENCE, 0
        self.speed = max(self.speed, 1.0)
        self.state = LEADING

    def _choose(self, heard: Heard) -> str:
        if heard.ringing:
            return LEADING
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
            # Back to the tempo of the recording gently, unless it was still catching up.
            wanted, most = 1.0, BRAKES if self.speed < 0.5 else MOST_CHANGE if self.speed > 1.3 else MOST_CHANGE / 4
        else:
            wanted, most = 0.0, BRAKES
        change = min(max(wanted - self.speed, -most / RATE), most / RATE)
        self.speed = min(max(self.speed + change, 0.0), FASTEST)
        self.orchestra = min(self.orchestra + self.speed, limit, len(self.score) - 1)
        if self.orchestra == limit:
            self.speed = 0.0
        return Decision(now / RATE, self.speed, state, heard.position / RATE, heard.alike, heard.level, faint=heard.faint)


class Performance:
    """A soloist and an orchestra, from [start] seconds in the recording."""

    def __init__(self, score: Score, model, start: float, threshold: float | None = None, tuning: float | None = None):
        """[tuning]: that of the soloist in cents, if known before."""
        self.score = score
        self.known_tuning = tuning
        self.tuning = Tuning(SOUND_RATE)
        self.unmeasured = []
        self.measured = 0.0
        self.follower = Follower(score, model, start * RATE, threshold)
        self.conductor = Conductor(score, start * RATE, model.control)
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
        if heard.ringing and ends and self.likeness < STRANGE:
            # In a cadenza of their own, a long note says nothing.
            heard.ringing = False
        if heard.ringing:
            # The orchestra goes on, and once it is in the rest it does not matter how long the note sounds.
            ends = []
            rest = self.score.next_rest[min(max(round(heard.position), 0), len(self.score) - 1)]
            if rest < len(self.score) and self.conductor.orchestra >= rest:
                self.follower.let_ring(float(rest))
        decision = self.conductor.decide(heard, ends[0] if ends else len(self.score) - 1)
        if self.known_tuning is not None:
            decision.tuning = difference(self.known_tuning, self.score.tuning)
        return decision

    def _tune(self, samples: torch.Tensor, heard: Heard):
        """Measures the soloist's tuning while they play. It takes a few seconds to be sure."""
        if not heard.playing or heard.level < self.follower.silence.limit:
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


def obey(performance: Performance, command: dict):
    """What the soloist asks for while playing."""
    if "cue" in command:
        performance.cue()
    elif "threshold" in command:
        performance.follower.silence.threshold = command["threshold"]


def read_mono(path: Path) -> torch.Tensor:
    sound, rate = soundfile.read(path, dtype="float32", always_2d=True)
    assert rate == SOUND_RATE, f"{path} has {rate} samples per second"
    return torch.from_numpy(sound.mean(axis=1))


def load_score(concert: Path, model) -> Score:
    """From the folder of a separated recording, or any file in it."""
    concert = concert.parent if concert.is_file() else concert
    return Score(read_mono(concert / "piano.wav"), model, read_mono(concert / "orchestra.wav"))


def follow_sound(score: Score, model, live: torch.Tensor, start: float = 0.0, threshold: float | None = None,
                 tuning: float | None = None) -> list[Decision]:
    """Exactly what would happen live, as fast as the computer can. [start] in seconds."""
    performance = Performance(score, model, start, threshold, tuning)
    blocks = live[: len(live) // STEP_SAMPLES * STEP_SAMPLES].reshape(-1, STEP_SAMPLES)
    return [performance.play(block) for block in blocks]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("concert", type=Path, help="folder with the separated recording that accompanies")
    options = parser.parse_args()
    torch.set_num_threads(2)
    model = generations.load()
    score = load_score(options.concert, model)
    say = lambda message: print(json.dumps(message), flush=True)
    say({"ready": True, "rests": score.rests(), "cadenzas": [(a / RATE, b / RATE) for a, b in score.cadenzas], "tuning": score.tuning})
    source = sys.stdin.buffer
    performance = recorder = None
    # Next to the folder with all concertos, so that tests keep theirs apart.
    folder = options.concert.resolve().parent.parent / "sessions"
    # A block may be preceded by a command: a line of JSON of its own.
    while kind := source.read(1):
        if kind == b"c":
            command = json.loads(source.readline())
            if "start" in command:
                performance = Performance(score, model, command["start"], command["threshold"], command.get("tuning"))
                if recorder:
                    recorder.close()
                recorder = sessions.Recorder(folder, options.concert.name, generations.current(), command)
            elif "report" in command:
                say(recorder.report(command["report"]) if recorder else {"reported": False})
            elif performance:
                obey(performance, command)
                recorder.command(command)
        elif kind == b"s":
            block = source.read(2 * STEP_SAMPLES)
            if len(block) < 2 * STEP_SAMPLES:
                break
            samples = torch.from_numpy(np.frombuffer(block, "<i2").astype(np.float32) / 32768)
            decision = asdict(performance.play(samples))
            say(decision)
            recorder.heard(block, decision)


if __name__ == "__main__":
    main()
