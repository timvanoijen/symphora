"""Makes other "performances" out of a single recording, by changing its tempo and sound at random.

Nobody has to mark anything: where each moment of a variant comes from in the recording is known
exactly, as this program decides it. What it cannot do is play other notes, or the same notes with
another touch. So two variants of one recording are more alike than two pianists.

Put recordings (wav, flac, mp3) in data/training/perturbed/<piece>/. Training makes the variants that it
needs; running this program makes them beforehand, or with --listen writes some to listen to."""

import argparse
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile
import torch

from tracker.data import PERTURBED, ROOT, Recording
from tracker.features import FINE_RATE, features

SOUND_RATE = 44100
VERSION = 1
"""Increase this when variants come out differently, so that old ones are not used any more."""
VARIANTS = 8
"""Of every recording, next to the recording as it is."""
SHORTEST = 60
"""Seconds of music in a recording."""
SOUNDS = (".wav", ".flac", ".mp3", ".ogg")

GRAIN = 2048
HOP = GRAIN // 4
MAP_RATE = 100
"""Points per second of the time map."""
BEFORE_ONSET = 0.04
"""A pause begins and ends this many seconds before the next note, so that nothing of it is heard yet."""


@dataclass
class Timing:
    """Which moment of the recording is heard at each point of the variant, MAP_RATE points per second."""
    source: np.ndarray
    pauses: list[tuple[float, float]]
    """Start and end in seconds of the variant."""

    @property
    def seconds(self) -> float:
        return (len(self.source) - 1) / MAP_RATE

    def at(self, time: np.ndarray) -> np.ndarray:
        return np.interp(time, np.arange(len(self.source)) / MAP_RATE, self.source)


def load_sound(path: Path) -> np.ndarray:
    """Mono, at SOUND_RATE."""
    sound, rate = soundfile.read(path, dtype="float32", always_2d=True)
    sound = sound.mean(axis=1)
    return sound if rate == SOUND_RATE else stretch_samples(sound, SOUND_RATE / rate)


def stretch_samples(sound: np.ndarray, ratio: float) -> np.ndarray:
    """[ratio] times as many samples. Played at the old rate, the sound is slower and lower."""
    places = np.arange(round(len(sound) * ratio)) / ratio
    return np.interp(places, np.arange(len(sound)), sound).astype(np.float32)


def onsets(sound: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Seconds at which notes are clearly struck, and how strongly."""
    hop = SOUND_RATE // 100
    frames = torch.from_numpy(np.pad(sound, 512)).unfold(0, 1024, hop)
    window = torch.hann_window(1024)
    level = torch.cat([torch.fft.rfft(part * window).abs()[:, :200] for part in frames.split(4000)])
    level = torch.log1p(100 * level / (level.quantile(0.999) if len(level) < 50000 else level.max()) + 0.0)
    rise = (level[2:] - level[:-2]).clamp(min=0).mean(dim=1).numpy()
    around = torch.nn.functional.max_pool1d(torch.from_numpy(rise)[None, None], 15, 1, 7)[0, 0].numpy()
    clear = rise > max(rise.mean() + rise.std(), 1e-4)
    index = np.flatnonzero((rise == around) & clear)
    return (index + 1) * hop / SOUND_RATE, rise[index]


def _wander(random: np.random.Generator, count: int, seconds: float, rate: float) -> np.ndarray:
    """Values that drift between about -1 and 1, turning roughly every [seconds]."""
    points = int(count / rate / seconds) + 3
    return np.interp(np.arange(count) / rate / seconds, np.arange(points) - random.random(), random.uniform(-1, 1, points))


def random_timing(random: np.random.Generator, seconds: float, struck: np.ndarray, freedom: float) -> Timing:
    """Another way to play a recording of [seconds] with notes at [struck]. [freedom]: 0 is strict, 1 very free."""
    count = int(seconds * MAP_RATE) + 1
    place = np.arange(count) / MAP_RATE
    # The logarithm of the tempo, at each moment of the recording.
    tempo = np.full(count, random.uniform(-0.2, 0.2))
    tempo += freedom * 0.15 * _wander(random, count, random.uniform(3, 10), MAP_RATE)
    tempo += freedom * 0.15 * _wander(random, count, random.uniform(0.3, 1.0), MAP_RATE)
    for _ in range(random.poisson(freedom * 4 * seconds / 60)):
        # An accelerando or a ritenuto: gradually faster or slower, then back at once.
        slower = random.random() < 0.6
        length, most = (random.uniform(1.5, 6), -random.uniform(0.2, 0.9)) if slower else (random.uniform(3, 12), random.uniform(0.1, 0.45))
        start = random.uniform(0, seconds)
        inside = (place >= start) & (place < start + length)
        tempo[inside] += most * ((place[inside] - start) / length) ** random.uniform(1, 2)
    if len(struck):
        for start in random.choice(struck, random.poisson(freedom * 10 * seconds / 60)):
            # A single note that is held a little longer.
            tempo[(place >= start) & (place < start + random.uniform(0.1, 0.35))] -= random.uniform(0.2, 0.7)
    taken = np.exp(-tempo.clip(-1.4, 0.8)) / MAP_RATE
    if len(struck):
        for start in np.unique(random.choice(struck, random.poisson(freedom * 1.5 * seconds / 60))):
            index = int((start - BEFORE_ONSET) * MAP_RATE)
            if index > 0:
                taken[index] += min(0.25 + random.exponential(0.8), 5)
    heard = np.concatenate([[0], np.cumsum(taken)[:-1]])
    moments = np.arange(int(heard[-1] * MAP_RATE) + 1) / MAP_RATE
    long = np.flatnonzero(np.diff(heard) > 0.2)
    return Timing(np.interp(moments, heard, place), [(heard[i], heard[i + 1]) for i in long])


def play(sound: np.ndarray, where: np.ndarray, struck: np.ndarray) -> np.ndarray:
    """[sound] with sample where[i] in the middle of moment i * HOP, at unchanged pitch.

    A phase vocoder that starts afresh at every note in [struck] (samples), which keeps attacks sharp."""
    padded = torch.from_numpy(np.pad(sound, (GRAIN // 2 + HOP, GRAIN))).float()
    window = torch.hann_window(GRAIN)
    first = torch.from_numpy(np.clip(where, 0, len(sound)).round().astype(np.int64))
    # A new start at the first moment whose grain has reached the note.
    fresh = np.zeros(len(where), bool)
    begins = np.searchsorted(np.maximum.accumulate(where), struck)
    fresh[begins[begins < len(where)]] = True
    fresh[0] = True
    fresh = torch.from_numpy(fresh)
    result = torch.zeros(len(where) * HOP + GRAIN)
    total = torch.zeros(len(where) * HOP + GRAIN)
    phase = torch.zeros(GRAIN // 2 + 1)
    offsets = torch.arange(GRAIN)
    for begin in range(0, len(where), 1000):
        part = first[begin : begin + 1000]
        now = torch.fft.rfft(padded[part[:, None] + HOP + offsets] * window)
        before = torch.fft.rfft(padded[part[:, None] + offsets] * window)
        angle = now.angle()
        moved = torch.cumsum((angle - before.angle()).double(), dim=0)
        # Since the latest new start, or else since the previous part.
        starts = torch.where(fresh[begin : begin + 1000], torch.arange(len(part)), -1).cummax(dim=0).values
        known = starts >= 0
        since = starts.clamp(min=0)
        phases = torch.where(known[:, None], angle[since] + moved - moved[since], phase + moved)
        phase = torch.remainder(phases[-1], 2 * torch.pi)
        grains = torch.fft.irfft(torch.polar(now.abs(), phases.float()), GRAIN) * window
        at = ((begin + torch.arange(len(part))) * HOP)[:, None] + offsets
        result.index_put_((at,), grains, accumulate=True)
        total.index_put_((at,), (window**2).expand(len(part), -1), accumulate=True)
    return (result / total.clamp(min=0.1))[GRAIN // 2 : GRAIN // 2 + len(where) * HOP].numpy()


def filtered(sound: np.ndarray, gain) -> np.ndarray:
    """[gain] gives the factor for an array of frequencies."""
    size = 2 ** int(np.ceil(np.log2(len(sound) + GRAIN)))
    spectrum = torch.fft.rfft(torch.from_numpy(sound).float(), size)
    factor = torch.from_numpy(gain(np.fft.rfftfreq(size, 1 / SOUND_RATE)).astype(np.float32))
    return torch.fft.irfft(spectrum * factor, size)[: len(sound)].numpy()


def fading(timing: Timing, count: int, random: np.random.Generator) -> np.ndarray:
    """The loudness of [count] samples: in a pause the last notes die away."""
    gain = np.ones(count, np.float32)
    for start, end in timing.pauses:
        a, b = int(start * SOUND_RATE), min(int(end * SOUND_RATE), count)
        gain[a:b] = np.exp(-np.arange(max(b - a, 0)) / SOUND_RATE / random.uniform(0.15, 1.5))
        back = gain[b : b + SOUND_RATE // 50]
        if b > a and len(back):
            back[:] = np.linspace(gain[b - 1], 1, len(back))
    return gain


def room(random: np.random.Generator) -> np.ndarray:
    """What a room or hall adds to a short click. The direct sound comes first, so nothing is delayed."""
    length = random.uniform(0.2, 2.2)
    time = np.arange(int(length * SOUND_RATE)) / SOUND_RATE
    echo = np.zeros(len(time))
    # High sounds die away sooner.
    for low, high, share in ((60, 500, 1.0), (500, 2500, 0.8), (2500, 9000, 0.45)):
        noise = filtered(random.normal(size=len(time)).astype(np.float32), lambda f: (f >= low) * (f < high) * 1.0)
        echo += noise / (noise.std() + 1e-9) * np.exp(-6.9 * time / (length * share))
    echo[: int(random.uniform(0.002, 0.03) * SOUND_RATE)] = 0
    echo *= 10 ** (random.uniform(-20, 0) / 20) / np.sqrt((echo**2).sum() + 1e-9)
    echo[0] = 1
    return echo.astype(np.float32)


def recorded(sound: np.ndarray, random: np.random.Generator) -> np.ndarray:
    """As if in another room, with another microphone, and with noise."""
    if random.random() < 0.8:
        click = room(random)
        size = 2 ** int(np.ceil(np.log2(len(sound) + len(click))))
        both = torch.fft.rfft(torch.from_numpy(sound).float(), size) * torch.fft.rfft(torch.from_numpy(click), size)
        sound = torch.fft.irfft(both, size)[: len(sound)].numpy()
    points = np.linspace(np.log(40), np.log(16000), 8)
    colour = random.uniform(-7, 7, len(points))
    lowest, highest = np.exp(random.uniform(np.log(30), np.log(150))), np.exp(random.uniform(np.log(4000), np.log(20000)))

    def microphone(frequency):
        level = np.interp(np.log(np.maximum(frequency, 1)), points, colour)
        return 10 ** (level / 20) / np.sqrt(1 + (lowest / np.maximum(frequency, 1)) ** 4) / np.sqrt(1 + (frequency / highest) ** 4)

    sound = filtered(sound, microphone)
    sound = sound / (np.quantile(np.abs(sound[::50]), 0.995) + 1e-6)
    noise = filtered(random.normal(size=len(sound)).astype(np.float32), lambda f: 1 / np.sqrt(np.maximum(f, 30)))
    sound = sound + noise / (noise.std() + 1e-9) * 10 ** (random.uniform(-75, -35) / 20)
    if random.random() < 0.3:  # Recorded too loud, or squeezed.
        sound = np.tanh(sound * random.uniform(0.7, 2))
    return (sound / (np.abs(sound).max() + 1e-9) * 0.9).astype(np.float32)


def perturbed(sound: np.ndarray, random: np.random.Generator, freedom: float | None = None) -> tuple[np.ndarray, Timing]:
    """Another performance of [sound], and its timing."""
    freedom = random.uniform(0.2, 1) if freedom is None else freedom
    struck, strength = onsets(sound)
    strong = struck[strength >= np.quantile(strength, 0.4)] if len(struck) else struck
    timing = random_timing(random, len(sound) / SOUND_RATE, strong, freedom)
    # Another piano is tuned a little higher or lower.
    ratio = 2 ** (random.uniform(-40, 40) / 1200)
    retuned = stretch_samples(sound, ratio)
    moments = np.arange(int(timing.seconds * SOUND_RATE / HOP)) * HOP / SOUND_RATE
    where = timing.at(moments)
    # Two hands that are not exactly together, and whose balance changes.
    split = np.exp(random.uniform(np.log(200), np.log(600)))
    low = lambda f: 1 / (1 + (f / split) ** 4)
    hands = []
    for gain in (low, lambda f: 1 - low(f)):
        apart = freedom * 0.03 * _wander(random, len(where), random.uniform(0.3, 1.5), SOUND_RATE / HOP)
        loud = 10 ** (4 * _wander(random, len(where), random.uniform(2, 8), SOUND_RATE / HOP) / 20)
        played = play(filtered(retuned, gain), (where + apart) * ratio * SOUND_RATE, (struck - 0.01) * ratio * SOUND_RATE)
        hands.append(played * np.repeat(loud, HOP))
    both = hands[0] + hands[1]
    both *= np.repeat(10 ** (6 * _wander(random, len(where), random.uniform(5, 20), SOUND_RATE / HOP) / 20), HOP)
    return recorded((both * fading(timing, len(both), random)).astype(np.float32), random), timing


def sources(piece: str) -> list[Path]:
    return sorted(path for path in (PERTURBED / piece).glob("*") if path.suffix.lower() in SOUNDS)


def _seed(piece: str, recording: str, number: int) -> list[int]:
    return [VERSION, zlib.crc32(f"{piece}/{recording}".encode()), number]


def variant_path(piece: str, path: Path, number: int) -> Path:
    return ROOT / "data" / "features" / "variants" / piece / f"{path.stem}-v{VERSION}-{number}.pt"


def make_variant(piece: str, path: Path, number: int) -> Path:
    """Stored as features, as the sound takes ten times the space. Number 0 is the recording as it is."""
    target = variant_path(piece, path, number)
    newest = max(path.stat().st_mtime, Path(__file__).with_name("features.py").stat().st_mtime)
    if target.exists() and target.stat().st_mtime > newest:
        return target
    torch.set_num_threads(2)
    sound = load_sound(path)
    struck = onsets(sound)[0]
    if len(struck) == 0 or struck[-1] - struck[0] < SHORTEST:
        raise ValueError(f"{path} has less than {SHORTEST} seconds of music, which is too short to train on")
    if number:
        made, timing = perturbed(sound, np.random.default_rng(_seed(piece, path.stem, number)))
    else:
        made, timing = sound, Timing(np.arange(int(len(sound) / SOUND_RATE * MAP_RATE) + 1) / MAP_RATE, [])
    target.parent.mkdir(parents=True, exist_ok=True)
    unfinished = target.with_suffix(".new")
    torch.save({
        "features": features(torch.from_numpy(made), SOUND_RATE).half(), "source": torch.from_numpy(timing.source),
        # Before the first note and after the last there is nothing to learn.
        "music": (float(struck[0]), float(struck[-1])),
    }, unfinished)
    unfinished.replace(target)
    return target


@dataclass
class Variant(Recording):
    source: np.ndarray = None
    """The moment of the recording that is heard at each point, MAP_RATE points per second."""
    music: tuple[float, float] = (0, 0)
    """First and last note, in seconds of the recording."""


def load_variant(piece: str, path: Path, number: int) -> Variant:
    # Not read into memory until used, and then shared between programs.
    saved = torch.load(variant_path(piece, path, number), mmap=True)
    return Variant(f"{path.stem}#{number}", saved["features"], {}, [], saved["source"].numpy(), saved["music"])


def make_all(piece: str, count: int = VARIANTS, workers: int = 3):
    """Makes the variants of a piece that do not exist yet."""
    jobs = [(piece, path, number) for path in sources(piece) for number in range(count + 1)]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(make_variant, *zip(*jobs)))


def load_variants(piece: str, count: int = VARIANTS) -> list[list[Variant]]:
    """Per recording of a piece: itself and [count] variants."""
    return [[load_variant(piece, path, number) for number in range(count + 1)] for path in sources(piece)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("piece", nargs="*", help="all, if none is given")
    parser.add_argument("--variants", type=int, default=VARIANTS)
    parser.add_argument("--listen", type=int, default=0, help="write this many variants of each recording as sound instead")
    options = parser.parse_args()
    for piece in options.piece or sorted(folder.name for folder in PERTURBED.iterdir() if folder.is_dir()):
        if not options.listen:
            make_all(piece, options.variants)
            print(f"{piece}: {options.variants} variants of each of {len(sources(piece))} recordings", flush=True)
            continue
        for path in sources(piece):
            for number in range(1, options.listen + 1):
                sound, _ = perturbed(load_sound(path), np.random.default_rng(_seed(piece, path.stem, number)))
                target = ROOT / "data" / "rendered" / "variants" / piece / f"{path.stem}-{number}.wav"
                target.parent.mkdir(parents=True, exist_ok=True)
                soundfile.write(target, sound, SOUND_RATE, subtype="PCM_16")
                print(f"Saved {target}")


if __name__ == "__main__":
    main()
