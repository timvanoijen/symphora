import dataclasses

import numpy as np
import pytest
import torch

from tracker import dtw
from tracker.data import NOTES, PIANO, RATE
from tracker.evaluate import LEARNED_COSTS
from tracker.features import FINE_RATE, Ear, features
from tracker.live import FOLLOWING, LEADING, SOUND_RATE, STEP_SAMPLES, WAITING, Conductor, Follower, Heard, Performance, Score, without_short
from tracker.kinds.dtw_tempo import DtwTempo
from tracker.kinds.place_speed import PlaceSpeed
from tracker.kinds.soft_dtw import SoftDtw
from tracker.kinds.soft_path import SoftPath
from tracker.model import Comparing
from tracker.tempo import Tempo, clues


def melody(seconds: float, seed: int = 0, speed: float = 1.0) -> torch.Tensor:
    """A random tune with four fading notes per second."""
    random = np.random.default_rng(seed)
    sound = np.zeros(int(seconds * SOUND_RATE))
    for i in range(int(seconds * 4 * speed)):
        start = int(i / 4 / speed * SOUND_RATE)
        time = np.arange(min(SOUND_RATE // 2, len(sound) - start)) / SOUND_RATE
        pitch = 440 * 2 ** ((random.integers(40, 84) - 69) / 12)
        sound[start : start + len(time)] += 0.2 * np.sin(2 * np.pi * pitch * time) * np.exp(-6 * time)
    return torch.from_numpy(sound).float()


def silence(seconds: float) -> torch.Tensor:
    return torch.zeros(int(seconds * SOUND_RATE))


def blocks(sound: torch.Tensor) -> torch.Tensor:
    return sound[: len(sound) // STEP_SAMPLES * STEP_SAMPLES].reshape(-1, STEP_SAMPLES)


@pytest.fixture(scope="module")
def dtw_tempo():
    torch.manual_seed(0)
    return DtwTempo(Comparing().eval(), Tempo().eval())


@pytest.fixture(scope="module", params=["dtw-tempo", "soft-dtw", "place-speed"])
def model(request):
    """Every kind of model, untrained."""
    torch.manual_seed(0)
    return {
        "dtw-tempo": lambda: DtwTempo(Comparing().eval(), Tempo().eval()),
        "soft-dtw": lambda: SoftDtw(SoftPath().eval(), Tempo().eval()),
        "place-speed": lambda: PlaceSpeed().eval(),
    }[request.param]()


def perform(score, model, live, start=0.0):
    follower, conductor = Follower(score, model, start * RATE), Conductor(score, start * RATE)
    return [conductor.decide(follower.hear(block)) for block in blocks(live)]


def test_sound_in_blocks_gives_the_same_features():
    sound = melody(3)
    ear = Ear(SOUND_RATE)
    found = torch.cat([ear.hear(block) for block in blocks(sound)], dim=1)
    # The first of all features is that of no sound at all.
    assert torch.allclose(found, features(sound, SOUND_RATE)[:, 1:], atol=1e-4)


def test_live_following_equals_following_afterwards(dtw_tempo):
    model = dtw_tempo
    reference, live = melody(20), melody(16, speed=1.25)
    score = Score(reference, model)
    assert not score.resting[:380].any()
    follower = Follower(score, model, 0, threshold=-50.0)
    seen, places = [], []
    clues_of = follower.following.clues
    follower.following.clues = lambda: seen.append(clues_of()) or seen[-1]
    for block in blocks(live):
        follower.hear(block)
        places.append(follower.following.place)
    sound = features(live, SOUND_RATE)[:, FINE_RATE // RATE :: FINE_RATE // RATE, PIANO : PIANO + NOTES].permute(1, 0, 2)
    with torch.no_grad():
        prints = model.tracker.encode(sound[None])
    positions = dtw.follow(prints, score.known.prints[None], torch.tensor([0.0]), LEARNED_COSTS)[0]
    # Afterwards, the first step does not move yet.
    assert torch.allclose(torch.tensor(places)[10:], positions[10:], atol=0.05)
    whole = clues(sound, score.sound, prints[0], score.known.prints, positions)
    # From when the memory of four seconds is filled.
    wrong = (torch.cat(seen)[100:] - whole[100:]).abs() > 0.02
    # A place that lies exactly between two steps may be rounded either way.
    assert wrong.float().mean() < 1e-3


def test_short_silences_are_no_rests():
    flags = np.array([1, 1, 0, 1, 0, 0, 1, 1, 1], bool)
    assert without_short(flags, 2).tolist() == [True, True, False, False, False, False, True, True, True]


def test_the_rests_of_the_piano_are_found(model):
    score = Score(torch.cat([silence(5), melody(5), silence(4), melody(3)]), model)
    (a, b), (c, d) = score.rests()
    assert a == 0 and abs(b - 5) <= 0.1 and abs(c - 10) < 0.7 and abs(d - 14) <= 0.1


@pytest.mark.parametrize("wait", [2.0, 5.0, 9.0])
def test_the_orchestra_leads_in_a_rest_and_meets_an_early_or_late_entry(model, wait):
    tune = melody(8)
    score = Score(torch.cat([silence(5), tune]), model)
    done = perform(score, model, torch.cat([silence(wait), tune]))
    assert done[RATE].state == LEADING and done[RATE].speed > 0.9
    if wait > 6:
        # Nobody came in: the orchestra stands still just after the expected entry.
        before = done[int(wait * RATE) - 5]
        assert before.state == WAITING and before.speed == 0 and 5 <= before.position < 5.7
    after = done[int((wait + 4) * RATE)]
    assert after.state == FOLLOWING and abs(after.position - 9) < 0.3


def test_the_orchestra_waits_for_a_soloist_who_stops(model):
    tune = melody(12)
    score = Score(tune, model)
    middle = 6 * SOUND_RATE
    done = perform(score, model, torch.cat([tune[:middle], silence(6), tune[middle:]]))
    stopped = done[int(11.5 * RATE)]
    assert stopped.state == WAITING and stopped.speed == 0 and stopped.position < 8
    assert abs(done[int(16 * RATE)].position - 10) < 0.3


def held(piano: torch.Tensor, seconds: float, loud: float = 0.03) -> torch.Tensor:
    """[piano] with its last moments sounding on, never silent."""
    time = torch.arange(int(seconds * SOUND_RATE)) / SOUND_RATE
    return torch.cat([piano, loud * torch.sin(2 * np.pi * 220 * time)])


@pytest.mark.parametrize("cadenza", [False, True])
def test_the_orchestra_does_not_wait_for_the_last_note_to_die_away(model, cadenza):
    tune = melody(18)
    piano = torch.cat([silence(2), tune, silence(8), melody(4, seed=3)])
    hum = 0.1 * torch.sin(2 * np.pi * 110 * torch.arange(len(piano)) / SOUND_RATE)
    hum[2 * SOUND_RATE : 20 * SOUND_RATE] *= 0.0 if cadenza else 1.0
    score = Score(piano, model, hum)
    assert bool(score.cadenzas) == cadenza
    performance = Performance(score, model, 0.0)
    live = torch.cat([held(torch.cat([silence(2), tune]), 8), melody(4, seed=3)])
    done = [performance.play(block) for block in blocks(live)]
    resting = done[25 * RATE]
    assert resting.state == LEADING and 23.5 < resting.position < 25.5
    after = done[int(31 * RATE)]
    assert after.state == FOLLOWING and abs(after.position - 31) < 0.5


@pytest.mark.parametrize("cadenza", [False, True])
def test_the_orchestra_does_not_wait_when_the_last_note_is_released_early(model, cadenza):
    """In the recording it sounds for four seconds, and the soloist lets go after one and a half."""
    tune = melody(18)
    last = 0.1 * torch.sin(2 * np.pi * 220 * torch.arange(4 * SOUND_RATE) / SOUND_RATE)
    piano = torch.cat([silence(2), tune, last, silence(6), melody(4, seed=3)])
    hum = 0.1 * torch.sin(2 * np.pi * 110 * torch.arange(len(piano)) / SOUND_RATE)
    hum[2 * SOUND_RATE : 24 * SOUND_RATE] *= 0.0 if cadenza else 1.0
    score = Score(piano, model, hum)
    assert bool(score.cadenzas) == cadenza
    performance = Performance(score, model, 0.0)
    live = torch.cat([silence(2), tune, last[: 3 * SOUND_RATE // 2], silence(6)])
    done = [performance.play(block) for block in blocks(live)]
    assert done[-1].state == LEADING and 25.5 < done[-1].position < 28.5


def test_a_long_note_in_the_middle_is_waited_for(model):
    tune = melody(12)
    score = Score(torch.cat([tune, silence(4)]), model)
    performance = Performance(score, model, 0.0)
    done = [performance.play(block) for block in blocks(held(tune[: 6 * SOUND_RATE], 5))]
    assert not any(decision.state == LEADING for decision in done[RATE:])


def test_at_the_start_the_orchestra_waits_for_the_soloist(model):
    tune = melody(10)
    done = perform(Score(tune, model), model, torch.cat([silence(3), tune[3 * SOUND_RATE :]]), start=3.0)
    assert done[50].state == WAITING and done[50].position == 3
    assert abs(done[-1].position - 10) < 0.4


def test_a_large_error_is_jumped_over(model):
    score = Score(melody(30), model)
    conductor = Conductor(score, 0)
    for _ in range(12):
        decision = conductor.decide(Heard(200.0, 1.0, True, 100, 1.0, -20.0))
    assert abs(decision.position * RATE - 200) < 5


def test_after_a_cadenza_of_their_own_the_orchestra_comes_in(model):
    """The recording has a cadenza of 18 seconds; this soloist plays something else of 25 seconds."""
    hum = 0.1 * torch.sin(2 * np.pi * 220 * torch.arange(5 * SOUND_RATE) / SOUND_RATE)
    piano = torch.cat([melody(3), silence(2), melody(18), silence(6)])
    orchestra = torch.cat([hum, silence(18), hum, silence(1)])
    score = Score(piano, model, orchestra)
    [(a, b)] = score.cadenzas
    assert abs(a / RATE - 5) < 0.3 and abs(b / RATE - 23) < 0.3
    performance = Performance(score, model, 0.0)
    # Untrained fingerprints find everything alike.
    performance.likeness = 0.0
    hear = performance.follower.hear
    performance.follower.hear = lambda block: dataclasses.replace(hear(block), alike=0.2)
    live = torch.cat([melody(3), silence(2), melody(25, seed=5), silence(3)])
    done = [performance.play(block) for block in blocks(live)]
    assert not any(d.state == LEADING for d in done[7 * RATE : 29 * RATE])
    assert done[-1].state == LEADING and 23 <= done[-1].position < 26


def test_the_orchestra_can_be_cued_by_hand(model):
    score = Score(torch.cat([melody(20), silence(5)]), model)
    performance = Performance(score, model, 0.0)
    for block in blocks(melody(4)):
        performance.play(block)
    performance.cue()
    decision = performance.play(silence(0.05))
    assert decision.state == LEADING and abs(decision.position - 20) < 0.7


def test_notes_that_are_too_soft_are_reported(model):
    tune = melody(8)
    performance = Performance(Score(tune, model), model, 0.0)
    done = [performance.play(block) for block in blocks(torch.cat([silence(1), tune * 0.002]))]
    assert done[-1].state == WAITING and done[-1].faint and not done[10].faint
