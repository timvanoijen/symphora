import numpy as np
import torch

from tracker import sessions
from tracker.kinds.place_speed import PlaceSpeed
from tracker.live import STEP_SAMPLES, Performance, Score, obey
from tests.test_live import blocks, melody, silence


def record(folder, blocks_of_sound, performance, commands=()):
    begin = {"start": 0.0, "threshold": -50.0, "tuning": None}
    recorder = sessions.Recorder(folder, "small", "none", begin)
    decisions = []
    for i, block in enumerate(blocks_of_sound):
        for command in dict(commands).get(i, []):
            obey(performance, command)
            recorder.command(command)
        data = (block.numpy() * 32767).astype("<i2")
        decisions.append(performance.play(torch.from_numpy(data.astype(np.float32) / 32768)))
        recorder.heard(data.tobytes(), vars(decisions[-1]))
    return recorder, decisions


def test_a_session_can_be_played_again_exactly(tmp_path):
    torch.manual_seed(0)
    model = PlaceSpeed().eval()
    score = Score(torch.cat([melody(8), silence(3)]), model)
    # Not closed: the app may be closed at any moment.
    recorder, decisions = record(tmp_path, blocks(melody(6)), Performance(score, model, 0.0, -50.0), {40: [{"threshold": -40.0}], 100: [{"cue": True}]}.items())
    [session] = sessions.sessions(tmp_path)
    with open(session / "session.jsonl", "a") as log:
        log.write('{"block": 120, "posi')
    begin, commands, before, sound = sessions.read(session)
    assert begin["concert"] == "small" and commands == {40: [{"threshold": -40.0}], 100: [{"cue": True}]}
    assert sound.shape == (120, STEP_SAMPLES) and before == decisions
    assert sessions.replay(session, score, model) == decisions
    assert sessions.story(before)
    recorder.close()


def test_only_the_last_sessions_are_kept_and_short_ones_do_not_count(tmp_path):
    (tmp_path / "my own notes").mkdir()
    for i in range(8):
        path = tmp_path / f"2026-01-0{i + 1}-120000"
        path.mkdir()
        (path / "session.jsonl").write_text("{}")
        (path / "solo.wav").write_bytes(bytes(44 + 2 * 44100 * (1 if i == 7 else 6)))
    recorder = sessions.Recorder(tmp_path, "small", "none", {"start": 0.0})
    recorder.close()
    found = [path.name for path in sessions.sessions(tmp_path)]
    assert found[:4] == [f"2026-01-0{i}-120000" for i in (4, 5, 6, 7)] and len(found) == sessions.KEPT
    assert (tmp_path / "my own notes").exists()


def test_playing_goes_on_when_nothing_can_be_written(tmp_path):
    blocked = tmp_path / "sessions"
    blocked.write_text("a file, not a folder")
    recorder = sessions.Recorder(blocked, "small", "none", {"start": 0.0})
    recorder.command({"cue": True})
    recorder.heard(bytes(10), {})
    assert recorder.report({}) == {"reported": False}


def test_a_reported_session_is_kept_until_it_is_handled(tmp_path, monkeypatch):
    begin = {"start": 0.0}
    recorder = sessions.Recorder(tmp_path, "small", "none", begin)
    assert recorder.report({"playhead": 12.5})["number"] == 0
    stored = recorder.report({"playhead": 14.0})
    assert stored["reported"] and stored["number"] == 1
    recorder.close()
    [session] = sessions.sessions(tmp_path)
    assert stored["session"] == session.name
    (session / "notes.jsonl").write_text('{"report": 1, "note": "Te laat, café"}\n', encoding="utf8")
    assert sessions.reports(session) == [{"second": 0.0, "playhead": 12.5}, {"second": 0.0, "playhead": 14.0, "note": "Te laat, café"}]
    # It is very short, but still it stays.
    sessions.tidy(tmp_path, 0)
    assert session.exists()
    monkeypatch.setattr("sys.argv", ["sessions", session.name, "--handled", "--folder", str(tmp_path)])
    sessions.main()
    assert sessions.reports(session) == []
    sessions.tidy(tmp_path, 0)
    assert not session.exists()
