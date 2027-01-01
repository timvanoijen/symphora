import argparse
from collections import Counter

import numpy as np
import pytest

from tracker import benchmark, generations, material, perturb, train
from tracker.data import pick


def test_small_lists_are_picked_as_often_as_large_ones():
    random = np.random.default_rng(0)
    picked = Counter(pick([["few"], [["many"] * 100, [lambda: "made"]]], random) for _ in range(4000))
    assert picked["few"] / 4000 == pytest.approx(0.5, abs=0.04)
    assert picked["made"] / 4000 == pytest.approx(0.25, abs=0.04)


@pytest.fixture
def pieces(monkeypatch):
    """Training data that exists in name only."""
    data = {"annotated": {"a", "b", benchmark.PIECES[0]}, "perturbed": {"b", "c", "d"}}
    monkeypatch.setattr(material, "available", data.get)
    monkeypatch.setattr(train, "load_piece", lambda piece: [])
    monkeypatch.setattr(perturb, "sources", lambda piece: [])


def options(**changes) -> argparse.Namespace:
    usual = dict(name="x", kind="dtw-tempo", approach="hybrid", pieces=None, variants=8, updates=600, tempo_updates=250, seed=0, note="")
    return argparse.Namespace(**usual | changes)


def test_each_approach_uses_its_own_pieces_and_never_the_benchmark(pieces):
    assert train.plan(options(approach="annotated"))["pieces"] == ["a", "b"]
    assert train.plan(options(approach="perturbed"))["pieces"] == ["b", "c", "d"]
    assert train.plan(options())["pieces"] == ["a", "b", "c", "d"]
    with pytest.raises(SystemExit, match="benchmark"):
        train.plan(options(pieces=["a", benchmark.PIECES[0]]))


def test_every_piece_has_a_tracker_that_did_not_hear_it(pieces):
    made = train.plan(options())
    assert made["unseen_by"].keys() == set("abcd")
    for piece, tracker in made["unseen_by"].items():
        assert piece not in made["trackers"][tracker] and made["trackers"][tracker]
    assert train.plan(options(pieces=["a"]))["unseen_by"] == {}


def test_only_a_finished_generation_can_be_used(tmp_path, monkeypatch):
    monkeypatch.setattr(generations, "MODELS_FOLDER", tmp_path)
    monkeypatch.setattr(generations, "CURRENT", tmp_path / "current.txt")
    for name, finished in (("old", "yes"), ("busy", None)):
        (tmp_path / name).mkdir()
        generations.write(name, "metadata.json", {"started": name, "finished": finished})
    generations.use("old")
    assert generations.current() == "old"
    with pytest.raises(SystemExit, match="busy"):
        generations.use("busy")
    assert generations.current() == "old"


def test_a_finished_generation_is_never_overwritten(pieces, tmp_path, monkeypatch):
    monkeypatch.setattr(generations, "MODELS_FOLDER", tmp_path)
    monkeypatch.setattr("sys.argv", ["train", "done", "--kind", "dtw-tempo", "--approach", "hybrid"])
    (tmp_path / "done").mkdir()
    generations.write("done", "metadata.json", {"started": "1", "finished": "2"})
    with pytest.raises(SystemExit, match="exists already"):
        train.main()
