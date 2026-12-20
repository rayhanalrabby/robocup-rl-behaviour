import json

import pytest

from train import goalie_plan
from train.train import KeepBest


@pytest.fixture
def angle_saves_half(monkeypatch):
    monkeypatch.setattr(goalie_plan.goalie_k1, "evaluate", lambda policy, env_config: {"save_rate": 0.5})


def finished_run(folder, rate):
    (folder / "eval.json").write_text(json.dumps({"save_rate": rate}))
    return folder


def test_plan_carries_on_when_it_learns(tmp_path, angle_saves_half):
    goalie_plan.gate(finished_run(tmp_path, 0.6), "easy")


def test_plan_stops_when_it_does_not_learn(tmp_path, angle_saves_half):
    with pytest.raises(SystemExit):
        goalie_plan.gate(finished_run(tmp_path, 0.4), "easy")


def test_targets_are_printed_at_the_start(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("train.train.PRACTICE_EPISODES", 5)
    KeepBest(goalie_plan.goalie_k1, {"stage": "full"}, 100, tmp_path)._on_training_start()
    assert "TO BEAT on the practice shots: intercept" in capsys.readouterr().out
