import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from reinforcement_learning_lab.cli import main
from reinforcement_learning_lab.dock import Controller, evaluate
from reinforcement_learning_lab.experiments import AGENTS, train


@pytest.mark.parametrize("name", AGENTS)
def test_train_and_reload_all_agents(name, tmp_path):
    torch.manual_seed(93)
    before = torch.get_rng_state().clone()
    fit = train(name, seed=7, rounds=3)
    assert torch.equal(before, torch.get_rng_state())
    assert fit.updates > 0 and fit.steps == 3 * 16 * 24
    assert np.isfinite([v for h in fit.history for v in h.values()]).all()
    file = tmp_path / f"{name}.pt"
    fit.controller.save(file)
    loaded = Controller.load(file)
    assert loaded.name == name
    expected = evaluate(fit.controller)
    actual = evaluate(loaded)
    torch.testing.assert_close(expected.forces, actual.forces)
    assert actual.forces.abs().max() <= 1


def test_ppo_repeatability():
    first = train("ppo", seed=103, rounds=3)
    second = train("ppo", seed=103, rounds=3)
    assert first.history == second.history


def test_packaged_checkpoints():
    reference = Path(__file__).resolve().parents[1] / "docs" / "reference"
    records = json.loads((reference / "results.json").read_text(encoding="utf-8"))["records"]
    saved = [r for r in records if "checkpoint" in r]
    assert len(saved) == 24
    for item in saved:
        model = Controller.load(reference / item["checkpoint"])
        assert item["method"] == model.name
        for label, gain in [("", 0.24), ("weak_", 0.15)]:
            scores = evaluate(model, gain=gain).metrics()
            for k, v in scores.items():
                # Allow a few changed discrete decisions across CPU backends.
                assert v == pytest.approx(item["scores"][label + k], abs=0.03)


def test_cli_complete_smoke(tmp_path):
    main(["all", "--quick", "--output", str(tmp_path), "--save-policies"])
    data = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert data["quick"] and data["seeds"] == [7]
    assert {r["study"] for r in data["records"]} == {
        "walk",
        "ridge",
        "dock",
        "imitation",
        "inspection",
        "duel",
    }
    assert len(list((tmp_path / "policies").glob("*.pt"))) == 8
    for name in ["README.md", "dock.png", "imitation.png", "curves.csv", "episodes.csv"]:
        assert (tmp_path / name).stat().st_size > 100
    with (tmp_path / "metrics.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == sum(len(r["scores"]) for r in data["records"])
    assert all(np.isfinite(float(row["value"])) for row in rows)


@pytest.mark.parametrize(
    "bad",
    [
        ["walk", "--agents", "ppo"],
        ["--seeds", "-1"],
        ["--seeds", "1", "1"],
        ["--agents", "sac", "sac"],
        ["ridge", "--save-policies"],
    ],
)
def test_invalid_args_write_nothing(tmp_path, bad):
    with pytest.raises(SystemExit, match="2"):
        main([*bad, "--output", str(tmp_path)])
    assert not list(tmp_path.iterdir())


def test_protect_nonempty_folder(tmp_path):
    existing = tmp_path / "README.md"
    existing.write_text("hello")
    with pytest.raises(SystemExit, match="2"):
        main(["all", "--output", str(tmp_path)])
    assert existing.read_text() == "hello"
