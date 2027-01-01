"""Check that the two opt-in reports can be reconstructed from their saved data."""

import csv
import json
import re
from collections import Counter

import numpy as np
import pytest

from reinforcement_learning_lab import __version__
from reinforcement_learning_lab.bandits import ARMS, METHODS
from reinforcement_learning_lab.cli import main
from reinforcement_learning_lab.robustness import CASES


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def quick(folder, study, *options):
    main([study, "--quick", *options, "--output", str(folder)])
    meta = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    assert meta["version"] == __version__
    assert meta["study"] == study and meta["quick"]
    assert meta["checkpoint_seeds"] == [7]
    report = (folder / "README.md").read_text(encoding="utf-8")
    links = set(re.findall(r"\]\(([^)#]+)\)", report))
    assert links == {f.name for f in folder.iterdir()} - {"README.md"}
    assert all((folder / link).stat().st_size > 0 for link in links)
    return meta


def test_robustness_report_preserves_pairing_and_last_tick(tmp_path):
    meta = quick(tmp_path, "robustness", "--starts", "80", "--gains", "0.24", "0.36")
    assert meta["original"]["n"] == 256
    assert meta["sweep"]["n"] == 80 and meta["sweep"]["start_seed"] == 93217
    assert len(meta["records"]) == len(read_csv(tmp_path / "metrics.csv")) == 20
    episodes = read_csv(tmp_path / "episodes.csv")
    assert len(episodes) == 5 * 2 * (80 + 256)
    ppo = {
        (row["gain"], row["start"]): row
        for row in episodes
        if row["batch"] == "sweep" and row["method"] == "ppo"
    }
    counts = Counter()
    choices = Counter()
    for row in read_csv(tmp_path / "alternatives.csv"):
        if row["batch"] != "sweep":
            continue
        index = row["gain"], row["start"]
        choices[index] += 1
        if row["chosen"] == row["force"]:
            assert all(row[k] == ppo[index][k] for k in ("x24", "v24", "parked"))
            counts[row["gain"], row["case"]] += 1
    assert choices == Counter(dict.fromkeys(ppo, 3))
    for record in meta["records"]:
        if record["batch"] == "sweep" and record["method"] == "ppo":
            for key in CASES:
                assert record["scores"][key] == counts[str(record["gain"]), key]
    changes = {
        row["start"]: row["change"]
        for row in read_csv(tmp_path / "changes.csv")
        if row["batch"] == "sweep" and row["before"] == row["after"] == "ppo"
    }
    for i in map(str, range(80)):
        a, b = ppo["0.24", i], ppo["0.36", i]
        assert (a["x0"], a["v0"]) == (b["x0"], b["v0"])
        diff = int(b["parked"]) - int(a["parked"])
        assert changes.get(i) == {-1: "lost", 0: None, 1: "gained"}[diff]


def test_bandit_report_reconstructs_every_run(tmp_path):
    meta = quick(
        tmp_path, "bandits", "--replications", "5", "--horizon", "25", "--dock-horizon", "15"
    )
    rows = read_csv(tmp_path / "metrics.csv")
    assert len(meta["records"]) == 4 * len(METHODS) + len(ARMS)
    assert len(rows) == 5 * len(meta["records"])
    assert len(set(meta["policy_stream_ids"].values())) == len(METHODS)
    for name, config in meta["experiments"].items():
        with np.load(tmp_path / f"{name}.npz", allow_pickle=False) as data:
            means, potential = data["means"], data["potential"]
            assert potential.shape == (5, config["horizon"], len(means))
            if "checkpoint_seed" in config:
                assert config["environment_seed"] != config["reference_seed"]
                np.testing.assert_allclose(means, data["reference"].mean(0))
                assert config["reference_choice"] == ARMS[means.argmax()]
            else:
                np.testing.assert_array_equal(means, config["probabilities"])
            for record in meta["records"]:
                if record["scenario"] != name:
                    continue
                method = record["method"]
                actions = data[f"{method}_actions"]
                rewards = np.take_along_axis(potential, actions[..., None], axis=2)[..., 0]
                np.testing.assert_array_equal(rewards, data[f"{method}_rewards"])
                gaps = means.max() - means[actions]
                scores = dict(
                    reward=rewards.mean(1),
                    pseudo_regret=gaps.sum(1),
                    optimal=(gaps == 0).mean(1),
                )
                for arm in range(len(means)):
                    scores[f"pulls_{arm}"] = (actions == arm).sum(1)
                if "reference" in data:
                    scores["cost"] = potential[:, :, means.argmax()].sum(1) - rewards.sum(1)
                    scores["return"] = data[f"{method}_returns"].mean(1)
                    scores["effort"] = data[f"{method}_effort"].mean(1)
                runs = [r for r in rows if r["scenario"] == name and r["method"] == method]
                assert [int(r["replication"]) for r in runs] == list(range(5))
                for key, values in scores.items():
                    assert record["scores"][key] == pytest.approx(values.mean())
                    assert record["se"][key] == pytest.approx(
                        values.astype(float).std(ddof=1) / np.sqrt(5)
                    )
                    np.testing.assert_allclose([float(r[key]) for r in runs], values)


@pytest.mark.parametrize("study", ["robustness", "bandits"])
def test_opt_in_studies_protect_outputs_and_validate_checkpoint_seeds(tmp_path, study):
    with pytest.raises(SystemExit, match="2"):
        main([study, "--seeds", "11", "--output", str(tmp_path)])
    assert not list(tmp_path.iterdir())
    keep = tmp_path / "results.json"
    keep.write_text("keep")
    with pytest.raises(SystemExit, match="2"):
        main([study, "--quick", "--output", str(tmp_path)])
    assert keep.read_text() == "keep"


@pytest.mark.parametrize(
    "options",
    [
        ["bandits", "--gains", "0.2"],
        ["robustness", "--starts", "0"],
        ["robustness", "--gains", "0.3", "0.3"],
        ["bandits", "--probabilities", "nan"],
        ["bandits", "--prior", "1", "0"],
        ["all", "--horizon", "10"],
    ],
)
def test_invalid_study_settings_create_no_output(tmp_path, options):
    with pytest.raises(SystemExit, match="2"):
        main([*options, "--output", str(tmp_path)])
    assert not list(tmp_path.iterdir())
