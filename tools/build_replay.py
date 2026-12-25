"""Refresh the embedded viewer traces from the reference inference weights."""

import json
import re
from pathlib import Path

import torch

from reinforcement_learning_lab.dock import TEST_SEED, Controller, evaluate, starts
from reinforcement_learning_lab.experiments import AGENTS, BASELINES
from reinforcement_learning_lab.plots import NAMES

ROOT = Path(__file__).resolve().parents[1]
CASES = [115, 131, 134, 30, 26, 221, 152, 18, 195, 161, 163, 146]


def values(tensor):
    return [round(float(v), 5) for v in tensor]


def build():
    reference = ROOT / "docs" / "reference"
    meta = json.loads((reference / "results.json").read_text(encoding="utf-8"))
    initial = starts(256, TEST_SEED)
    agents = [
        "ppo",
        "sac",
        *(a for a in AGENTS if a not in ("ppo", "sac")),
        "bc",
        "dagger",
        *BASELINES,
    ]
    traces = {}
    for name in agents:
        for seed in [0] if name in BASELINES else meta["seeds"]:
            controller = (
                name
                if name in BASELINES
                else Controller.load(reference / f"policies/{name}-{seed}.pt")
            )
            for mode, gain in [("standard", 0.24), ("weak", 0.15)]:
                run = evaluate(controller, initial, gain=gain)
                for j in CASES:
                    x, v, _ = run.states[:, j].T
                    a = run.forces[:, j]
                    traces[f"{name}-{seed}-{mode}-{j}"] = {
                        "x": values(x),
                        "v": values(v),
                        "a": [0, *values(a)],
                        "ret": round(float(run.returns[j]), 5),
                        "parked": bool(run.parked[j]),
                        "effort": round(float(a.square().mean()), 5),
                    }
    return {
        "agents": {a: NAMES[a] for a in agents},
        "seeds": meta["seeds"],
        "cases": CASES,
        "fixed": BASELINES,
        "traces": traces,
    }


def main():
    torch.set_num_threads(1)
    data = build()
    path = ROOT / "docs" / "replay.html"
    html = path.read_text(encoding="utf-8")
    block = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    result, n = re.subn(
        r'(<script id="traces" type="application/json">).*?(</script>)',
        lambda m: m[1] + block + m[2],
        html,
        flags=re.S,
    )
    if n != 1:
        raise ValueError("Expected one data block")
    path.write_text(result, encoding="utf-8")
    print(len(data["traces"]), "trajectories written")


if __name__ == "__main__":
    main()
