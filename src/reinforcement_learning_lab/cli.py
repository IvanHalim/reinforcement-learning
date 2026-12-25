"""Run one or more RL studies and export metrics, curves and optional controllers."""

import argparse
import csv
import json
import platform
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import torch

from . import __version__
from .dock import TEST_SEED, VALID_SEED
from .experiments import AGENTS, STUDIES, benchmark


def _csv(path, rows):
    if not rows:
        return
    fields = dict.fromkeys(k for row in rows for k in row)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def generate(args, out):
    meta = {
        "version": __version__,
        "python": platform.python_version(),
        "packages": {k: version(k) for k in ("numpy", "torch", "matplotlib")},
        "study": args.study,
        "seeds": args.seeds,
        "agents": list(args.agents or AGENTS),
        "quick": args.quick,
        "test_seed": TEST_SEED,
        "validation_seed": VALID_SEED,
        "records": [],
    }
    curves = []
    metrics = []
    episodes = []
    for run in benchmark(args.study, args.seeds, args.quick, args.agents or AGENTS):
        row = {"study": run.study, "method": run.method, "seed": run.seed}
        record = {**row, "scores": run.scores}
        if args.save_policies and run.controller is not None:
            rel = f"policies/{run.method}-{run.seed}.pt"
            run.controller.save(out / rel)
            record["checkpoint"] = rel
        meta["records"].append(record)
        metrics.extend({**row, "metric": k, "value": v} for k, v in run.scores.items())
        curves.extend({**row, **pt} for pt in run.history)
        episodes.extend({**row, **pt} for pt in run.episodes)
        print(
            run.study,
            run.method,
            run.seed if run.seed is not None else "fixed",
            " ".join(f"{k}={v:.4f}" for k, v in list(run.scores.items())[:3]),
            flush=True,
        )
    (out / "results.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    _csv(out / "metrics.csv", metrics)
    _csv(out / "curves.csv", curves)
    _csv(out / "episodes.csv", episodes)
    return meta


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["all", *STUDIES], default="all", nargs="?")
    parser.add_argument("--quick", action="store_true", help="Use small smoke-test budgets")
    parser.add_argument("--seeds", type=int, nargs="+", default=[7])
    parser.add_argument("--agents", nargs="+", choices=AGENTS, help="Restrict the dock study")
    parser.add_argument(
        "--save-policies", action="store_true", help="Save neural inference weights"
    )
    parser.add_argument("--output", type=Path, help="Empty or new report directory")
    args = parser.parse_args(argv)
    if (
        min(args.seeds) < 0
        or max(args.seeds) >= 2**32
        or len(set(args.seeds)) != len(args.seeds)
    ):
        parser.error("Use distinct nonnegative 32-bit seeds")
    if args.agents and (
        args.study not in ("dock", "all") or len(set(args.agents)) != len(args.agents)
    ):
        parser.error("Specify unique --agents with dock or all")
    if args.save_policies and args.study not in ("all", "dock", "imitation"):
        parser.error("Only dock and imitation have neural checkpoints")
    out = args.output or Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error("Output must be a new or empty directory")
    out.mkdir(parents=True, exist_ok=True)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        meta = generate(args, out)
        from .report import report

        report(meta, out)
    finally:
        torch.set_num_threads(threads)
    print(f"Saved {out / 'README.md'}")
