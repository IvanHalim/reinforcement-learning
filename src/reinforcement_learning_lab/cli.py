"""Run one or more RL studies and export metrics, curves and optional controllers."""

import argparse
import json
import math
import platform
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import torch

from . import __version__
from .dock import TEST_SEED, VALID_SEED
from .experiments import AGENTS, STUDIES, benchmark
from .report import report, write_csv

EXTRA_STUDIES = ("robustness", "bandits")
POLICIES = Path(__file__).resolve().parents[2] / "docs/reference/policies"


def generate(args, out):
    meta = {
        "version": __version__,
        "python": platform.python_version(),
        "packages": {k: version(k) for k in ("numpy", "torch", "matplotlib")},
        "study": args.study,
        "seeds": args.seeds,
        "quick": args.quick,
        "records": [],
    }
    if args.study in EXTRA_STUDIES:
        import matplotlib

        matplotlib.use("Agg")
        if args.study == "robustness":
            from .robustness_report import run_study
        else:
            from .bandit_report import run_study

        meta.update(checkpoint_seeds=args.seeds, policies=str(args.policies))
        meta.update(run_study(args, out))
    else:
        meta.update(
            agents=list(args.agents or AGENTS), test_seed=TEST_SEED, validation_seed=VALID_SEED
        )
        _original_studies(args, out, meta)
    (out / "results.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return meta


def _original_studies(args, out, meta):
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
    write_csv(out / "metrics.csv", metrics)
    write_csv(out / "curves.csv", curves)
    write_csv(out / "episodes.csv", episodes)


def _study_options(parser):
    parser.add_argument(
        "--policies", type=Path, help="Inference weights for robustness or bandits"
    )
    audit = parser.add_argument_group("robustness")
    audit.add_argument(
        "--starts", type=int, help="Paired sweep starts (default 2048, quick 64)"
    )
    audit.add_argument("--start-seed", type=int, help="Sweep environment seed (default 93217)")
    audit.add_argument(
        "--gains", nargs="+", type=float, help="Distinct nonnegative motor gains"
    )
    audit.add_argument(
        "--tolerance", type=float, help="Absolute reward tie tolerance (default 1e-6)"
    )
    game = parser.add_argument_group("bandits")
    game.add_argument("--horizon", type=int, help="Synthetic rounds (default 500, quick 40)")
    game.add_argument(
        "--probabilities",
        type=float,
        nargs="+",
        help="Replace all synthetic scenarios with one set of arm means",
    )
    game.add_argument(
        "--replications", type=int, help="Independent runs per condition (default 100, quick 8)"
    )
    game.add_argument("--epsilon", type=float, help="Exploration probability (default 0.1)")
    game.add_argument(
        "--prior",
        type=float,
        nargs=2,
        metavar=("ALPHA", "BETA"),
        help="Thompson prior (default 1 1)",
    )
    game.add_argument("--gain", type=float, help="Fixed gain for online docking (default 0.24)")
    game.add_argument(
        "--dock-horizon", type=int, help="Episodes per selection run (default 200, quick 30)"
    )


def _validate_study(parser, args):
    options = {
        "robustness": ("starts", "start_seed", "gains", "tolerance"),
        "bandits": (
            "horizon",
            "probabilities",
            "replications",
            "epsilon",
            "prior",
            "gain",
            "dock_horizon",
        ),
    }
    for study, keys in options.items():
        for key in keys:
            if args.study != study and getattr(args, key) is not None:
                parser.error(f"Use --{key.replace('_', '-')} with {study}")
    if args.study not in EXTRA_STUDIES:
        if args.policies is not None:
            parser.error("Use --policies with robustness or bandits")
        return
    args.policies = args.policies or POLICIES
    methods = (
        ("ppo", "double-dqn", "sac") if args.study == "robustness" else ("ppo", "double-dqn")
    )
    for seed in args.seeds:
        for method in methods:
            path = args.policies / f"{method}-{seed}.pt"
            if not path.is_file():
                parser.error(
                    f"Missing {path}. Use saved checkpoint seeds and --policies to select their directory"
                )
    if any(
        n is not None and n < 1
        for n in (args.starts, args.horizon, args.replications, args.dock_horizon)
    ):
        parser.error("Use positive sample counts and horizons")
    if args.start_seed is not None and not 0 <= args.start_seed < 2**32:
        parser.error("Use a nonnegative 32-bit sweep seed")
    if args.gains and (
        len(set(args.gains)) != len(args.gains)
        or any(not math.isfinite(x) or x < 0 for x in args.gains)
    ):
        parser.error("Use distinct finite nonnegative gains")
    if args.tolerance is not None and (not math.isfinite(args.tolerance) or args.tolerance < 0):
        parser.error("Use a finite nonnegative reward tolerance")
    if args.epsilon is not None and not 0 <= args.epsilon <= 1:
        parser.error("Use an exploration probability in [0, 1]")
    if args.probabilities and any(not 0 <= p <= 1 for p in args.probabilities):
        parser.error("Use probabilities in [0, 1]")
    if args.prior and any(not math.isfinite(x) or x <= 0 for x in args.prior):
        parser.error("Use positive finite prior parameters")
    if args.gain is not None and (not math.isfinite(args.gain) or args.gain <= 0):
        parser.error("Use a positive finite docking gain")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "study",
        choices=["all", *STUDIES, *EXTRA_STUDIES],
        default="all",
        nargs="?",
        help="all runs the six original studies. Request robustness and bandits separately.",
    )
    parser.add_argument("--quick", action="store_true", help="Use small smoke-test budgets")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        help="Training seeds, or checkpoint IDs for the two opt-in studies",
    )
    parser.add_argument("--agents", nargs="+", choices=AGENTS, help="Restrict the dock study")
    parser.add_argument(
        "--save-policies", action="store_true", help="Save neural inference weights"
    )
    parser.add_argument("--output", type=Path, help="Empty or new report directory")
    _study_options(parser)
    args = parser.parse_args(argv)
    if args.seeds is None:
        args.seeds = [7, 19, 41] if args.study in EXTRA_STUDIES and not args.quick else [7]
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
    _validate_study(parser, args)
    out = args.output or Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error("Output must be a new or empty directory")
    out.mkdir(parents=True, exist_ok=True)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        meta = generate(args, out)
        if args.study not in EXTRA_STUDIES:
            report(meta, out)
    finally:
        torch.set_num_threads(threads)
    print(f"Saved {out / 'README.md'}")
