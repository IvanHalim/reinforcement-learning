"""Evaluate frozen docking policies and audit their last command offline."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .dock import TEST_SEED, Controller, Evaluation, evaluate, move, starts

GAINS = (0.15, 0.24, 0.30, 0.36)
FORCES = (-1, 0, 1)
CASES = ("more", "tie", "less", "infeasible")
FAILURES = ("position_only", "speed_only", "both")


def failure_modes(final: torch.Tensor) -> np.ndarray:
    """Classify terminal states, including equality at either strict boundary."""
    position_ok, speed_ok = (final[..., :2].abs() < 0.2).unbind(-1)
    return np.select(
        [position_ok & speed_ok, speed_ok, position_ok],
        ["parked", "position_only", "speed_only"],
        default="both",
    )


@dataclass
class Diagnosis:
    """Outcomes by start and force (-1, 0, +1), then one decision per start.

    best_force maximizes reward among parking actions, breaking exact ties by
    force order. It and delta (best parking reward minus observed reward) are
    NaN when parking is infeasible. Only failures enter the four case counts.
    """

    states: np.ndarray
    rewards: np.ndarray
    parked: np.ndarray
    best_force: np.ndarray
    delta: np.ndarray
    case: np.ndarray


def diagnose(evaluation: Evaluation, gain: float, tolerance=1e-6) -> Diagnosis:
    """Intervene at the final tick only. This audit needs the true simulator gain."""
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Use a finite nonnegative absolute reward tolerance")
    previous = evaluation.states[-2]
    chosen = evaluation.forces[-1].numpy()
    if not np.isin(chosen, FORCES).all():
        raise ValueError("Expected a discrete final force")

    # Hold the prefix fixed and use the same dynamics as the original rollout.
    outcomes = [move(previous, torch.full_like(evaluation.forces[-1], a), gain) for a in FORCES]
    states, rewards, done = (torch.stack(x, dim=1) for x in zip(*outcomes, strict=True))
    parked = failure_modes(states) == "parked"
    rows = np.arange(len(chosen))
    observed = (rows, chosen.astype(int) + 1)
    if not (
        done.all()
        and torch.equal(states[observed], evaluation.states[-1])
        and torch.equal(rewards[observed], evaluation.rewards[-1])
        and np.array_equal(parked[observed], evaluation.parked.numpy())
    ):
        raise ValueError("Final-action replay disagrees with the recorded trajectory")

    rewards = rewards.numpy()
    best = np.where(parked, rewards, -np.inf).argmax(axis=1)
    feasible = parked.any(axis=1)
    best_force = np.where(feasible, np.array(FORCES)[best], np.nan)
    delta = np.where(feasible, rewards[rows, best] - rewards[observed], np.nan)
    case = np.select(
        [parked[observed], ~feasible, delta > tolerance, delta < -tolerance],
        ["parked", "infeasible", "more", "less"],
        default="tie",
    )
    return Diagnosis(states.numpy(), rewards, parked, best_force, delta, case)


@dataclass
class Run:
    batch: str
    gain: float
    method: str
    seed: int | None
    evaluation: Evaluation
    failure: np.ndarray
    diagnosis: Diagnosis | None
    scores: dict


def sweep(
    policies: Path, seeds=(7, 19, 41), *, gains=GAINS, n=2048, start_seed=93217, tolerance=1e-6
) -> list[Run]:
    """Replay the original test batch, then vary gain on a second shared batch."""
    seeds, gains = tuple(seeds), tuple(gains)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Use distinct checkpoint seeds")
    if (
        not gains
        or len(set(gains)) != len(gains)
        or not np.isfinite(gains).all()
        or min(gains) < 0
    ):
        raise ValueError("Use distinct finite nonnegative gains")

    controllers = [(name, None, name) for name in ("discrete-feedback", "feedback")]
    for seed in seeds:
        for name in ("ppo", "sac", "double-dqn"):
            policy = Controller.load(Path(policies) / f"{name}-{seed}.pt")
            if policy.name != name:
                raise ValueError(f"Expected a {name} checkpoint for seed {seed}")
            controllers.append((name, seed, policy))

    runs = []
    for batch, initial, settings in [
        ("original", starts(256, TEST_SEED), (0.24, 0.15)),
        ("sweep", starts(n, start_seed), gains),
    ]:
        for gain in settings:
            for name, seed, policy in controllers:
                result = evaluate(policy, initial, gain=gain)
                failure = failure_modes(result.states[-1])
                scores = result.metrics()
                scores["failed"] = int((~result.parked).sum())
                scores.update({key: int((failure == key).sum()) for key in FAILURES})
                diagnosis = None
                if name == "ppo":
                    diagnosis = diagnose(result, gain, tolerance)
                    scores.update({key: int((diagnosis.case == key).sum()) for key in CASES})
                runs.append(Run(batch, gain, name, seed, result, failure, diagnosis, scores))
    return runs


def examples(runs) -> dict[str, tuple[Run, int]]:
    """First occurrence of each failure case in run order, then by start ID."""
    selected = {}
    for run in runs:
        if run.diagnosis is None:
            continue
        for case in CASES:
            ids = np.flatnonzero(run.diagnosis.case == case)
            if len(ids) and case not in selected:
                selected[case] = (run, int(ids[0]))
    return selected


@dataclass
class Paired:
    before: Run
    after: Run
    differences: dict[str, np.ndarray]
    lost: list[int]
    gained: list[int]

    def summary(self):
        return paired_summary([self])


def paired(before: Run, after: Run) -> Paired:
    """Subtract before from after, preserving start IDs and parking switches."""
    a, b = before.evaluation, after.evaluation
    if before.batch != after.batch or not torch.equal(a.states[0], b.states[0]):
        raise ValueError("Expected the same starts in the same order")
    differences = {
        "return": (b.returns - a.returns).numpy(),
        "parked": (b.parked.int() - a.parked.int()).numpy(),
        "effort": (b.forces.square().mean(0) - a.forces.square().mean(0)).numpy(),
    }
    lost = np.flatnonzero(differences["parked"] < 0).tolist()
    gained = np.flatnonzero(differences["parked"] > 0).tolist()
    return Paired(before, after, differences, lost, gained)


def paired_summary(pairs) -> dict:
    """Start SE holds controllers fixed. Training SD holds the batch fixed.

    Average over policies *within each start* before taking the standard error.
    For the sample SD across training runs reverse the order of aggregation.
    """
    pairs = list(pairs)
    if not pairs:
        raise ValueError("Supply at least one pair")
    initial = pairs[0].before.evaluation.states[0]
    if any(not torch.equal(p.before.evaluation.states[0], initial) for p in pairs[1:]):
        raise ValueError("All pairs must share their start IDs")
    scores = {}
    for metric in pairs[0].differences:
        values = np.array([p.differences[metric] for p in pairs], dtype=float)
        by_start, by_seed = values.mean(axis=0), values.mean(axis=1)
        n = len(by_start)
        scores[metric] = float(by_start.mean())
        scores[metric + "_se"] = float(by_start.std(ddof=1) / np.sqrt(n)) if n > 1 else None
        scores[metric + "_sd"] = float(by_seed.std(ddof=1)) if len(pairs) > 1 else None
    return scores
