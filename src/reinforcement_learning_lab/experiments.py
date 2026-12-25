"""Protocol shared by the CLI, the reference report and the example notebooks."""

from dataclasses import dataclass

import numpy as np

from .dock import TEST_SEED, Controller, evaluate, starts
from .duel import gap, self_play
from .imitation import imitate
from .inspection import Inspection
from .policy import train_policy
from .qlearning import train_dqn
from .sac import train_sac
from .tabular import control, greedy_route, predict, walk_paths

AGENTS = ("dqn", "double-dqn", "reinforce", "a2c", "ppo", "sac")
STUDIES = ("walk", "ridge", "dock", "inspection", "imitation", "duel")
BASELINES = ("random", "coast", "discrete-feedback", "feedback")


@dataclass
class Record:
    study: str
    method: str
    seed: int | None
    scores: dict
    history: list
    episodes: list
    controller: Controller | None = None


def train(name, seed=7, rounds=72, lanes=16):
    if name in {"dqn", "double-dqn"}:
        return train_dqn(seed, rounds, lanes, double=name == "double-dqn")
    if name == "sac":
        return train_sac(seed, rounds, lanes)
    return train_policy(name, seed, rounds, lanes)


def _score_policy(study, name, seed=None, fit=None):
    policy = name if fit is None else fit.controller
    initial = starts(256, TEST_SEED)
    episodes = []
    scores = {}
    for label, gain in [("standard", 0.24), ("weak", 0.15)]:
        result = evaluate(policy, initial, gain=gain)
        scores.update(
            {
                ("" if label == "standard" else "weak_") + k: v
                for k, v in result.metrics().items()
            }
        )
        for i, (r, park, u) in enumerate(
            zip(
                result.returns.tolist(),
                result.parked.tolist(),
                result.forces.square().mean(0).tolist(),
                strict=True,
            )
        ):
            episodes.append(
                {"condition": label, "start": i, "return": r, "parked": int(park), "effort": u}
            )
    history = []
    model = None
    if fit is not None:
        scores.update(steps=fit.steps, updates=fit.updates)
        history = fit.history
        model = fit.controller
    return Record(study, name, seed, scores, history, episodes, model)


def benchmark(study, seeds, quick=False, agents=AGENTS):
    if study not in (*STUDIES, "all"):
        raise ValueError("Unknown study")
    if study in ("walk", "all"):
        truth = np.arange(1, 8) / 8
        for seed in seeds:
            paths = list(walk_paths(25 if quick else 120, seed))
            for method, kw in [("MC", {"mc": True}), ("TD(0)", {}), ("TD(0.7)", {"lam": 0.7})]:
                estimates = predict(paths, **kw)
                rmse = np.sqrt(((estimates - truth) ** 2).mean(1))
                yield Record(
                    "walk",
                    method,
                    seed,
                    {"mean_rmse": float(rmse[1:].mean()), "final_rmse": float(rmse[-1])},
                    [{"episode": i, "rmse": float(v)} for i, v in enumerate(rmse)],
                    [],
                )
    if study in ("ridge", "all"):
        for seed in seeds:
            for method in ("q", "sarsa", "expected", "dyna"):
                result = control(method, seed, episodes=65 if quick else 450)
                tail = slice(-20 if quick else -100, None)
                _, score = greedy_route(result.q)
                scores = {
                    "train_return": float(result.returns[tail].mean()),
                    "falls": float(result.falls[tail].mean()),
                    "greedy_return": score,
                    "steps": int(result.lengths.sum()),
                    "simulated": result.simulated,
                }
                log = [
                    {
                        "episode": i + 1,
                        "return": float(v),
                        "steps": int(result.lengths[i]),
                        "falls": int(result.falls[i]),
                        "complete": int(result.completed[i]),
                        "start_value": float(result.start_values[i]),
                    }
                    for i, v in enumerate(result.returns)
                ]
                yield Record("ridge", method, seed, scores, log, [])
    if study in ("dock", "all"):
        for base in BASELINES:
            yield _score_policy("dock", base)
        for seed in seeds:
            for name in agents:
                fit = train(name, seed, rounds=8 if quick else 72)
                yield _score_policy("dock", name, seed, fit)
    if study in ("inspection", "all"):
        task = Inspection()
        for label, pi in [
            ("one read", task.fixed(1)),
            ("five reads", task.fixed(5)),
            ("optimal", task.solve().argmax(2)),
        ]:
            yield Record("inspection", label, None, task.evaluate(pi), [], [])
        for seed in seeds:
            q, _ = task.learn(seed, episodes=1200 if quick else 16000)
            yield Record("inspection", "q", seed, task.evaluate(q.argmax(2)), [], [])
    if study in ("imitation", "all"):
        yield _score_policy("imitation", "discrete-feedback")
        for seed in seeds:
            for name in ("bc", "dagger"):
                fit = imitate(name, seed, rounds=2 if quick else 6, epochs=10 if quick else 25)
                yield _score_policy("imitation", name, seed, fit)
    if study in ("duel", "all"):
        for seed in seeds:
            steps = 800 if quick else 8000
            run = self_play(seed, steps)
            p, q = run.average
            avg_gap = gap(p, q)
            now = gap(run.row, run.col)
            scores = {
                "average_gap": float(avg_gap[-1]),
                "last_gap": float(now[-1]),
                "row_payoff": float(run.rewards.mean()),
                "steps": steps,
            }
            log = [
                {
                    "steps": t + 1,
                    "average_gap": float(avg_gap[t]),
                    "current_gap": float(now[t]),
                    "p0": float(p[t, 0]),
                    "q0": float(q[t, 0]),
                }
                for t in range(steps - 1, -1, -max(1, steps // 100))
            ]
            yield Record("duel", "EXP3", seed, scores, list(reversed(log)), [])
