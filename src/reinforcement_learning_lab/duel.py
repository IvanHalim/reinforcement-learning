"""Two independent bandit learners in a simultaneous zero-sum matrix game."""

from dataclasses import dataclass

import numpy as np

PAYOFF = np.array([[2.0, -1.0], [-1.0, 1.0]])


def gap(p, q, matrix=PAYOFF):
    """Sum of best-response gains. Supports batches of mixed policies."""
    p, q = np.asarray(p), np.asarray(q)
    return (q @ matrix.T).max(axis=-1) - (p @ matrix).min(axis=-1)


def mix(scores, explore):
    weights = np.exp(scores - scores.max())
    return (1 - explore) * weights / weights.sum() + explore / len(scores)


@dataclass
class Duel:
    row: np.ndarray
    col: np.ndarray
    rewards: np.ndarray
    actions: np.ndarray

    @property
    def average(self):
        counts = np.arange(1, len(self.row) + 1)[:, None]
        return self.row.cumsum(0) / counts, self.col.cumsum(0) / counts


def self_play(seed=7, steps=8000, explore=0.06, matrix=PAYOFF):
    """EXP3 with payoffs rescaled into [0,1] for each player.

    Each player sees only its own sampled action and realized scalar reward.
    Both sample before either player updates. The evaluator knows the matrix.
    """
    m = np.asarray(matrix, dtype=float)
    if m.ndim != 2 or not m.size or not np.isfinite(m).all() or np.ptp(m) <= 0:
        raise ValueError("Use a finite nonconstant payoff matrix")
    if steps < 1 or not 0 < explore <= 1:
        raise ValueError("Check the horizon and exploration probability")
    lo, span = m.min(), np.ptp(m)
    nr, nc = m.shape
    x, y = np.zeros(nr), np.zeros(nc)
    ps, qs = np.empty((steps, nr)), np.empty((steps, nc))
    rewards = np.empty(steps)
    actions = np.empty((steps, 2), dtype=int)
    uniforms = np.random.default_rng(seed).random((steps, 2))
    for t, (u, v) in enumerate(uniforms):
        p, q = mix(x, explore), mix(y, explore)
        a = int((u >= p.cumsum()[:-1]).sum())
        b = int((v >= q.cumsum()[:-1]).sum())
        ps[t], qs[t], actions[t] = p, q, (a, b)
        rewards[t] = m[a, b]
        gain = (rewards[t] - lo) / span
        x[a] += explore / nr * gain / p[a]
        y[b] += explore / nc * (1 - gain) / q[b]
    return Duel(ps, qs, rewards, actions)
