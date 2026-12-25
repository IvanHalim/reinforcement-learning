"""Prediction on a random walk and model-free or model-based control on a ridge."""

from dataclasses import dataclass

import numpy as np


def walk_paths(episodes=80, seed=7, n=7):
    """States 0 and n+1 terminate the walk. Only reaching the right end pays 1."""
    if n < 1 or episodes < 1:
        raise ValueError("Need positive states and episodes")
    rng = np.random.default_rng(seed)
    for _ in range(episodes):
        path = [(n + 1) // 2]
        while 0 < path[-1] <= n:
            path.append(path[-1] + (1 if rng.random() < 0.5 else -1))
        yield path


def predict(paths, n=7, *, alpha=0.08, lam=0.0, mc=False):
    """Undiscounted accumulating-trace TD(lambda) or every-visit Monte Carlo.

    Returns a row per episode, plus initialization. The terminal payoff is
    carried by the reward, so both terminal continuation values stay zero.
    """
    if n < 1 or not 0 < alpha <= 1 or not 0 <= lam <= 1:
        raise ValueError("Invalid prediction parameters")
    values = np.zeros(n + 2)
    values[1:-1] = 0.5
    history = [values[1:-1].copy()]
    for path in paths:
        states = np.asarray(path)
        if (
            states.ndim != 1
            or len(states) < 2
            or states.dtype.kind not in "iu"
            or states[-1] not in (0, n + 1)
            or np.any((states[:-1] < 1) | (states[:-1] > n))
            or np.any(abs(np.diff(states.astype(int))) != 1)
        ):
            raise ValueError("Pass a complete nearest-neighbor walk")
        outcome = float(states[-1] == n + 1)
        eligibility = np.zeros_like(values)
        for s, t in zip(states[:-1], states[1:], strict=True):
            if mc:
                values[s] += alpha * (outcome - values[s])
            else:
                reward = float(t == n + 1)
                delta = reward + values[t] - values[s]
                eligibility[s] += 1
                values += alpha * delta * eligibility
                eligibility *= lam
        history.append(values[1:-1].copy())
    return np.array(history)


@dataclass(frozen=True)
class Ridge:
    """Reach the lower right corner. An unsafe step sends the agent back to start."""

    rows: int = 4
    cols: int = 9
    penalty: float = -35.0

    def __post_init__(self):
        if (
            self.rows < 2
            or self.cols < 3
            or not np.isfinite(self.penalty)
            or self.penalty >= -1
        ):
            raise ValueError("Need a usable grid and a penalty below -1")

    @property
    def start(self):
        return (self.rows - 1) * self.cols

    @property
    def goal(self):
        return self.rows * self.cols - 1

    def step(self, state, action):
        if action not in range(4) or not 0 <= state <= self.goal:
            raise ValueError("Invalid state or action")
        if state == self.goal:
            return state, 0.0, True
        y, x = divmod(int(state), self.cols)
        dy, dx = ((-1, 0), (0, 1), (1, 0), (0, -1))[action]
        y = min(self.rows - 1, max(0, y + dy))
        x = min(self.cols - 1, max(0, x + dx))
        s = y * self.cols + x
        if self.start < s < self.goal:
            return self.start, self.penalty, False
        return s, -1.0, s == self.goal


def optimal_q(env, gamma=0.98):
    """Value iteration using every transition. Used only as a reference."""
    if not 0 <= gamma < 1:
        raise ValueError("Use a contraction discount in [0,1)")
    transitions = np.array([[env.step(s, a) for a in range(4)] for s in range(env.goal + 1)])
    successor, reward, done = np.moveaxis(transitions, -1, 0)
    q = np.zeros_like(reward)
    for _ in range(10000):
        updated = reward + gamma * (1 - done) * q.max(1)[successor.astype(int)]
        if abs(updated - q).max() < 1e-10:
            return updated
        q = updated
    raise RuntimeError("Value iteration did not converge")


def epsilon_action(row, epsilon, rng):
    if rng.random() < epsilon:
        return int(rng.integers(len(row)))
    best = np.flatnonzero(row == row.max())
    return int(best[0] if len(best) == 1 else rng.choice(best))


def backup(method, row, next_action, epsilon):
    if method == "sarsa":
        return row[next_action]
    if method == "expected":
        return (1 - epsilon) * row.max() + epsilon * row.mean()
    if method in ("q", "dyna"):
        return row.max()
    raise ValueError("Choose sarsa, expected, q or dyna")


class LearnedModel:
    """Cache the observed outcome for each visited deterministic state-action pair."""

    def __init__(self):
        self.pairs = []
        self.outcomes = {}

    def record(self, s, a, outcome):
        if (s, a) not in self.outcomes:
            self.pairs.append((s, a))
        self.outcomes[s, a] = outcome

    def plan(self, q, rng, alpha, gamma, count):
        if not self.pairs:
            raise ValueError("Observe a transition before planning")
        for idx in rng.integers(len(self.pairs), size=count):
            s, a = self.pairs[idx]
            nxt, r, done = self.outcomes[s, a]
            target = r if done else r + gamma * q[nxt].max()
            q[s, a] += alpha * (target - q[s, a])


@dataclass
class Control:
    q: np.ndarray
    returns: np.ndarray
    falls: np.ndarray
    lengths: np.ndarray
    completed: np.ndarray
    simulated: int
    start_values: np.ndarray


def control(
    method="sarsa",
    seed=7,
    episodes=450,
    *,
    env=Ridge(),
    epsilon=0.12,
    alpha=0.32,
    gamma=0.98,
    limit=150,
    planning=8,
):
    """Run epsilon-greedy control. A collection cutoff still bootstraps.

    Draw the next behavior action before making the current update. SARSA
    both learns from and executes that same action. Planning has its own RNG.
    """
    if (
        episodes < 1
        or limit < 1
        or planning < 0
        or not 0 <= epsilon <= 1
        or not 0 < alpha <= 1
        or not 0 <= gamma <= 1
    ):
        raise ValueError("Invalid control parameters")
    if method not in ("sarsa", "expected", "q", "dyna"):
        raise ValueError("Unknown control method")
    rng = np.random.default_rng(seed)
    plan_rng = np.random.default_rng(np.random.SeedSequence([seed, 724]))
    model = LearnedModel()
    q = np.zeros((env.goal + 1, 4))
    returns, values = np.zeros((2, episodes))
    falls, lengths = np.zeros((2, episodes), dtype=int)
    completed = np.zeros(episodes, dtype=bool)
    for i in range(episodes):
        s = env.start
        a = epsilon_action(q[s], epsilon, rng)
        for _ in range(limit):
            nxt, r, done = env.step(s, a)
            returns[i] += r
            lengths[i] += 1
            falls[i] += r == env.penalty
            na = None if done else epsilon_action(q[nxt], epsilon, rng)
            target = r if done else r + gamma * backup(method, q[nxt], na, epsilon)
            q[s, a] += alpha * (target - q[s, a])
            if method == "dyna":
                model.record(s, a, (nxt, r, done))
                model.plan(q, plan_rng, alpha, gamma, planning)
            if done:
                completed[i] = True
                break
            s, a = nxt, na
        values[i] = q[env.start].max()
    simulated = int(lengths.sum()) * planning if method == "dyna" else 0
    return Control(q, returns, falls, lengths, completed, simulated, values)


def greedy_route(q, env=Ridge(), limit=150):
    """Evaluate without exploration, breaking ties by action index."""
    if q.shape != (env.goal + 1, 4) or limit < 1:
        raise ValueError("Check Q dimensions and step limit")
    s = env.start
    path = [s]
    total = 0.0
    for _ in range(limit):
        s, r, done = env.step(s, int(q[s].argmax()))
        path.append(s)
        total += r
        if done:
            break
    return np.array(path), total
