"""A small POMDP with costly measurements and a finite budget."""

from dataclasses import dataclass

import numpy as np

from .tabular import epsilon_action

READ = 2


@dataclass(frozen=True)
class Inspection:
    """A hidden binary cause stays fixed. Pay to read an imperfect sensor, or decide."""

    accuracy: float = 0.74
    cost: float = 0.045
    budget: int = 6

    def __post_init__(self):
        if not 0.5 <= self.accuracy < 1 or not 0 <= self.cost or not 1 <= self.budget <= 32:
            raise ValueError("Need accuracy in [0.5,1), nonnegative cost and 1–32 readings")

    def belief(self, n: int, ones: int):
        """Posterior P(cause=1) for a fair prior and conditionally independent signals."""
        if not 0 <= ones <= n <= self.budget:
            raise ValueError("Impossible counts")
        odds = (self.accuracy / (1 - self.accuracy)) ** (2 * ones - n)
        return odds / (1 + odds)

    def solve(self):
        """Backward induction over all reachable (reading count, positive count) pairs."""
        q = np.full((self.budget + 1, self.budget + 1, 3), -np.inf)
        for n in range(self.budget, -1, -1):
            for k in range(n + 1):
                p = self.belief(n, k)
                q[n, k, 0:2] = [1 - 2 * p, 2 * p - 1]
                if n < self.budget:
                    prob = p * self.accuracy + (1 - p) * (1 - self.accuracy)
                    q[n, k, READ] = (
                        -self.cost
                        + (1 - prob) * q[n + 1, k].max()
                        + prob * q[n + 1, k + 1].max()
                    )
        return q

    def fixed(self, count):
        """Take exactly count readings, then choose the more frequent label."""
        if not 0 <= count <= self.budget:
            raise ValueError("Invalid number of readings")
        n, k = np.indices((self.budget + 1, self.budget + 1))
        return np.where(n < count, READ, (k > n / 2).astype(int))

    def evaluate(self, policy):
        """Exact forward probability flow conditional on each true cause.

        Uses neither the posterior formula nor dynamic programming values.
        """
        if policy.shape != (self.budget + 1, self.budget + 1):
            raise ValueError("Use one action per count pair")
        accuracy = reads = 0.0
        for truth in (0, 1):
            mass = np.zeros_like(policy, dtype=float)
            mass[0, 0] = 0.5
            prob = self.accuracy if truth else 1 - self.accuracy
            for n in range(self.budget + 1):
                for k in range(n + 1):
                    action = policy[n, k]
                    weight = mass[n, k]
                    if action in (0, 1):
                        accuracy += weight * int(action == truth)
                    elif action == READ and n < self.budget:
                        reads += weight
                        mass[n + 1, k] += weight * (1 - prob)
                        mass[n + 1, k + 1] += weight * prob
                    else:
                        raise ValueError("Action unavailable")
        return {
            "accuracy": float(accuracy),
            "reads": float(reads),
            "return": float(2 * accuracy - 1 - self.cost * reads),
        }

    def learn(self, seed=7, episodes=16000):
        """Q-learning with observable counts, no access to cause or posterior in the policy."""
        if episodes < 1:
            raise ValueError("Provide a positive episode count")
        rng = np.random.default_rng(seed)
        q = np.zeros((self.budget + 1, self.budget + 1, 3))
        q[-1, :, READ] = -np.inf
        visits = np.zeros_like(q)
        for i in range(episodes):
            truth = int(rng.integers(2))
            n = k = 0
            eps = max(0.08, 0.55 * (1 - i / episodes))
            while True:
                action = epsilon_action(q[n, k, : 2 if n == self.budget else 3], eps, rng)
                visits[n, k, action] += 1
                lr = visits[n, k, action] ** (-0.65)
                if action == READ:
                    signal = truth if rng.random() < self.accuracy else 1 - truth
                    target = -self.cost + q[n + 1, k + signal].max()
                else:
                    target = 1.0 if truth == action else -1.0
                q[n, k, action] += lr * (target - q[n, k, action])
                if action != READ:
                    break
                n, k = n + 1, k + signal
        return q, visits
