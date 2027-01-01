"""Stationary bandits. Rows are independent replications, columns are rounds or arms."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

METHODS = ("uniform", "epsilon-greedy", "ucb1", "thompson")
SCENARIOS = {
    "separated": (0.1, 0.5, 0.9),
    "near": (0.48, 0.50, 0.52),
    "equal": (0.5, 0.5, 0.5),
}
ARMS = ("discrete-feedback", "ppo", "double-dqn")


class Learner:
    """One independent learner per row. Only selected arms and binary rewards enter update."""

    def __init__(
        self, method, n_arms, *, replications=1, seed=7, epsilon=0.1, prior=(1.0, 1.0)
    ):
        if method not in METHODS or n_arms < 1 or replications < 1:
            raise ValueError("Use a known method and positive arm and replication counts")
        prior = np.asarray(prior, dtype=float)
        if prior.shape != (2,) or not np.all(np.isfinite(prior) & (prior > 0)):
            raise ValueError("Use two positive finite Beta parameters")
        if not 0 <= epsilon <= 1:
            raise ValueError("Use an exploration probability in [0, 1]")
        self.method, self.epsilon, self.prior = method, epsilon, prior
        self.rng = np.random.default_rng([seed, 1 + METHODS.index(method)])
        self.counts = np.zeros((replications, n_arms), dtype=int)
        self.successes = np.zeros_like(self.counts)
        self.means = np.zeros_like(self.counts, dtype=float)

    @property
    def posterior(self):
        """Beta shape parameters for every arm after observing successes and failures."""
        failures = self.counts - self.successes
        return self.prior[0] + self.successes, self.prior[1] + failures

    def ucb(self):
        """Round t is one-based. Untried arms take precedence over every finite score."""
        t = 1 + self.counts.sum(axis=1, keepdims=True)
        bonus = np.sqrt(2 * np.log(t) / np.maximum(1, self.counts))
        return np.where(self.counts == 0, np.inf, self.means + bonus)

    def select(self):
        """Choose one arm per row before seeing the round's outcomes."""
        rows, arms = self.counts.shape
        if self.method == "uniform":
            return self.rng.integers(arms, size=rows)
        if self.method == "thompson":
            scores = self.rng.beta(*self.posterior)
        else:
            scores = self.ucb() if self.method == "ucb1" else self.means
        # IID priorities give every maximizer equal probability, including at round one.
        eligible = scores == scores.max(axis=1, keepdims=True)
        if self.method == "epsilon-greedy":
            eligible |= self.rng.random((rows, 1)) < self.epsilon
        priority = self.rng.random(scores.shape)
        return np.where(eligible, priority, -1).argmax(axis=1)

    def update(self, actions, rewards):
        actions, rewards = np.asarray(actions), np.asarray(rewards)
        rows, arms = self.counts.shape
        if actions.shape != (rows,) or rewards.shape != (rows,):
            raise ValueError("Provide one arm and one observed reward per replication")
        if actions.dtype.kind not in "iu" or np.any((actions < 0) | (actions >= arms)):
            raise ValueError("Invalid arm index")
        if not np.all((rewards == 0) | (rewards == 1)):
            raise ValueError("Expected binary rewards")
        index = (np.arange(rows), actions)
        self.counts[index] += 1
        self.successes[index] += rewards.astype(int)
        self.means[index] += (rewards - self.means[index]) / self.counts[index]


@dataclass
class Trace:
    """Per-round observations and evaluator scores. Cost counts lost parks per run."""

    actions: np.ndarray
    rewards: np.ndarray
    gaps: np.ndarray
    pulls: np.ndarray
    returns: np.ndarray | None = None
    effort: np.ndarray | None = None
    cost: np.ndarray | None = None

    @property
    def optimal(self):
        return self.gaps == 0

    def metrics(self):
        """One score per replication. Docking gaps use estimated reference rates."""
        scores = {
            "reward": self.rewards.mean(axis=1),
            "pseudo_regret": self.gaps.sum(axis=1),
            "optimal": self.optimal.mean(axis=1),
        }
        if self.cost is not None:
            scores["return"] = self.returns.mean(axis=1)
            scores["effort"] = self.effort.mean(axis=1)
            scores["cost"] = self.cost
        return scores


@dataclass
class Study:
    """Evaluator data. Potential rewards have axes (replication, round, arm)."""

    means: np.ndarray
    traces: dict[str, Trace]
    potential: np.ndarray
    reference: np.ndarray | None = None

    @property
    def best_arm(self):
        """Select the first maximizer for a single fixed comparator, even with ties."""
        return int(self.means.argmax())


def _play(study, policy_seed, epsilon, prior, returns=None, effort=None):
    """Use the same hidden outcomes for all methods, with independent policy streams."""
    replications, horizon, n_arms = study.potential.shape
    rows = np.arange(replications)
    methods = METHODS if study.reference is None else METHODS + ARMS
    for method in methods:
        if method in METHODS:
            learner = Learner(
                method,
                n_arms,
                replications=replications,
                seed=policy_seed,
                epsilon=epsilon,
                prior=prior,
            )
            actions = np.empty((replications, horizon), dtype=int)
            for t in range(horizon):
                chosen = learner.select()
                actions[:, t] = chosen
                learner.update(chosen, study.potential[rows, t, chosen])
        else:
            actions = np.full((replications, horizon), ARMS.index(method))

        # Score only after all decisions. Even the reference ranking stays hidden.
        index = (rows[:, None], np.arange(horizon), actions)
        rewards = study.potential[index]
        gaps = study.means.max() - study.means[actions]
        pulls = np.stack([(actions == i).sum(axis=1) for i in range(n_arms)], axis=1)
        trace = Trace(actions, rewards, gaps, pulls)
        if study.reference is not None:
            trace.returns = returns[index]
            trace.effort = effort[index]
            benchmark = study.potential[:, :, study.best_arm]
            trace.cost = benchmark.sum(axis=1) - rewards.sum(axis=1)
        study.traces[method] = trace
    return study


def synthetic(
    probabilities,
    *,
    horizon=500,
    replications=100,
    environment_seed=10001,
    policy_seed=20001,
    epsilon=0.1,
    prior=(1.0, 1.0),
):
    """Draw independent Bernoulli outcomes, shared across methods within a replication."""
    means = np.asarray(probabilities, dtype=float)
    if means.ndim != 1 or not means.size or not np.all((means >= 0) & (means <= 1)):
        raise ValueError("Use a nonempty vector of probabilities in [0, 1]")
    if horizon < 1 or replications < 1:
        raise ValueError("Use a positive horizon and replication count")
    rng = np.random.default_rng(environment_seed)
    potential = rng.random((replications, horizon, len(means))) < means
    return _play(Study(means, {}, potential), policy_seed, epsilon, prior)


def docking(
    policies: Path,
    checkpoint_seed,
    *,
    gain=0.24,
    horizon=200,
    replications=100,
    environment_seed=30001,
    policy_seed=40001,
    reference_seed=50001,
    reference_n=4096,
    epsilon=0.1,
    prior=(1.0, 1.0),
):
    """Choose one fixed controller for a whole episode without seeing the initial state.

    Batch the simulator in advance. Each round has a fresh hidden start, shared by
    all controller arms. Estimate parking rates on a separate reference batch.
    """
    from .dock import Controller, evaluate, starts

    if horizon < 1 or replications < 1 or reference_n < 1:
        raise ValueError("Use positive episode, replication and reference counts")
    if not np.isfinite(gain) or gain <= 0:
        raise ValueError("Use a positive finite motor gain")
    # Torch's CPU generator can repeat a sequence when only the upper bits differ.
    if environment_seed % 2**32 == reference_seed % 2**32:
        raise ValueError("Use separate seeds for online and reference starts")
    initial = starts(replications * horizon, environment_seed)
    holdout = starts(reference_n, reference_seed)
    reference = np.empty((reference_n, len(ARMS)), dtype=bool)
    potential = np.empty((len(initial), len(ARMS)), dtype=bool)
    returns = np.empty_like(potential, dtype=np.float32)
    effort = np.empty_like(returns)
    for i, name in enumerate(ARMS):
        controller = name
        if name != "discrete-feedback":
            controller = Controller.load(Path(policies) / f"{name}-{checkpoint_seed}.pt")
            if controller.name != name:
                raise ValueError(f"Expected a {name} checkpoint")
        reference[:, i] = evaluate(controller, holdout, gain=gain).parked.numpy()
        # Bound memory spent on complete 24-tick histories as the horizon grows.
        for offset in range(0, len(initial), 4096):
            batch = slice(offset, offset + 4096)
            run = evaluate(controller, initial[batch], gain=gain)
            potential[batch, i] = run.parked.numpy()
            returns[batch, i] = run.returns.numpy()
            effort[batch, i] = run.forces.square().mean(0).numpy()
    shape = (replications, horizon, len(ARMS))
    study = Study(reference.mean(axis=0), {}, potential.reshape(shape), reference)
    return _play(
        study, policy_seed, epsilon, prior, returns.reshape(shape), effort.reshape(shape)
    )
