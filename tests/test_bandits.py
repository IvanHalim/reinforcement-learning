from pathlib import Path

import numpy as np
import pytest
import torch
from numpy.testing import assert_allclose, assert_array_equal

from reinforcement_learning_lab.bandits import ARMS, METHODS, Learner, docking, synthetic
from reinforcement_learning_lab.dock import Controller, evaluate, starts

POLICIES = Path(__file__).resolve().parents[1] / "docs/reference/policies"


def test_only_chosen_arm_changes_in_each_replication():
    learner = Learner("thompson", 3, replications=2, prior=(2, 0.5))
    learner.update([0, 1], [1, 0])
    learner.update([0, 2], [0, 1])
    learner.update([0, 1], [1, 1])
    assert_array_equal(learner.counts, [[3, 0, 0], [0, 2, 1]])
    assert_array_equal(learner.successes, [[2, 0, 0], [0, 1, 1]])
    assert_allclose(learner.means, [[2 / 3, 0, 0], [0, 0.5, 1]])
    alpha, beta = learner.posterior
    assert_array_equal(alpha, [[4, 2, 2], [2, 3, 3]])
    assert_array_equal(beta, [[1.5, 0.5, 0.5], [0.5, 1.5, 0.5]])


@pytest.mark.parametrize(
    ("actions", "rewards"), [([1], [[1, 0, 1]]), ([-1], [1]), ([1], [0.7]), ([3], [0])]
)
def test_reject_full_feedback_and_invalid_observations(actions, rewards):
    learner = Learner("ucb1", 3)
    with pytest.raises(ValueError):
        learner.update(actions, rewards)
    assert learner.counts.sum() == 0


def test_ucb_initialization_then_bonus():
    learner = Learner("ucb1", 3, replications=8)
    for _ in range(3):
        assert_array_equal(np.isposinf(learner.ucb()), learner.counts == 0)
        chosen = learner.select()
        assert_array_equal(learner.counts[np.arange(8), chosen], 0)
        learner.update(chosen, np.ones(8))
    assert_array_equal(learner.counts, 1)
    assert_allclose(learner.ucb(), 1 + np.sqrt(2 * np.log(4)))
    learner.update(np.zeros(8, int), np.zeros(8))
    assert_allclose(learner.ucb()[:, 0], 0.5 + np.sqrt(np.log(5)))
    assert_allclose(learner.ucb()[:, 1:], 1 + np.sqrt(2 * np.log(5)))


def test_epsilon_greedy_ties_and_exploration():
    for epsilon in (0, 1):
        learner = Learner("epsilon-greedy", 3, replications=100, epsilon=epsilon)
        learner.update(np.zeros(100, int), np.ones(100))
        learner.update(np.ones(100, int), np.ones(100))
        assert set(learner.select()) == ({0, 1} if epsilon == 0 else {0, 1, 2})


def test_common_outcomes_and_hidden_means():
    cfg = dict(replications=6, horizon=20, environment_seed=13, policy_seed=21)
    study = synthetic([0.1, 0.8, 0.8], **cfg)
    changed = synthetic([1, 0, 0], **cfg)
    other_policies = synthetic(study.means, **{**cfg, "policy_seed": 22})
    repeated = synthetic(study.means, **cfg)
    expected = np.random.default_rng(13).random((6, 20, 3)) < study.means
    assert_array_equal(study.potential, expected)
    assert_array_equal(other_policies.potential, expected)
    for method in METHODS:
        run = study.traces[method]
        # Before the first observation, the mean vector cannot affect the choice.
        assert_array_equal(run.actions[:, 0], changed.traces[method].actions[:, 0])
        assert_array_equal(run.actions, repeated.traces[method].actions)
        assert_array_equal(
            run.rewards, expected[np.arange(6)[:, None], np.arange(20), run.actions]
        )
        assert_array_equal(run.optimal, run.actions != 0)
        assert_array_equal(run.pulls.sum(axis=1), 20)
        assert_allclose(run.metrics()["pseudo_regret"], 0.7 * run.pulls[:, 0])


def test_all_arms_optimal_even_on_unsuccessful_pulls():
    study = synthetic([0.5] * 4, replications=5, horizon=17)
    for run in study.traces.values():
        assert_array_equal(run.gaps, 0)
        assert_array_equal(run.metrics()["pseudo_regret"], 0)
        assert_array_equal(run.metrics()["optimal"], 1)


@pytest.mark.parametrize(
    "config",
    [
        {"probabilities": []},
        {"probabilities": [np.nan]},
        {"probabilities": [-0.1, 1.1]},
        {"horizon": 0},
        {"replications": 0},
        {"epsilon": 1.1},
        {"prior": (0.0, 1.0)},
    ],
)
def test_invalid_settings(config):
    with pytest.raises(ValueError):
        synthetic(**{"probabilities": [0, 1], **config})


def test_docking_uses_whole_episodes_and_an_independent_reference(monkeypatch):
    arms = {name: Controller.load(POLICIES / f"{name}-7.pt") for name in ARMS[1:]}
    weights = {name: [p.clone() for p in arm.net.parameters()] for name, arm in arms.items()}
    monkeypatch.setattr(Controller, "load", lambda path: arms[path.stem.removesuffix("-7")])
    cfg = dict(gain=0.36, replications=3, horizon=11, environment_seed=99, reference_n=41)
    study = docking(POLICIES, 7, reference_seed=100, **cfg)
    alternate = docking(POLICIES, 7, reference_seed=101, **cfg)
    online, reference = starts(33, 99), starts(41, 100)
    for i, name in enumerate(ARMS):
        controller = arms.get(name, name)
        episode = evaluate(controller, online, gain=0.36)
        held_out = evaluate(controller, reference, gain=0.36)
        assert_array_equal(study.reference[:, i], held_out.parked)
        assert_array_equal(study.potential[:, :, i], episode.parked.reshape(3, 11))
        fixed = study.traces[name]
        assert_array_equal(fixed.actions, i)
        assert_allclose(fixed.returns, episode.returns.reshape(3, 11))
        assert_allclose(fixed.effort, episode.forces.square().mean(0).reshape(3, 11))
    assert_allclose(study.means, study.reference.mean(axis=0))
    best_fixed = study.potential[:, :, study.means.argmax()].sum(axis=1)
    for method, run in study.traces.items():
        assert_array_equal(run.actions, alternate.traces[method].actions)
        assert_array_equal(run.cost, best_fixed - run.rewards.sum(axis=1))
        for i, name in enumerate(ARMS):
            mask = run.actions == i
            for key in ("rewards", "returns", "effort"):
                assert_array_equal(
                    getattr(run, key)[mask], getattr(study.traces[name], key)[mask]
                )
    for name, arm in arms.items():
        for before, after in zip(weights[name], arm.net.parameters(), strict=True):
            assert torch.equal(before, after)


@pytest.mark.parametrize("reference_seed", [2, 2 + 2**32])
def test_reject_reused_reference_starts(reference_seed):
    with pytest.raises(ValueError, match="separate"):
        docking(POLICIES, 7, environment_seed=2, reference_seed=reference_seed)
