from itertools import product

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from reinforcement_learning_lab.duel import gap, mix, self_play
from reinforcement_learning_lab.inspection import READ, Inspection


@pytest.mark.parametrize("accuracy", [0.5, 0.61, 0.74, 0.98])
def test_bayes_value_matches_independent_forward_evaluation(accuracy):
    env = Inspection(accuracy)
    q = env.solve()
    policy = q.argmax(2)
    assert not np.any(policy[-1] == READ)
    assert_allclose(env.evaluate(policy)["return"], q[0, 0].max(), atol=1e-11)
    assert all(
        env.evaluate(env.fixed(i))["return"] <= q[0, 0].max() + 1e-12
        for i in range(env.budget + 1)
    )
    for k in range(env.budget + 1):
        assert_allclose(env.belief(env.budget, k) + env.belief(env.budget, env.budget - k), 1)


def test_optimal_against_every_policy_on_small_tree():
    env = Inspection(budget=2)
    returns = []
    for acts in product(range(3), range(3), range(3), range(2), range(2), range(2)):
        pi = np.zeros((3, 3), int)
        pi[np.tril_indices(3)] = acts
        returns.append(env.evaluate(pi)["return"])
    assert max(returns) == pytest.approx(env.solve()[0, 0].max())


def test_reading_cost_and_accuracy():
    env = Inspection(accuracy=0.8, cost=0.07)
    score = env.evaluate(env.fixed(3))
    assert score["accuracy"] == pytest.approx(0.8**3 + 3 * 0.8**2 * 0.2)
    assert score["reads"] == pytest.approx(3.0)
    assert score["return"] == pytest.approx(2 * score["accuracy"] - 1 - 0.21)
    assert Inspection(cost=2).solve()[0, 0].max() == 0.0


def test_learner_only_visits_legal_actions():
    env = Inspection()
    q, n = env.learn(7, episodes=1000)
    assert n[0, 0].sum() == 1000
    assert n[-1, :, READ].sum() == 0 and np.isneginf(q[-1, :, READ]).all()
    assert np.triu(n.sum(2), 1).sum() == 0
    assert env.evaluate(q.argmax(2))["return"] <= env.solve()[0, 0].max() + 1e-12


def test_unavailable_read_rejected():
    env = Inspection()
    with pytest.raises(ValueError):
        env.evaluate(np.full((7, 7), READ))


def test_equilibrium_and_profitable_deviations():
    eq = np.array([0.4, 0.6])
    assert_allclose(gap(eq, eq), 0, atol=1e-12)
    assert_allclose(gap([[1, 0], [0, 1]], [[1, 0], [0, 1]]), [3, 2])
    assert_allclose(mix(np.array([1e5, -1e5]), 0.12), [0.94, 0.06])


def test_simultaneous_play_matches_first_manual_update():
    r = self_play(7, steps=2, explore=0.2)
    assert_allclose(r.row[0], [0.5, 0.5])
    assert_allclose(r.col[0], [0.5, 0.5])
    gain = (r.rewards[0] + 1) / 3
    a, b = r.actions[0]
    assert_allclose(r.row[1], mix(np.eye(2)[a] * 0.2 * gain, 0.2))
    assert_allclose(r.col[1], mix(np.eye(2)[b] * 0.2 * (1 - gain), 0.2))


def test_rectangular_game_normalization_and_reproducibility():
    matrix = np.array([[2.0, 1.0, -2.0], [0.0, 1.0, -1.0]])
    r = self_play(11, 150, 0.09, matrix)
    for policy, avg in zip([r.row, r.col], r.average, strict=True):
        assert_allclose(policy.sum(1), 1)
        assert policy.min() >= 0.09 / policy.shape[1]
        assert_allclose(avg[-1], policy.mean(0))
    assert_array_equal(r.actions, self_play(11, 150, 0.09, matrix).actions)
    assert np.all(gap(*r.average, matrix) >= -1e-12)
