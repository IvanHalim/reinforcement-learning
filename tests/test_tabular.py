import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from reinforcement_learning_lab.tabular import (
    LearnedModel,
    Ridge,
    backup,
    control,
    greedy_route,
    optimal_q,
    predict,
    walk_paths,
)


def test_walk_exact_probability_and_reproducibility():
    paths = list(walk_paths(3000, 19))
    assert paths[:10] == list(walk_paths(10, 19))
    assert all(p[0] == 4 and p[-1] in {0, 8} for p in paths)
    assert abs(np.mean([p[-1] == 8 for p in paths]) - 0.5) < 0.035


def test_trace_credit_assignment():
    paths = [[4, 5, 6, 7, 8]]
    assert_allclose(predict(paths, alpha=0.2)[-1], [0.5] * 6 + [0.6])
    assert_allclose(predict(paths, alpha=0.2, mc=True)[-1], [0.5] * 3 + [0.6] * 4)
    assert_allclose(
        predict(paths, alpha=0.2, lam=0.5)[-1], [0.5] * 3 + [0.5125, 0.525, 0.55, 0.6]
    )
    assert_allclose(predict([[2, 1, 0]], alpha=0.2, lam=0.5)[-1][:2], [0.4, 0.45])


def test_traces_reset_at_absorption():
    h = predict([[7, 8], [1, 0]], lam=0.8)
    assert h[1, 6] == h[2, 6]


@pytest.mark.parametrize("path", [[4, 5], [1, 0, 1, 0], [1, 3, 4, 5, 6, 7, 8], [], [-1, 0]])
def test_invalid_walk(path):
    with pytest.raises(ValueError):
        predict([path])


def test_ridge_terminal_and_fall():
    env = Ridge()
    assert env.step(env.start, 1) == (env.start, env.penalty, False)
    assert env.step(env.goal - env.cols, 2) == (env.goal, -1, True)
    assert env.step(env.goal, 0) == (env.goal, 0, True)
    assert env.step(0, 3) == (0, -1.0, False)


@pytest.mark.parametrize("width", [3, 6, 9])
def test_optimal_path_has_analytic_value(width):
    env = Ridge(cols=width)
    q = optimal_q(env, 0.91)
    path, score = greedy_route(q, env)
    assert path[0] == env.start and path[-1] == env.goal
    assert score == -(width + 1)
    assert_allclose(q[env.start].max(), -sum(0.91**i for i in range(width + 1)))
    assert_allclose(q[env.goal], 0)


def test_control_backups_are_distinct_and_tie_aware():
    v = np.array([2, 2, 0, -4])
    assert backup("sarsa", v, 2, 0.2) == 0
    assert backup("expected", v, 2, 0.2) == pytest.approx(1.6)
    assert backup("q", v, 2, 0.2) == 2


def test_dyna_reset_is_nonterminal_and_model_updates():
    model = LearnedModel()
    model.record(0, 1, (0, -5, False))
    model.record(0, 1, (0, -2, False))
    assert len(model.pairs) == 1
    q = np.array([[10.0, 0.0]])
    model.plan(q, np.random.default_rng(2), 1.0, 0.9, 1)
    assert q[0, 1] == 7.0
    model.record(0, 1, (0, -2, True))
    model.plan(q, np.random.default_rng(2), 1.0, 0.9, 1)
    assert q[0, 1] == -2.0


def test_zero_planning_identical_and_work_accounted():
    direct = control("q", episodes=40)
    dyna = control("dyna", episodes=40, planning=0)
    assert_array_equal(direct.q, dyna.q)
    assert_array_equal(direct.returns, dyna.returns)
    planned = control("dyna", episodes=35, planning=4)
    assert planned.simulated == 4 * planned.lengths.sum()
    assert direct.simulated == 0


def test_collection_limit_reports_incomplete_episodes():
    run = control("sarsa", episodes=10, limit=1)
    assert not run.completed.any()
    assert run.lengths.sum() == 10
