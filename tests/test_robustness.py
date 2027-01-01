from pathlib import Path

import numpy as np
import pytest
import torch
from numpy.testing import assert_allclose, assert_array_equal

from reinforcement_learning_lab.dock import (
    HORIZON,
    TEST_SEED,
    Controller,
    Evaluation,
    move,
    starts,
)
from reinforcement_learning_lab.robustness import (
    CASES,
    FAILURES,
    FORCES,
    diagnose,
    examples,
    failure_modes,
    paired,
    paired_summary,
    sweep,
)

POLICIES = Path(__file__).resolve().parents[1] / "docs/reference/policies"


@pytest.mark.parametrize("sign", [-1, 1])
def test_both_parking_boundaries_are_strict(sign):
    final = sign * torch.tensor(
        [[0.19999, 0.19999, 0], [0.2, 0, 0], [0, 0.2, 0], [0.2, 0.2, 0]]
    )
    result = Evaluation(final[None], torch.empty(0), torch.empty(0))
    assert_array_equal(result.parked, [True, False, False, False])
    assert_array_equal(failure_modes(final), ["parked", "position_only", "speed_only", "both"])


def last_tick(position, velocity, gain):
    previous = torch.tensor([[x, velocity, 1 / HORIZON] for x in position])
    force = torch.ones(len(position))
    final, reward, _ = move(previous, force, gain)
    return Evaluation(torch.stack((previous, final)), force[None], reward[None])


def test_all_four_failure_cases_and_absolute_tolerance():
    # With v=0 and x in [-0.06, 0], r(0) - r(+1) = 0.06 + 0.0144 + 0.025 + 2x.
    result = last_tick([0, -0.0497, -0.1, 0.5, -0.0496996], 0, 0.24)
    assert not result.parked.any()
    audit = diagnose(result, 0.24)
    assert_array_equal(audit.case, ["more", "tie", "less", "infeasible", "tie"])
    assert_array_equal(audit.best_force, [0, 0, 0, np.nan, 0])
    assert_allclose(audit.delta, [0.0994, 0, -0.0206, np.nan, 8e-7], atol=1e-7)
    assert diagnose(result, 0.24, tolerance=1e-7).case[-1] == "more"


def test_pick_highest_reward_among_multiple_parking_actions():
    result = last_tick([0.15, 0.0], 0.1 / 0.88, 0.15)
    audit = diagnose(result, 0.15)
    assert_array_equal(audit.parked, [[True, True, False], [True, True, False]])
    assert_array_equal(audit.best_force, [-1, 0])
    for column, force in enumerate(FORCES):
        state, reward, _ = move(result.states[-2], torch.full((2,), float(force)), 0.15)
        assert_array_equal(audit.states[:, column], state)
        assert_array_equal(audit.rewards[:, column], reward)


def test_replay_detects_wrong_gain_state_and_reward():
    result = last_tick([0, -0.25], 0, 0.24)
    with pytest.raises(ValueError, match="replay"):
        diagnose(result, 0.15)
    result.rewards[-1, 0] += 0.1
    with pytest.raises(ValueError, match="replay"):
        diagnose(result, 0.24)
    result = last_tick([0, -0.25], 0, 0.24)
    result.states[-1, 1, 0] = 1
    with pytest.raises(ValueError, match="replay"):
        diagnose(result, 0.24)


def test_shared_starts_frozen_weights_and_failure_accounting(monkeypatch):
    loaded = []
    load = Controller.load

    def record(path):
        policy = load(path)
        loaded.append((policy, [p.detach().clone() for p in policy.net.parameters()]))
        return policy

    monkeypatch.setattr(Controller, "load", record)
    runs = sweep(POLICIES, [7, 19], gains=[0.15, 0.36], n=128, start_seed=673)
    assert len(loaded) == 6
    for policy, weights in loaded:
        for p, w in zip(policy.net.parameters(), weights, strict=True):
            assert torch.equal(p, w) and p.grad is None
    assert len(runs) == len({(r.batch, r.gain, r.method, r.seed) for r in runs}) == 4 * (6 + 2)
    for run in runs:
        if run.batch == "original":
            assert run.gain in (0.15, 0.24)
            initial = starts(256, TEST_SEED)
        else:
            assert run.gain in (0.15, 0.36)
            initial = starts(128, 673)
        assert torch.equal(run.evaluation.states[0], initial)
        assert (run.seed is None) == run.method.endswith("feedback")
        failed = run.scores["failed"]
        assert failed == len(initial) - int(run.evaluation.parked.sum())
        assert failed == sum(run.scores[k] for k in FAILURES)
        if run.method == "ppo":
            assert failed == sum(run.scores[k] for k in CASES)
            assert_array_equal(run.diagnosis.case == "parked", run.evaluation.parked)
        else:
            assert run.diagnosis is None
    for case, (run, i) in examples(runs).items():
        first = next(r for r in runs if r.diagnosis and r.scores[case])
        assert run is first and i == list(run.diagnosis.case).index(case)


def test_switches_and_distinct_units_of_uncertainty():
    runs = sweep(POLICIES, [7, 19], gains=[0.24, 0.36], n=128)
    ppo = {(r.gain, r.seed): r for r in runs if r.batch == "sweep" and r.method == "ppo"}
    pairs = [paired(ppo[0.24, seed], ppo[0.36, seed]) for seed in (7, 19)]
    for pair in pairs:
        a, b = pair.before.evaluation.parked, pair.after.evaluation.parked
        assert pair.lost == np.flatnonzero(a & ~b).tolist()
        assert pair.gained == np.flatnonzero(~a & b).tolist()
        assert pair.summary()["parked"] == (len(pair.gained) - len(pair.lost)) / 128
        assert pair.summary()["parked_sd"] is None
    d = np.array([p.differences["return"] for p in pairs], dtype=float)
    result = paired_summary(pairs)
    assert result["return"] == pytest.approx(d.mean())
    assert result["return_se"] == pytest.approx(d.mean(0).std(ddof=1) / np.sqrt(128))
    assert result["return_sd"] == pytest.approx(d.mean(1).std(ddof=1))
    ppo[0.36, 7].evaluation.states[0] = ppo[0.36, 7].evaluation.states[0].flip(0)
    with pytest.raises(ValueError, match="same starts"):
        paired(ppo[0.24, 7], ppo[0.36, 7])
