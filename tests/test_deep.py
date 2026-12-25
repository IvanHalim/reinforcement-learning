import numpy as np
import pytest
import torch
from torch.testing import assert_close

from reinforcement_learning_lab.dock import HORIZON, Controller, evaluate, mlp, move, starts
from reinforcement_learning_lab.imitation import demonstrate, imitate
from reinforcement_learning_lab.policy import (
    clipped_surrogate,
    discounted_returns,
    gae,
    leave_one_out,
)
from reinforcement_learning_lab.qlearning import dqn_target
from reinforcement_learning_lab.replay import Batch, Replay, update_target
from reinforcement_learning_lab.sac import log_squash_jacobian, sample_force, soft_target


def test_bounds_and_deadline():
    s = starts(8, 7)
    initial = s.clone()
    for i in range(HORIZON):
        s, r, d = move(s, torch.full((8,), 9.0))
        assert (s[:, 0].abs() <= 2.5).all() and (s[:, 1].abs() <= 1).all()
        assert_close(s[:, 2], torch.full((8,), (HORIZON - i - 1) / HORIZON))
        assert d.all().item() == (i == HORIZON - 1)
        assert r.max() <= 1
    assert_close(initial, starts(8, 7))
    assert_close(s[:, 0], torch.full((8,), 2.5))


def test_dynamics_and_cost_manual():
    s = torch.tensor([[1.0, 0.0, 1.0]])
    xp, r, _ = move(s, torch.tensor([-1.0]))
    assert_close(xp[0], torch.tensor([0.94, -0.24, 23 / 24]))
    assert r.item() == pytest.approx(1 - 0.94 - 0.25 * 0.24**2 - 0.025, abs=1e-6)


def test_optimal_coast_at_origin_and_paired_starts():
    origin = torch.tensor([[0.0, 0.0, 1.0]]).repeat(3, 1)
    out = evaluate("coast", origin)
    assert out.metrics() == {"return": 24, "parked": 1, "effort": 0, "worst_decile": 24}
    assert_close(evaluate("random").states[0], evaluate("feedback").states[0])
    x = evaluate("random", gain=0.15)
    assert_close(x.forces, evaluate("random").forces)


def test_batch_replay_wrap_and_detach():
    rng = torch.Generator().manual_seed(2)
    replay = Replay(capacity=3)
    with pytest.raises(ValueError):
        replay.sample(3, rng)
    for i in (0, 2):
        x = torch.arange(i, i + 2).float()
        state = x[:, None].repeat(1, 3).requires_grad_(True)
        replay.add(Batch(state, x.long(), x, state + 1, x == 3))
    assert replay.size == 3 and replay.pos == 1
    assert_close(replay.data.reward, torch.tensor([3.0, 1.0, 2.0]))
    sample = replay.sample(80, rng)
    assert set(sample.reward.tolist()) == {1.0, 2.0, 3.0}
    assert_close(sample.state[:, 0], sample.reward)
    assert_close(sample.next_state, sample.state + 1)
    assert_close(sample.terminal, sample.reward == 3)
    assert not sample.state.requires_grad


def test_soft_target_interpolation():
    a, b = torch.nn.Linear(1, 1), torch.nn.Linear(1, 1)
    with torch.no_grad():
        for p in a.parameters():
            p.fill_(2.0)
        for p in b.parameters():
            p.fill_(6.0)
    update_target(a, b, 0.25)
    for p in a.parameters():
        assert_close(p, torch.full_like(p, 3.0))
    update_target(a, b)
    for p, q in zip(a.parameters(), b.parameters(), strict=True):
        assert_close(p, q)


@pytest.mark.parametrize(("double", "expected"), [(True, 2.0), (False, 4.5)])
def test_selection_and_scoring(double, expected):
    online = torch.tensor([[4.0, 0.0], [4.0, 0.0]], requires_grad=True)
    slow = torch.tensor([[2.0, 7.0], [2.0, 7.0]], requires_grad=True)
    target = dqn_target(torch.ones(2), torch.tensor([False, True]), online, slow, 0.5, double)
    assert_close(target, torch.tensor([expected, 1.0]))
    assert not target.requires_grad


def test_returns_and_gae_limits():
    r = torch.tensor([[1.0, 2.0], [3.0, -1.0], [5.0, 0.0]])
    d = torch.tensor([[False, False], [True, False], [True, True]])
    v = torch.tensor([[2.0, 1.0], [0.2, 0.5], [1.0, 1.0]])
    nv = torch.cat((v[1:], torch.full_like(v[:1], 77.0)))
    g = discounted_returns(r, d, 0.5)
    assert_close(g, torch.tensor([[2.5, 1.5], [3.0, -1.0], [5.0, 0.0]]))
    assert_close(gae(r, v, nv, d, gamma=0.5, lam=1), g - v)
    assert_close(gae(r, v, nv, d, gamma=0.5, lam=0), r + 0.5 * (~d) * nv - v)


def test_gae_bootstraps_at_collector_reset_but_cuts_trace():
    r = torch.tensor([1.0, 100.0])
    d = torch.tensor([False, True])
    nv = torch.tensor([4.0, 1000.0])
    actual = gae(
        r, torch.zeros(2), nv, d, gamma=0.25, lam=0.9, boundaries=torch.tensor([True, True])
    )
    assert_close(actual, torch.tensor([2.0, 100.0]))


def test_baseline_excludes_current_lane():
    returns = torch.tensor([[1.0, 4.0, 7.0]])
    credit = leave_one_out(returns)
    assert_close(credit, torch.tensor([[-4.5, 0.0, 4.5]]))
    with pytest.raises(ValueError):
        leave_one_out(returns[:, :1])


def test_ppo_clipping_sign_and_gradient():
    ratios = torch.tensor([1.5, 0.5, 1.5, 0.5], requires_grad=True)
    old = torch.zeros(4, requires_grad=True)
    obj, _ = clipped_surrogate(ratios.log(), old, torch.tensor([1.0, 1.0, -1.0, -1.0]))
    assert_close(obj, torch.tensor([1.2, 0.5, -1.5, -0.8]))
    obj.sum().backward()
    assert_close(ratios.grad, torch.tensor([0.0, 1.0, -1.0, 0.0]))
    assert old.grad is None


def test_squashed_normal_matches_change_of_variables():
    params = torch.tensor([[0.2, -0.1], [0.4, 0.3]], dtype=torch.float64, requires_grad=True)
    noise = torch.tensor([-0.4, 0.75], dtype=torch.float64)
    a, lp = sample_force(params, noise)
    expected = -0.5 * noise**2 - 0.5 * np.log(2 * np.pi) - params[:, 1] - torch.log1p(-(a**2))
    assert_close(lp, expected)
    assert torch.isfinite(log_squash_jacobian(torch.tensor([-100.0, 100.0]))).all()
    assert torch.autograd.gradcheck(lambda x: sample_force(x, noise), params)


def test_sac_takes_lower_critic_and_masks_entropy_after_termination():
    r = torch.ones(3)
    q = torch.tensor([3.0, 5.0, 50.0], requires_grad=True)
    target = soft_target(
        r, torch.tensor([False, False, True]), q, torch.tensor([7.0, 2.0, 9.0]), -r, 0.3, 0.5
    )
    assert_close(target, torch.tensor([2.65, 2.15, 1.0]))
    assert not target.requires_grad


def test_student_trajectories_keep_expert_labels():
    net = mlp(3, 3)
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
    # Tied scores select action 0 even though the initial optimal action is coast.
    initial = torch.tensor([[0.0, 0.0, 1.0]])
    x, labels = demonstrate(initial, Controller("bc", net))
    assert labels[0] == 1 and x[1, 0] < 0
    assert labels[-1] == 2
    expert, _ = demonstrate(initial)
    assert torch.all(expert[:, 0] == 0)


def test_dagger_and_bc_match_initial_round_and_budget():
    one = imitate("bc", rounds=1, epochs=3)
    two = imitate("dagger", rounds=1, epochs=3)
    assert one.steps == two.steps == 6 * 24
    assert one.history == two.history
    for p, q in zip(
        one.controller.net.parameters(), two.controller.net.parameters(), strict=True
    ):
        assert_close(p, q)
