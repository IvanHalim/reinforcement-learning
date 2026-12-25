"""Soft actor-critic for one bounded continuous action, with twin Q networks."""

import math
from copy import deepcopy

import torch
from torch import nn
from torch.distributions import Normal
from torch.nn.functional import softplus
from torch.optim import Adam

from .dock import HORIZON, OBS, Controller, Fit, batches, mlp, move, snapshot
from .replay import Batch, Replay, update_target


def log_squash_jacobian(raw):
    """Log derivative of tanh, evaluated stably even when tanh rounds to 1."""
    return 2 * (math.log(2.0) - raw - softplus(-2.0 * raw))


def sample_force(params, noise=None):
    """Reparameterized Gaussian followed by tanh and a change of density."""
    mean, log_std = params.unbind(-1)
    std = log_std.clamp(-5.0, 1.0).exp()
    normal = Normal(mean, std)
    raw = normal.rsample() if noise is None else mean + std * noise
    logp = normal.log_prob(raw) - log_squash_jacobian(raw)
    return raw.tanh(), logp


class TwinQ(nn.Module):
    def __init__(self):
        super().__init__()
        self.first, self.second = mlp(OBS + 1, 1), mlp(OBS + 1, 1)

    def forward(self, x, a):
        inputs = torch.cat((x, a.unsqueeze(-1)), dim=-1)
        return self.first(inputs).squeeze(-1), self.second(inputs).squeeze(-1)


@torch.no_grad()
def soft_target(rewards, terminal, q1, q2, logp, alpha, gamma=0.98):
    future = torch.minimum(q1, q2) - alpha * logp
    return rewards + gamma * (~terminal) * future


def _step(loss, optimizer, params):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(params, 10.0, error_if_nonfinite=True)
    optimizer.step()


@torch.random.fork_rng(devices=[])
def train_sac(
    seed=7,
    rounds=72,
    lanes=16,
    *,
    gamma=0.98,
    alpha=0.15,
    tune=True,
    target_entropy=-0.5,
    tau=0.02,
):
    """One critic, policy and optional log-temperature update per vector step."""
    if not 0 < tau <= 1 or not alpha > 0 or not 0 <= gamma <= 1:
        raise ValueError("Check tau, alpha and gamma")
    data = batches(rounds, lanes, seed)
    torch.manual_seed(seed)
    policy = Controller("sac", mlp(OBS, 2))
    critic = TwinQ()
    target = deepcopy(critic).requires_grad_(False)
    actor_opt = Adam(policy.net.parameters(), lr=0.001)
    q_opt = Adam(critic.parameters(), lr=0.002)
    log_alpha = torch.tensor(math.log(alpha), requires_grad=True)
    temp_opt = Adam([log_alpha], lr=0.002)
    buffer = Replay(max(20000, lanes), continuous=True)
    generator = torch.Generator().manual_seed(seed + 311)
    updates = steps = 0
    history = []
    snapshot(history, policy, 0, 0, alpha=alpha)
    for i, state in enumerate(data, 1):
        total = torch.zeros(lanes)
        for _ in range(HORIZON):
            with torch.no_grad():
                force = (
                    2 * torch.rand(lanes) - 1
                    if steps < 512
                    else sample_force(policy.net(state))[0]
                )
            following, r, done = move(state, force)
            buffer.add(Batch(state, force, r, following, done))
            steps += lanes
            state = following
            total += r
            if buffer.size < 512:
                continue
            b = buffer.sample(128, generator)
            temperature = log_alpha.detach().exp()
            with torch.no_grad():
                next_a, next_logp = sample_force(policy.net(b.next_state))
                y = soft_target(
                    b.reward,
                    b.terminal,
                    *target(b.next_state, next_a),
                    next_logp,
                    temperature,
                    gamma,
                )
            q1, q2 = critic(b.state, b.action)
            q_loss = (q1 - y).square().mean() + (q2 - y).square().mean()
            _step(q_loss, q_opt, critic.parameters())

            # Freeze Q parameters while retaining dQ/da for the policy update.
            critic.requires_grad_(False)
            a, logp = sample_force(policy.net(b.state))
            value = torch.minimum(*critic(b.state, a))
            loss = (temperature * logp - value).mean()
            _step(loss, actor_opt, policy.net.parameters())
            critic.requires_grad_(True)
            if tune:
                loss_alpha = -log_alpha * (logp.detach() + target_entropy).mean()
                _step(loss_alpha, temp_opt, [log_alpha])
            update_target(target, critic, tau)
            updates += 1
        if i % max(1, rounds // 12) == 0 or i == rounds:
            stats = {
                "alpha": float(log_alpha.detach().exp()),
                "train_return": float(total.mean()),
            }
            if updates:
                stats.update(
                    critic_loss=float(q_loss.detach()), entropy=float(-logp.detach().mean())
                )
            snapshot(history, policy, steps, updates, **stats)
    return Fit(policy, history, steps, updates)
