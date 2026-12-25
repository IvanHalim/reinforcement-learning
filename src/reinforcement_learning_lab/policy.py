"""Episodic REINFORCE, synchronous advantage actor-critic and clipped PPO."""

import torch
from torch import Tensor, nn
from torch.distributions import Categorical
from torch.optim import Adam

from .dock import ACTIONS, HORIZON, OBS, Controller, Fit, batches, mlp, move, snapshot


def discounted_returns(rewards: Tensor, terminal: Tensor, gamma=0.98):
    """Backward reward-to-go for complete trajectories, time on axis 0."""
    if rewards.shape != terminal.shape or rewards.numel() == 0 or not 0 <= gamma <= 1:
        raise ValueError("Check shapes and discount")
    carry = torch.zeros_like(rewards[0])
    out = torch.empty_like(rewards)
    for t in range(len(rewards) - 1, -1, -1):
        carry = rewards[t] + gamma * (~terminal[t]) * carry
        out[t] = carry
    return out


def gae(rewards, values, next_values, terminal, *, gamma=0.98, lam=0.95, boundaries=None):
    """GAE with separate masks for value bootstrapping and trace recursion.

    next_values must use the actual successor, including the last observation
    of a truncated trajectory. boundaries may additionally mark reset points.
    """
    if not 0 <= gamma <= 1 or not 0 <= lam <= 1:
        raise ValueError("Discount and lambda must be in [0,1]")
    if not rewards.numel() or any(
        x.shape != rewards.shape for x in (values, next_values, terminal)
    ):
        raise ValueError("Expected equal nonempty time-major shapes")
    if boundaries is not None and boundaries.shape != terminal.shape:
        raise ValueError("Boundary mask must match terminal mask")
    cuts = terminal if boundaries is None else (terminal | boundaries)
    residual = rewards + gamma * (~terminal) * next_values - values
    return discounted_returns(residual, cuts, gamma * lam)


def leave_one_out(returns):
    """Subtract the mean of *other* simultaneous independent episodes at every time."""
    n = returns.shape[1]
    if n < 2:
        raise ValueError("Need two or more episodes to form a baseline")
    return returns - (returns.sum(dim=1, keepdim=True) - returns) / (n - 1)


def clipped_surrogate(logp, old_logp, advantage, clip=0.2):
    """Return the per-item PPO objective to maximize and the unclipped ratio."""
    if not 0 < clip < 1:
        raise ValueError("clip must be in (0,1)")
    ratio = (logp - old_logp.detach()).exp()
    bounded = ratio.clamp(1 - clip, 1 + clip)
    return torch.minimum(ratio * advantage, bounded * advantage), ratio


@torch.no_grad()
def rollout(net, initial):
    """One complete, on-policy batch. All lanes finish together."""
    states, actions, rewards, ends, logps = [], [], [], [], []
    state = initial
    for _ in range(HORIZON):
        dist = Categorical(logits=net(state))
        action = dist.sample()
        states.append(state)
        actions.append(action)
        logps.append(dist.log_prob(action))
        state, r, done = move(state, action.float() - 1.0)
        rewards.append(r)
        ends.append(done)
    return tuple(torch.stack(part) for part in [states, actions, rewards, ends, logps])


def _optimize(loss, optimizer, net):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()


@torch.random.fork_rng(devices=[])
def train_policy(
    method="ppo",
    seed=7,
    rounds=72,
    lanes=16,
    *,
    gamma=0.98,
    lam=0.95,
    clip=0.2,
    epochs=4,
    baseline=True,
):
    """Train at most one rollout before refreshing the old policy.

    REINFORCE uses a time-specific leave-one-out baseline by default. A2C
    and PPO fit a separate state-value network to frozen lambda returns.
    """
    if method not in ("reinforce", "a2c", "ppo") or epochs < 1:
        raise ValueError("Choose reinforce, a2c or ppo and positive epochs")
    data = batches(rounds, lanes, seed)
    torch.manual_seed(seed)
    actor = mlp(OBS, ACTIONS)
    critic = mlp(OBS, 1)
    policy = Controller(method, actor)
    opt = Adam(actor.parameters(), lr=0.0025 if method == "ppo" else 0.006)
    vopt = Adam(critic.parameters(), lr=0.006)
    horizon_weights = gamma ** torch.arange(HORIZON, dtype=torch.float32)[:, None]
    history = []
    updates = 0
    snapshot(history, policy, 0, 0)
    for i, start in enumerate(data, 1):
        x, a, r, done, old_logp = rollout(actor, start)
        with torch.no_grad():
            if method == "reinforce":
                g = discounted_returns(r, done, gamma)
                advantage = leave_one_out(g) if baseline else g
                advantage = advantage * horizon_weights
            else:
                values = critic(x).squeeze(-1)
                successor = torch.cat([values[1:], torch.zeros_like(values[:1])])
                adv = gae(r, values, successor, done, gamma=gamma, lam=lam)
                targets = (values + adv).flatten()
                advantage = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        flat = x.flatten(0, 1)
        actions = a.flatten()
        weights = advantage.flatten()
        old = old_logp.flatten()
        count = len(flat)
        batch_size = min(128, count) if method == "ppo" else count
        clip_sum = entropy_sum = kl_sum = 0.0
        used = 0
        for _ in range(epochs if method == "ppo" else 1):
            for ids in torch.randperm(count).split(batch_size):
                dist = Categorical(logits=actor(flat[ids]))
                logp = dist.log_prob(actions[ids])
                entropy = dist.entropy().mean()
                if method == "ppo":
                    surrogate, ratio = clipped_surrogate(logp, old[ids], weights[ids], clip)
                    actor_loss = -surrogate.mean() - 0.01 * entropy
                    with torch.no_grad():
                        clip_sum += float(((ratio - 1).abs() > clip).sum())
                        kl_sum += float(((ratio - 1) - (logp - old[ids])).sum())
                else:
                    actor_loss = -(logp * weights[ids]).mean()
                    if method == "a2c":
                        actor_loss = actor_loss - 0.01 * entropy
                _optimize(actor_loss, opt, actor)
                if method != "reinforce":
                    value_loss = (critic(flat[ids]).squeeze(-1) - targets[ids]).square().mean()
                    _optimize(value_loss, vopt, critic)
                used += len(ids)
                entropy_sum += float(entropy.detach()) * len(ids)
                updates += 1
        if i % max(1, rounds // 12) == 0 or i == rounds:
            stats = {"train_return": float(r.sum(0).mean()), "entropy": entropy_sum / used}
            if method == "ppo":
                stats.update(clip_fraction=clip_sum / used, approx_kl=kl_sum / used)
            if method != "reinforce":
                stats["value_mse"] = float(value_loss.detach())
            snapshot(history, policy, i * count, updates, **stats)
    return Fit(policy, history, rounds * lanes * HORIZON, updates)
