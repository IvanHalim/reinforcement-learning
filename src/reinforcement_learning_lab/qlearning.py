"""A deep Q network, target copies and a switch for Double DQN."""

from copy import deepcopy

import torch
from torch.nn import functional as F
from torch.optim import Adam

from .dock import ACTIONS, HORIZON, OBS, Controller, Fit, batches, mlp, move, snapshot
from .replay import Batch, Replay, update_target


@torch.no_grad()
def dqn_target(reward, terminal, online_next, target_next, gamma=0.98, double=True):
    """Double DQN selects with the online network and scores with the target."""
    if double:
        choice = online_next.argmax(1, keepdim=True)
        following = target_next.gather(1, choice).squeeze(1)
    else:
        following = target_next.max(1).values
    return reward + gamma * (~terminal) * following


@torch.random.fork_rng(devices=[])
def train_dqn(seed=7, rounds=72, lanes=16, *, double=True, gamma=0.98, sync=64, capacity=20000):
    if sync < 1 or capacity < max(lanes, 256) or not 0 <= gamma <= 1:
        raise ValueError("Check target interval, discount and replay capacity")
    data = batches(rounds, lanes, seed)
    torch.manual_seed(seed)
    net = mlp(OBS, ACTIONS)
    target = deepcopy(net).requires_grad_(False)
    agent = Controller("double-dqn" if double else "dqn", net)
    replay = Replay(capacity)
    rng = torch.Generator().manual_seed(seed + 311)
    opt = Adam(net.parameters(), lr=0.0025)
    updates = steps = 0
    history = []
    snapshot(history, agent, steps, updates)
    for i, state in enumerate(data, 1):
        returns = torch.zeros(lanes)
        for _ in range(HORIZON):
            eps = max(0.06, 1.0 - steps / (rounds * lanes * HORIZON * 0.7))
            with torch.no_grad():
                action = torch.where(
                    torch.rand(lanes) < eps,
                    torch.randint(ACTIONS, (lanes,)),
                    net(state).argmax(1),
                )
            following, r, done = move(state, action.float() - 1.0)
            replay.add(Batch(state, action, r, following, done))
            state = following
            steps += lanes
            returns += r
            if replay.size < 256:
                continue
            b = replay.sample(128, rng)
            with torch.no_grad():
                y = dqn_target(
                    b.reward, b.terminal, net(b.next_state), target(b.next_state), gamma, double
                )
            scores = net(b.state).gather(1, b.action[:, None]).squeeze(1)
            loss = F.smooth_l1_loss(scores, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0, error_if_nonfinite=True)
            opt.step()
            updates += 1
            if updates % sync == 0:
                update_target(target, net)
        if i % max(1, rounds // 12) == 0 or i == rounds:
            stats = {"epsilon": eps, "train_return": float(returns.mean())}
            if updates:
                stats["huber"] = float(loss.detach())
            snapshot(history, agent, steps, updates, **stats)
    return Fit(agent, history, steps, updates)
