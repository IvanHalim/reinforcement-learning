"""A finite-horizon, vectorized control problem. No simulator or display required."""

from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor, nn

HORIZON = 24
OBS = 3
ACTIONS = 3
TEST_SEED = 32071
VALID_SEED = 21043


def starts(n: int, seed: int) -> Tensor:
    """Sample position, velocity and fraction of the episode remaining."""
    if n < 1 or seed < 0:
        raise ValueError("Use a positive number of starts and a nonnegative seed")
    u = torch.rand(n, 2, generator=torch.Generator().manual_seed(seed))
    return torch.stack((2.8 * u[:, 0] - 1.4, 0.8 * u[:, 1] - 0.4, torch.ones(n)), dim=1)


def move(state: Tensor, force: Tensor, gain: float = 0.24) -> tuple[Tensor, Tensor, Tensor]:
    """One simultaneous step. Actions are bounded. There is no automatic reset.

    The clock is observed and reaching zero is a true terminal event.
    Position is constrained by the track, velocity by the motor governor.
    """
    if state.ndim != 2 or state.shape[1] != OBS or force.shape != state.shape[:1]:
        raise ValueError("Expected a (batch,3) state and a (batch,) force")
    x, v, left = state.unbind(1)
    a = force.clamp(-1.0, 1.0)
    velocity = (0.88 * v + gain * a).clamp(-1.0, 1.0)
    position = (x + 0.25 * velocity).clamp(-2.5, 2.5)
    remaining = (torch.round(left * HORIZON) - 1).clamp(min=0) / HORIZON
    reward = 1 - position.abs() - 0.25 * velocity.square() - 0.025 * a.square()
    return torch.stack((position, velocity, remaining), dim=1), reward, remaining == 0


def feedback(state: Tensor) -> Tensor:
    """A hand-designed proportional and derivative controller, used as a reference."""
    return (-3.0 * state[:, 0] - 3.0 * state[:, 1]).clamp(-1, 1)


def mlp(inputs: int, outputs: int, hidden: int = 48) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(inputs, hidden),
        nn.Tanh(),
        nn.Linear(hidden, hidden),
        nn.Tanh(),
        nn.Linear(hidden, outputs),
    )


@dataclass
class Controller:
    """Scores are Q values or logits for discrete policies, Gaussian parameters for SAC."""

    name: str
    net: nn.Module

    def force(self, state):
        scores = self.net(state)
        if self.name == "sac":
            return scores[..., 0].tanh()
        return scores.argmax(-1).float() - 1

    def save(self, path):
        """Save inference weights only, without training/replay state."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"version": 1, "name": self.name, "weights": self.net.state_dict()}, path)

    @classmethod
    def load(cls, path):
        obj = torch.load(path, map_location="cpu", weights_only=True)
        if obj["version"] != 1:
            raise ValueError("Unrecognized checkpoint version")
        name = obj["name"]
        with torch.random.fork_rng(devices=[]):
            net = mlp(OBS, 2 if name == "sac" else ACTIONS)
        net.load_state_dict(obj["weights"])
        return cls(name, net.eval())


class Evaluation(NamedTuple):
    states: Tensor
    forces: Tensor
    rewards: Tensor

    @property
    def returns(self):
        return self.rewards.sum(0)

    @property
    def parked(self):
        return (self.states[-1, :, :2].abs() < 0.2).all(-1)

    def metrics(self):
        k = max(1, len(self.returns) // 10)
        return {
            "return": float(self.returns.mean()),
            "worst_decile": float(self.returns.sort().values[:k].mean()),
            "parked": float(self.parked.float().mean()),
            "effort": float(self.forces.square().mean()),
        }


@torch.no_grad()
def evaluate(
    policy: Controller | str, initial: Tensor | None = None, *, gain=0.24, action_seed=6563
):
    """Evaluate from paired starts, without advancing the training generators."""
    state = starts(256, TEST_SEED) if initial is None else initial
    if (
        state.ndim != 2
        or state.shape[1] != OBS
        or not len(state)
        or not torch.all(state[:, 2] == 1)
    ):
        raise ValueError("Use a nonempty batch of time-zero states")
    rng = torch.Generator().manual_seed(action_seed)
    history, actions, rewards = [state], [], []
    for _ in range(HORIZON):
        if isinstance(policy, Controller):
            force = policy.force(state)
        elif policy == "coast":
            force = torch.zeros(len(state))
        elif policy == "feedback":
            force = feedback(state)
        elif policy == "discrete-feedback":
            force = feedback(state).round()
        elif policy == "random":
            force = torch.randint(3, (len(state),), generator=rng).float() - 1
        else:
            raise ValueError("Unknown policy")
        state, reward, _ = move(state, force, gain)
        history.append(state)
        actions.append(force)
        rewards.append(reward)
    return Evaluation(torch.stack(history), torch.stack(actions), torch.stack(rewards))


@dataclass
class Fit:
    controller: Controller
    history: list[dict]
    steps: int
    updates: int


def snapshot(history, model, steps, updates, **diagnostics):
    """A development curve on fixed starts separate from the final test batch."""
    result = evaluate(model, starts(64, VALID_SEED))
    history.append(
        dict(
            steps=steps,
            updates=updates,
            validation_return=float(result.returns.mean()),
            **diagnostics,
        )
    )


def batches(rounds, lanes, seed):
    if rounds < 1 or lanes < 2 or seed < 0:
        raise ValueError("Expect positive rounds, at least two lanes and a nonnegative seed")
    # Use common start states across all algorithms, independent of action noise.
    return starts(rounds * lanes, seed + 500_000).reshape(rounds, lanes, OBS)
