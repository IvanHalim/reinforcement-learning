"""Small CPU ring buffer shared by DQN and SAC."""

from typing import NamedTuple

import torch
from torch import Tensor, nn

from .dock import OBS


class Batch(NamedTuple):
    state: Tensor
    action: Tensor
    reward: Tensor
    next_state: Tensor
    terminal: Tensor


class Replay:
    def __init__(self, capacity=20000, continuous=False):
        if capacity < 1:
            raise ValueError("Capacity must be positive")
        self.capacity = capacity
        self.pos = self.size = 0
        self.data = Batch(
            torch.empty(capacity, OBS),
            torch.empty(capacity, dtype=torch.float32 if continuous else torch.long),
            torch.empty(capacity),
            torch.empty(capacity, OBS),
            torch.empty(capacity, dtype=torch.bool),
        )

    @torch.no_grad()
    def add(self, batch: Batch):
        n = len(batch.state)
        if (
            n == 0
            or n > self.capacity
            or any(
                src.shape != (n, *dest.shape[1:])
                for dest, src in zip(self.data, batch, strict=True)
            )
        ):
            raise ValueError("Invalid transition batch size or shapes")
        indices = (torch.arange(n) + self.pos) % self.capacity
        for dest, src in zip(self.data, batch, strict=True):
            dest[indices] = src
        self.pos = (self.pos + n) % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample(self, n: int, generator: torch.Generator):
        if n < 1 or self.size == 0:
            raise ValueError("Need a nonempty buffer and a positive batch size")
        indices = torch.randint(self.size, (n,), generator=generator)
        return Batch(*(part[indices] for part in self.data))


@torch.no_grad()
def update_target(target: nn.Module, online: nn.Module, tau=1.0):
    """tau=1 copies the latest parameters. Smaller values implement Polyak averaging."""
    if not 0 < tau <= 1:
        raise ValueError("tau must be in (0,1]")
    for slow, fast in zip(target.parameters(), online.parameters(), strict=True):
        slow.lerp_(fast, tau)
