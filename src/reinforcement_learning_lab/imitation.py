"""Behavior cloning and dataset aggregation using matched teacher query budgets."""

import torch
from torch.nn.functional import cross_entropy
from torch.optim import Adam

from .dock import ACTIONS, HORIZON, OBS, Controller, Fit, batches, feedback, mlp, move, snapshot


@torch.no_grad()
def demonstrate(start, student=None):
    """Record expert labels on all visited states, including learner mistakes."""
    state = start
    xs, ys = [], []
    for _ in range(HORIZON):
        teacher = feedback(state).round()
        xs.append(state)
        ys.append((teacher + 1).long())
        action = teacher if student is None else student.force(state)
        state, _, _ = move(state, action)
    return torch.cat(xs), torch.cat(ys)


@torch.random.fork_rng(devices=[])
def imitate(method="dagger", seed=7, rounds=6, lanes=6, epochs=25):
    if method not in ("bc", "dagger") or epochs < 1:
        raise ValueError("Choose bc or dagger and a positive epoch count")
    data = batches(rounds, lanes, seed)
    torch.manual_seed(seed)
    model = Controller(method, mlp(OBS, ACTIONS))
    opt = Adam(model.net.parameters(), lr=0.008)
    inputs, labels, history = [], [], []
    snapshot(history, model, 0, 0)
    for i, start in enumerate(data, 1):
        # DAgger starts with one teacher round, then always executes the learner.
        student = model if method == "dagger" and i > 1 else None
        x, y = demonstrate(start, student)
        inputs.append(x)
        labels.append(y)
        X, Y = torch.cat(inputs), torch.cat(labels)
        for _ in range(epochs):
            loss = cross_entropy(model.net(X), Y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            accuracy = float((model.net(X).argmax(1) == Y).float().mean())
        snapshot(history, model, len(Y), i * epochs, label_accuracy=accuracy)
    return Fit(model, history, len(Y), rounds * epochs)
