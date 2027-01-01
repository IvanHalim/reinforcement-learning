"""Shared figures for the two frozen-controller studies and notebooks."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from .plots import GOLD, INK, NAMES, ORANGE, TEAL, VIOLET, style

LABELS = {
    "uniform": "Uniform",
    "epsilon-greedy": "ε-greedy",
    "ucb1": "UCB1",
    "thompson": "Thompson",
}


def mean_se(samples):
    """Average over replications, conditional on the arm distributions."""
    se = samples.std(axis=0, ddof=1) / np.sqrt(len(samples)) if len(samples) > 1 else None
    return samples.mean(axis=0), se


def bandit_figure(study, title):
    """Show the cost and allocation of exploration under known Bernoulli means."""
    style()
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.8), layout="constrained")
    arms = np.arange(len(study.means))
    rounds = np.arange(1, study.potential.shape[1] + 1)
    for i, (method, trace) in enumerate(study.traces.items()):
        label = LABELS[method]
        curves = (trace.gaps.cumsum(1), trace.optimal.cumsum(1) / rounds)
        for ax, curve in zip(axes[:2], curves, strict=True):
            mean, se = mean_se(curve)
            (line,) = ax.plot(
                rounds, mean, label=label, lw=2, marker="o" if len(rounds) == 1 else None
            )
            if se is not None:
                ax.fill_between(
                    rounds, mean - se, mean + se, color=line.get_color(), alpha=0.16
                )
        pulls, error = mean_se(trace.pulls)
        axes[2].bar(
            arms + (i - 1.5) * 0.2,
            pulls,
            0.19,
            yerr=error,
            error_kw=dict(ecolor=INK, lw=1, capsize=2),
        )
    axes[0].set(
        title="Cumulative pseudo-regret", xlabel="Round", ylabel="Expected rewards lost"
    )
    axes[1].set(title="Optimal pulls so far", xlabel="Round", ylim=(-0.02, 1.04))
    axes[1].yaxis.set_major_formatter(PercentFormatter(1, 0))
    axes[2].set(title="Mean pulls per arm", xlabel="Arm (true mean)")
    axes[2].set_xticks(
        arms,
        [f"{i} ({p:g})" for i, p in enumerate(study.means)],
        rotation=45 if len(arms) > 4 else 0,
    )
    for ax in axes:
        ax.grid(axis="y")
    fig.legend(
        *axes[0].get_legend_handles_labels(), ncols=4, loc="outside lower center", fontsize=9
    )
    fig.suptitle(title, weight="bold", color=INK)
    return fig


def controller_figure(studies):
    """Compare with each fixed arm on the same online starts."""
    style()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.4, 4.5), sharey=True, layout="constrained")
    methods = list(next(iter(studies.values())).traces)
    y = np.arange(len(methods))
    for i, (seed, study) in enumerate(studies.items()):
        scores = [study.traces[m].metrics() for m in methods]
        offset = (i - (len(studies) - 1) / 2) * 0.68 / len(studies)
        for panel, key in ((ax, "reward"), (bx, "cost")):
            mean, se = mean_se(np.stack([s[key] for s in scores], axis=1))
            panel.errorbar(
                mean, y + offset, xerr=se, fmt="o", capsize=2, ms=5, label=f"Seed {seed}"
            )
    ax.set_yticks(y, [LABELS.get(m) or "Fixed " + NAMES[m] for m in methods])
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1, 1))
    ax.set(title="Parking rate", xlabel="Fraction of episodes parked")
    bx.axvline(0, color=INK, lw=1, ls="--")
    bx.set(title="Shortfall against reference choice", xlabel="Fewer parks over the full run")
    for panel in (ax, bx):
        panel.grid(axis="x")
        panel.axhline(len(LABELS) - 0.5, color="#bfccd6", lw=1)
    fig.legend(*ax.get_legend_handles_labels(), ncols=3, loc="outside lower center", fontsize=9)
    return fig


def sweep_figure(runs):
    """Show equally weighted checkpoint means with individual checkpoints as dots."""
    style()
    fig, panels = plt.subplots(2, 2, figsize=(10, 6.4), layout="constrained")
    gains = sorted({r.gain for r in runs})
    metrics = {
        "return": "Mean undiscounted return",
        "worst_decile": "Worst-decile return",
        "parked": "Parked at tick 24",
        "effort": "Mean squared force",
    }
    for ax, (metric, title) in zip(panels.flat, metrics.items(), strict=True):
        for name in ("discrete-feedback", "ppo", "double-dqn", "feedback", "sac"):
            rows = [r for r in runs if r.method == name]
            values = [np.mean([r.scores[metric] for r in rows if r.gain == g]) for g in gains]
            # SAC and continuous feedback can overlap exactly at 100% parking.
            label = "Continuous feedback" if name == "feedback" else NAMES[name]
            (line,) = ax.plot(
                gains, values, "o--" if name == "sac" else "o-", ms=4, lw=2, label=label
            )
            if rows[0].seed is not None:
                ax.scatter(
                    [r.gain for r in rows],
                    [r.scores[metric] for r in rows],
                    color=line.get_color(),
                    s=18,
                    alpha=0.45,
                )
        ax.set(title=title, xticks=gains)
        ax.grid(axis="y")
    for ax in panels[-1]:
        ax.set_xlabel("Motor gain")
    panels[1, 0].yaxis.set_major_formatter(PercentFormatter(1, 0))
    fig.legend(
        *panels[0, 0].get_legend_handles_labels(),
        ncols=5,
        loc="outside lower center",
        fontsize=9,
    )
    return fig


def failure_figure(runs):
    """Pooled PPO failure counts under a one-step intervention."""
    style()
    fig, ax = plt.subplots(figsize=(8.6, 3.3), layout="constrained")
    gains = sorted({r.gain for r in runs})
    x = np.arange(len(gains))
    total = np.zeros(len(gains), dtype=int)
    for case, label, color in (
        ("more", "Higher reward", TEAL),
        ("tie", "Tie", GOLD),
        ("less", "Lower reward", ORANGE),
        ("infeasible", "No legal park", VIOLET),
    ):
        counts = [
            sum(r.scores[case] for r in runs if r.gain == g and r.method == "ppo")
            for g in gains
        ]
        ax.bar(x, counts, bottom=total, width=0.62, color=color, label=label)
        total += counts
    for i, count in enumerate(total):
        ax.annotate(
            str(count), (i, count), xytext=(0, 4), textcoords="offset points", ha="center"
        )
    ax.set_ylim(0, max(1, total.max()) * 1.18)
    ax.set_xticks(x, [str(g) for g in gains])
    ax.set(title="Best parking action at tick 24", ylabel="PPO failures", xlabel="Motor gain")
    ax.grid(axis="y")
    ax.legend(ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.23), fontsize=9)
    return fig


def save(figure, path):
    figure.savefig(path, dpi=140, bbox_inches="tight", pad_inches=0.15)
    plt.close(figure)
