"""Matplotlib defaults shared between the notebooks and benchmark report."""

import matplotlib.pyplot as plt

BLUE = "#2460a4"
TEAL = "#00796a"
ORANGE = "#c04a2a"
GOLD = "#a46c09"
VIOLET = "#7657ac"
INK = "#192f47"


def style():
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.prop_cycle": plt.cycler(color=[BLUE, TEAL, ORANGE, VIOLET, GOLD]),
            "axes.labelcolor": INK,
            "text.color": INK,
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.titlepad": 11,
            "axes.edgecolor": "#bfccd6",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": "#44576a",
            "ytick.color": "#44576a",
            "grid.color": "#dce5ed",
            "axes.axisbelow": True,
            "legend.frameon": False,
            "font.size": 10,
            "image.interpolation": "nearest",
        }
    )


NAMES = {
    "dqn": "DQN",
    "double-dqn": "Double DQN",
    "ppo": "PPO",
    "sac": "SAC",
    "a2c": "A2C",
    "reinforce": "REINFORCE",
    "bc": "Cloning",
    "dagger": "DAgger",
    "random": "Random",
    "coast": "Coast",
    "feedback": "Feedback",
    "discrete-feedback": "Discrete feedback",
    "q": "Q-learning",
    "dyna": "Dyna-Q",
    "expected": "Expected SARSA",
    "sarsa": "SARSA",
}


def route(ax, path, env, title):
    """Draw a ridge path in cell coordinates, with row zero at the top."""
    import numpy as np
    from matplotlib.patches import Rectangle

    ax.add_patch(Rectangle((0.5, env.rows - 1.5), env.cols - 2, 1, color="#f9ddd0"))
    ax.text(
        (env.cols - 1) / 2, env.rows - 1, "Reset zone", ha="center", va="center", color=ORANGE
    )
    y, x = np.divmod(path, env.cols)
    ax.plot(x, y, "o-", lw=2.1, color=BLUE, ms=4)
    for col, label, color in [(0, "S", INK), (env.cols - 1, "G", TEAL)]:
        ax.text(
            col,
            env.rows - 1,
            label,
            weight="bold",
            color="white",
            ha="center",
            va="center",
            bbox=dict(boxstyle="circle,pad=.27", facecolor=color, edgecolor="none"),
        )
    ax.set(
        xlim=(-0.5, env.cols - 0.5),
        ylim=(env.rows - 0.5, -0.5),
        aspect="equal",
        xticks=np.arange(env.cols + 1) - 0.5,
        yticks=np.arange(env.rows + 1) - 0.5,
        title=title,
    )
    ax.tick_params(labelbottom=False, labelleft=False, length=0)
    ax.grid()


def learning(ax, fit, **kwargs):
    ax.plot(
        [h["steps"] for h in fit.history],
        [h["validation_return"] for h in fit.history],
        marker="o",
        lw=1.9,
        ms=3.8,
        label=NAMES[fit.controller.name],
        **kwargs,
    )
    ax.set(xlabel="Training transitions", ylabel="Mean validation return")
    ax.grid(axis="y")
