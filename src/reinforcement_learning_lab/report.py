"""Build readable local reports from the raw per-seed records."""

import csv
from collections import defaultdict

import numpy as np

DETAIL = {
    "walk": (
        "Random walk",
        "RMSE against exact hitting probabilities over seven starting states. The first column averages errors over training episodes, excluding initialization.",
        ["mean_rmse", "final_rmse"],
    ),
    "ridge": (
        "Ridge routes",
        "Training return and falls average over the final 100 episodes (20 in quick mode). Greedy return uses no exploration. Steps count real interactions. Simulated counts extra model updates.",
        ["train_return", "falls", "greedy_return", "steps", "simulated"],
    ),
    "dock": (
        "Docking",
        "DQN, Double DQN, REINFORCE, A2C and PPO choose among three motor settings. SAC uses continuous force. All see the same 256 test starts. Return and parking are higher-is-better. Effort is mean squared force. The lower tail averages the 25 lowest returns per policy and seed.",
        ["return", "parked", "worst_decile", "effort", "weak_return", "weak_parked"],
    ),
    "inspection": (
        "Costly readings",
        "Exact expectations under equally likely causes. The sensor is correct with probability 0.74. Each reading costs 0.045. Correct and incorrect decisions earn +1 and −1.",
        ["accuracy", "reads", "return"],
    ),
    "imitation": (
        "Imitating a controller",
        "Cloning samples expert trajectories. DAgger queries the expert on learner trajectories after the first round. The training label budgets match. Evaluation follows the same protocol as docking.",
        ["return", "parked", "worst_decile", "effort", "weak_return", "weak_parked"],
    ),
    "duel": (
        "Two-player learning",
        "Average gap uses time-averaged mixed strategies. Last gap uses the final pair of policies before the last update. The gap is the total gain available from unilateral best responses. Smaller is better.",
        ["average_gap", "last_gap", "row_payoff", "steps"],
    ),
}


def write_csv(path, rows, fields=None):
    if not rows and fields is None:
        return
    fields = fields or dict.fromkeys(k for row in rows for k in row)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def comparison(groups, path):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    from .plots import INK, NAMES, ORANGE, TEAL, style

    style()
    ys = np.arange(len(groups))
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(11.6, max(3.0, len(ys) * 0.43 + 1.55)))
    for ax, (metric, title) in zip(
        axes,
        [
            ("return", "Episode return"),
            ("parked", "Parked at finish"),
            ("effort", "Motor effort"),
        ],
        strict=True,
    ):
        for y, values in enumerate(groups.values()):
            a = np.mean(values[metric])
            b = np.mean(values["weak_" + metric])
            ax.plot([a, b], [y, y], c="#b4c7d4", lw=2.5, zorder=1)
            ax.scatter(a, y, color=TEAL, s=57, zorder=2)
            ax.scatter(
                b, y, color=ORANGE, edgecolor="white", lw=0.6, s=35, zorder=3, marker="D"
            )
        ax.set_title(title, loc="left", pad=12)
        ax.set_ylim(len(ys) - 0.45, -0.6)
        ax.grid(axis="x")
        ax.tick_params(axis="y", length=0, pad=10)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(False)
        if metric == "parked":
            ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        if metric != "return":
            ax.set_xlim(-0.045, 1.06)
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    axes[0].set_yticks(ys, labels=[NAMES.get(key, key) for key in groups], color=INK)
    legend = [
        Line2D([], [], color=c, marker=m, linestyle="none", ms=7, label=label)
        for c, m, label in [(TEAL, "o", "Standard motor"), (ORANGE, "D", "Weaker motor")]
    ]
    fig.legend(handles=legend, loc="lower center", ncols=2)
    fig.subplots_adjust(
        left=0.175, right=0.985, wspace=0.17, bottom=0.18 if len(ys) > 5 else 0.28, top=0.87
    )
    fig.savefig(path, dpi=145, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def report(meta, out):
    from .plots import NAMES

    studies = {}
    for rec in meta["records"]:
        metrics = studies.setdefault(rec["study"], {}).setdefault(
            rec["method"], defaultdict(list)
        )
        for k, v in rec["scores"].items():
            metrics[k].append(v)
    lines = [
        "# Experiment results",
        "",
        "**Short smoke test.** Use the full budget before interpreting differences."
        if meta["quick"]
        else "Full training budgets.",
        "",
        "Training seeds "
        + ", ".join(map(str, meta["seeds"]))
        + ". Cells summarize the mean ± sample standard deviation across training seeds. Fixed baselines and single runs show a single number. Rates use a 0–1 scale.",
        "",
    ]
    links = [
        ("metrics.csv", "Metrics"),
        ("results.json", "Metadata and records"),
        ("curves.csv", "Learning curves"),
        ("episodes.csv", "Individual test episodes"),
    ]
    lines.extend(
        [
            " · ".join(f"[{label}]({file})" for file, label in links if (out / file).is_file()),
            "",
        ]
    )
    for key, groups in studies.items():
        title, note, keys = DETAIL[key]
        lines.extend(["## " + title, "", note, ""])
        if key in ("dock", "imitation"):
            comparison(groups, out / (key + ".png"))
            lines.extend(
                [
                    "The weak motor uses 0.15 acceleration per unit of force instead of 0.24. The policy receives no additional training.",
                    "",
                    f"![{title} across two motor settings]({key}.png)",
                    "",
                ]
            )
        lines.extend(
            [
                "| Method | "
                + " | ".join(k.replace("_", " ").title().replace("Rmse", "RMSE") for k in keys)
                + " |",
                "|---|" + "---:|" * len(keys),
            ]
        )
        for name, values in groups.items():
            row = []
            for metric in keys:
                vals = values[metric]
                fmt = ".0f" if metric in ("steps", "simulated") else ".4f"
                cell = f"{np.mean(vals):{fmt}}"
                if len(vals) > 1:
                    cell += f" ± {np.std(vals, ddof=1):{fmt}}"
                row.append(cell)
            lines.append("| " + NAMES.get(name, name) + " | " + " | ".join(row) + " |")
        lines.append("")
    saved = [r for r in meta["records"] if "checkpoint" in r]
    if saved:
        lines.extend(
            [
                "## Inference checkpoints",
                "",
                "Load these files with the package's `Controller.load` method. Each file contains only the policy definition tag and weights. Training state is excluded.",
                "",
            ]
        )
        for name in dict.fromkeys(r["method"] for r in saved):
            links = [
                f"[seed {r['seed']}]({r['checkpoint']})" for r in saved if r["method"] == name
            ]
            lines.append("- " + NAMES.get(name, name) + " · " + " · ".join(links))
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
