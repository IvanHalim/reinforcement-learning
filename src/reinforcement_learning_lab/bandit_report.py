"""Export independent runs, hidden potential outcomes and online selection costs."""

import numpy as np

from .bandits import ARMS, METHODS, SCENARIOS, docking, synthetic
from .plots import NAMES
from .report import write_csv
from .study_plots import LABELS, bandit_figure, controller_figure, mean_se, save


def _record(study, scenario, seed, out, rows):
    """All per-round arrays share replication and round axes. No object arrays."""
    raw = dict(means=study.means, potential=study.potential)
    if study.reference is not None:
        raw["reference"] = study.reference
    records = []
    for method, trace in study.traces.items():
        ids = dict(scenario=scenario, checkpoint_seed=seed, method=method)
        for key in ("actions", "rewards", "returns", "effort"):
            values = getattr(trace, key)
            if values is not None:
                raw[f"{method}_{key}"] = values
        metrics = trace.metrics()
        metrics.update({f"pulls_{arm}": counts for arm, counts in enumerate(trace.pulls.T)})
        for i in range(len(trace.actions)):
            rows.append({**ids, "replication": i, **{k: v[i] for k, v in metrics.items()}})
        scores, errors = {}, {}
        for key, values in metrics.items():
            mean, se = mean_se(values.astype(float))
            scores[key] = float(mean)
            errors[key] = float(se) if se is not None else None
        records.append(dict(**ids, scores=scores, se=errors))
    np.savez_compressed(out / f"{scenario}.npz", **raw)
    return records


def _table(records, columns):
    yield "| Method | " + " | ".join(columns.values()) + " |"
    yield "|---|" + "---:|" * len(columns)
    for row in records:
        name = row["method"]
        label = LABELS.get(name) or "Fixed " + NAMES[name]
        values = []
        for key in columns:
            mean, se = row["scores"][key], row["se"][key]
            digits = 2 if key in ("cost", "pseudo_regret") else 4
            cell = f"{mean:.{digits}f}"
            if se is not None:
                cell += f" ± {se:.{digits}f}"
            values.append(cell)
        yield "| " + label + " | " + " | ".join(values) + " |"


def run_study(args, out):
    common = dict(
        replications=args.replications or (8 if args.quick else 100),
        epsilon=0.1 if args.epsilon is None else args.epsilon,
        prior=args.prior or (1.0, 1.0),
    )
    scenarios = {"custom": args.probabilities} if args.probabilities else SCENARIOS
    horizon = args.horizon or (40 if args.quick else 500)
    online = dict(
        **common,
        horizon=args.dock_horizon or (30 if args.quick else 200),
        gain=args.gain or 0.24,
        environment_seed=30001,
        policy_seed=40001,
        reference_seed=50001,
        reference_n=256 if args.quick else 4096,
    )
    records, rows, experiments = [], [], {}
    lines = [
        "# Learning from one outcome per round",
        "",
        "**Quick check.**" if args.quick else "**Stationary bandits.**",
        "",
        f"Each condition has {common['replications']} independent replications. Tables, ribbons and bars show means with one standard error when available. The methods share hidden outcomes within each replication and have separate random streams. ε-greedy uses ε = {common['epsilon']:g}. Thompson sampling starts with Beta({common['prior'][0]:g}, {common['prior'][1]:g}).",
        "",
        "[Settings and summaries](results.json) · [Per-replication metrics and pull counts](metrics.csv)",
        "",
        "## Synthetic arms",
        "",
        f"Each run lasts {horizon} rounds. The evaluator sums the best mean minus each chosen mean for cumulative pseudo-regret. Any maximizer counts as optimal. Realized reward is the observed fraction of successes, which can differ even when pseudo-regret is zero.",
        "",
    ]
    for i, (name, means) in enumerate(scenarios.items()):
        cfg = dict(
            **common,
            probabilities=means,
            horizon=horizon,
            environment_seed=10001 + i,
            policy_seed=20001 + i,
        )
        study = synthetic(**cfg)
        experiments[name] = cfg
        summary = _record(study, name, None, out, rows)
        records.extend(summary)
        save(bandit_figure(study, name.title() + " arms"), out / f"{name}.png")
        lines.extend(
            [
                f"### {name.title()} arms",
                "",
                f"True means {', '.join(map(str, means))} · [Round data]({name}.npz)",
                "",
                *_table(
                    summary,
                    dict(
                        reward="Realized reward",
                        pseudo_regret="Cumulative pseudo-regret",
                        optimal="Optimal fraction",
                    ),
                ),
                "",
                f"![Regret, optimal pulls and arm counts]({name}.png)",
                "",
            ]
        )
        print(
            name,
            "· mean cumulative pseudo-regret",
            " ".join(f"{r['method']}={r['scores']['pseudo_regret']:.2f}" for r in summary),
        )

    lines.extend(
        [
            "## Which controller to trust?",
            "",
            f"At fixed gain {online['gain']:g}, choose before seeing a fresh start. Each of the {online['horizon']} choices commits to 24 ticks. Only the parking bit reaches the learner. Return and mean squared force are separate evaluation metrics. Revealing the start first would enable contextual selection.",
            "",
            f"Choose one fixed arm using {online['reference_n']} independent reference starts, breaking ties by arm order. Shortfall counts how many more times that arm parked on the same online starts. It includes exploration and mistaken choices, and can be negative. Estimated pseudo-regret uses the reference rates. Both comparisons are conditional on those estimates and checkpoints.",
            "",
            "![Online performance and observed shortfall](controllers.png)",
            "",
        ]
    )
    studies = {}
    for seed in args.seeds:
        name = f"dock-{seed}"
        study = studies[seed] = docking(args.policies, seed, **online)
        best = ARMS[study.best_arm]
        experiments[name] = dict(
            **online,
            checkpoint_seed=seed,
            arms=ARMS,
            reference_means=study.means.tolist(),
            reference_choice=best,
        )
        summary = _record(study, name, seed, out, rows)
        records.extend(summary)
        rates = ", ".join(
            f"{NAMES[arm]} {p:.2%}" for arm, p in zip(ARMS, study.means, strict=True)
        )
        lines.extend(
            [
                f"### Checkpoint seed {seed}",
                "",
                f"Reference estimates in arm order are {rates}. The fixed comparison uses **{NAMES[best]}**. [Round and reference data]({name}.npz)",
                "",
                *_table(
                    summary,
                    {
                        "reward": "Parked",
                        "cost": "Shortfall (parks)",
                        "pseudo_regret": "Est. pseudo-regret",
                        "return": "Mean return",
                        "effort": "Effort",
                    },
                ),
                "",
            ]
        )
        print(
            name,
            "· observed shortfall vs",
            best,
            " ".join(
                f"{r['method']}={r['scores']['cost']:.2f}"
                for r in summary
                if r["method"] in METHODS
            ),
        )
    save(controller_figure(studies), out / "controllers.png")
    write_csv(out / "metrics.csv", rows)
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dict(
        experiments=experiments,
        policy_stream_ids={m: i + 1 for i, m in enumerate(METHODS)},
        records=records,
    )
