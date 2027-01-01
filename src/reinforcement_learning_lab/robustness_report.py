"""Export paired frozen-controller evaluations and the offline PPO audit."""

import csv
from collections import defaultdict
from itertools import combinations

import numpy as np

from .dock import TEST_SEED
from .plots import NAMES
from .report import write_csv
from .robustness import CASES, FORCES, GAINS, examples, paired, paired_summary, sweep
from .study_plots import failure_figure, save, sweep_figure


def _key(run):
    return dict(batch=run.batch, gain=run.gain, method=run.method, checkpoint_seed=run.seed)


def _episodes(runs, out):
    """Stream one row per start, with a second table of all three PPO alternatives."""
    with (
        (out / "episodes.csv").open("w", newline="", encoding="utf-8") as episodes,
        (out / "alternatives.csv").open("w", newline="", encoding="utf-8") as alternatives,
    ):
        log, audit = csv.writer(episodes), csv.writer(alternatives)
        log.writerow(
            [
                *_key(runs[0]),
                "start",
                "x0",
                "v0",
                "return",
                "effort",
                "x24",
                "v24",
                "parked",
                "outcome",
            ]
        )
        audit.writerow(
            [
                *_key(runs[0]),
                "start",
                "x23",
                "v23",
                "chosen",
                "force",
                "x24",
                "v24",
                "reward",
                "parked",
                "case",
                "best_parking_force",
                "delta",
            ]
        )
        for run in runs:
            key = list(_key(run).values())
            e, d = run.evaluation, run.diagnosis
            initial, previous, final = e.states[[0, -2, -1], :, :2].tolist()
            returns, effort = e.returns.tolist(), e.forces.square().mean(0).tolist()
            parked, chosen = e.parked.int().tolist(), e.forces[-1].int().tolist()
            for i in range(len(initial)):
                log.writerow(
                    [
                        *key,
                        i,
                        *initial[i],
                        returns[i],
                        effort[i],
                        *final[i],
                        parked[i],
                        run.failure[i],
                    ]
                )
                if d is not None:
                    best = None if np.isnan(d.best_force[i]) else int(d.best_force[i])
                    delta = None if best is None else float(d.delta[i])
                    for j, force in enumerate(FORCES):
                        audit.writerow(
                            [
                                *key,
                                i,
                                *previous[i],
                                chosen[i],
                                force,
                                *d.states[i, j, :2].tolist(),
                                float(d.rewards[i, j]),
                                int(d.parked[i, j]),
                                d.case[i],
                                best,
                                delta,
                            ]
                        )


def _comparisons(runs):
    """Pair gains, compare like action spaces and reproduce the PPO–SAC contrast."""
    index = {(r.method, r.seed, r.gain): r for r in runs}
    gains = sorted({r.gain for r in runs})
    for method, seed in dict.fromkeys((r.method, r.seed) for r in runs):
        for low, high in combinations(gains, 2):
            yield paired(index[method, seed, low], index[method, seed, high])
    for run in runs:
        if run.seed is not None:
            base = "feedback" if run.method == "sac" else "discrete-feedback"
            yield paired(index[base, None, run.gain], run)
            if run.method == "ppo":
                yield paired(index["double-dqn", run.seed, run.gain], run)
                yield paired(index["sac", run.seed, run.gain], run)


def _pairs(runs, out):
    groups = defaultdict(list)
    for batch in ("original", "sweep"):
        for pair in _comparisons([r for r in runs if r.batch == batch]):
            a, b = pair.before, pair.after
            groups[batch, a.method, a.gain, b.method, b.gain].append(pair)
    keys = ["batch", "before", "gain_before", "after", "gain_after", "checkpoint_seed"]
    rows, changes, pooled = [], [], []
    for key, pairs in groups.items():
        for pair in pairs:
            ids = dict(zip(keys, [*key, pair.after.seed], strict=True))
            rows.append(
                dict(**ids, lost=len(pair.lost), gained=len(pair.gained), **pair.summary())
            )
            for direction, starts in [("lost", pair.lost), ("gained", pair.gained)]:
                changes.extend(dict(**ids, change=direction, start=i) for i in starts)
        pooled.append(
            dict(
                zip(keys[:-1], key, strict=True),
                lost=sum(len(p.lost) for p in pairs),
                gained=sum(len(p.gained) for p in pairs),
                **paired_summary(pairs),
            )
        )
    write_csv(out / "pairs.csv", rows)
    write_csv(out / "changes.csv", changes, fields=[*keys, "change", "start"])
    write_csv(out / "pooled.csv", pooled)
    return pooled


def _audit_table(runs):
    lines = [
        "| Gain | Checkpoint | Failed | More | Tie | Less | Infeasible |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for gain in sorted({r.gain for r in runs}):
        selected = [r for r in runs if r.gain == gain and r.diagnosis is not None]
        groups = [(str(r.seed), [r]) for r in selected] + [("Pooled", selected)]
        for label, group in groups:
            counts = [sum(r.scores[k] for r in group) for k in ("failed", *CASES)]
            lines.append(f"| {gain:g} | {label} | " + " | ".join(map(str, counts)) + " |")
        print(
            f"PPO gain {gain:g} · {counts[0]} failures · {counts[1]} more · {counts[2]} ties · {counts[3]} less · {counts[4]} infeasible"
        )
    return lines


def _examples(runs):
    for case, (run, i) in examples(runs).items():
        e, d = run.evaluation, run.diagnosis
        x, v = e.states[-2, i, :2]
        yield f"### {case.title()} · gain {run.gain:g}, seed {run.seed}, start {i}"
        yield ""
        yield f"After 23 ticks x = {x:+.7f} and v = {v:+.7f}. PPO chose {int(e.forces[-1, i]):+d}."
        yield ""
        if case != "infeasible":
            yield f"The best parking force was {int(d.best_force[i]):+d}. It changed total return by {d.delta[i]:+.7f}."
            yield ""
        yield "| Force | Final x | Final v | Reward | Parked |"
        yield "|---:|---:|---:|---:|---|"
        for j, force in enumerate(FORCES):
            x, v = d.states[i, j, :2]
            yield f"| {force:+d} | {x:+.7f} | {v:+.7f} | {d.rewards[i, j]:.7f} | {bool(d.parked[i, j])} |"
        yield ""


def _delta(row, metric):
    parts = [f"{row[metric]:+.4f}"]
    for suffix in ("_se", "_sd"):
        value = row[metric + suffix]
        parts.append(f"{value:.4f}" if value is not None else "—")
    return " / ".join(parts)


def run_study(args, out):
    settings = dict(
        gains=args.gains or GAINS,
        n=args.starts or (64 if args.quick else 2048),
        start_seed=93217 if args.start_seed is None else args.start_seed,
        tolerance=1e-6 if args.tolerance is None else args.tolerance,
    )
    runs = sweep(args.policies, args.seeds, **settings)
    records = [{**_key(r), "scores": r.scores} for r in runs]
    write_csv(out / "metrics.csv", [{**_key(r), **r.scores} for r in runs])
    _episodes(runs, out)
    pooled = _pairs(runs, out)
    grid = [r for r in runs if r.batch == "sweep"]
    save(sweep_figure(grid), out / "sweep.png")
    save(failure_figure(grid), out / "failures.png")
    lines = [
        "# What changes when the motor gets stronger?",
        "",
        "**Quick check.**" if args.quick else "**Frozen checkpoints.**",
        "",
        f"The original batch has 256 starts from seed {TEST_SEED}. The sweep pairs {settings['n']} starts from seed {settings['start_seed']} across gains and policies. PPO, Double DQN and discrete feedback share three commands. SAC and continuous feedback share the interval [−1, 1].",
        "",
        "[Settings](results.json) · [Per-run metrics](metrics.csv) · [Episodes](episodes.csv) · [PPO alternatives](alternatives.csv)",
        "",
        "![Performance by gain](sweep.png)",
        "",
        "Lines average checkpoints. Faint dots show individual training runs. Fixed controls run once per condition. Return sums all 24 rewards. The lower tail averages the lowest floor(n/10) returns, with at least one. Effort averages squared force. Parking requires both absolute final position and speed strictly below 0.2.",
        "",
        "[Jump to the PPO final-action audit](#could-ppo-have-parked-at-tick-24)",
        "",
        "## Individual controllers",
        "",
        "| Batch | Gain | Controller | Seed | Return | Lower tail | Effort | Parked | Position only | Speed only | Both |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in runs:
        s = r.scores
        lines.append(
            f"| {r.batch} | {r.gain:g} | {NAMES[r.method]} | {r.seed if r.seed is not None else 'fixed'} | {s['return']:.4f} | {s['worst_decile']:.4f} | {s['effort']:.4f} | {s['parked']:.2%} | {s['position_only']} | {s['speed_only']} | {s['both']} |"
        )
    lines.extend(
        [
            "",
            "## Paired changes in the sweep",
            "",
            "Subtract the first condition from the second. Each cell gives the difference / start SE / training SD. Average paired differences over checkpoints within a start for the SE. Average over starts within each checkpoint for the sample SD. A dash means only one observation on that axis. Lost and gained count individual start–checkpoint pairs.",
            "",
            "The PPO–SAC comparison changes both controller and action space. It cannot isolate the effect of the learning algorithm.",
            "",
            "[Individual comparisons](pairs.csv) · [Pooled comparisons](pooled.csv) · [Start IDs that switched](changes.csv)",
            "",
            "| Before | After | Return | Parking fraction | Effort | Lost | Gained |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in pooled:
        if row["batch"] == "sweep":
            lines.append(
                f"| {NAMES[row['before']]} {row['gain_before']:g} | {NAMES[row['after']]} {row['gain_after']:g} | {_delta(row, 'return')} | {_delta(row, 'parked')} | {_delta(row, 'effort')} | {row['lost']} | {row['gained']} |"
            )
    lines.extend(
        [
            "",
            "## Could PPO have parked at tick 24?",
            "",
            f"Replay of the chosen command matched the stored successor, reward and parking flag. Holding ticks 1–23 fixed cancels their rewards in a return difference. Compare the highest parking reward with the observed final reward, counting absolute differences ≤ {settings['tolerance']:g} as ties.",
            "",
            "A higher reward means the policy missed a better parking command. A lower reward means that the reward favors the observed failure over every legal park. A terminal parking bonus could change that preference. The simulator knows the hidden gain. The feedforward policy sees only position, velocity and time. This audit cannot prescribe earlier actions or evaluate a retrained policy.",
            "",
            "![PPO failures by final action](failures.png)",
            "",
            *_audit_table(grid),
            "",
            "The first example of each observed failure case follows sweep order, then checkpoint order, then start ID.",
            "",
            *_examples(grid),
        ]
    )
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dict(
        original=dict(n=256, start_seed=TEST_SEED, gains=[0.24, 0.15]),
        sweep=settings,
        records=records,
    )
