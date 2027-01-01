# Reproduction guide

[Project overview](../README.md) · [Measured results](reference/README.md) · [Offline replay](replay.html)

## Set up a local environment

The reference run used Python 3.12 on a Linux CPU. The [version constraints](../constraints-py312.txt) pin direct dependencies. The project requires Python 3.10 or newer. With a different Python version, leave out `-c constraints-py312.txt` so pip can resolve compatible packages. The first installation needs network access to install dependencies.

**macOS** users can follow the [main setup](../README.md). If `python3.12` is unavailable, use a compatible interpreter that is installed and check its version before creating the environment. All training uses CPU tensors.

**Linux CPU** users can install the PyTorch CPU wheel first to avoid unnecessary GPU dependencies.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c constraints-py312.txt -e ".[lab,dev]"
python -m pip check
```

**Windows PowerShell** users can invoke the environment's executable directly.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -c constraints-py312.txt -e ".[lab,dev]"
.\.venv\Scripts\python.exe -m reinforcement_learning_lab all --quick
.\.venv\Scripts\python.exe -m jupyterlab
```

Use `python -m pip install -e .` for the Python package and CLI alone. The `lab` extra adds notebook support. The `dev` extra adds pytest and Ruff. Launch JupyterLab from the project root. If imports fail, check the kernel executable with `import sys` followed by `print(sys.executable)` and select the environment where you installed the lab.

## Run a study

The following examples assume an activated environment. `python -m reinforcement_learning_lab` and `rl-lab` are equivalent.

```bash
rl-lab all --quick
rl-lab ridge --seeds 7 19 41
rl-lab dock --agents dqn double-dqn --seeds 7 19 --save-policies
rl-lab all --seeds 7 19 41 --save-policies --output runs/reproduction
```

The last command reproduces the packaged report. Use a new or empty output directory. Omit the output option for a timestamped directory under `runs/`. The original six studies default to seed 7. Quick mode checks that each experiment runs with a smaller budget. Use full runs to compare methods.

| Study | Full budget per seed | Quick budget |
|---|---|---|
| `walk` | 120 shared walks per prediction method | 25 walks |
| `ridge` | 450 episodes per method, 150 steps maximum | 65 episodes |
| `dock` | 72 rounds × 16 lanes × 24 ticks per method | 8 rounds |
| `inspection` | 16,000 simulated training episodes | 1,200 episodes |
| `imitation` | 6 rounds × 6 trajectories × 24 labels, 25 optimizer steps per round | 2 rounds, 10 steps per round |
| `duel` | 8,000 simultaneous plays | 800 plays |

The CLI writes `results.json` for the configuration, versions and per-run results and `metrics.csv` for individual measurements. Studies with curves add `curves.csv`. The dock and imitation reports include plots and `episodes.csv`. Blank fields identify inapplicable measurements. A blank seed denotes a fixed baseline, including the random-action baseline with its own fixed draw sequence. The report uses mean ± sample standard deviation across training seeds.

## Frozen-controller studies

The two v0.2 studies are opt-in. `all` continues to mean the six studies above. Run these commands from the project root after installation.

```bash
python -m reinforcement_learning_lab robustness --quick
python -m reinforcement_learning_lab bandits --quick
python -m reinforcement_learning_lab robustness --seeds 7 19 41
python -m reinforcement_learning_lab bandits --seeds 7 19 41
```

For these two commands, `--seeds` identifies saved **training checkpoints**. The default is 7 in quick mode and 7, 19, 41 in full mode. Each command uses `docs/reference/policies` in the checkout. Supply `--policies PATH` to select another directory containing the corresponding `ppo-SEED.pt`, `double-dqn-SEED.pt` and, for the sweep, `sac-SEED.pt` files. No optimizer runs. The archived six-study report retains its original version and scores.

| Experiment | Full | Quick | Random streams |
|---|---|---|---|
| Original test | 256 starts at 0.24 and 0.15 | Same | Start seed 32071 |
| Gain sweep | 2,048 starts at 0.15, 0.24, 0.30, 0.36 | 64 starts at the same gains | Start seed 93217 |
| Synthetic arms | 100 replications × 500 rounds per scenario | 8 × 40 | Environment seeds 10001–10003, policy seeds 20001–20003 |
| Controller selection | 100 replications × 200 episodes per checkpoint pair | 8 × 30 | Online start seed 30001, policy seed 40001 |
| Fixed comparator | 4,096 independent reference starts per arm | 256 | Reference start seed 50001 |

Override individual settings to try a smaller experiment. The probability vector replaces the three synthetic scenarios. The gain in the bandit command stays fixed for the entire docking experiment.

```bash
rl-lab robustness --seeds 7 --gains 0.18 0.24 0.32 --starts 512 --start-seed 93218 --tolerance 1e-6
rl-lab bandits --seeds 19 --probabilities 0.4 0.6 0.6 --horizon 300 --replications 120 --epsilon 0.05 --prior 2 2 --gain 0.30 --dock-horizon 150
```

### Assess the last command

[Notebook 13](../notebooks/13_docking_robustness.ipynb) checks the original scores, then uses [the sweep](../src/reinforcement_learning_lab/robustness.py) to pair starts across gains and controllers. PPO, Double DQN and discrete feedback share three forces. SAC and unrounded feedback share the continuous interval. Each fixed control runs once per batch and gain. For a change in gain, subtract the lower-gain score from the higher-gain score. The same-start differences in return, parking and effort are averaged over checkpoints within each start for the conditional standard error. For the sample standard deviation across training runs, average over starts within each checkpoint first.

The simulator retries −1, 0 and +1 from every PPO state after tick 23 and checks the chosen action against the recorded ending. The first 23 rewards cancel, so compare the best legal parking reward with the actual final reward. Absolute differences up to $10^{-6}$ count as ties. The strict parking boundaries never use this tolerance.

| Gain | PPO failures out of 6,144 | More reward | Tie | Less reward | No parking action |
|---:|---:|---:|---:|---:|---:|
| 0.15 | 0 | 0 | 0 | 0 | 0 |
| 0.24 | 275 | 72 | 0 | 203 | 0 |
| 0.30 | 728 | 672 | 0 | 56 | 0 |
| 0.36 | 855 | 853 | 0 | 2 | 0 |

All measured PPO failures in the sweep were speed violations alone. Going from 0.24 to 0.36 gained 250 parks and lost 830 across the three checkpoints. Mean return increased by 0.3105 while parking fell by 9.44 percentage points (start SE 0.67 points, training SD 0.51 points). The 6,144 evaluations reuse 2,048 starts.

At 0.24 a terminal parking bonus could reverse the ranking for the 203 sacrifices if it exceeded the individual reward losses. At 0.36 the current reward already favors a successful alternative in 853 cases. This local comparison uses the true gain. A memoryless policy sees only position, velocity and remaining time. Testing a new objective or an adaptive policy would require a separate experiment.

Open the generated `README.md` for plots and examples. `results.json` records settings and per-run scores. `metrics.csv` gives one row per controller, training seed, batch and gain. Join `episodes.csv` and `alternatives.csv` on these four fields plus zero-based start ID. The latter contains three rows per PPO ending, including successes. A blank best force or reward difference denotes infeasibility. `pairs.csv` gives individual contrasts, `pooled.csv` separates start SE and training SD, and `changes.csv` lists each lost or gained park. A start ID has meaning only within its batch.

### Learn from one bit per choice

[Notebook 14](../notebooks/14_multi_armed_bandits.ipynb) derives the updates implemented in [bandits.py](../src/reinforcement_learning_lab/bandits.py). The default true arm means are (0.1, 0.5, 0.9), (0.48, 0.50, 0.52) and (0.5, 0.5, 0.5), in that order. The evaluator draws a common reward table indexed by replication, round and arm. Uniform, ε-greedy (ε = 0.1), UCB1 and Thompson sampling (Beta(1, 1)) each use a NumPy generator seeded by the pair `[policy_seed, stream_id]`, with stream IDs 1 through 4 in this order. Only the selected bit enters the update. Each row of learners starts with empty counts. In the original EXP3 game both players adapt, so the expected payoff of an action can change over time.

Cumulative pseudo-regret sums the best true mean minus the mean of the chosen arm each round. All maximizing arms count as optimal. The equal scenario therefore has zero pseudo-regret even when success counts differ. Uncertainty bands and error bars show one standard error across independent replications, conditional on each experiment's settings.

For docking, choose discrete feedback, PPO or Double DQN before observing the initial state. The selected controller gets all 24 ticks. The evaluator batches the three potential outcomes for each fresh start and withholds return, effort and unchosen outcomes from the learner. Showing the start to the selector first would allow a contextual bandit. Training seeds change the neural weights. Online starts, selector streams and reference starts are paired across checkpoint experiments. Synthetic experiments run once per scenario.

For each checkpoint pair, freeze the arm with the highest **estimated** parking rate on the separate reference batch, breaking ties in arm order. Shortfall counts that arm's actual parks minus the selector's parks on the same online starts. It includes both exploration and decisions based on limited evidence. It can be negative. The estimated pseudo-regret instead uses the gaps between reference rates. Neither statistic uses a controller picked in hindsight for each start.

| Checkpoint seed | Reference choice | Uniform | ε-greedy | UCB1 | Thompson |
|---:|---|---:|---:|---:|---:|
| 7 | Discrete feedback | 22.98 | 5.75 | 10.35 | 3.35 |
| 19 | Double DQN | 3.98 | 2.07 | 3.71 | 2.00 |
| 41 | Double DQN | 3.10 | 1.82 | 2.76 | 1.70 |

Cells show the mean shortfall in parks over 200 episodes at gain 0.24 across 100 replications. The reference choice can be wrong on a finite sample. The reported standard errors exclude uncertainty in that choice and variability from future training runs.

The report links to `results.json` with experiment settings, means and standard errors, `metrics.csv` with each replication's scores and pull counts, and one compressed NumPy archive per scenario or checkpoint pair. In each archive, `potential` has axes (replication, round, arm). Method names prefix the action and reward arrays. Docking adds `reference` with axes (reference start, arm) and per-method returns and effort. For example, run this in the generated full bandit report directory to reconstruct a measured shortfall.

```python
import numpy as np

with np.load("dock-7.npz", allow_pickle=False) as data:
    arm = data["reference"].mean(axis=0).argmax()
    fixed = data["potential"][:, :, arm].sum(axis=1)
    online = data["thompson_rewards"].sum(axis=1)
    print((fixed - online).mean())  # 3.35 with the default full settings
```

## How the original experiments work

### Prediction, control and planning

[tabular.py](../src/reinforcement_learning_lab/tabular.py) generates fair random walks starting at state 4. All three estimators initialize the seven transient values at 0.5 and use step size 0.08. Their error is the root mean square against $s/8$. The walk ends at 0 or 8.

The ridge benchmark uses a 4 × 9 grid, a step cost of 1 and a reset penalty of 35. It uses a fixed exploration probability of 0.12, learning rate 0.32 and discount 0.98. The goal terminates. Falling resets position and continues the task. An artificial collection cutoff at 150 steps still bootstraps. Greedy evaluation disables exploration and breaks ties by action index. Check `complete` in the episode curves for training cutoffs. Dyna-Q makes eight extra backups per real step from observed deterministic transitions. Changing the environment to stochastic outcomes calls for a different learned model.

### Docking

[dock.py](../src/reinforcement_learning_lab/dock.py) defines a 24-tick environment. The state comprises position, velocity and remaining time fraction. The initial position is uniform on [−1.4, 1.4] and velocity on [−0.4, 0.4]. For bounded force $a$ and motor gain $g$,

$$v'=\operatorname{clip}(0.88v+ga,-1,1),\qquad x'=\operatorname{clip}(x+0.25v',-2.5,2.5).$$

Each step pays $1-|x'|-0.25(v')^2-0.025a^2$. The networks train with discount 0.98. The report scores the **undiscounted** sum over all ticks, including those after first reaching the origin. The highest possible return is 24. A vehicle is parked if both the absolute final position and speed are strictly below 0.2. Effort is the average squared action. The lower-tail score averages the worst 25 of 256 returns per policy, approximating the lowest tenth.

The training start generator uses the run seed plus 500,000. A separate batch of 64 validation starts uses seed 21043. The last policies are tested with 256 common starts from seed 32071. The weaker motor changes only the gain from 0.24 to 0.15. Test results never feed optimizer updates or checkpoint selection. No early stopping is used. The same test starts are reused across conditions and training seeds.

Every network uses two tanh hidden layers of width 48 and an Adam optimizer. All six RL methods see the same number of training transitions. Their update counts, objectives and possible actions differ.

| Method | Key choices |
|---|---|
| [DQN and Double DQN](../src/reinforcement_learning_lab/qlearning.py) | Three actions. Huber loss, learning rate 0.0025, first update after 256 transitions, replay batches of 128, target copy every 64 updates. Exploration decays to 0.06. |
| [REINFORCE](../src/reinforcement_learning_lab/policy.py) | One update per batch of complete episodes. Discounted return-to-go, baseline from the other lanes, learning rate 0.006. |
| [A2C](../src/reinforcement_learning_lab/policy.py) | Separate actor and critic networks. Generalized advantage estimation with λ = 0.95. Standardized actor advantages, unstandardized critic targets and entropy bonus 0.01. |
| [PPO](../src/reinforcement_learning_lab/policy.py) | Same advantage estimator as A2C, four epochs of shuffled minibatches of 128, clip width 0.2, policy learning rate 0.0025. |
| [SAC](../src/reinforcement_learning_lab/sac.py) | Continuous throttle. Squashed Gaussian policy and two critics. Target blend 0.02, initial temperature 0.15 and target entropy −0.5. Warm up for 512 transitions. |
| [Cloning and DAgger](../src/reinforcement_learning_lab/imitation.py) | Supervised three-class cross-entropy on matched budgets of teacher labels. The teacher rounds a clipped proportional and derivative controller. |

Both replay-based methods use [a ring buffer](../src/reinforcement_learning_lab/replay.py) of 20,000 transitions with uniform sampling and one learning iteration per vectorized environment step after warm-up. For actor-critic methods `updates` counts actor steps. During evaluation, discrete controllers choose the highest-scoring action and SAC uses the squashed Gaussian location. The hand-written feedback baseline computes $a=\operatorname{clip}(-3x-3v,-1,1)$. Its discrete variant rounds that action. The random baseline uses a uniform discrete action with seed 6563.

The original benchmark tests a small system under two gains. Position, velocity and time are observable. The motor gain is hidden. A high score gives limited information about other physics, long horizons or real equipment. The strongest reference score depends on the metric you prioritize.

### Hidden information and opponents

[inspection.py](../src/reinforcement_learning_lab/inspection.py) solves a finite-horizon POMDP by backward induction over reading counts. Its independent evaluator propagates probability mass forward conditional on each true cause. The Q learner observes the counts and rewards. The exact model provides an evaluation reference. The posterior assumes conditionally independent sensor errors and a fixed hidden cause.

[duel.py](../src/reinforcement_learning_lab/duel.py) runs independent EXP3 learners with exploration 0.06. Both actions are drawn before any update. Each learner observes its sampled gain. The evaluator uses the known payoff matrix to compute the sum of best-response gains. The average strategy is the mean of the pre-update distributions. The experiment demonstrates simultaneous learning with bandit feedback in a single-state game.

## Reuse and check the project

The reference checkpoints store policy weights and a method identifier. They support inference. Resuming optimization would additionally require critic and optimizer states, random streams and, for DQN and SAC, replay buffers. The [evaluation notebook](../notebooks/12_policy_evaluation.ipynb) shows how to pair returns before averaging and how to resample starts conditional on the trained policies. The offline viewer stores rounded traces for 12 selected starts. Refresh those traces with `python tools/build_replay.py` after changing the reference weights.

```bash
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
python tools/check_notebooks.py
python -m reinforcement_learning_lab all --quick
```

The notebook checker validates each file and runs it in a fresh Python process with an in-process IPython kernel. Use `python tools/check_notebooks.py --match "07*"` for a single lesson. Add `--write` to refresh stored outputs. The tests exercise analytic backups, gradients, boundary masks, exact solutions, replay, controller round trips, packaged policy scores and the CLI. The [CI workflow](../.github/workflows/checks.yml) runs the same checks on Python 3.12.

Use a single CPU thread when comparing numerical results closely. The CLI and notebooks set this automatically. Small differences between libraries or processors can change a sampled action and lead to a different training trajectory. Compare distributions across runs before drawing general conclusions.
