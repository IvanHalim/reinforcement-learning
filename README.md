# Reinforcement Learning Lab

**Which controller would you trust to park a vehicle?** A policy can earn a high return while repeatedly reversing the motor. Two policies can arrive at the same place with very different speeds. This lab lets you inspect the decisions behind the score.

**[Open the replay](docs/replay.html)** · [Start with temporal differences](notebooks/01_temporal_difference.ipynb) · [Read the benchmark](docs/reference/README.md) · [Reproduce it](docs/reproduce.md)

## Try it without installing anything

Extract the ZIP and open `docs/replay.html` in a browser. Start with PPO and SAC on test start 115. Press **Play**, scrub the last few commands and try the weaker motor. The viewer includes 12 selected starts, three training seeds, eight learned agents and four baselines. It works offline. On a repository hosting site, download the file to run the viewer locally.

The 12 notebooks include their executed outputs. If you already know tabular Q-learning, jump to [DQN](notebooks/04_deep_q_networks.ipynb). To work with trained weights immediately, start with [policy evaluation](notebooks/12_policy_evaluation.ipynb).

## Run the code

Use a terminal in the extracted folder containing `pyproject.toml`. On macOS or Linux with Python 3.12, run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints-py312.txt -e ".[lab,dev]"
python -m reinforcement_learning_lab dock --agents ppo sac --quick
python -m jupyterlab
```

Select a notebook and run the cells in order. The [environment guide](docs/reproduce.md) includes Windows instructions and the smaller CPU wheel setup for Linux. After installation the experiments need no network, downloaded datasets, external simulator or GPU. NumPy handles the tabular examples. PyTorch supplies automatic differentiation and optimizers. The agents, losses, replay buffer and environments are implemented in this repository.

## Choose a chapter

| Notebook | Question to investigate |
|---|---|
| [01 · Monte Carlo, TD(0) and TD(λ)](notebooks/01_temporal_difference.ipynb) | How far back can a single terminal reward change a value estimate? |
| [02 · SARSA, Expected SARSA and Q-learning](notebooks/02_sarsa_and_q_learning.ipynb) | Why would a learner prefer a longer route? |
| [03 · Model-based RL with Dyna-Q](notebooks/03_dyna_q.ipynb) | How many real interactions can planning save, and how many extra updates does it take? |
| [04 · DQN and Double DQN](notebooks/04_deep_q_networks.ipynb) | Which network should select the next action and which should score it? |
| [05 · REINFORCE](notebooks/05_reinforce.ipynb) | How can a baseline reduce policy gradient variance? |
| [06 · A2C and generalized advantage estimation](notebooks/06_advantage_actor_critic.ipynb) | When should a critic bootstrap through a reset? |
| [07 · Proximal policy optimization](notebooks/07_ppo.ipynb) | Which side of the objective goes flat when the advantage is negative? |
| [08 · Soft actor-critic](notebooks/08_soft_actor_critic.ipynb) | How does bounding a continuous action change its probability density? |
| [09 · Partially observable control](notebooks/09_partial_observability.ipynb) | When is another sensor reading worth buying? |
| [10 · Behavior cloning and DAgger](notebooks/10_imitation_learning.ipynb) | Who should drive while the expert labels states? |
| [11 · Multi-agent learning with EXP3](notebooks/11_multi_agent_learning.ipynb) | How exploitable is the average strategy in a zero-sum game? |
| [12 · Paired policy evaluation](notebooks/12_policy_evaluation.ipynb) | Which variation comes from the test starts, and which from training? |

## Inspect a trained controller

```python
from reinforcement_learning_lab.dock import Controller, evaluate

agent = Controller.load("docs/reference/policies/ppo-7.pt")
for gain in (0.24, 0.15):
    result = evaluate(agent, gain=gain)
    print(gain, result.metrics())
print(result.forces[:, 115])  # Commands for the weaker motor on test start 115
```

The ZIP includes inference weights for all eight learned neural controllers at each of the three reference seeds. To train a new agent, use `rl-lab dock --agents ppo --seeds 11 --save-policies`. Each CLI run creates a fresh report under `runs/` unless you choose a destination.

## Read the results

![Docking return, final parking rate and motor effort on two motor settings](docs/reference/dock.png)

On the standard motor, PPO averaged **20.77** return with **96.5%** parked. SAC averaged **20.71** with **100%** parked and lower mean squared force (0.103 versus 0.486). The hand-written continuous feedback rule also parked in every test case and used even less force. It earned a slightly lower return of **20.53**.

These are results for a small simulated task with dense rewards. The two learned policies use different action spaces. The comparison measures complete controllers on the same starts. Three training seeds give limited information about variability across future runs.

The [full report](docs/reference/README.md) also covers the random walk, ridge, costly inspections, imitation and two-player experiments. Use the [protocol](docs/reproduce.md) for definitions, costs and limitations.
