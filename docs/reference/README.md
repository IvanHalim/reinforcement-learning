# Experiment results

Full training budgets.

Training seeds 7, 19, 41. Cells summarize the mean ± sample standard deviation across training seeds. Fixed baselines and single runs show a single number. Rates use a 0–1 scale.

[Metrics](metrics.csv) · [Metadata and records](results.json) · [Learning curves](curves.csv) · [Individual test episodes](episodes.csv)

## Random walk

RMSE against exact hitting probabilities over seven starting states. The first column averages errors over training episodes, excluding initialization.

| Method | Mean RMSE | Final RMSE |
|---|---:|---:|
| MC | 0.1877 ± 0.0107 | 0.2287 ± 0.0566 |
| TD(0) | 0.0737 ± 0.0100 | 0.0472 ± 0.0103 |
| TD(0.7) | 0.0806 ± 0.0112 | 0.0596 ± 0.0245 |

## Ridge routes

Training return and falls average over the final 100 episodes (20 in quick mode). Greedy return uses no exploration. Steps count real interactions. Simulated counts extra model updates.

| Method | Train Return | Falls | Greedy Return | Steps | Simulated |
|---|---:|---:|---:|---:|---:|
| Q-learning | -22.7300 ± 1.2750 | 0.2800 ± 0.0400 | -10.0000 ± 0.0000 | 7655 ± 75 | 0 ± 0 |
| SARSA | -18.5933 ± 1.1219 | 0.0667 ± 0.0252 | -14.0000 ± 0.0000 | 8953 ± 23 | 0 ± 0 |
| Expected SARSA | -15.1267 ± 0.4277 | 0.0333 ± 0.0153 | -12.0000 ± 0.0000 | 8107 ± 60 | 0 ± 0 |
| Dyna-Q | -23.7867 ± 1.1514 | 0.3067 ± 0.0321 | -10.0000 ± 0.0000 | 6199 ± 78 | 49595 ± 626 |

## Docking

DQN, Double DQN, REINFORCE, A2C and PPO choose among three motor settings. SAC uses continuous force. All see the same 256 test starts. Return and parking are higher-is-better. Effort is mean squared force. The lower tail averages the 25 lowest returns per policy and seed.

The weak motor uses 0.15 acceleration per unit of force instead of 0.24. The policy receives no additional training.

![Docking across two motor settings](dock.png)

| Method | Return | Parked | Worst Decile | Effort | Weak Return | Weak Parked |
|---|---:|---:|---:|---:|---:|---:|
| Random | 0.0564 | 0.0469 | -26.8330 | 0.6732 | 3.6374 | 0.0820 |
| Coast | 6.9360 | 0.1680 | -13.6087 | 0.0000 | 6.9360 | 0.1680 |
| Discrete feedback | 19.7382 | 0.9883 | 15.4130 | 0.1419 | 19.4669 | 1.0000 |
| Feedback | 20.5318 | 1.0000 | 15.8260 | 0.0874 | 19.9566 | 1.0000 |
| DQN | 19.9218 ± 0.3747 | 0.7891 ± 0.2354 | 15.8566 ± 0.4236 | 0.2765 ± 0.0859 | 19.3109 ± 0.3247 | 0.9792 ± 0.0361 |
| Double DQN | 19.8679 ± 0.3523 | 0.9023 ± 0.1691 | 15.8940 ± 0.3041 | 0.2442 ± 0.0587 | 19.3099 ± 0.3445 | 0.9297 ± 0.1218 |
| REINFORCE | 19.9995 ± 0.0722 | 0.7721 ± 0.0266 | 15.9486 ± 0.0626 | 0.9941 ± 0.0077 | 19.6107 ± 0.0906 | 0.9844 ± 0.0135 |
| A2C | 19.9312 ± 0.1962 | 0.7969 ± 0.0358 | 15.8259 ± 0.2486 | 0.9937 ± 0.0103 | 19.4964 ± 0.2099 | 0.9883 ± 0.0117 |
| PPO | 20.7715 ± 0.0039 | 0.9648 ± 0.0068 | 16.5848 ± 0.0167 | 0.4863 ± 0.0210 | 20.1015 ± 0.0095 | 1.0000 ± 0.0000 |
| SAC | 20.7131 ± 0.0691 | 1.0000 ± 0.0000 | 16.3686 ± 0.0927 | 0.1026 ± 0.0022 | 20.0236 ± 0.0625 | 1.0000 ± 0.0000 |

## Costly readings

Exact expectations under equally likely causes. The sensor is correct with probability 0.74. Each reading costs 0.045. Correct and incorrect decisions earn +1 and −1.

| Method | Accuracy | Reads | Return |
|---|---:|---:|---:|
| one read | 0.7400 | 1.0000 | 0.4350 |
| five reads | 0.8857 | 5.0000 | 0.5463 |
| optimal | 0.8679 | 2.9177 | 0.6045 |
| Q-learning | 0.8827 ± 0.0051 | 4.2940 ± 0.2620 | 0.5722 ± 0.0072 |

## Imitating a controller

Cloning samples expert trajectories. DAgger queries the expert on learner trajectories after the first round. The training label budgets match. Evaluation follows the same protocol as docking.

The weak motor uses 0.15 acceleration per unit of force instead of 0.24. The policy receives no additional training.

![Imitating a controller across two motor settings](imitation.png)

| Method | Return | Parked | Worst Decile | Effort | Weak Return | Weak Parked |
|---|---:|---:|---:|---:|---:|---:|
| Discrete feedback | 19.7382 | 0.9883 | 15.4130 | 0.1419 | 19.4669 | 1.0000 |
| Cloning | 19.7056 ± 0.0122 | 0.9896 ± 0.0023 | 15.4675 ± 0.0128 | 0.1333 ± 0.0034 | 19.3875 ± 0.0287 | 1.0000 ± 0.0000 |
| DAgger | 19.7404 ± 0.0197 | 0.9948 ± 0.0045 | 15.4788 ± 0.0295 | 0.1369 ± 0.0033 | 19.4139 ± 0.0355 | 1.0000 ± 0.0000 |

## Two-player learning

Average gap uses time-averaged mixed strategies. Last gap uses the final pair of policies before the last update. The gap is the total gain available from unilateral best responses. Smaller is better.

| Method | Average Gap | Last Gap | Row Payoff | Steps |
|---|---:|---:|---:|---:|
| EXP3 | 0.1326 ± 0.1166 | 1.5748 ± 1.0541 | 0.2046 ± 0.0457 | 8000 ± 0 |

## Inference checkpoints

Load these files with the package's `Controller.load` method. Each file contains only the policy definition tag and weights. Training state is excluded.

- DQN · [seed 7](policies/dqn-7.pt) · [seed 19](policies/dqn-19.pt) · [seed 41](policies/dqn-41.pt)
- Double DQN · [seed 7](policies/double-dqn-7.pt) · [seed 19](policies/double-dqn-19.pt) · [seed 41](policies/double-dqn-41.pt)
- REINFORCE · [seed 7](policies/reinforce-7.pt) · [seed 19](policies/reinforce-19.pt) · [seed 41](policies/reinforce-41.pt)
- A2C · [seed 7](policies/a2c-7.pt) · [seed 19](policies/a2c-19.pt) · [seed 41](policies/a2c-41.pt)
- PPO · [seed 7](policies/ppo-7.pt) · [seed 19](policies/ppo-19.pt) · [seed 41](policies/ppo-41.pt)
- SAC · [seed 7](policies/sac-7.pt) · [seed 19](policies/sac-19.pt) · [seed 41](policies/sac-41.pt)
- Cloning · [seed 7](policies/bc-7.pt) · [seed 19](policies/bc-19.pt) · [seed 41](policies/bc-41.pt)
- DAgger · [seed 7](policies/dagger-7.pt) · [seed 19](policies/dagger-19.pt) · [seed 41](policies/dagger-41.pt)
