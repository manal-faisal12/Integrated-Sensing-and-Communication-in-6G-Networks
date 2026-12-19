# 6G ISAC Dynamic Power Allocation via Deep Reinforcement Learning

This repository implements a dynamic power allocation scheduler for 6G Integrated Sensing and Communication (ISAC) systems using Deep Reinforcement Learning (PPO). In every time slot, a base station splits its power budget between a communication link and a radar sensing beam, based on the current channel conditions.

## Key Features

- **Custom 6G environment**: a Gymnasium environment with Rayleigh fading channels, Shannon data rate and radar sensing SINR.
- **PPO DRL scheduler**: power allocation decisions in about 0.1 ms per time slot.
- **Fair benchmark**: 1,000 channel trials where every method sees the same channels, compared against an optimal upper bound and five baselines.
- **Plots**: training curve, rate vs. sensing Pareto trade-off, power budget sweep and learned policy.

## System Model

The base station has a total power budget $P_{max}$ and splits it as $P_{com} + P_{sen} = P_{max}$.
The channel power gains follow Rayleigh fading, $h_{com}, h_{sen} \sim \text{Exp}(1)$, and change every time slot. $\sigma^2$ is the noise variance.

| Quantity | Formula |
|---|---|
| Communication data rate (bps/Hz) | $R = \log_2\left(1 + \frac{P_{com}\, h_{com}}{\sigma^2}\right)$ |
| Sensing SINR (linear) | $\Gamma = \frac{P_{sen}\, h_{sen}}{\sigma^2}$ |
| Reward | $r = \alpha R + (1-\alpha)\log_{10}(1 + \Gamma)$ |

- **State**: the channel gains $[h_{com}, h_{sen}]$.
- **Action**: two values in $[0, 1]$, normalised into the fraction of power for communication.
- **α** sets the trade-off: α = 1 cares only about communication and α = 0 only about sensing. The default is α = 0.5.
- An episode is 100 time slots.

Note: the reward uses $\log_2$ for rate but $\log_{10}$ for sensing, so sensing is weighted about 3.3 times less than α alone suggests. This is why the optimal policy at α = 0.5 gives most power to communication.

## Project Structure

| File | Purpose |
|---|---|
| `isac_env.py` | The ISAC environment, plus helpers: `metrics()`, `comm_fraction()` and `optimal_split()` |
| `train_agent.py` | Trains the PPO agent (100,000 steps, seed 0) and logs rewards to `logs/` |
| `evaluate.py` | 1,000-trial benchmark of PPO vs. baselines, and decision latency |
| `plot_results.py` | Generates all figures into `plots/` |

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the agent (about 1 to 2 minutes on a CPU)

```bash
python train_agent.py
```

### 3. Run the benchmark

```bash
python evaluate.py
```

### 4. Generate the plots

```bash
python plot_results.py
```

## Results

Benchmark over 1,000 test channels with $P_{max}$ = 10 W and α = 0.5. Every method sees the same channels. "Optimal" tries 201 power splits per channel and picks the best, so it is the upper bound.

| Method | Comm rate (bps/Hz) | Sensing SINR | Reward | % of optimal |
|---|---|---|---|---|
| **PPO (DRL)** | 2.82 | 0.97 | 1.458 | **95.0%** |
| Optimal (grid search) | 2.67 | 2.51 | 1.534 | 100.0% |
| 50/50 fixed | 2.11 | 4.98 | 1.380 | 90.0% |
| Greedy (by channel) | 2.11 | 6.63 | 1.388 | 90.5% |
| Random | 1.96 | 4.91 | 1.277 | 83.2% |
| All comm | 2.86 | 0.00 | 1.427 | 93.1% |
| All sensing | 0.00 | 9.96 | 0.439 | 28.7% |

PPO decision latency: about 0.12 ms per time slot (average of 1,000 calls on a CPU). Exact numbers vary slightly between machines.

### Figures

**Training progress**

![Training curve](plots/training_curve.png)

**Comm rate vs. sensing trade-off.** The adaptive optimal curve lies above the fixed-split curve: that gap is the gain from channel-aware power allocation.

![Pareto trade-off](plots/pareto_tradeoff.png)

**Performance vs. power budget.** PPO was trained at $P_{max}$ = 10 W only.

![Power sweep](plots/power_sweep.png)

**Learned policy vs. optimal policy**

![Policy vs channel](plots/policy_vs_channel.png)

## Discussion

- PPO reaches about 96% of the optimal reward and beats every fixed or heuristic baseline.
- PPO learned to give almost all power to communication. It sends more power to sensing only when the sensing channel is much stronger. The optimal policy keeps a little more power for sensing, which is where the remaining 4% gap comes from.
- Adapting the split to the channel moves the system above the fixed-split trade-off curve.

## Limitations and Future Work

- Channels are independent from slot to slot, so the problem has no memory. Time-correlated fading (for example an AR(1) or Jakes model tied to user speed) would make reinforcement learning more meaningful.
- Single user only. Multiple users would allow a study of throughput vs. fairness (for example with Jain's fairness index).
- No QoS constraints. A minimum sensing SINR for radar detection, or a minimum data rate, could be added.
- No traffic or queues. Packet arrivals and buffers would add delay as a metric.
- Only PPO is tested. SAC or TD3 could be compared.
