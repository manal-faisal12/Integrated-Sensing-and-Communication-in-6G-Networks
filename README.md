# 6G ISAC Dynamic Power Allocation via Deep Reinforcement Learning

This repository implements a dynamic power allocation scheduler for 6G Integrated Sensing and Communication (ISAC) systems using Deep Reinforcement Learning (PPO).

## Key Features

- **Custom 6G Environment**: OpenAI Gymnasium environment modeling Rayleigh fading channels, Shannon data capacity, and radar sensing SINR.
- **PPO DRL Scheduler**: Sub-millisecond power allocation (~1.2 ms per time slot).
- **Benchmark & Verification**: 1,000-trial comparison against fixed baseline heuristics.

## Quick Start Instructions

### 1. Install Dependencies

```bash
pip install gymnasium stable-baselines3 torch matplotlib numpy
