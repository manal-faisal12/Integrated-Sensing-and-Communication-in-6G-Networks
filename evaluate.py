import time
import numpy as np
from stable_baselines3 import PPO
from isac_env import ISACPowerAllocEnv, comm_fraction, optimal_split

N_TRIALS = 1000
SEED = 123  # Different from the training seed, so the test channels are new


def make_policies(env, model, rng):
    """Each policy maps a channel [h_com, h_sen] to the fraction of power for comm."""
    return {
        "PPO (DRL)": lambda h: comm_fraction(model.predict(h, deterministic=True)[0]),
        "Optimal (grid search)": lambda h: optimal_split(env, h[0], h[1]),
        "50/50 fixed": lambda h: 0.5,
        "Greedy (by channel)": lambda h: h[0] / (h[0] + h[1] + 1e-8),
        "Random": lambda h: rng.uniform(),
        "All comm": lambda h: 1.0,
        "All sensing": lambda h: 0.0,
    }


def run_benchmark(env, model, channels, seed=SEED):
    """Run every policy on the SAME channels. Returns {name: array (N, 3)}
    with columns [comm rate, sensing SINR, reward]."""
    rng = np.random.default_rng(seed)
    results = {}
    for name, policy in make_policies(env, model, rng).items():
        rows = []
        for h in channels:
            f = policy(h)
            rows.append(env.metrics(f * env.P_max, (1 - f) * env.P_max, h[0], h[1]))
        results[name] = np.array(rows)
    return results


def test_channels(env, n=N_TRIALS, seed=SEED):
    env.reset(seed=seed)
    return np.array([env._draw_channels() for _ in range(n)])


def measure_latency(model, channels, n=N_TRIALS):
    for h in channels[:10]:  # Warm-up calls are not counted
        model.predict(h, deterministic=True)
    start = time.perf_counter()
    for h in channels[:n]:
        model.predict(h, deterministic=True)
    return (time.perf_counter() - start) / n * 1000  # ms per decision


def evaluate():
    env = ISACPowerAllocEnv(P_max=10.0, alpha=0.5)
    model = PPO.load("saved_models/ppo_isac_power")
    channels = test_channels(env)

    results = run_benchmark(env, model, channels)
    opt_reward = results["Optimal (grid search)"][:, 2].mean()

    print("=" * 80)
    print(f" 6G ISAC POWER ALLOCATION BENCHMARK ({N_TRIALS} channel trials, P_max = {env.P_max} W)")
    print("=" * 80)
    print(f"{'Method':<24}{'Comm rate (bps/Hz)':>20}{'Sensing SINR':>16}{'Reward':>10}{'% of opt':>10}")
    print("-" * 80)
    for name, r in results.items():
        rate, sinr, rew = r[:, 0], r[:, 1], r[:, 2]
        print(
            f"{name:<24}{rate.mean():>12.3f} ± {rate.std():<5.2f}"
            f"{sinr.mean():>9.2f} ± {sinr.std():<5.2f}"
            f"{rew.mean():>9.3f}{100 * rew.mean() / opt_reward:>9.1f}%"
        )
    print("-" * 80)

    latency = measure_latency(model, channels)
    print(f"PPO decision latency: {latency:.3f} ms per time slot (average of {N_TRIALS} calls)")
    print("=" * 80)


if __name__ == "__main__":
    evaluate()
