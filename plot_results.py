import os
import matplotlib

matplotlib.use("Agg")  # Save figures without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from isac_env import ISACPowerAllocEnv, comm_fraction, optimal_split
from evaluate import run_benchmark, test_channels

N_CHANNELS = 500
COLORS = {
    "PPO (DRL)": "tab:green",
    "Optimal (grid search)": "black",
    "50/50 fixed": "tab:red",
    "Greedy (by channel)": "tab:orange",
    "Random": "tab:gray",
}


def plot_training_curve():
    """PLOT 1: Episode reward during training (from logs/monitor.csv)."""
    print("Generating Plot 1: Training curve...")
    log = pd.read_csv("logs/monitor.csv", skiprows=1)  # First line is a comment
    steps = log["l"].cumsum()
    smooth = log["r"].rolling(20, min_periods=1).mean()

    plt.figure(figsize=(8, 5))
    plt.plot(steps, log["r"], color="tab:green", alpha=0.25, label="Episode reward")
    plt.plot(steps, smooth, color="tab:green", linewidth=2, label="Moving average (20 episodes)")
    plt.title("PPO Training Progress", fontsize=12, fontweight="bold")
    plt.xlabel("Training time steps", fontsize=11)
    plt.ylabel("Total reward per episode (100 slots)", fontsize=11)
    plt.legend(fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig("plots/training_curve.png", dpi=300)
    plt.close()


def plot_pareto(model):
    """PLOT 2: Comm rate vs sensing SINR trade-off.

    - Fixed split: the same split for every channel (what most simple systems do).
    - Adaptive optimal: for each alpha, the best split for EACH channel.
    The adaptive curve lies above the fixed one: that gap is the gain from
    channel-aware power allocation. PPO (trained at alpha = 0.5) is one point.
    """
    print("Generating Plot 2: Pareto trade-off curve...")
    env = ISACPowerAllocEnv(P_max=10.0)
    channels = test_channels(env, n=N_CHANNELS)
    h_com, h_sen = channels[:, 0], channels[:, 1]

    fixed_rate, fixed_sinr, adapt_rate, adapt_sinr = [], [], [], []
    for a in np.linspace(0.0, 1.0, 21):
        # Fixed split: fraction a of the power to comm, for every channel
        r, s, _ = env.metrics(a * env.P_max, (1 - a) * env.P_max, h_com, h_sen)
        fixed_rate.append(r.mean())
        fixed_sinr.append(s.mean())

        # Adaptive optimal split with trade-off weight alpha = a
        env.alpha = a
        f = np.array([optimal_split(env, hc, hs) for hc, hs in channels])
        r, s, _ = env.metrics(f * env.P_max, (1 - f) * env.P_max, h_com, h_sen)
        adapt_rate.append(r.mean())
        adapt_sinr.append(s.mean())

    # Operating points of PPO and 50/50 at alpha = 0.5
    env.alpha = 0.5
    results = run_benchmark(env, model, channels)

    plt.figure(figsize=(8, 5))
    plt.plot(fixed_sinr, fixed_rate, "r--o", markersize=4, label="Fixed split (same for every channel)")
    plt.plot(adapt_sinr, adapt_rate, "k-s", markersize=4, label="Adaptive optimal split (sweep of α)")
    for name, marker in [("PPO (DRL)", "*"), ("50/50 fixed", "^")]:
        r = results[name]
        plt.plot(r[:, 1].mean(), r[:, 0].mean(), marker, color=COLORS[name],
                 markersize=16 if marker == "*" else 11, label=f"{name}, α = 0.5")
    plt.title("6G ISAC Pareto Trade-Off: Comm Data Rate vs. Sensing SINR",
              fontsize=12, fontweight="bold")
    plt.xlabel("Average Radar Sensing SINR (linear)", fontsize=11)
    plt.ylabel("Average Comm Data Rate (bps/Hz)", fontsize=11)
    plt.legend(fontsize=9)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig("plots/pareto_tradeoff.png", dpi=300)
    plt.close()


def plot_power_sweep(model):
    """PLOT 3: Reward, comm rate and sensing SINR vs power budget P_max.

    Note: PPO was trained at P_max = 10 W only and does not observe P_max,
    so it uses the same split rule at every budget.
    """
    print("Generating Plot 3: Power budget sweep...")
    p_max_range = np.arange(1, 21, 2)
    names = ["PPO (DRL)", "Optimal (grid search)", "50/50 fixed", "Greedy (by channel)", "Random"]
    curves = {n: {"rate": [], "sinr": [], "reward": []} for n in names}

    for p_val in p_max_range:
        env = ISACPowerAllocEnv(P_max=float(p_val))
        channels = test_channels(env, n=N_CHANNELS)
        results = run_benchmark(env, model, channels)
        for n in names:
            curves[n]["rate"].append(results[n][:, 0].mean())
            curves[n]["sinr"].append(results[n][:, 1].mean())
            curves[n]["reward"].append(results[n][:, 2].mean())

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    panels = [("reward", "Average reward (α = 0.5)"),
              ("rate", "Average comm data rate (bps/Hz)"),
              ("sinr", "Average sensing SINR (linear)")]
    for ax, (key, label) in zip(axes, panels):
        for n in names:
            style = "--" if n == "Optimal (grid search)" else "-"
            ax.plot(p_max_range, curves[n][key], style, marker="o", markersize=4,
                    color=COLORS[n], label=n, linewidth=2)
        ax.set_xlabel("Power budget $P_{max}$ (W)", fontsize=11)
        ax.set_ylabel(label, fontsize=11)
        ax.grid(True, linestyle="--", alpha=0.7)
    axes[0].legend(fontsize=9)
    fig.suptitle("Performance vs. Transmit Power Budget", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig("plots/power_sweep.png", dpi=300)
    plt.close(fig)


def plot_policy(model):
    """PLOT 4: What split does each method choose for a given channel?"""
    print("Generating Plot 4: Learned policy vs optimal policy...")
    env = ISACPowerAllocEnv(P_max=10.0)
    channels = test_channels(env, n=N_CHANNELS)
    ratio_db = 10 * np.log10((channels[:, 0] + 1e-6) / (channels[:, 1] + 1e-6))
    ppo = [comm_fraction(model.predict(h, deterministic=True)[0]) for h in channels]
    opt = [optimal_split(env, h[0], h[1]) for h in channels]

    plt.figure(figsize=(8, 5))
    plt.scatter(ratio_db, opt, s=12, color="black", alpha=0.6, label="Optimal (grid search)")
    plt.scatter(ratio_db, ppo, s=12, color="tab:green", alpha=0.6, label="PPO (DRL)")
    plt.axhline(0.5, color="tab:red", linestyle="--", label="50/50 fixed")
    plt.title("Power Split Decision vs. Channel Quality", fontsize=12, fontweight="bold")
    plt.xlabel("Channel ratio $h_{com} / h_{sen}$ (dB)", fontsize=11)
    plt.ylabel("Fraction of power given to communication", fontsize=11)
    plt.xlim(-20, 20)
    plt.legend(fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig("plots/policy_vs_channel.png", dpi=300)
    plt.close()


def generate_plots():
    os.makedirs("plots", exist_ok=True)
    model = PPO.load("saved_models/ppo_isac_power")
    plot_training_curve()
    plot_pareto(model)
    plot_power_sweep(model)
    plot_policy(model)
    print("All plots saved in the plots/ folder!")


if __name__ == "__main__":
    generate_plots()
