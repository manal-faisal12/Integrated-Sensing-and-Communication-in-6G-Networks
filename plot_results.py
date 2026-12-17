import os
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO
from isac_env import ISACPowerAllocEnv


def generate_plots():
    os.makedirs("plots", exist_ok=True)
    env = ISACPowerAllocEnv(P_max=10.0)
    model = PPO.load("saved_models/ppo_isac_power")

    # -------------------------------------------------------------
    # PLOT 1: Pareto Trade-off Curve (Comm Rate vs. Sensing SINR)
    # -------------------------------------------------------------
    print("Generating Plot 1: Pareto Trade-off Curve...")
    alphas = np.linspace(0.0, 1.0, 20)
    comm_rates, sensing_sinrs = [], []

    # Run 200 channel trials per alpha weight
    for a in alphas:
        r_list, s_list = [], []
        for _ in range(200):
            state, _ = env.reset()
            h_com, h_sen = state[0], state[1]

            # Simulate allocation weighted by alpha
            p_com = a * env.P_max
            p_sen = (1 - a) * env.P_max

            rate = np.log2(1 + (p_com * h_com) / env.sigma2)
            sinr = (p_sen * h_sen) / env.sigma2

            r_list.append(rate)
            s_list.append(sinr)

        comm_rates.append(np.mean(r_list))
        sensing_sinrs.append(np.mean(s_list))

    plt.figure(figsize=(8, 5))
    plt.plot(sensing_sinrs, comm_rates, "b-o", linewidth=2, markersize=6)
    plt.title(
        "6G ISAC Pareto Trade-Off: Comm Data Rate vs. Sensing SINR",
        fontsize=12,
        fontweight="bold",
    )
    plt.xlabel("Average Radar Sensing SINR", fontsize=11)
    plt.ylabel("Average Comm Data Rate (bps/Hz)", fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig("plots/pareto_tradeoff.png", dpi=300)
    plt.close()
    print("Saved plots/pareto_tradeoff.png")

    # -------------------------------------------------------------
    # PLOT 2: Power Budget Sweep (P_max from 1W to 20W)
    # -------------------------------------------------------------
    print("Generating Plot 2: Power Budget Sweep...")
    p_max_range = np.arange(1, 21, 2)
    drl_rates, base_rates = [], []

    for p_val in p_max_range:
        temp_env = ISACPowerAllocEnv(P_max=float(p_val))
        d_rates, b_rates = [], []

        for _ in range(200):
            state, _ = temp_env.reset()
            action, _ = model.predict(state, deterministic=True)
            act_sum = np.sum(action) + 1e-8
            p_com_drl = (action / act_sum) * p_val
            rate_drl = np.log2(1 + (p_com_drl * state) / temp_env.sigma2)
            d_rates.append(rate_drl)

            # Baseline 50/50
            p_com_base = 0.5 * p_val
            rate_base = np.log2(1 + (p_com_base * state) / temp_env.sigma2)
            b_rates.append(rate_base)

        drl_rates.append(np.mean(d_rates))
        base_rates.append(np.mean(b_rates))

    plt.figure(figsize=(8, 5))
    plt.plot(p_max_range, drl_rates, "g-s", label="Trained DRL Agent (PPO)", linewidth=2)
    plt.plot(
        p_max_range,
        base_rates,
        "r--^",
        label="50/50 Equal Power Baseline",
        linewidth=2,
    )
    plt.title(
        "Communication Rate vs. Transmit Power Budget ($P_{max}$)",
        fontsize=12,
        fontweight="bold",
    )
    plt.xlabel("Maximum Base Station Power Budget $P_{max}$ (Watts)", fontsize=11)
    plt.ylabel("Average Comm Data Rate (bps/Hz)", fontsize=11)
    plt.legend(fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig("plots/power_sweep.png", dpi=300)
    plt.close()
    print("Saved plots/power_sweep.png")

    print("All plots generated successfully!")


if __name__ == "__main__":
    generate_plots()