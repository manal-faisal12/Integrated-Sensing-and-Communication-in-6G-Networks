import time
import numpy as np
from stable_baselines3 import PPO
from isac_env import ISACPowerAllocEnv


def evaluate():
    # 1. Instantiate environment and load trained AI model
    env = ISACPowerAllocEnv(P_max=10.0)
    model = PPO.load("saved_models/ppo_isac_power")

    # Reset environment to get a test channel realization
    state, _ = env.reset()

    # 2. Test DRL Agent Inference Speed and Allocation
    start_time = time.time()
    action, _ = model.predict(state, deterministic=True)
    latency_ms = (time.time() - start_time) * 1000  # Convert to milliseconds
    _, reward, _, _, info = env.step(action)

    print("==========================================")
    print(" 6G ISAC POWER ALLOCATION RESULTS ")
    print("==========================================")
    print("--- Trained DRL Agent (PPO) ---")
    print(
        f"Power Split : P_com = {info['p_com']:.2f} W | P_sen = {info['p_sen']:.2f} W"
    )
    print(f"Comm Data Rate : {info['rate_com']:.2f} bps/Hz")
    print(f"Sensing SINR : {info['sinr_sen']:.2f}")
    print(f"Decision Latency : {latency_ms:.4f} ms")

    # 3. Test 50/50 Fixed Equal Power Baseline
    fixed_action = np.array([0.5, 0.5])
    _, base_reward, _, _, base_info = env.step(fixed_action)
    print("\n--- 50/50 Fixed Equal Power Baseline ---")
    print(
        f"Power Split : P_com = {base_info['p_com']:.2f} W | P_sen = {base_info['p_sen']:.2f} W"
    )
    print(f"Comm Data Rate : {base_info['rate_com']:.2f} bps/Hz")
    print(f"Sensing SINR : {base_info['sinr_sen']:.2f}")
    print("==========================================")


if __name__ == "__main__":
    evaluate()