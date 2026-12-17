import os
import time
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from isac_env import ISACPowerAllocEnv

SEED = 0
TOTAL_STEPS = 100_000


def train():
    # 1. Create the environment. Monitor logs every episode's reward to
    #    logs/monitor.csv, which plot_results.py turns into a training curve.
    os.makedirs("logs", exist_ok=True)
    env = Monitor(ISACPowerAllocEnv(P_max=10.0, alpha=0.5), "logs/")
    env.reset(seed=SEED)

    # 2. Initialize the PPO agent (neural network policy)
    model = PPO("MlpPolicy", env, verbose=1, learning_rate=1e-3, seed=SEED)

    # 3. Train
    print(f"Training DRL Agent for {TOTAL_STEPS} time steps...")
    start_time = time.time()
    model.learn(total_timesteps=TOTAL_STEPS)
    training_time = time.time() - start_time
    print(f"Training completed in {training_time:.2f} seconds!")

    # 4. Save the trained model
    os.makedirs("saved_models", exist_ok=True)
    model.save("saved_models/ppo_isac_power")
    print("Model saved to saved_models/ppo_isac_power.zip")


if __name__ == "__main__":
    train()
