import os
import time
from stable_baselines3 import PPO
from isac_env import ISACPowerAllocEnv


def train():
    # 1. Instantiate the environment we created in isac_env.py
    env = ISACPowerAllocEnv(P_max=10.0)

    # 2. Initialize the PPO AI Agent (Neural Network)
    model = PPO("MlpPolicy", env, verbose=1, learning_rate=1e-3)

    # 3. Train the AI over 20,000 time steps
    print("Training DRL Agent...")
    start_time = time.time()
    model.learn(total_timesteps=20000)
    training_time = time.time() - start_time
    print(f"Training completed in {training_time:.2f} seconds!")

    # 4. Save the trained AI model to disk
    os.makedirs("saved_models", exist_ok=True)
    model.save("saved_models/ppo_isac_power")
    print("Model saved to saved_models/ppo_isac_power.zip")


if __name__ == "__main__":
    train()