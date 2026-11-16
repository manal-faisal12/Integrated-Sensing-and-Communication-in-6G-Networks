import gymnasium as gym
from gymnasium import spaces
import numpy as np


class ISACPowerAllocEnv(gym.Env):
    """Custom ISAC Environment for 6G Power Allocation

    Base station allocates power between Communication (P_com) and Sensing
    (P_sen).
    """

    def __init__(self, P_max=10.0, sigma2=1.0):
        super(ISACPowerAllocEnv, self).__init__()
        self.P_max = P_max  # Maximum transmit power budget (Watts)
        self.sigma2 = sigma2  # Noise variance

        # Action Space: 2 continuous values [p_com_ratio, p_sen_ratio]
        self.action_space = spaces.Box(
            low=0.0, high=1.0, shape=(2,), dtype=np.float32
        )

        # State Space: Channel gains [h_communication, h_sensing]
        self.observation_space = spaces.Box(
            low=0.0, high=5.0, shape=(2,), dtype=np.float32
        )
        self.state = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # Generate random Rayleigh fading channel gains (|h|^2 ~ Exponential distribution)
        h_com = np.random.exponential(scale=1.0)
        h_sen = np.random.exponential(scale=1.0)
        self.state = np.array([h_com, h_sen], dtype=np.float32)
        return self.state, {}

    def step(self, action):
        h_com, h_sen = self.state

        # Normalize actions so P_com + P_sen <= P_max
        act_sum = np.sum(action) + 1e-8
        p_com = (action[0] / act_sum) * self.P_max
        p_sen = (action[1] / act_sum) * self.P_max

        # 1. Communication Metric: Data Rate (bps/Hz)
        sinr_com = (p_com * h_com) / self.sigma2
        rate_com = np.log2(1 + sinr_com)

        # 2. Sensing Metric: Target Detection SINR (dB)
        sinr_sen = (p_sen * h_sen) / self.sigma2

        # 3. Combined Reward Function (Trade-off weight alpha = 0.5)
        alpha = 0.5
        reward = alpha * rate_com + (1 - alpha) * np.log10(1 + sinr_sen)

        # Generate next state (dynamic channel realization)
        self.state = np.array(
            [
                np.random.exponential(scale=1.0),
                np.random.exponential(scale=1.0),
            ],
            dtype=np.float32,
        )

        terminated = False
        truncated = False
        info = {
            "rate_com": rate_com,
            "sinr_sen": sinr_sen,
            "p_com": p_com,
            "p_sen": p_sen,
        }

        return self.state, reward, terminated, truncated, info


if __name__ == "__main__":
    env = ISACPowerAllocEnv()
    state, _ = env.reset()
    print("Environment created successfully!")
    print(f"Initial State (Channel Gains): {state}")