import gymnasium as gym
from gymnasium import spaces
import numpy as np


class ISACPowerAllocEnv(gym.Env):
    """Custom ISAC Environment for 6G Power Allocation.

    In every time slot the base station splits its power budget P_max between
    Communication (P_com) and Sensing (P_sen), after observing the current
    channel gains [h_com, h_sen].
    """

    H_MAX = 5.0  # Upper limit of the observed channel gains

    def __init__(self, P_max=10.0, sigma2=1.0, alpha=0.5, max_steps=100):
        super().__init__()
        self.P_max = P_max  # Maximum transmit power budget (Watts)
        self.sigma2 = sigma2  # Noise variance
        self.alpha = alpha  # Trade-off weight: 1 = only comm, 0 = only sensing
        self.max_steps = max_steps  # Time slots per episode
        self.steps = 0

        # Action Space: 2 continuous values [p_com_ratio, p_sen_ratio]
        self.action_space = spaces.Box(low=0.0, high=1.0, shape=(2,), dtype=np.float32)

        # State Space: Channel gains [h_communication, h_sensing]
        self.observation_space = spaces.Box(
            low=0.0, high=self.H_MAX, shape=(2,), dtype=np.float32
        )
        self.state = None

    # ------------------------------------------------------------------
    # Helpers (also used by evaluate.py and plot_results.py)
    # ------------------------------------------------------------------
    def _draw_channels(self):
        """Rayleigh fading: |h|^2 ~ Exponential(1), clipped to the observation range."""
        h = self.np_random.exponential(scale=1.0, size=2)
        return np.clip(h, 0.0, self.H_MAX).astype(np.float32)

    def metrics(self, p_com, p_sen, h_com, h_sen):
        """Return (comm rate [bps/Hz], sensing SINR [linear], reward).

        Works on single numbers and on numpy arrays.
        """
        rate_com = np.log2(1 + p_com * h_com / self.sigma2)
        sinr_sen = p_sen * h_sen / self.sigma2
        reward = self.alpha * rate_com + (1 - self.alpha) * np.log10(1 + sinr_sen)
        return rate_com, sinr_sen, reward

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        self.state = self._draw_channels()
        return self.state, {}

    def step(self, action):
        h_com, h_sen = self.state

        # Normalize actions so P_com + P_sen = P_max
        frac = comm_fraction(action)
        p_com = frac * self.P_max
        p_sen = (1 - frac) * self.P_max

        # Communication data rate, sensing SINR (linear, not dB) and reward
        rate_com, sinr_sen, reward = self.metrics(p_com, p_sen, h_com, h_sen)

        # Next time slot: new channel realization
        self.state = self._draw_channels()
        self.steps += 1

        terminated = False
        truncated = self.steps >= self.max_steps
        info = {
            "rate_com": float(rate_com),
            "sinr_sen": float(sinr_sen),
            "p_com": float(p_com),
            "p_sen": float(p_sen),
        }
        return self.state, float(reward), terminated, truncated, info


def comm_fraction(action):
    """Turn the agent's 2-value action into the fraction of power given to comm."""
    action = np.clip(np.asarray(action, dtype=np.float64), 0.0, 1.0)
    total = action[0] + action[1]
    if total < 1e-8:
        return 0.5  # Agent output (0, 0): split equally
    return action[0] / total


def optimal_split(env, h_com, h_sen, n=201):
    """Best comm power fraction for one channel, found by grid search.

    Each time slot is a 1-D problem, so trying n splits gives the true optimum
    (to within 1/(n-1)). This is the upper bound every method is compared to.
    """
    fracs = np.linspace(0.0, 1.0, n)
    _, _, rewards = env.metrics(fracs * env.P_max, (1 - fracs) * env.P_max, h_com, h_sen)
    return fracs[int(np.argmax(rewards))]


if __name__ == "__main__":
    env = ISACPowerAllocEnv()
    state, _ = env.reset(seed=0)
    print("Environment created successfully!")
    print(f"Initial State (Channel Gains): {state}")
    print(f"Optimal comm fraction for this channel: {optimal_split(env, *state):.2f}")
