"""Observation conditions; observations are copied and never reshuffled later."""
from collections import deque
import gymnasium as gym
import numpy as np

CONDITIONS = ("single", "history", "repeated", "shuffled")


class VisualHistory(gym.Wrapper):
    def __init__(self, env, condition="single", shuffle_seed=3000):
        super().__init__(env)
        if condition not in CONDITIONS:
            raise ValueError(f"condition must be one of {CONDITIONS}")
        if type(shuffle_seed) is not int or shuffle_seed < 0:
            raise ValueError("shuffle_seed must be a nonnegative integer")
        self.condition = condition
        self.shuffle_seed = shuffle_seed
        self._shuffle_rng = np.random.default_rng(shuffle_seed)
        self.frames = deque(maxlen=4)
        channels = 1 if condition == "single" else 4
        self.observation_space = gym.spaces.Box(
            0, 255, (channels, *env.observation_space.shape[1:]), np.uint8)

    def _output(self):
        if self.condition == "single":
            return self.frames[-1].copy()
        if self.condition == "repeated":
            return np.concatenate([self.frames[-1]] * 4)
        frames = list(self.frames)
        if self.condition == "shuffled":
            frames = [frames[i] for i in self._shuffle_rng.permutation(3)] + [frames[-1]]
        return np.concatenate(frames)

    def reset(self, *, seed=None, options=None):
        observation, info = self.env.reset(seed=seed, options=options)
        if seed is not None:
            self._shuffle_rng = np.random.default_rng(np.random.SeedSequence([self.shuffle_seed, seed]))
        self.frames.clear()
        self.frames.extend(observation.copy() for _ in range(4))
        return self._output(), info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(observation.copy())
        return self._output(), reward, terminated, truncated, info
