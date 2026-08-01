"""
Member 2: Reinforcement Learning & Adaptive Learning Path
Module: Gymnasium Environment Formulation
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Dict, Tuple

class MathAdaptiveEnv(gym.Env):
    """
    State: 13 dimensions
      - [0:5]   Chapter Mastery Probabilities
      - [5:10]  Weak Topic Binary Flags (< 0.50)
      - [10:13] Misconception History Counts
    Action: MultiDiscrete([5, 3])
      - Select Chapter (0-4)
      - Select Difficulty (0: Easy, 1: Medium, 2: Hard)
    """
    def __init__(self):
        super().__init__()
        self.observation_space = spaces.Box(low=0.0, high=10.0, shape=(13,), dtype=np.float32)
        self.action_space = spaces.MultiDiscrete([5, 3])
        self.reset()
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.mastery = np.array([0.25, 0.52, 0.70, 0.81, 0.45], dtype=np.float32)
        self.weak_flags = (self.mastery < 0.50).astype(np.float32)
        self.misconceptions = np.array([2.0, 1.0, 0.0], dtype=np.float32)
        self.step_count = 0
        return self._get_obs(), {}
        
    def _get_obs(self):
        return np.concatenate([self.mastery, self.weak_flags, self.misconceptions])
        
    def step(self, action: Tuple[int, int]):
        ch_idx, diff_idx = action[0], action[1]
        self.step_count += 1
        
        current_mastery = self.mastery[ch_idx]
        reward = 2.0 if current_mastery < 0.50 else 0.5
        
        if diff_idx == 0 and current_mastery < 0.40:
            reward += 1.5
        elif diff_idx == 1 and 0.40 <= current_mastery < 0.70:
            reward += 1.5
        elif diff_idx == 2 and current_mastery >= 0.70:
            reward += 1.5
            
        learning_gain = 0.10 * (1.0 / (diff_idx + 1))
        self.mastery[ch_idx] = min(1.0, self.mastery[ch_idx] + learning_gain)
        self.weak_flags = (self.mastery < 0.50).astype(np.float32)
        
        done = self.step_count >= 10
        return self._get_obs(), reward, done, False, {}
