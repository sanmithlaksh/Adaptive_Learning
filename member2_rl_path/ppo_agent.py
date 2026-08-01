"""
Member 2: Reinforcement Learning & Adaptive Learning Path
Module: PPO Agent Training & Path Recommendation Engine
"""

from stable_baselines3 import PPO
from .math_env import MathAdaptiveEnv
from typing import Tuple

def train_ppo_agent(env: MathAdaptiveEnv, timesteps: int = 3000, seed: int = 42) -> PPO:
    print("--- [Member 2] Training PPO Reinforcement Learning Agent ---")
    agent = PPO("MlpPolicy", env, verbose=0, learning_rate=0.001, seed=seed)
    agent.learn(total_timesteps=timesteps)
    print("[Member 2 PPO RL] Agent Training Complete!")
    return agent

def recommend_next_step(agent: PPO, env: MathAdaptiveEnv) -> Tuple[int, int]:
    obs, _ = env.reset()
    action, _ = agent.predict(obs, deterministic=True)
    return int(action[0]), int(action[1])
