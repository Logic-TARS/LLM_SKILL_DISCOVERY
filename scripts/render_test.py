import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
import imageio

model = PPO.load("llm_guided_ant_model_500k")
env = gym.make("Ant-v4", render_mode="rgb_array")

obs, _ = env.reset()
frames = []

for _ in range(500):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    frames.append(env.render())
    if terminated or truncated:
        obs, _ = env.reset()

env.close()
imageio.mimsave("ant_result_500k.mp4", frames, fps=30)
print(f"✅ 视频已保存：ant_result_500k.mp4 ({len(frames)} 帧)")
