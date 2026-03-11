import os
os.environ["MUJOCO_GL"] = "egl"

import gymnasium
import mujoco
import numpy as np
import imageio

print("创建 Ant 环境...")
env = gymnasium.make("Ant-v5", render_mode="rgb_array", width=1280, height=720)

obs, info = env.reset(seed=42)
frames = []
total_reward = 0

duration = 5.0  # 模拟 5 秒
fps = 30
dt = env.unwrapped.dt  # 环境的时间步长
steps_per_frame = max(1, int(1.0 / (dt * fps)))
total_steps = int(duration / dt)

print(f"开始模拟蚂蚁运动 ({duration}s, {total_steps} 步)...")

for step in range(total_steps):
    # 生成随机动作让蚂蚁动起来（带有前进倾向）
    action = env.action_space.sample()
    # 给前腿施加更大的力，让蚂蚁尝试向前爬
    action = np.clip(action * 1.5, -1, 1)

    obs, reward, terminated, truncated, info = env.step(action)
    total_reward += reward

    if step % steps_per_frame == 0:
        frame = env.render()
        if frame is not None:
            frames.append(frame)

    if len(frames) % 30 == 0 and step % steps_per_frame == 0 and len(frames) > 0:
        print(f"  已渲染 {len(frames)} 帧 (t={step * dt:.1f}s, 累计奖励: {total_reward:.1f})")

    if terminated or truncated:
        print(f"  蚂蚁在 t={step * dt:.1f}s 翻倒，重新开始...")
        obs, info = env.reset()

env.close()

# 保存视频
output_path = os.path.expanduser("~/ant_demo.mp4")
print(f"\n保存视频到 {output_path} ...")
imageio.mimwrite(output_path, frames, fps=fps, quality=8)

# 保存截图
screenshot_path = os.path.expanduser("~/ant_screenshot.png")
if frames:
    imageio.imwrite(screenshot_path, frames[len(frames) // 4])
    print(f"保存截图到 {screenshot_path}")

print(f"\n完成! 共 {len(frames)} 帧, {duration}s")
