import os
os.environ["MUJOCO_GL"] = "egl"

import mujoco
import numpy as np
import imageio

# 创建一个包含多个物体的场景
xml = """
<mujoco model="demo">
  <option gravity="0 0 -9.81" timestep="0.002"/>

  <visual>
    <global offwidth="1280" offheight="720"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1=".4 .6 .8" rgb2="0 0 0" width="512" height="512"/>
    <texture name="grid" type="2d" builtin="checker" rgb1=".2 .3 .4" rgb2=".3 .4 .5" width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="8 8" reflectance=".2"/>
  </asset>

  <worldbody>
    <light pos="0 0 3.5" dir="0 0 -1" diffuse=".8 .8 .8" specular=".3 .3 .3"/>
    <light pos="2 2 3" dir="-1 -1 -1" diffuse=".5 .5 .5"/>

    <!-- 地面 -->
    <geom type="plane" size="5 5 0.1" material="grid"/>

    <!-- 红色球 - 从高处落下 -->
    <body name="red_ball" pos="0 0 2.5">
      <joint type="free"/>
      <geom type="sphere" size="0.12" rgba="1 0.2 0.2 1" mass="1"/>
    </body>

    <!-- 绿色盒子 - 从侧面落下 -->
    <body name="green_box" pos="0.5 0 1.8">
      <joint type="free"/>
      <geom type="box" size="0.1 0.1 0.1" rgba="0.2 0.9 0.3 1" mass="0.8"/>
    </body>

    <!-- 蓝色圆柱 - 从另一侧落下 -->
    <body name="blue_cylinder" pos="-0.4 0.3 2.0">
      <joint type="free"/>
      <geom type="cylinder" size="0.08 0.12" rgba="0.2 0.4 1 1" mass="1.2"/>
    </body>

    <!-- 黄色胶囊 -->
    <body name="yellow_capsule" pos="0.2 -0.3 2.8">
      <joint type="free"/>
      <geom type="capsule" size="0.06 0.1" rgba="1 0.9 0.1 1" mass="0.5"/>
    </body>
  </worldbody>
</mujoco>
"""

print("加载模型...")
model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)

# 设置渲染器（离屏渲染）
renderer = mujoco.Renderer(model, height=720, width=1280)

# 设置相机参数
camera = mujoco.MjvCamera()
camera.azimuth = 135
camera.elevation = -25
camera.distance = 4.0
camera.lookat[:] = [0, 0, 0.5]

frames = []
duration = 3.0  # 模拟 3 秒
fps = 30
steps_per_frame = int(1.0 / (model.opt.timestep * fps))

print(f"开始渲染... (共 {int(duration * fps)} 帧)")

step = 0
while data.time < duration:
    mujoco.mj_step(model, data)
    step += 1

    if step % steps_per_frame == 0:
        renderer.update_scene(data, camera)
        frame = renderer.render()
        frames.append(frame.copy())

        if len(frames) % 30 == 0:
            print(f"  已渲染 {len(frames)} 帧 (t={data.time:.1f}s)")

# 保存为 MP4 视频
output_path = os.path.expanduser("~/mujoco_demo.mp4")
print(f"\n保存视频到 {output_path} ...")
imageio.mimwrite(output_path, frames, fps=fps, quality=8)

# 同时保存一帧截图
screenshot_path = os.path.expanduser("~/mujoco_screenshot.png")
imageio.imwrite(screenshot_path, frames[0])
print(f"保存截图到 {screenshot_path}")

print(f"\n完成! 视频: {len(frames)} 帧, {duration}s, {fps}fps")
