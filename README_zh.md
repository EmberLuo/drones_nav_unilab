# drones_nav_unilab

[English Documentation](README.md)

## 四旋翼无人机三维导航

在 UniLab 中用 PPO 训练四旋翼无人机，让它根据仿真的 360° 激光雷达观测绕开静态障碍物，飞向目标。

每个任务的起点和目标之间都有高柱挡住直线路径。策略根据机体状态、目标相对位置和最近几帧雷达观测输出三维速度指令，推理时无需地图、路径规划器或航点。项目仅在仿真中验证，仓库不含预训练权重。

## 安装

在仓库根目录执行以下命令。需要 Git 和 Python 3.11，推荐使用 Linux x86-64 和 NVIDIA GPU。

~~~bash
conda create -n drones_nav_unilab python=3.11 pip
conda activate drones_nav_unilab
~~~

按显卡驱动选择合适的 CUDA 版 [PyTorch 2.10.0](https://pytorch.org/get-started/previous-versions/)，再安装仿真依赖。

~~~bash
python -m pip install -r requirements-mjwarp.txt
python -m pip check
~~~

仅用 CPU 试跑时，安装 CPU 版 PyTorch，并将上面的依赖安装命令换成 `python -m pip install -r requirements.txt`。

## 训练与评估

~~~bash
python drones_train.py
~~~

在 CUDA 上默认使用 MuJoCo Warp，开启 1,024 个并行环境训练 600 轮。显存不足时可加 `-B 256` 降低并行数。用 CPU 试跑一轮可执行 `python drones_train.py --device cpu -B 4 --max_iterations 1`。

训练结束后终端会打印模型路径。将下方 `model` 的值换成该路径，并保留模型同目录下的 `config.yaml`。请仅加载可信的模型。

~~~bash
model=logs/navigation3d_TIMESTAMP/model_600.pt
python drones_eval.py "$model" --device cuda:0 --terrain-seed 57 --seed 9100 --batches 1 --count 256 --output eval_57.json
python drones_eval.py "$model" --device cuda:0 --terrain-seed 57 --seed 9100 --batches 1 --count 1 --view
~~~

第一条评估命令在种子为 57 的地图上运行 256 个回合，并将结果写入 `eval_57.json`。第二条用 MuJoCo 查看单架无人机的飞行过程，需要桌面环境。两条命令都使用确定性动作。

省略 `--terrain-seed 57` 可沿用训练地图（默认种子为 0）。修改 `--seed` 可重新采样起终点。

- 在 CPU 上评估 GPU 训练的模型时，将 `--device cuda:0` 换成 `--device cpu --physics-backend mujoco`。
- 从第 600 轮续训到第 800 轮可执行 `python drones_train.py --resume_ckpt "$model" --max_iterations 800`。

## 配置与开发

- [地图与任务](envs/scenario/terrain.py) — 所有环境共享一张 40 × 40 米的地图。每次重置时，各环境独立采样同一连通区域内的起终点，水平距离至少 12 米。
- [激光雷达](envs/lidar/) — 扫描频率为 10 Hz，每帧发射 20,000 条射线，最大量程 45 米。仿真器实时生成扫描方向，无需下载扫描表。旧版 v3 配置中的 `mid360` 也使用这套仿真雷达。它近似模拟了设备视场，扫描轨迹与实物有差异，请重新评估旧策略。
- [观测与控制](config/envs/navigation.yaml) — 策略输入为 21 维状态、80 × 40 的雷达网格和此前 5 帧历史观测。策略以 50 Hz 输出速度指令，每轴范围为 ±4 米/秒。
- [PPO 配置](config/train/navigation.yaml)和[开发指南](CONTRIBUTING.md) — 训练参数、回归测试与物理对照方法。

## 致谢

导航任务、历史观测处理和 `point_rl` 改编自 [drones_nav_genesis](https://github.com/EmberLuo/drones_nav_genesis/tree/9abfae63dea13a32e882458378de8903f9506ebf)。

- 仿真与感知 — [UniLab](https://github.com/Motphys/UniLab)、[MuJoCo](https://github.com/google-deepmind/mujoco)、[MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) 和 [Warp](https://github.com/NVIDIA/warp)
- 强化学习 — [PyTorch](https://github.com/pytorch/pytorch) 和 [TensorDict](https://github.com/pytorch/tensordict)

## 许可证

[MIT 许可证](LICENSE)。代码来源和外部依赖见[第三方声明](THIRD_PARTY_NOTICES.md)。
