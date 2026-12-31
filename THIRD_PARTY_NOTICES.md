# 第三方代码与数据

本项目采用 [MIT 许可证](LICENSE)。外部依赖各自遵循其授权条件。

## 导航与雷达

导航任务、历史观测处理和 `point_rl` 源自 [drones_nav_genesis 固定版本](https://github.com/EmberLuo/drones_nav_genesis/tree/9abfae63dea13a32e882458378de8903f9506ebf)，沿用其 [MIT 许可证](https://github.com/EmberLuo/drones_nav_genesis/blob/9abfae63dea13a32e882458378de8903f9506ebf/LICENSE) 和版权声明。

[雷达模块](envs/lidar/) 使用 Warp 的公开 API 实现程序化射线采样、网格求交和历史重投影，采用本项目的 MIT 许可证。仓库未包含第三方雷达组件或扫描表。

## 外部依赖

[UniLab](https://github.com/Motphys/UniLab/tree/dc9848e66dd63c8c56262832e3b969152da8d778)、[MuJoCo](https://github.com/google-deepmind/mujoco)、[MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp)、[Warp](https://github.com/NVIDIA/warp)、[PyTorch](https://github.com/pytorch/pytorch) 和 [TensorDict](https://github.com/pytorch/tensordict) 等由包管理器安装。版本见 [requirements.txt](requirements.txt) 和 [requirements-mjwarp.txt](requirements-mjwarp.txt)。
