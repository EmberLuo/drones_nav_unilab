# 参与开发

按 [README](README.md) 创建独立环境。在仓库根目录运行以下检查。

    python -m pip install ruff==0.14.10
    ruff check .
    ruff format --check .
    python tests/run.py

测试使用与训练相同的程序化雷达，覆盖解析测距、扫描分布、独立重置和射线更新。新增回归请写成 tests 下独立可执行的 Python 文件，入口会逐个运行。

修改训练代码时，请用 `python drones_train.py --device cpu -B 4 --max_iterations 1` 做一次短训练，再从 `model_1.pt` 续训到第 2 轮。修改雷达时请在 CUDA 上检查重置后静态网格保持不变，射线更新时保持原有存储地址。修改控制接口或检查点时，请验证缺失、错误的控制接口和与 v3 不匹配的版本、架构均被拒绝，更新文档中的兼容性说明。

安装可选的 GPU 依赖后运行 CUDA 回归和物理对照。

    PYTHONPATH=. LIDAR_TEST_DEVICE=cuda:0 python tests/lidar_procedural.py
    PYTHONPATH=. LIDAR_TEST_DEVICE=cuda:0 python tests/scan_and_rewards.py
    PYTHONPATH=. PPO_TEST_DEVICE=cuda:0 python tests/ppo_rollout.py
    PYTHONPATH=. TERRAIN_TEST_DEVICE=cuda:0 python tests/terrain.py
    PYTHONPATH=. python scripts/compare_physics.py --device cuda:0 --seed 81

物理对照使用三维速度指令重放相同的悬停、机动和碰撞片段。两后端须使用相同的初始状态，终止掩码须一致。位置、姿态、线速度、角速度及奖励逐项检查，绝对容差为 2e-4，相对容差为 1e-4。

提交实验结果时，请记录提交号、命令、控制接口、物理后端、训练和评估地形种子、采样种子、批数和每批回合数。分别保留训练地图与留出地图的评估 JSON。对照组应使用相同的初始条件。请保留碰撞、出界、超时和到达时间等分项。不要提交训练日志、模型或含本机路径的配置快照。
