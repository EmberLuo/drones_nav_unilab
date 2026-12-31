# drones_nav_unilab

[中文文档](README_zh.md)

## 3D quadrotor navigation

Train a quadrotor to navigate around static obstacles in UniLab using PPO and simulated 360° LiDAR.

In each episode, a tall post blocks the straight path to the goal. The policy uses the drone’s state, relative goal position and recent LiDAR scans to command 3D velocity. It needs no map, path planner or waypoints at inference time. This project covers simulation only and includes no pretrained weights.

## Setup

Run the commands from the repository root. Use Git and Python 3.11. We recommend Linux x86-64 and an NVIDIA GPU.

~~~bash
conda create -n drones_nav_unilab python=3.11 pip
conda activate drones_nav_unilab
~~~

Install [PyTorch 2.10.0](https://pytorch.org/get-started/previous-versions/) with a CUDA build compatible with your driver. Then install the simulation dependencies.

~~~bash
python -m pip install -r requirements-mjwarp.txt
python -m pip check
~~~

For a CPU trial, install the CPU build of PyTorch and use `python -m pip install -r requirements.txt` in place of the GPU installation command.

## Train and evaluate

~~~bash
python drones_train.py
~~~

On CUDA, training uses MuJoCo Warp with 1,024 parallel environments for 600 iterations by default. Use `-B 256` if GPU memory is limited. For a short CPU run, use `python drones_train.py --device cpu -B 4 --max_iterations 1`.

Training prints the final checkpoint path. Set `model` below to that path and keep `config.yaml` alongside the checkpoint. Only load checkpoints you trust.

~~~bash
model=logs/navigation3d_TIMESTAMP/model_600.pt
python drones_eval.py "$model" --device cuda:0 --terrain-seed 57 --seed 9100 --batches 1 --count 256 --output eval_57.json
python drones_eval.py "$model" --device cuda:0 --terrain-seed 57 --seed 9100 --batches 1 --count 1 --view
~~~

The first evaluation runs 256 episodes on map 57 and writes the results to `eval_57.json`. The second shows one flight in the MuJoCo viewer (desktop required). Both use deterministic actions.

Omit `--terrain-seed 57` to reuse the training map (seed 0 by default). Change `--seed` to sample different start and goal positions.

- To evaluate a GPU checkpoint on CPU, replace `--device cuda:0` with `--device cpu --physics-backend mujoco`.
- To continue from iteration 600 to 800, run `python drones_train.py --resume_ckpt "$model" --max_iterations 800`.

## Configuration and development

- [Terrain](envs/scenario/terrain.py) — All environments share a 40 × 40 m map. Each reset independently samples a start and goal at least 12 m apart horizontally in the same connected region.
- [LiDAR](envs/lidar/) — The simulator casts 20,000 rays per scan at 10 Hz with a maximum range of 45 m. It generates directions without a scan table. Legacy v3 configurations with `mid360` now use this simulated field of view. The scan pattern differs from the physical sensor, so re-evaluate older policies.
- [Observations and control](config/envs/navigation.yaml) — The policy reads a 21-element state vector, an 80 × 40 LiDAR grid and five previous frames. It commands velocity at 50 Hz, with a limit of ±4 m/s per axis.
- [PPO settings](config/train/navigation.yaml) and [development guide](CONTRIBUTING.md) — Training parameters, regression tests and physics checks.

## Credits

The navigation task, observation history and `point_rl` are adapted from [drones_nav_genesis](https://github.com/EmberLuo/drones_nav_genesis/tree/9abfae63dea13a32e882458378de8903f9506ebf).

- Simulation and sensing — [UniLab](https://github.com/Motphys/UniLab), [MuJoCo](https://github.com/google-deepmind/mujoco), [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) and [Warp](https://github.com/NVIDIA/warp)
- Reinforcement learning — [PyTorch](https://github.com/pytorch/pytorch) and [TensorDict](https://github.com/pytorch/tensordict)

## License

[MIT License](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for attribution and dependency details.
