import math

import torch
from tensordict import TensorDict

import utils.mixer as mixer
from envs.geom import inv_quat, quat_to_R
from envs.physics import Quadrotor
from envs.scenario import (
    ActionSpec,
    LidarMixin,
    ObservationMixin,
    ObsSpec,
    ObstacleMixin,
    RewardMixin,
    StepPipelineMixin,
    TerminationMixin,
)
from point_rl.spec import (
    ACTION_DIM,
    AZIMUTH_BINS,
    CONTROL_MODE,
    ELEVATION_BINS,
    HISTORY_DIM,
    HISTORY_LEN,
)


class HoverEnv(
    ObstacleMixin,
    LidarMixin,
    RewardMixin,
    ObservationMixin,
    TerminationMixin,
    StepPipelineMixin,
):
    def __init__(
        self,
        num_envs,  # 环境数量
        env_cfg,  # 环境配置
        obs_cfg,  # 观测配置
        reward_cfg,  # 奖励配置
        command_cfg,  # 指令配置
        show_viewer=False,  # 是否显示可视化界面
        device="cuda",  # 计算设备
    ):
        # 初始化设备和设备类型
        self.device = torch.device(device)
        self.wp_device = str(self.device)

        # 存储基本配置参数
        self.num_envs = int(num_envs)
        self.env_cfg = env_cfg
        self.obs_cfg = obs_cfg
        self.reward_cfg = reward_cfg
        self.command_cfg = command_cfg

        # 解析环境配置中的各个子配置
        self.sim_cfg = env_cfg["sim"]  # 仿真配置
        self.episode_cfg = env_cfg["episode"]  # 剧集配置
        self.action_cfg = env_cfg["action"]  # 动作配置
        self.termination_cfg = env_cfg["termination"]  # 终止条件配置
        self.init_state_cfg = env_cfg["init_state"]  # 初始状态配置
        self.obstacle_cfg = env_cfg["obstacles"]  # 障碍物配置
        self.static_obs_cfg = self.obstacle_cfg["static"]  # 静态障碍物配置
        self.lidar_cfg = env_cfg["lidar"]  # 激光雷达配置

        # 解析观测配置中的目标采样和归一化参数
        self.obs_norm_cfg = obs_cfg.get("normalization", {})

        # 设置状态和障碍物的归一化参数
        self.state_xy_norm = float(self.obs_norm_cfg.get("state_xy_norm", 3.0))
        self.state_z_norm = float(self.obs_norm_cfg.get("state_z_norm", 2.0))
        self.state_vel_scale = float(self.obs_norm_cfg.get("state_vel_scale", 0.1))
        # 设置动作和指令的维度
        mode = env_cfg.get("control_mode", CONTROL_MODE)
        if mode != CONTROL_MODE:
            raise ValueError(f"Unsupported control_mode={mode!r}; expected {CONTROL_MODE!r}.")
        self.num_actions = ACTION_DIM
        boundary = self.termination_cfg["world_boundary"]
        self.xy_min = torch.tensor([boundary["x_min"], boundary["y_min"]], device=self.device)
        self.xy_max = torch.tensor([boundary["x_max"], boundary["y_max"]], device=self.device)
        self.num_commands = int(self.command_cfg["num_commands"])

        # 设置控制参数
        self.dt = float(self.sim_cfg["dt"])  # 时间步长
        self.control_hz = float(self.action_cfg.get("control_hz", 50.0))  # 控制频率
        self.hold_steps = max(1, int(self.action_cfg.get("hold_steps", 20)))  # 保持步数
        self.policy_dt = self.hold_steps * self.dt  # 策略时间步长
        self.effective_control_hz = 1.0 / self.policy_dt  # 有效控制频率
        # 检查控制时序一致性
        target_policy_dt = 1.0 / self.control_hz
        if abs(self.policy_dt - target_policy_dt) > 1e-8:
            raise ValueError(
                "Inconsistent control timing: hold_steps * dt must equal 1 / control_hz. "
                f"got hold_steps={self.hold_steps}, dt={self.dt}, control_hz={self.control_hz}."
            )
        # 设置最大剧集长度
        self.max_episode_length = math.ceil(float(self.episode_cfg["length_s"]) / self.dt)
        self.global_step_counter = 0

        # 设置奖励缩放因子
        self.reward_scales = dict(reward_cfg["reward_scales"])

        # 初始化无人机的基础位置和姿态
        self.base_init_pos = torch.tensor(
            self.init_state_cfg["base_pos"], device=self.device, dtype=torch.float32
        )
        self.base_init_quat = torch.tensor(
            self.init_state_cfg["base_quat"], device=self.device, dtype=torch.float32
        )
        self.inv_base_init_quat = inv_quat(self.base_init_quat)
        if show_viewer:
            raise ValueError("Only headless training is supported")
        self.lidar_ground_half_extent = float(self.lidar_cfg["ground_half_extent"])
        self._setup_obstacles()
        # Limits for the vehicle centre, matching the termination checks.
        self.floor_z = float(self.termination_cfg["min_height"])
        self.ceiling_z = float(boundary["z_max"]) - self.static_collision_drone_radius
        self.drone = Quadrotor(
            self.num_envs, self.dt, self.device, self.sim_cfg.get("backend", "mujoco")
        )
        # 设置PID控制器
        pid_cfg = self.action_cfg["pid"]
        self.quad_mixer = mixer.QuadXMixer(
            roll_p=pid_cfg["roll"]["p"],
            roll_i=pid_cfg["roll"]["i"],
            roll_d=pid_cfg["roll"]["d"],
            pitch_p=pid_cfg["pitch"]["p"],
            pitch_i=pid_cfg["pitch"]["i"],
            pitch_d=pid_cfg["pitch"]["d"],
            yaw_p=pid_cfg["yaw"]["p"],
            yaw_i=pid_cfg["yaw"]["i"],
            yaw_d=pid_cfg["yaw"]["d"],
            num_envs=self.num_envs,
            device=self.device,
        )
        # 设置电机RPM因子
        if self.action_cfg.get("calibrate_hover", False):
            hover_rpm = torch.sqrt(
                self.drone.get_mass().reshape(-1, 1)
                * 9.81
                / (self.drone.n_propellers * self.drone.KF)
            )
        else:
            # Preserve the actuation model saved with older checkpoints.
            hover_rpm = float(self.action_cfg.get("rpm_scale", 14468.429183500699)) * float(
                self.action_cfg.get("rpm_gain", 4.71)
            )
        self.motor_rpm_factor = math.sqrt(float(self.action_cfg["twr_max"])) * hover_rpm

        # 初始化奖励函数和剧集总和（过滤掉零权重奖励项）
        reward_scale_eps = 1e-12
        raw_reward_scales = dict(self.reward_scales)
        self.reward_scales, self.reward_functions, self.episode_sums = {}, {}, {}
        for name, scale in raw_reward_scales.items():
            scaled = float(scale)
            if abs(scaled) <= reward_scale_eps:
                continue
            self.reward_scales[name] = scaled
            self.reward_functions[name] = getattr(self, "_reward_" + name)
            self.episode_sums[name] = torch.zeros(
                (self.num_envs,), device=self.device, dtype=torch.float32
            )

        self.discrete_terms = set(reward_cfg["discrete_terms"])
        self.metric_sums = {
            key: torch.zeros(self.num_envs, device=self.device)
            for key in ("clearance_m", "speed_mps", "toward_goal_mps")
        }
        # 初始化各种缓冲区
        self.rew_buf = torch.zeros((self.num_envs,), device=self.device, dtype=torch.float32)
        self.episode_length_buf = torch.zeros(
            (self.num_envs,), device=self.device, dtype=torch.int32
        )
        self.commands = torch.zeros(
            (self.num_envs, self.num_commands), device=self.device, dtype=torch.float32
        )

        # 初始化动作相关变量
        self.actions = torch.zeros(
            (self.num_envs, self.num_actions), device=self.device, dtype=torch.float32
        )
        self.last_actions = torch.zeros_like(self.actions)

        # 初始化无人机状态变量
        self.base_pos = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.base_quat = torch.zeros((self.num_envs, 4), device=self.device, dtype=torch.float32)
        self.frame_quat = torch.zeros_like(self.base_quat)
        self.local_to_world = torch.zeros(self.num_envs, 3, 3, device=self.device)
        self.base_lin_vel = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.base_ang_vel = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.last_base_pos = torch.zeros_like(self.base_pos)
        self.episode_start_pos = self.base_init_pos.view(1, 3).repeat(self.num_envs, 1).clone()

        # 初始化相对位置变量
        self.rel_pos = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.last_rel_pos = torch.zeros_like(self.rel_pos)
        self.base_euler = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)

        # 初始化其他变量
        self.timeout_observation = None
        self.extras = {}
        self.nonfinite_control_count = torch.zeros(
            (self.num_envs,), device=self.device, dtype=torch.float32
        )
        self.nonfinite_control_total = torch.zeros((), device=self.device, dtype=torch.long)

        # 配置激光雷达可视化参数
        self.enable_lidar_vis = show_viewer and bool(self.lidar_cfg.get("visualize", True))
        self.lidar_vis_stride = max(1, int(self.lidar_cfg.get("vis_stride", 2)))
        self.lidar_max_points = int(self.lidar_cfg.get("max_points", 200))
        self.lidar_sensor_max_range_m = float(self.lidar_cfg.get("max_range", 30.0))
        self.lidar_point_radius = float(self.lidar_cfg.get("point_radius", 0.015))
        self.lidar_sensor_translation = torch.tensor(
            self.lidar_cfg.get("sensor_translation", [0.0, 0.0, 0.05]),
            device=self.device,
            dtype=torch.float32,
        )

        # 初始化激光雷达状态
        self._init_lidar_state()

        # 配置激光雷达参数
        self.lidar_task_range_m = float(self.lidar_cfg.get("range", 4.0))
        self.lidar_update_frequency_hz = float(self.lidar_cfg.get("update_frequency_hz", 10.0))
        self.lidar_vertical_fov_deg_min = float(self.lidar_cfg.get("vertical_fov_deg_min", -7.0))
        self.lidar_vertical_fov_deg_max = float(self.lidar_cfg.get("vertical_fov_deg_max", 52.0))

        # 配置激光雷达表示参数
        lidar_rep_cfg = env_cfg.get("lidar_representation", {})
        self.sector_az_bins = int(lidar_rep_cfg.get("sector_az_bins", 80))
        self.sector_el_bins = int(lidar_rep_cfg.get("sector_el_bins", 40))
        self.lidar_sector_dim = self.sector_az_bins * self.sector_el_bins
        self.history_hz = max(1e-6, float(lidar_rep_cfg.get("history_hz", 10.0)))
        self.history_k = max(1, int(lidar_rep_cfg.get("history_k", 5)))
        self.distance_cap_m = float(lidar_rep_cfg.get("distance_cap_m", 10.0))
        self.unknown_base = float(lidar_rep_cfg.get("unknown_base", 20.0))
        self.no_hit_threshold = float(lidar_rep_cfg.get("no_hit_threshold", 999.0))
        self.lidar_env_chunk_size = max(1, int(lidar_rep_cfg.get("env_chunk_size", 256)))
        self.history_sample_interval = max(1, int(round((1.0 / self.history_hz) / self.dt)))
        self.lidar_num_rays = 0
        # 初始化激光雷达历史变量
        self._lidar_hist_ranges = None
        self._lidar_hist_sensor_pos = None
        self._lidar_hist_sensor_quat = None
        self._lidar_hist_valid = None
        self._lidar_hist_head = None
        self._lidar_hist_ray_dirs = None
        self._lidar_hist_ray_valid = None
        self._lidar_hist_ray_ref = None

        # 设置激光雷达传感器
        self._setup_lidar_sensor()
        self._initialize_lidar_runtime_buffers()

        # 设置观测和动作规格
        if (self.sector_az_bins, self.sector_el_bins) != (AZIMUTH_BINS, ELEVATION_BINS):
            raise ValueError("CNN requires 80 azimuth by 40 elevation bins")
        stride = round(0.1 / self.policy_dt)
        if stride < 1 or abs(stride * self.policy_dt - 0.1) > 1e-6:
            raise ValueError("Policy timing must support 100 ms history spacing")
        self.history_stride = stride
        self._policy_lags = torch.arange(HISTORY_LEN, 0, -1, device=self.device) * stride
        self._policy_frames = torch.zeros(
            self.num_envs, HISTORY_LEN * stride + 1, HISTORY_DIM, device=self.device
        )
        self.observation_spec = ObsSpec(
            num_envs=self.num_envs,
            lidar_sector_dim=self.lidar_sector_dim,
            device=str(self.device),
        )
        self.action_spec = ActionSpec(num_envs=self.num_envs, action_dim=self.num_actions)

    def step(self, action_td: TensorDict) -> TensorDict:
        return self._step_pipeline(action_td)

    def _accumulate_metrics(self, elapsed):
        clearance = self._step_distances.amin(1) - self.static_collision_drone_radius
        self.metric_sums["clearance_m"] += clearance.clamp_min(0) * elapsed
        self.metric_sums["speed_mps"] += self.base_lin_vel.norm(dim=1) * elapsed
        self.metric_sums["toward_goal_mps"] += self._reward_target_progress()

    def _finish_episodes(self, ids):
        seconds = self.episode_length_buf[ids].float() * self.dt
        metrics = {
            "duration_s": seconds,
            "distance_left_m": self.rel_pos[ids].norm(dim=1),
            "progress_m": self.metric_sums["toward_goal_mps"][ids],
            "scene_distance_m": (self.commands[ids] - self.episode_start_pos[ids]).norm(dim=1),
            "nonfinite_control": self.nonfinite_control_count[ids],
        }
        for key in (
            "target_reached",
            "static_collision",
            "crash",
            "world_boundary_violation",
            "timeout",
            "close_to_ground",
            "attitude_violation",
        ):
            metrics[key + "_rate"] = self.termination_reasons[key][ids].float()
        collision = self.termination_reasons["static_collision"][ids]
        metrics["collision_speed_mps"] = self.base_lin_vel[ids][collision].norm(dim=1)
        for key, total in self.episode_sums.items():
            metrics["rew_" + key] = total[ids] / seconds
        for key, total in self.metric_sums.items():
            metrics[key] = total[ids] / seconds
        self.extras["episode"] = metrics

    def reset_idx(self, envs_idx, success_mask: torch.Tensor | None = None):
        # 如果传入的环境索引列表为空，则直接返回
        if len(envs_idx) == 0:
            return

        if success_mask is not None:
            self._finish_episodes(envs_idx)
        else:
            self.extras["episode"] = {}
        pairs = self.terrain.select(envs_idx)
        respawn_pos = pairs[:, 0]
        # 更新多个位置相关状态：当前位置、上一个位置和回合开始位置
        self.base_pos[envs_idx] = respawn_pos
        self.last_base_pos[envs_idx] = respawn_pos
        self.episode_start_pos[envs_idx] = respawn_pos
        delta = pairs[:, 1] - pairs[:, 0]
        half_yaw = 0.5 * torch.atan2(delta[:, 1], delta[:, 0])
        reset_quat = self.base_quat.new_zeros((len(envs_idx), 4))
        reset_quat[:, 0] = half_yaw.cos()
        reset_quat[:, 3] = half_yaw.sin()
        self.base_quat[envs_idx] = reset_quat
        self.frame_quat[envs_idx] = reset_quat
        self.local_to_world[envs_idx] = quat_to_R(reset_quat)

        # 设置无人机位置和姿态，并将速度置零
        self.drone.reset(envs_idx, self.base_pos[envs_idx], self.base_quat[envs_idx])

        # 重置线速度和角速度为零
        self.base_lin_vel[envs_idx] = 0
        self.base_ang_vel[envs_idx] = 0
        # 将所有自由度的速度置零

        # 重置动作相关状态
        self.actions[envs_idx] = 0.0
        self.last_actions[envs_idx] = 0.0
        self.episode_length_buf[envs_idx] = 0
        self._policy_frames[envs_idx] = 0

        # 重置四轴混频器
        self.quad_mixer.reset(envs_idx)

        for total in (*self.episode_sums.values(), *self.metric_sums.values()):
            total[envs_idx] = 0
        self.nonfinite_control_count[envs_idx] = 0.0
        self.commands[envs_idx] = pairs[:, 1]

        # 更新相对位置状态
        self.rel_pos = self.commands - self.base_pos
        self.last_rel_pos = self.commands - self.last_base_pos

        # 重置激光雷达扫描缓存
        self._invalidate_lidar_scan_cache()
        # 重置激光雷达历史有效标志和头部索引
        self._lidar_hist_valid[envs_idx] = False
        self._lidar_hist_head[envs_idx] = 0

    def reset(self) -> TensorDict:
        self.reset_idx(torch.arange(self.num_envs, device=self.device, dtype=torch.int32))
        return self._build_obs_tensordict()
