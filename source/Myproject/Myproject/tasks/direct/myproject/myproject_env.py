# myproject_env.py
# Jetbot 미로 goal-reaching DirectRLEnv
#  - wheel joint 기반 제어
#  - RayCaster / LiDAR 없음
#  - 에피소드 단위 success rate / episode return 로깅
#  - 1000 step마다 샘플링/러닝 시간 로깅

from __future__ import annotations

import math
import time
from collections.abc import Sequence

import torch
from torch.utils.tensorboard import SummaryWriter

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils.math import euler_xyz_from_quat, sample_uniform

import os

from .myproject_env_cfg import MyprojectEnvCfg

LOG_DIR = r"C:\Users\NSL\Desktop\IL_Project\Myproject\logs\custom"
os.makedirs(LOG_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Jetbot 기하 파라미터 (Isaac Sim Jetbot 모델 기준 대략값)
# ---------------------------------------------------------------------------
JETBOT_WHEEL_RADIUS = 0.03     # [m]   바퀴 반지름
JETBOT_WHEEL_BASE = 0.1125     # [m]   좌우 바퀴 중심 간 거리
MAX_WHEEL_SPEED = 50.0         # [rad/s] 바퀴 각속도 상한 (안정성용)


class MyprojectEnv(DirectRLEnv):
    """Jetbot 미로 내 goal-reaching task."""

    cfg: MyprojectEnvCfg

    def __init__(self, cfg: MyprojectEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        # scene.articulations["robot"] 는 _setup_scene에서 등록됨
        self.robot: Articulation = self.scene.articulations["robot"]

        # root state (N x 13): pos(3) + quat(4) + lin_vel(3) + ang_vel(3)
        self.root_state_w = self.robot.data.root_state_w

        # Jetbot 바퀴 조인트 인덱스
        self._left_wheel_idx, _ = self.robot.find_joints("left_wheel_joint")
        self._right_wheel_idx, _ = self.robot.find_joints("right_wheel_joint")

        num_envs = self.scene.num_envs
        device = self.device
        self.got_goal_buf = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.prev_goal_dist = torch.zeros(num_envs, device=device)

        # goal 위치 (world frame, z = 0)
        self.goal_pos = torch.zeros((num_envs, 3), device=device)


        # 충돌 / out-of-bounds flag
        self.collision_buf = torch.zeros(num_envs, dtype=torch.bool, device=device)

        # action 버퍼
        self.actions = torch.zeros((num_envs, self.cfg.action_space), device=device)
        self.prev_actions = torch.zeros_like(self.actions, device=device)

        # 에피소드 누적 리턴 버퍼
        self.episode_return = torch.zeros(num_envs, device=device)

        # ===== 성공률 통계 & TensorBoard =====
        self.tb_writer = SummaryWriter(log_dir=LOG_DIR)
        self.success_episodes = 0
        self.total_episodes = 0

        # episode 기반 global step (에피소드 단위 지표용)
        self.tb_episode_step = 0

        # ===== 시간 측정용 변수 (샘플링 vs 러닝) =====
        self.sampling_time_acc = 0.0   # env.step 안에서 쓴 시간 누적 (초)
        self.sampling_steps = 0        # env.step 호출 횟수
        self.train_start_time = time.perf_counter()  # 전체 학습 시작 시각

    # ------------------------------------------------------------------
    # Gym step override: 샘플링 시간 측정용
    # ------------------------------------------------------------------
    def step(self, actions):
        start = time.perf_counter()
        obs, reward, terminated, truncated, info = super().step(actions)
        dt = time.perf_counter() - start

        self.sampling_time_acc += dt
        self.sampling_steps += 1

        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------
    # Scene setup
    # ------------------------------------------------------------------
    def _setup_scene(self):
        # Jetbot
        self.robot = Articulation(self.cfg.robot_cfg)

        # ground
        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())

        # === Mini Maze 파라미터 ===
        ROOM_HALF = 3.0
        WALL_THICKNESS = 0.2
        WALL_HEIGHT = 1.0

        # ----- Walls (외곽 4면) -----
        wall_cfg = sim_utils.CuboidCfg(
            size=(2 * ROOM_HALF, WALL_THICKNESS, WALL_HEIGHT),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True,
                disable_gravity=True,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.9, 0.9, 0.9),
            ),
        )
        wall_cfg.func(
            "/World/Walls/North", wall_cfg,
            translation=(0.0, ROOM_HALF, WALL_HEIGHT / 2.0),
        )
        wall_cfg.func(
            "/World/Walls/South", wall_cfg,
            translation=(0.0, -ROOM_HALF, WALL_HEIGHT / 2.0),
        )

        side_wall_cfg = sim_utils.CuboidCfg(
            size=(WALL_THICKNESS, 2 * ROOM_HALF, WALL_HEIGHT),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True,
                disable_gravity=True,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.9, 0.9, 0.9),
            ),
        )
        side_wall_cfg.func(
            "/World/Walls/East", side_wall_cfg,
            translation=(ROOM_HALF, 0.0, WALL_HEIGHT / 2.0),
        )
        side_wall_cfg.func(
            "/World/Walls/West", side_wall_cfg,
            translation=(-ROOM_HALF, 0.0, WALL_HEIGHT / 2.0),
        )

        # ----- 장애물 (간단 미로) -----
        OBSTACLES = [
            (0.0, 0.0, 1.2, 0.3),  # 가운데 가로 막대
            (0.0, 1.0, 0.3, 1.0),  # 위쪽 세로 막대
        ]
        for i, (cx, cy, sx, sy) in enumerate(OBSTACLES):
            obst_cfg = sim_utils.CuboidCfg(
                size=(sx, sy, WALL_HEIGHT),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    kinematic_enabled=True,
                    disable_gravity=True,
                ),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(0.3, 0.7, 0.9),
                ),
            )
            obst_cfg.func(
                f"/World/Obstacles/Obs_{i}", obst_cfg,
                translation=(cx, cy, WALL_HEIGHT / 2.0),
            )

        # ----- Start / Goal 마커 -----
        start_cfg = sim_utils.CuboidCfg(
            size=(1.2, 1.2, 0.05),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True,
                disable_gravity=True,
            ),
            collision_props=None,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.3, 0.9, 0.3),
            ),
        )
        start_cfg.func(
            "/World/Start", start_cfg,
            translation=(-2.0, -2.0, 0.025),
        )

        goal_cfg = sim_utils.CuboidCfg(
            size=(1.2, 1.2, 0.05),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True,
                disable_gravity=True,
            ),
            collision_props=None,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.9, 0.3, 0.3),
            ),
        )
        goal_cfg.func(
            "/World/Goal", goal_cfg,
            translation=(2.0, 2.0, 0.025),
        )

        # env 복제
        self.scene.clone_environments(copy_from_source=False)

        # scene 등록
        self.scene.articulations["robot"] = self.robot

        # light
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0)
        light_cfg.func("/World/Light", light_cfg)

    # ------------------------------------------------------------------
    # RL 인터페이스
    # ------------------------------------------------------------------
    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        if actions is None:
            return
        self.actions = actions.clone().to(self.device)

    def _apply_action(self) -> None:
        """(v_cmd, w_cmd)를 Jetbot 좌/우 바퀴 각속도로 변환해서 joint velocity로 적용."""

        # 정규화 action -> 실제 선속도 / 각속도
        v_cmd = torch.clamp(self.actions[:, 0], -1.0, 1.0) * self.cfg.max_lin_vel  # [m/s]
        w_cmd = torch.clamp(self.actions[:, 1], -1.0, 1.0) * self.cfg.max_ang_vel  # [rad/s]

        L = JETBOT_WHEEL_BASE
        R = JETBOT_WHEEL_RADIUS

        v_l = (v_cmd - 0.5 * w_cmd * L) / R
        v_r = (v_cmd + 0.5 * w_cmd * L) / R

        v_l = torch.clamp(v_l, -MAX_WHEEL_SPEED, MAX_WHEEL_SPEED)
        v_r = torch.clamp(v_r, -MAX_WHEEL_SPEED, MAX_WHEEL_SPEED)

        self.robot.set_joint_velocity_target(
            v_l.unsqueeze(-1),
            joint_ids=self._left_wheel_idx,
        )
        self.robot.set_joint_velocity_target(
            v_r.unsqueeze(-1),
            joint_ids=self._right_wheel_idx,
        )

        self.prev_actions[:] = self.actions

    def _get_observations(self) -> dict:
        root_state = self.robot.data.root_state_w
        pos = root_state[:, 0:3]
        quat = root_state[:, 3:7]
        lin_vel = root_state[:, 7:10]
        ang_vel = root_state[:, 10:13]

        # goal 상대 위치
        rel_pos = self.goal_pos[:, 0:2] - pos[:, 0:2]

        # heading & goal 방향
        _, _, yaw = euler_xyz_from_quat(quat)
        goal_dir = torch.atan2(rel_pos[:, 1], rel_pos[:, 0])
        heading_diff = goal_dir - yaw
        heading_diff = (heading_diff + math.pi) % (2 * math.pi) - math.pi
        heading_align = torch.cos(heading_diff)

        # obs: rel_pos(2) + heading_align(1) + lin_vel(2) + yaw_rate(1) + prev_action(2) = 8
        obs = torch.cat(
            [
                rel_pos,                     # 0:2
                heading_align.unsqueeze(-1), # 2
                lin_vel[:, 0:2],             # 3:5
                ang_vel[:, 2:3],             # 5
                self.prev_actions,           # 6:8
            ],
            dim=-1,
        )

        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        root_state = self.robot.data.root_state_w
        pos = root_state[:, 0:3]
        quat = root_state[:, 3:7]
        lin_vel = root_state[:, 7:10]

        # goal까지 거리
        rel_pos = self.goal_pos[:, 0:2] - pos[:, 0:2]
        dist = torch.linalg.norm(rel_pos, dim=-1)

        # heading 정렬도
        _, _, yaw = euler_xyz_from_quat(quat)
        goal_dir = torch.atan2(rel_pos[:, 1], rel_pos[:, 0])
        heading_diff = goal_dir - yaw
        heading_diff = (heading_diff + math.pi) % (2 * math.pi) - math.pi
        heading_align = torch.cos(heading_diff)

        # progress 보상 (가까워지면 +)
        progress = self.prev_goal_dist - dist
        rew_progress = self.cfg.rew_scale_progress * progress

        # heading 보상
        rew_heading = self.cfg.rew_scale_heading * heading_align

        # step penalty
        rew_step = self.cfg.rew_scale_step * torch.ones_like(dist)

        # goal 도달 보상
        reached_goal = dist < self.cfg.goal_radius
        rew_goal = self.cfg.rew_scale_goal * reached_goal.float()
        self.got_goal_buf |= reached_goal
        # ---- 벽 근처 패널티 ----
        ROOM_HALF = 3.0
        NEAR_MARGIN = 0.15

        near_wall_x = torch.abs(pos[:, 0]) > (ROOM_HALF - NEAR_MARGIN)
        near_wall_y = torch.abs(pos[:, 1]) > (ROOM_HALF - NEAR_MARGIN)
        near_wall = near_wall_x | near_wall_y

        rew_collision = self.cfg.rew_scale_collision * near_wall.float()

        # 거의 안 움직이고 벽에 붙어있으면 강한 패널티
        speed = torch.linalg.norm(lin_vel[:, 0:2], dim=-1)
        stuck = (near_wall & (speed < 0.05))
        rew_stuck = -10.0 * stuck.float()   # stuck penalty 강도

        total_reward = (
            rew_progress
            + rew_heading
            + rew_step
            + rew_goal
            + rew_collision
            + rew_stuck
        )

        # 에피소드 리턴 업데이트
        self.episode_return += total_reward
        self.prev_goal_dist = dist.clone()

        return total_reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        root_state_w = self.root_state_w
        pos = root_state_w[:, 0:3]

        # goal 도달 여부
        rel_goal = self.goal_pos[:, 0:2] - pos[:, 0:2]
        dist = torch.linalg.norm(rel_goal, dim=-1)
        reached_goal = dist < self.cfg.goal_radius
        # ✅ 성공 여부는 "이 에피소드에서 goal reward(100)를 받은 적 있는가"
        reached_goal = self.got_goal_buf

        # workspace 벗어났는지
        out_of_bounds = torch.linalg.norm(pos[:, 0:2], dim=-1) > self.cfg.workspace_radius

        # episode time out (트레이너에서 bootstrap=True면 truncated로 사용)
        time_out = self.episode_length_buf >= self.max_episode_length - 1

        # 리턴이 너무 낮으면 강제 종료
        low_return = self.episode_return < self.cfg.min_episode_return

        reset_terminated = reached_goal | out_of_bounds | low_return
        finished = reset_terminated | time_out

        # ----- 성공률 / episode return: "에피소드 끝날 때마다" 기록 -----
        if finished.any():
            successes = reached_goal & finished

            # 성공/전체 에피소드 카운트
            self.success_episodes += int(successes.sum().item())
            self.total_episodes += int(finished.sum().item())

            success_rate = (
                self.success_episodes / self.total_episodes
                if self.total_episodes > 0
                else 0.0
            )

            # 이번 step에 끝난 env들의 평균 episode return
            finished_returns = self.episode_return[finished]
            avg_episode_return = (
                finished_returns.mean().item()
                if finished_returns.numel() > 0
                else 0.0
            )

            # 콘솔 출력 (원하면 주기 조정 가능)
            if self.total_episodes % 100 == 0:
                print(
                    f"[STATS] episodes={self.total_episodes} "
                    f"success_rate={success_rate:.3f} "
                    f"avg_return={avg_episode_return:.2f}"
                )

            # extras에 success_rate 넣기 (skrl info에서 사용 가능)
            self.extras["success_rate"] = torch.tensor(
                success_rate,
                device=self.device,
            )

            # ✅ 에피소드 단위 global step 증가
            self.tb_episode_step += 1

            # TensorBoard에 에피소드 기반 지표 기록 (x축 = 에피소드 인덱스)
            self.tb_writer.add_scalar(
                "Metrics/success_rate",
                success_rate,
                self.tb_episode_step,
            )
            self.tb_writer.add_scalar(
                "Metrics/episode_return",
                avg_episode_return,
                self.tb_episode_step,
            )

            # 끝난 env들의 episode_return도 바로 리셋
            self.episode_return[finished] = 0.0

        # ----- 샘플링 vs 러닝 시간: 1000 step마다 기록 -----
        if self.sampling_steps > 0 and (self.sampling_steps % 1000 == 0):
            avg_sampling_time = self.sampling_time_acc / self.sampling_steps
            total_elapsed = time.perf_counter() - self.train_start_time
            learning_time = total_elapsed - self.sampling_time_acc

            # x축 = 환경 step 수 (self.sampling_steps)
            self.tb_writer.add_scalar(
                "Timing/avg_sampling_time_per_step",
                avg_sampling_time,
                self.sampling_steps,
            )
            self.tb_writer.add_scalar(
                "Timing/total_sampling_time",
                self.sampling_time_acc,
                self.sampling_steps,
            )
            self.tb_writer.add_scalar(
                "Timing/learning_time",
                learning_time,
                self.sampling_steps,
            )

        return reset_terminated, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)

        super()._reset_idx(env_ids)

        # 기본 root state에서 시작
        root_state = self.robot.data.default_root_state[env_ids].clone()

        # 각 env origin
        origins = self.scene.env_origins[env_ids]
        root_state[:, :3] += origins

        # 시작 위치: 왼쪽 아래 영역 근처 (Start zone 부근)
        START_X_MIN, START_X_MAX = -2.5, -1.0
        START_Y_MIN, START_Y_MAX = -2.5, -1.0

        root_state[:, 0] = sample_uniform(
            START_X_MIN, START_X_MAX, (len(env_ids),), self.device
        )
        root_state[:, 1] = sample_uniform(
            START_Y_MIN, START_Y_MAX, (len(env_ids),), self.device
        )
        root_state[:, 2] = 0.0

        # yaw 랜덤 초기화
        yaw = sample_uniform(-math.pi, math.pi, (len(env_ids),), self.device)
        quat = torch.zeros((len(env_ids), 4), device=self.device)
        quat[:, 0] = torch.cos(yaw / 2.0)  # w
        quat[:, 1] = 0.0
        quat[:, 2] = 0.0
        quat[:, 3] = torch.sin(yaw / 2.0)  # z
        root_state[:, 3:7] = quat

        # 속도 초기화
        root_state[:, 7:13] = 0.0

        # goal 위치: 오른쪽 위 영역 근처 (Goal zone)
        GOAL_X_MIN, GOAL_X_MAX = 1.0, 2.5
        GOAL_Y_MIN, GOAL_Y_MAX = 1.0, 2.5

        goal_pos = torch.zeros((len(env_ids), 3), device=self.device)
        goal_pos[:, 0] = sample_uniform(
            GOAL_X_MIN, GOAL_X_MAX, (len(env_ids),), self.device
        )
        goal_pos[:, 1] = sample_uniform(
            GOAL_Y_MIN, GOAL_Y_MAX, (len(env_ids),), self.device
        )
        goal_pos[:, 2] = 0.0

        self.goal_pos[env_ids] = goal_pos

        # prev_goal_dist 초기화
        rel = self.goal_pos[env_ids, 0:2] - root_state[:, 0:2]
        self.prev_goal_dist[env_ids] = torch.linalg.norm(rel, dim=-1)

        # collision / action / return 버퍼 초기화
        self.collision_buf[env_ids] = False
        self.prev_actions[env_ids] = 0.0
        self.actions[env_ids] = 0.0
        self.episode_return[env_ids] = 0.0
        self.got_goal_buf[env_ids] = False   # ✅ goal reward 버퍼 리셋
        # 시뮬레이터에 상태 반영
        self.robot.write_root_pose_to_sim(root_state[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(root_state[:, 7:], env_ids)
