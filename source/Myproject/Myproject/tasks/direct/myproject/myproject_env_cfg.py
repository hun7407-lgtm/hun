# myproject_env_cfg.py
# Jetbot + 미로 환경 (DirectRLEnv용 설정)

from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR


# ---------------------------------------------------------------------
# Jetbot 설정 (USD 직접 지정)
# ---------------------------------------------------------------------
JETBOT_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ISAAC_NUCLEUS_DIR}/Robots/NVIDIA/Jetbot/jetbot.usd"
    ),
    actuators={
        "wheel_acts": ImplicitActuatorCfg(
            joint_names_expr=[".*"],
            damping=None,
            stiffness=None,
        )
    },
)


@configclass
class MyprojectEnvCfg(DirectRLEnvCfg):
    """Jetbot 미로 내 goal-reaching RL 환경 Config"""

    # env
    decimation = 2
    episode_length_s = 180   # 3분

    # action: [v_cmd, w_cmd]
    action_space = 2

    # obs:
    # rel_goal(2) + heading_align(1) + lin_vel(2) + yaw_rate(1) + prev_action(2)
    observation_space = 8
    state_space = 0

    # simulation
    sim: SimulationCfg = SimulationCfg(
        dt=1.0 / 120.0,
        render_interval=decimation,
    )

    # robot
    robot_cfg: ArticulationCfg = JETBOT_CFG.replace(
        prim_path="/World/envs/env_.*/Robot"
    )

    # scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=512,            # 원하는 값으로 조절 가능
        env_spacing=8.0,
        replicate_physics=True,
        clone_in_fabric=True,
    )

    # 제어 파라미터
    max_lin_vel: float = 1.0
    max_ang_vel: float = 1.5

    # goal / workspace
    goal_radius: float = 0.35
    workspace_radius: float = 4.5

    # reward scale
    rew_scale_progress: float = 4.0
    rew_scale_heading: float = 0.5
    rew_scale_step: float = -0.0005
    rew_scale_goal: float = 100.0
    rew_scale_collision: float = -5.0
    min_episode_return: float = -100.0
