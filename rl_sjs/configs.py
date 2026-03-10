"""configs.py"""
import importlib
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
import numpy as np
import wandb
from brax.io import mjcf
from etils import epath
from jax import numpy as jp
from ml_collections import config_dict
import mujoco
from pupperv3_mjx import domain_randomization
from runtime_env_setup import HAS_NVIDIA_GPU

# 프로젝트 루트를 sys.path 최상단에 추가하여 모듈 임포트 경로 확보
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

@dataclass(frozen=True) # 읽기 전용 객체
class RuntimeSettings:
    # 런타임 실행 설정 (테스트 여부 및 WandB 모드)
    smoke_test: bool
    wandb_mode: str


@dataclass(frozen=True)
class ConfigBundle:
    # 설정값, 경로, Lower/Upper limit을 저장하는 데이터 클래스
    config: config_dict.FrozenConfigDict
    project_root: Path
    joint_lower_limits: np.ndarray
    joint_upper_limits: np.ndarray


def _get_hash(repo_dir: Path) -> str:
    """Return git commit hash for a repository directory."""
    try:
        # 해당 디렉토리에서 Git 현재 커밋 해시 추출 및 문자열 변환
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_dir)
            .strip()
            .decode("utf-8")
        )
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        # Git 미설치 또는 오류 발생 시 'unknown' 반환
        return "unknown"


def initialize_runtime() -> RuntimeSettings:
    # .env 파일 로드 및 WandB 관련 환경 변수 설정
    load_dotenv()
    wandb_key = os.environ.get("WANDB_KEY")
    wandb_mode = os.environ.get("WANDB_MODE", "disabled")
    os.environ["WANDB_MODE"] = wandb_mode

    # smoke_test 활성화 여부 확인
    smoke_test = os.environ.get("PUPPER_SMOKE_TEST", "0") == "1"
    if smoke_test:
        print("PUPPER_SMOKE_TEST=1: lightweight configuration enabled.")

    # WandB 로그인 시도 및 실패 시 오프라인 모드 전환
    if wandb_mode not in {"offline", "disabled"}:
        try:
            wandb.login(key=wandb_key if wandb_key else None)
        except (ConnectionError, OSError, RuntimeError, TimeoutError, ValueError) as exc:
            print(f"wandb login failed ({exc}). Falling back to offline mode.")
            os.environ["WANDB_MODE"] = "offline"
    else:
        print(f"WANDB_MODE={wandb_mode}, skipping wandb.login().")

    # XLA(JAX 최적화) 플래그 및 MuJoCo 렌더링 백엔드 설정
    xla_flags = os.environ.get("XLA_FLAGS", "")
    if "--xla_gpu_triton_gemm_any=True" not in xla_flags:
        xla_flags = (xla_flags + " --xla_gpu_triton_gemm_any=True").strip()
    os.environ["XLA_FLAGS"] = xla_flags
    os.environ["MUJOCO_GL"] = "egl"

    # # GPU가 없으면 JAX를 CPU 모드로 설정
    # if not HAS_NVIDIA_GPU:
    #     print("No NVIDIA GPU found. Continuing in CPU mode.")
    #     os.environ.setdefault("JAX_PLATFORMS", "cpu")

    print("MUJOCO_GL =", os.environ["MUJOCO_GL"])

    # 빈 XML로 MuJoCo 설치 및 EGL 설정 정상 작동 테스트
    try:
        mujoco.MjModel.from_xml_string("<mujoco/>")
    except (RuntimeError, TypeError, ValueError) as exc:
        raise RuntimeError("MuJoCo installation or EGL GPU setup is invalid.") from exc

    print("Installation successful.")
    np.set_printoptions(precision=3, suppress=True, linewidth=100)
    return RuntimeSettings(
        smoke_test=smoke_test,
        wandb_mode=os.environ.get("WANDB_MODE", "disabled"),
    )


def get_pupperv3_mjx_config() -> config_dict.ConfigDict:
    pupperv3_mjx_config = config_dict.ConfigDict()
    pupperv3_mjx_config.branch = "main"
    return pupperv3_mjx_config


def get_simulation_config(project_root: Path) -> tuple[config_dict.ConfigDict, np.ndarray, np.ndarray]:
    # 시뮬레이션 설정 객체 생성 및 모델 소스(GitHub) 지정
    simulation_config = config_dict.ConfigDict()
    simulation_config.model_repo = "https://github.com/g-levine/pupper_v3_description"
    simulation_config.model_branch = "master"
    # 원본 XML 파일 경로 설정 및 텍스트 데이터 로드
    simulation_config.original_model_path = (
        f"{project_root}/pupper_v3_description/description/mujoco_xml/"
        "pupper_v3_complete.mjx.position.no_body.self_collision.two_iterations.xml"
    )
    simulation_config.model_xml = epath.Path(simulation_config.original_model_path).read_text()
    # 장애물이 포함된 모델 경로 설정
    simulation_config.model_path = (
        f"{project_root}/pupper_v3_description/description/mujoco_xml/model_with_obstacles.xml"
    )
    # 로봇의 부위별(허벅지, 종아리, 발, 몸체) 명칭 정의
    simulation_config.upper_leg_body_names = [
        "leg_front_r_2",
        "leg_front_l_2",
        "leg_back_r_2",
        "leg_back_l_2",
    ]
    simulation_config.lower_leg_body_names = [
        "leg_front_r_3",
        "leg_front_l_3",
        "leg_back_r_3",
        "leg_back_l_3",
    ]
    simulation_config.foot_site_names = [
        "leg_front_r_3_foot_site",
        "leg_front_l_3_foot_site",
        "leg_back_r_3_foot_site",
        "leg_back_l_3_foot_site",
    ]
    simulation_config.torso_name = "base_link"
    # 물리 접촉 및 충돌 관련 세부 파라미터 설정
    simulation_config.foot_radius = 0.02
    simulation_config.max_contact_points = 20
    simulation_config.max_geom_pairs = 20

    # 모델을 실제로 로드하여 관절 가동 범위(Limit) 추출
    sys_temp = mjcf.load(simulation_config.original_model_path)
    joint_upper_limits = np.array(sys_temp.jnt_range[1:, 1])
    joint_lower_limits = np.array(sys_temp.jnt_range[1:, 0])

    # 추출한 한계값 저장 및 물리 시뮬레이션 타임스텝(dt) 설정
    simulation_config.joint_upper_limits = joint_upper_limits.tolist()
    simulation_config.joint_lower_limits = joint_lower_limits.tolist()
    simulation_config.physics_dt = 0.004
    return simulation_config, joint_lower_limits, joint_upper_limits


def get_training_config(runtime: RuntimeSettings) -> config_dict.ConfigDict:
    # 훈련 설정 객체 생성 및 기본 타임스텝 설정
    training_config = config_dict.ConfigDict()
    training_config.checkpoint_run_number = None
    training_config.environment_dt = 0.02
    # PPO 알고리즘 하이퍼파라미터(학습률, 배치 사이즈, 환경 개수 등) 설정
    training_config.ppo = config_dict.ConfigDict()
    training_config.ppo.num_timesteps = 300_000_000 #300_000_000
    training_config.ppo.episode_length = 500
    training_config.ppo.num_evals = 11 #11
    training_config.ppo.reward_scaling = 1
    training_config.ppo.normalize_observations = True
    training_config.ppo.action_repeat = 1
    training_config.ppo.unroll_length = 20
    training_config.ppo.num_minibatches = 32
    training_config.ppo.num_updates_per_batch = 4
    training_config.ppo.discounting = 0.97
    training_config.ppo.learning_rate = 3.0e-4
    training_config.ppo.entropy_cost = 1e-2
    training_config.ppo.num_envs = 8192
    training_config.ppo.batch_size = 256
    # Smoke Test(빠른 검증) 모드일 경우 파라미터 축소
    if runtime.smoke_test:
        training_config.ppo.num_timesteps = 10_000
        training_config.ppo.episode_length = 100
        training_config.ppo.num_evals = 2
        training_config.ppo.num_envs = 256
        training_config.ppo.unroll_length = 10
        training_config.ppo.num_minibatches = 8
        training_config.ppo.batch_size = 64
    # 로봇의 목표 속도 범위 및 제어 명령 확률 설정
    training_config.resample_velocity_step = training_config.ppo.episode_length // 2
    training_config.lin_vel_x_range = [-0.75, 0.75]
    training_config.lin_vel_y_range = [-0.5, 0.5]
    training_config.ang_vel_yaw_range = [-2.0, 2.0]
    training_config.zero_command_probability = 0.02
    training_config.stand_still_command_threshold = 0.05
    # 자세 제한 및 에피소드 조기 종료(Termination) 조건 설정
    training_config.maximum_pitch_command = 0.0
    training_config.maximum_roll_command = 0.0
    training_config.desired_world_z_in_body_frame = (0.0, 0.0, 1.0)
    training_config.terminal_body_z = 0.05
    training_config.terminal_body_angle = 0.70
    training_config.early_termination_step_threshold = (
        training_config.ppo.episode_length // 2
    )
    # 물리 제어 파라미터(댐핑, KP 게인) 및 기본 포즈 설정
    training_config.dof_damping = 0.25
    training_config.position_control_kp = 5.0
    training_config.default_pose = jp.array(
        [0.26, 0.0, -0.52, -0.26, 0.0, 0.52, 0.26, 0.0, -0.52, -0.26, 0.0, 0.52]
    )
    # reset 시 초기 관절 자세를 약간 흔들어 강건성 향상
    training_config.initial_joint_position_noise = (
        0.03,
        0.03,
        0.05,
        0.03,
        0.03,
        0.05,
        0.03,
        0.03,
        0.05,
        0.03,
        0.03,
        0.05,
    )
    training_config.initial_joint_limit_margin = 0.03
    # 지형(Height Field) 관련 무작위성 및 생성 규칙 설정
    training_config.desired_abduction_angles = jp.array([0.0, 0.0, 0.0, 0.0])
    training_config.height_field_random = False
    training_config.height_field_steps = False
    training_config.height_field_step_size = 4
    training_config.height_field_grid_size = 256
    training_config.height_field_group = "0"
    training_config.height_field_radius_x = 10.0
    training_config.height_field_radius_y = 10.0
    training_config.height_field_elevation_z = 0.02
    training_config.height_field_base_z = 0.2
    # 센서 노이즈 및 외력(Kick) 등 도메인 랜덤화 설정
    training_config.kick_probability = 0.04
    training_config.kick_vel = 0.10
    training_config.angular_velocity_noise = 0.1
    training_config.gravity_noise = 0.05
    training_config.motor_angle_noise = 0.05
    training_config.last_action_noise = 0.01
    training_config.position_control_kp_multiplier_range = (0.6, 1.1)
    training_config.position_control_kd_multiplier_range = (0.8, 1.5)
    # 시작 위치 무작위화 및 지연 시간(Latency) 분포 설정
    training_config.start_position_config = domain_randomization.StartPositionRandomization(
        x_min=-2.0, x_max=2.0, y_min=-2.0, y_max=2.0, z_min=0.15, z_max=0.20
    )
    training_config.latency_distribution = jp.array([0.2, 0.8])
    training_config.imu_latency_distribution = jp.array([0.5, 0.5])
    # 질량, 관성, 마찰력 등 물리적 특성 랜덤화 범위 설정
    training_config.body_com_x_shift_range = (-0.02, 0.03)
    training_config.body_com_y_shift_range = (-0.005, 0.005)
    training_config.body_com_z_shift_range = (-0.005, 0.005)
    training_config.body_mass_scale_range = (0.9, 1.3)
    training_config.body_inertia_scale_range = (0.9, 1.3)
    training_config.friction_range = (0.6, 1.4)
    # 장애물(Obstacles) 배치 설정
    training_config.n_obstacles = 0
    training_config.obstacle_x_range = (-3.0, 3.0)
    training_config.obstacle_y_range = (-3.0, 3.0)
    training_config.obstacle_height = 0.04
    training_config.obstacle_length = 2.0
    return training_config


def get_policy_config() -> config_dict.ConfigDict:
    # 정책(Policy) 네트워크 설정 객체 생성
    policy_config = config_dict.ConfigDict()
    # IMU 센서 데이터 사용 여부 및 관측 데이터 이력(History) 길이 설정
    policy_config.use_imu = True
    policy_config.observation_history = 4
    # 출력 액션의 크기 보정(Scale) 계수 및 신경망 은닉층 구조 설정
    policy_config.action_scale = 0.75
    policy_config.hidden_layer_sizes = (256, 128, 128, 128)
    # 활성화 함수로 ELU(Exponential Linear Unit) 사용
    policy_config.activation = "elu"
    return policy_config


def get_reward_config() -> config_dict.ConfigDict:
    reward_config = config_dict.ConfigDict()
    reward_config.rewards = config_dict.ConfigDict()
    reward_config.rewards.scales = config_dict.ConfigDict()
    # 목표 속도(선속도, 각속도) 및 자세 유지에 대한 보상
    reward_config.rewards.scales.tracking_lin_vel = 1.5
    reward_config.rewards.scales.tracking_ang_vel = 0.8
    reward_config.rewards.scales.tracking_orientation = 0.5
    # 불필요한 움직임(수직 이동, 흔들림)에 대한 패널티
    reward_config.rewards.scales.lin_vel_z = -0.1
    reward_config.rewards.scales.ang_vel_xy = -0.002
    reward_config.rewards.scales.orientation = -0.0
    # 에너지 효율 및 관절 보호를 위한 패널티
    reward_config.rewards.scales.torques = -0.025
    reward_config.rewards.scales.joint_acceleration = -1e-6
    reward_config.rewards.scales.mechanical_work = 0
    reward_config.rewards.scales.action_rate = -0.1
    # 보행 특성(체공 시간, 관절 각도) 관련 보상 및 패널티
    reward_config.rewards.scales.feet_air_time = 0.02
    reward_config.rewards.scales.stand_still = -0.00
    reward_config.rewards.scales.stand_still_joint_velocity = -0.2
    reward_config.rewards.scales.abduction_angle = -0.01
    # 위험 상황(종료 조건 충돌, 미끄러짐, 충돌)에 대한 강력한 패널티
    reward_config.rewards.scales.termination = -100.0
    reward_config.rewards.scales.foot_slip = -0.2
    reward_config.rewards.scales.knee_collision = -10.0
    reward_config.rewards.scales.body_collision = -0.5
    reward_config.rewards.tracking_sigma = 0.25
    return reward_config


def get_export_config() -> config_dict.ConfigDict:
    # 현재 시간을 포함한 이름으로 결과물 저장 디렉토리 생성
    export_config = config_dict.ConfigDict()
    export_config.gdrive_save_dir = "./pupper_policies_" + datetime.now().strftime("%Y%m%d_%H%M")
    os.makedirs(export_config.gdrive_save_dir, exist_ok=True)
    return export_config


def get_repo_config(project_root: Path) -> config_dict.ConfigDict:
    # 각 레포지토리의 Git 커밋 해시를 기록하여 버전 추적
    repo_config = config_dict.ConfigDict()
    repo_config.pupperv3_mjx_hash = _get_hash(project_root / "pupperv3_mjx")
    repo_config.pupper_v3_description_hash = _get_hash(project_root / "pupper_v3_description")
    return repo_config


def build_config(runtime: RuntimeSettings, project_root: Path | None = None) -> ConfigBundle:
    # 프로젝트 루트 설정 및 도메인 랜덤화 모듈 갱신
    project_root = project_root or PROJECT_ROOT
    importlib.reload(domain_randomization)

    pupperv3_mjx_config = get_pupperv3_mjx_config()
    simulation_config, joint_lower_limits, joint_upper_limits = get_simulation_config(project_root)
    training_config = get_training_config(runtime)
    policy_config = get_policy_config()
    reward_config = get_reward_config()
    export_config = get_export_config()
    repo_config = get_repo_config(project_root)

    temp_config = config_dict.ConfigDict()
    temp_config.simulation = simulation_config
    temp_config.training = training_config
    temp_config.policy = policy_config
    temp_config.reward = reward_config
    temp_config.export = export_config
    temp_config.repo = repo_config
    temp_config.pupperv3_mjx = pupperv3_mjx_config

    return ConfigBundle(
        config=config_dict.FrozenConfigDict(temp_config),
        project_root=project_root,
        joint_lower_limits=joint_lower_limits,
        joint_upper_limits=joint_upper_limits,
    )
