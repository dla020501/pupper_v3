#!/usr/bin/env python
# coding: utf-8

import functools
import importlib
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path
import xml.etree.ElementTree as ET

from brax import envs
from brax.io import mjcf, model
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo
from dotenv import load_dotenv
from etils import epath
import jax
from jax import numpy as jp
from matplotlib import pyplot as plt
import mediapy as media
from ml_collections import config_dict
import mujoco
from mujoco.mjx import benchmark
import numpy as np
import plotly.graph_objects as go
import wandb

from pupperv3_mjx import domain_randomization
from pupperv3_mjx import environment
from pupperv3_mjx import export
from pupperv3_mjx import obstacles
from pupperv3_mjx import plotting
from pupperv3_mjx import utils
from runtime_env_setup import HAS_NVIDIA_GPU

load_dotenv()
wandb_key = os.environ.get("WANDB_KEY")
WANDB_MODE = os.environ.get("WANDB_MODE", "disabled")
os.environ["WANDB_MODE"] = WANDB_MODE
SMOKE_TEST = os.environ.get("PUPPER_SMOKE_TEST", "0") == "1"
wandb_run = None
if SMOKE_TEST:
    print("PUPPER_SMOKE_TEST=1: lightweight configuration enabled.")

if WANDB_MODE not in {"offline", "disabled"}:
    try:
        wandb.login(key=wandb_key if wandb_key else None)
    except (ConnectionError, OSError, RuntimeError, TimeoutError, ValueError) as exc:
        print(f"wandb login failed ({exc}). Falling back to offline mode.")
        os.environ["WANDB_MODE"] = "offline"
else:
    print(f"WANDB_MODE={WANDB_MODE}, skipping wandb.login().")

xla_flags = os.environ.get('XLA_FLAGS', '')
xla_flags += ' --xla_gpu_triton_gemm_any=True'
os.environ['XLA_FLAGS'] = xla_flags
os.environ["MUJOCO_GL"] = "egl"

if not HAS_NVIDIA_GPU:
    print("GPU를 찾을 수 없습니다. CPU 모드로 계속 실행합니다.")
    os.environ.setdefault("JAX_PLATFORMS", "cpu")

xla_flags = os.environ.get("XLA_FLAGS", "")
xla_flags += " --xla_gpu_triton_gemm_any=True"
os.environ["XLA_FLAGS"] = xla_flags
os.environ["MUJOCO_GL"] = "egl"
print("MUJOCO_GL =", os.environ["MUJOCO_GL"])

try:
    mujoco.MjModel.from_xml_string("<mujoco/>")
except (RuntimeError, TypeError, ValueError) as e:
    raise RuntimeError("MuJoCo 설치 또는 GPU EGL 설정에 문제가 있습니다.") from e
print("Installation successful.")

np.set_printoptions(precision=3, suppress=True, linewidth=100)

# Config
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# pupperv3-mjx repo config
pupperv3_mjx_config = config_dict.ConfigDict()
pupperv3_mjx_config.branch = "main"

# Simulation Config

# Pupper model configuration
simulation_config = config_dict.ConfigDict()
simulation_config.model_repo = 'https://github.com/g-levine/pupper_v3_description'
simulation_config.model_branch = 'master'

# Select model
simulation_config.original_model_path = (
    f"{PROJECT_ROOT}/pupper_v3_description/description/mujoco_xml/"
    "pupper_v3_complete.mjx.position.no_body.self_collision.two_iterations.xml"
)  # 3Nm max

simulation_config.model_xml = epath.Path(simulation_config.original_model_path).read_text()
simulation_config.model_path = (
    f"{PROJECT_ROOT}/pupper_v3_description/description/mujoco_xml/model_with_obstacles.xml"
)

# Model body names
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

# Foot radius
simulation_config.foot_radius = 0.02

# Collision detection
simulation_config.max_contact_points = 20 # Default: 8. 20 recommended for non-flat terrain.
simulation_config.max_geom_pairs = 20 # Default: 8. 20 recommended for non-flat terrain.

# Joint limits
sys_temp = mjcf.load(simulation_config.original_model_path)
joint_upper_limits = sys_temp.jnt_range[1:, 1]
joint_lower_limits = sys_temp.jnt_range[1:, 0]
simulation_config.joint_upper_limits = np.array(joint_upper_limits).tolist()
simulation_config.joint_lower_limits = np.array(joint_lower_limits).tolist()

# Physics timestep
simulation_config.physics_dt = 0.004 # Physics dt [s]

# Training Config
importlib.reload(domain_randomization)

training_config = config_dict.ConfigDict()

# Checkpoint
# Will use checkpoint from W&B run "blah-blah-{checkpoint_run_number}"
training_config.checkpoint_run_number = None

# Environment timestep
training_config.environment_dt = 0.02

# PPO params
training_config.ppo = config_dict.ConfigDict()
training_config.ppo.num_timesteps = 300_000_000   # Default: 300M. Set to 1B for better policy.
training_config.ppo.episode_length = 500          # Default: 500
training_config.ppo.num_evals = 11                # Default: 10
training_config.ppo.reward_scaling = 1            # Default: 1
training_config.ppo.normalize_observations = True # Default: True
training_config.ppo.action_repeat = 1             # Default: 1
training_config.ppo.unroll_length = 20            # Default: 20
training_config.ppo.num_minibatches = 32          # Default: 32
training_config.ppo.num_updates_per_batch = 4     # Default: 4
training_config.ppo.discounting = 0.97            # Default: 0.97
training_config.ppo.learning_rate = (
    3.0e-4
)  # Default: 3.0e-4. Set to 3e-5 if using >300M timesteps.
training_config.ppo.entropy_cost = 1e-2           # Default: 1e-2
training_config.ppo.num_envs = 8192               # Default: 8192
training_config.ppo.batch_size = 256              # Default: 256
if SMOKE_TEST:
    training_config.ppo.num_timesteps = 10_000
    training_config.ppo.episode_length = 100
    training_config.ppo.num_evals = 2
    training_config.ppo.num_envs = 256
    training_config.ppo.unroll_length = 10
    training_config.ppo.num_minibatches = 8
    training_config.ppo.batch_size = 64

# Command sampling
training_config.resample_velocity_step = training_config.ppo.episode_length // 2
training_config.lin_vel_x_range = [-0.75, 0.75]  # min max [m/s]. Default: [-0.75, 0.75]
training_config.lin_vel_y_range = [-0.5, 0.5]    # min max [m/s]. Default: [-0.5, 0.5]
training_config.ang_vel_yaw_range = [-2.0, 2.0]  # min max [rad/s]. Default: [-2.0, 2.0]
training_config.zero_command_probability = 0.02
training_config.stand_still_command_threshold = 0.05

# Orientation command sampling in degrees
training_config.maximum_pitch_command = 0.0 # [radians]
training_config.maximum_roll_command = 0.0  # [radians]

# Desired body orientation
training_config.desired_world_z_in_body_frame = (0.0, 0.0, 1.0) # Default: (0.0, 0.0, 1.0)

# Termination
# NOTE: without a body collision geometry, can't train recovery policy
training_config.terminal_body_z = (
    0.05
)  # Episode ends if body center goes below this height [m]. Default: 0.10
training_config.terminal_body_angle = (
    0.70
)  # Episode ends if body angle relative to vertical is above this. Default: 0.52
training_config.early_termination_step_threshold = (
    training_config.ppo.episode_length // 2
)  # Default: 500

# Joint PD overrides
training_config.dof_damping = 0.25  # Joint damping [Nm / (rad/s)] Default: 0.25
training_config.position_control_kp = 5.0  # Joint stiffness [Nm / rad] Default: 5.0

# Default joint angles
training_config.default_pose = jp.array(
    [0.26, 0.0, -0.52, -0.26, 0.0, 0.52, 0.26, 0.0, -0.52, -0.26, 0.0, 0.52]
)

# 3 legs (BL up)
# training_config.default_pose = jp.array(
#     [0.26, 0.0, -0.52, -0.26, 0.0, 0.52, 0.26, 0.0, -0.52, -0.26, 0.0, -0.6]
# )

# Desired abduction angles
training_config.desired_abduction_angles = jp.array(
    [0.0, 0.0, 0.0, 0.0] #[-0.2, 0.2, -0.2, 0.2]
)

# Height field
# Type of height field
training_config.height_field_random = False
training_config.height_field_steps = False
# Steps type params
training_config.height_field_step_size = 4
# General height field settings
training_config.height_field_grid_size = 256
training_config.height_field_group = "0"
training_config.height_field_radius_x = 10.0 # [m]
training_config.height_field_radius_y = 10.0 # [m]
training_config.height_field_elevation_z = 0.02 # [m]
training_config.height_field_base_z = 0.2 # [m]

# Domain randomization
# Perturbations
training_config.kick_probability = 0.04        # Kick the robot with this probability. Default: 0.04
training_config.kick_vel = (
    0.10
)  # Change torso velocity by up to this amount in x/y [m/s]. Default: 0.1
training_config.angular_velocity_noise = 0.1  # Default: 0.1 [rad/s]
training_config.gravity_noise = 0.05            # Default: 0.05 [u]
training_config.motor_angle_noise = 0.05        # Default: 0.05 [rad]
training_config.last_action_noise = 0.01       # Default: 0.01 [rad]

# Motors
training_config.position_control_kp_multiplier_range = (0.6, 1.1)
training_config.position_control_kd_multiplier_range = (0.8, 1.5)

# Starting position
training_config.start_position_config = domain_randomization.StartPositionRandomization(
    x_min=-2.0, x_max=2.0, y_min=-2.0, y_max=2.0, z_min=0.15, z_max=0.20
)

# Latency distribution
# Action latency
# 0 latency with 20% prob, 1 timestep latency with 80% prob
training_config.latency_distribution = jp.array([0.2, 0.8])

# IMU latency
# 0 latency with 50% prob, 1 timestep latency with 50% prob
training_config.imu_latency_distribution = jp.array([0.5, 0.5])

# Body CoM
training_config.body_com_x_shift_range = (-0.02, 0.03) # Default: -0.02, 0.02
training_config.body_com_y_shift_range = (-0.005, 0.005)
training_config.body_com_z_shift_range = (-0.005, 0.005)

# Mass and inertia randomization for all bodies
training_config.body_mass_scale_range = (0.9, 1.3)
training_config.body_inertia_scale_range = (0.9, 1.3)

# Friction
training_config.friction_range = (0.6, 1.4)

# Obstacles
# Set to ~20 for a policy that can go over obstacles.
# Rather than train a policy on obstacles from scratch, it is best to fine-tune
# a policy trained on flat ground.
# Set training_config.checkpoint_run_number above to fine-tune that policy.
# This downloads model weights from Weights and Biases.
training_config.n_obstacles = 0 #
training_config.obstacle_x_range = (-3.0, 3.0)  # [m]
training_config.obstacle_y_range = (-3.0, 3.0)  # [m]
training_config.obstacle_height = 0.04  # [m]
training_config.obstacle_length = 2.0  # [m]

# Policy config
policy_config = config_dict.ConfigDict()

policy_config.use_imu = True # Whether to use IMU in policy. Default: True

policy_config.observation_history = 4  # number of stacked observations to give the policy

# 4 legs
policy_config.action_scale = 0.75  # Default 0.75

# 3 legs (BL up)
# policy_config.action_scale = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0.1]
# no back left knee or front knee

policy_config.hidden_layer_sizes = (256, 128, 128, 128)

policy_config.activation = "elu"

# Reward config
reward_config = config_dict.ConfigDict()
reward_config.rewards = config_dict.ConfigDict()
reward_config.rewards.scales = config_dict.ConfigDict()

# Track linear velocity
reward_config.rewards.scales.tracking_lin_vel = 1.5

# Track the angular velocity along z-axis, i.e. yaw rate.
reward_config.rewards.scales.tracking_ang_vel = 0.8

# Track the given body orientation (desired world z axis in body frame)
# Not working right nowkick
reward_config.rewards.scales.tracking_orientation = 0.5 # 0.5 default

# Below are regularization terms, we roughly divide the
# terms to base state regularizations, joint
# regularizations, and other behavior regularizations.
# Penalize the base velocity in z direction, L2 penalty.
reward_config.rewards.scales.lin_vel_z = -0.1  # -2.0

# Penalize the base roll and pitch rate. L2 penalty.
reward_config.rewards.scales.ang_vel_xy = -0.002  # -0.05,

# Penalize non-zero roll and pitch angles. L2 penalty.
reward_config.rewards.scales.orientation = -0.0  # -5.0

# L2 regularization of joint torques, sum(|tau|^2).
reward_config.rewards.scales.torques = -0.025  # Default -0.025

# L2 regularization of joint accelerations sum(|qdd|^2)
reward_config.rewards.scales.joint_acceleration = -1e-6 # [rad/s/s] Default: -1e-6

# L1 regularization of mechanical work, |v * tau|.
reward_config.rewards.scales.mechanical_work = 0  # -0.01,

# Penalize the change in the action and encourage smooth
# actions. L1 regularization |action - last_action|^2
reward_config.rewards.scales.action_rate = -0.1  # Default: -0.1 originally -0.01

# Encourage long swing steps. However, it does not
# encourage high clearances.
reward_config.rewards.scales.feet_air_time = 0.02 # 0.02  # originally 0.2

# Encourage joints at default position at zero command, L1 regularization
# |q - q_default|.
reward_config.rewards.scales.stand_still = -0.00  # -0.5

# Encourage zero joint velocity at zero command, L1 regularization
# |q_dot|.
# Activates when norm(command) < stand_still_command_threshold
# Commands below this threshold are sampled with probability zero_command_probability
reward_config.rewards.scales.stand_still_joint_velocity = -0.2  # -0.05 was not enough with 1%

# Encourage zero abduction angle so legs don't spread so far out
# L2 loss on ||abduction_motors - desired||^2
reward_config.rewards.scales.abduction_angle = -0.01  # Tuned from larger penalties.

# Early termination penalty.
reward_config.rewards.scales.termination = -100.0

# Penalizing foot slipping on the ground.
reward_config.rewards.scales.foot_slip = -0.2

# Penalize knees hitting the ground
reward_config.rewards.scales.knee_collision = -10.0

# Penalize body hitting ground
reward_config.rewards.scales.body_collision = -0.5

# Tracking reward = exp(-error^2/sigma).
reward_config.rewards.tracking_sigma = 0.25

# Export config
# Define the path to the subdirectory
export_config = config_dict.ConfigDict()
today = datetime.date.today().strftime("%Y%m%d")
export_config.gdrive_save_dir = "./pupper_policies_" + today

os.makedirs(export_config.gdrive_save_dir, exist_ok=True)

# Github repo config
def get_hash():
    """Return git commit hash for current repository directory."""
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"]
    ).strip().decode("utf-8")

repo_config = config_dict.ConfigDict()

BASE_DIR = str(PROJECT_ROOT)

os.chdir(os.path.join(BASE_DIR, "pupperv3_mjx"))
repo_config.pupperv3_mjx_hash = get_hash()

os.chdir(os.path.join(BASE_DIR, "pupper_v3_description"))
repo_config.pupper_v3_description_hash = get_hash()

os.chdir(BASE_DIR)

# Create aggregated config
temp_config = config_dict.ConfigDict()
temp_config.simulation = simulation_config
temp_config.training = training_config
temp_config.policy = policy_config
temp_config.reward = reward_config
temp_config.export = export_config
temp_config.repo = repo_config
temp_config.pupperv3_mjx = pupperv3_mjx_config

CONFIG = config_dict.FrozenConfigDict(temp_config)

# Prevent user from accidentally making changes to these configs which are not used
del temp_config, reward_config, policy_config, training_config, simulation_config, export_config

# Modify robot model

# Set contact options
xml_str = epath.Path(CONFIG.simulation.original_model_path).read_text()
tree = ET.ElementTree(ET.fromstring(xml_str))

importlib.reload(utils)

tree = utils.set_mjx_custom_options(tree,
                                    max_contact_points=CONFIG.simulation.max_contact_points,
                                    max_geom_pairs=CONFIG.simulation.max_geom_pairs)

# Add obstacles
importlib.reload(obstacles)

tree = obstacles.add_boxes_to_model(
    tree,
    n_boxes=CONFIG.training.n_obstacles,
    x_range=CONFIG.training.obstacle_x_range,
    y_range=CONFIG.training.obstacle_y_range,
    height=CONFIG.training.obstacle_height,
    # depth=CONFIG.training.obstacle_depth,
    length=CONFIG.training.obstacle_length
)

# Add height field ground
if CONFIG.training.height_field_random or CONFIG.training.height_field_steps:
    if CONFIG.training.height_field_random:
        # Height field with 8cm resolution
        noise = np.array(
            jax.random.uniform(
                jax.random.PRNGKey(0),
                (
                    CONFIG.training.height_field_grid_size,
                    CONFIG.training.height_field_grid_size,
                ),
            )
        )

        # Height field with 1m resolution
        area_noise = jax.random.uniform(
            jax.random.PRNGKey(1),
            (
                int(
                    CONFIG.training.height_field_grid_size
                    // CONFIG.training.height_field_radius_x
                ),
                int(
                    CONFIG.training.height_field_grid_size
                    // CONFIG.training.height_field_radius_y
                ),
            ),
        )
        upscaled_area_noise = np.array(
            jax.image.resize(
                image=area_noise,
                shape=(
                    CONFIG.training.height_field_grid_size,
                    CONFIG.training.height_field_grid_size,
                ),
                method="nearest",
            )
        )

        scaled_noise = noise * upscaled_area_noise
        fig, axs = plt.subplots(1, 3, figsize=(15, 5))
        axs[0].imshow(noise, cmap="viridis")
        axs[0].set_title("High resolution base noise")
        axs[1].imshow(area_noise, cmap="viridis")
        axs[1].set_title("Low resolution noise to make discrete areas")
        axs[2].imshow(scaled_noise, cmap="viridis")
        axs[2].set_title("Final height field noise")

    if CONFIG.training.height_field_steps:
        # steps with 24cm width
        steps = jax.random.uniform(
            jax.random.PRNGKey(0),
            (
                CONFIG.training.height_field_grid_size
                // CONFIG.training.height_field_step_size,
                CONFIG.training.height_field_grid_size
                // CONFIG.training.height_field_step_size,
            ),
        )
        scaled_noise = np.array(
            jax.image.resize(
                image=steps,
                shape=(
                    CONFIG.training.height_field_grid_size,
                    CONFIG.training.height_field_grid_size,
                ),
                method="nearest",
            )
        )

        fig, axs = plt.subplots(1, 2, figsize=(15, 5))
        axs[0].imshow(steps, cmap="viridis")
        axs[0].set_title("Low resolution step heights")
        axs[1].imshow(scaled_noise, cmap="viridis")
        axs[1].set_title("Final height field noise")

    root = tree.getroot()
    worldbody = root.find("worldbody")
    asset = root.find("asset")

    ET.SubElement(
        asset,
        "hfield",
        name="hfield_geom",
        nrow=f"{CONFIG.training.height_field_grid_size}",
        ncol=f"{CONFIG.training.height_field_grid_size}",
        elevation=" ".join(scaled_noise.astype(str).flatten().tolist()),
        size=(
            f"{CONFIG.training.height_field_radius_x} "
            f"{CONFIG.training.height_field_radius_y} "
            f"{CONFIG.training.height_field_elevation_z} "
            f"{CONFIG.training.height_field_base_z}"
        ),
    )

    ET.SubElement(
        worldbody,
        "geom",
        name="hfield_floor",
        type="hfield",
        hfield="hfield_geom",
        material="grid",
        conaffinity="1",
        contype="1",
        condim="3",
        group=CONFIG.training.height_field_group,
    )

# Write new model

with open(CONFIG.simulation.model_path, "w+", encoding="utf-8") as file:
    tree.write(file, encoding="unicode")

# Benchmark pupper model
# A100 GPU
# * ~2M physics steps/s with 20 max collision pairs/pts and flat ground.

print(jax.devices())

# Using `with` syntax
# bfloat16: 2M
# tensorfloat32: 1.8M
# float32: 1.8M
# with jax.default_matmul_precision("bfloat16"):

# Using `jax.config.update` method
# high: 1.8M
# bfloat16: 2.05M
# tensorfloat32: 1.8M
# default: 2.05M
jax.config.update('jax_default_matmul_precision', 'high')
sys = mjcf.load(CONFIG.simulation.model_path)
if SMOKE_TEST:
    PHYSICS_STEPS_PER_SEC = 0.0
else:
    jit_time, run_time, steps = benchmark(
        sys.mj_model,
        batch_size=CONFIG.training.ppo.num_envs,
    )
    PHYSICS_STEPS_PER_SEC = steps / run_time
print('Steps per sec: ', PHYSICS_STEPS_PER_SEC)

# Pupper V3 Env
# Create Pupper V3 Env
importlib.reload(environment)

envs.register_environment('pupper', environment.PupperV3Env)

env_kwargs = {
    "path": CONFIG.simulation.model_path,
    "action_scale": CONFIG.policy.action_scale,
    "observation_history": CONFIG.policy.observation_history,
    "joint_lower_limits": joint_lower_limits,
    "joint_upper_limits": joint_upper_limits,
    "dof_damping": CONFIG.training.dof_damping,
    "position_control_kp": CONFIG.training.position_control_kp,
    "foot_site_names": CONFIG.simulation.foot_site_names,
    "torso_name": CONFIG.simulation.torso_name,
    "upper_leg_body_names": CONFIG.simulation.upper_leg_body_names,
    "lower_leg_body_names": CONFIG.simulation.lower_leg_body_names,
    "resample_velocity_step": CONFIG.training.resample_velocity_step,
    "linear_velocity_x_range": CONFIG.training.lin_vel_x_range,
    "linear_velocity_y_range": CONFIG.training.lin_vel_y_range,
    "angular_velocity_range": CONFIG.training.ang_vel_yaw_range,
    "zero_command_probability": CONFIG.training.zero_command_probability,
    "stand_still_command_threshold": CONFIG.training.stand_still_command_threshold,
    "maximum_pitch_command": CONFIG.training.maximum_pitch_command,
    "maximum_roll_command": CONFIG.training.maximum_roll_command,
    "start_position_config": CONFIG.training.start_position_config,
    "default_pose": CONFIG.training.default_pose,
    "desired_abduction_angles": CONFIG.training.desired_abduction_angles,
    "reward_config": CONFIG.reward,
    "angular_velocity_noise": CONFIG.training.angular_velocity_noise,
    "gravity_noise": CONFIG.training.gravity_noise,
    "motor_angle_noise": CONFIG.training.motor_angle_noise,
    "last_action_noise": CONFIG.training.last_action_noise,
    "kick_vel": CONFIG.training.kick_vel,
    "kick_probability": CONFIG.training.kick_probability,
    "terminal_body_z": CONFIG.training.terminal_body_z,
    "early_termination_step_threshold": (
        CONFIG.training.early_termination_step_threshold
    ),
    "terminal_body_angle": CONFIG.training.terminal_body_angle,
    "foot_radius": CONFIG.simulation.foot_radius,
    "environment_timestep": CONFIG.training.environment_dt,
    "physics_timestep": CONFIG.simulation.physics_dt,
    "latency_distribution": CONFIG.training.latency_distribution,
    "imu_latency_distribution": CONFIG.training.imu_latency_distribution,
    "desired_world_z_in_body_frame": jp.array(
        CONFIG.training.desired_world_z_in_body_frame
    ),
    "use_imu": CONFIG.policy.use_imu,
}

ENV_NAME = "pupper"
env = envs.get_environment(ENV_NAME, **env_kwargs)

if SMOKE_TEST:
    smoke_state = env.reset(jax.random.PRNGKey(0))
    smoke_action = jp.zeros((sys.nu,))
    _ = env.step(smoke_state, smoke_action)
    print("Smoke test completed successfully.")
    if wandb_run is not None:
        wandb.finish()
    raise SystemExit(0)

# Visualize single env
visualization_env = envs.get_environment(ENV_NAME, **env_kwargs)

# initialize the state
rng = jax.random.PRNGKey(1)

jit_reset = jax.jit(visualization_env.reset)
jit_step = jax.jit(visualization_env.step)

state = jit_reset(rng)
state.info['command'] = jp.array([0, 0, 0])

rollout = [state.pipeline_state]
states = [state]

# grab a trajectory
n_steps = 200
if SMOKE_TEST:
    n_steps = 20
render_every = 2

for i in range(n_steps):
    act_rng, rng = jax.random.split(rng)
    ctrl = jp.ones(shape=(sys.nu,)) * jp.sin(i * visualization_env.dt * 2 * 3.14 * 2) * 0.25
    # ctrl = jp.array(np.random.uniform(low=-1.0, high=1.0, size=sys.nu))*0.5
    state = jit_step(state, ctrl)
    rollout.append(state.pipeline_state)
    states.append(state)

if not SMOKE_TEST:
    try:
        media.show_video(
            visualization_env.render(rollout[::render_every], camera="tracking_cam"),
            fps=1.0 / visualization_env.dt / render_every,
        )
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        print(f"Visualization skipped (single env render failed): {exc}")

_ = states[-1].info["rewards"]

# prompt: using plotly, plot states[i].pipeline_state.qpos where i is the x axis
x_axis = list(range(len(states)))
y_axis = [state.pipeline_state.qpos for state in states]

fig = go.Figure()

for i in range(y_axis[0].shape[0]):
    fig.add_trace(
        go.Scatter(
            x=x_axis,
            y=[qpos[i] for qpos in y_axis],
            mode="lines",
            name=f"Joint {i}",
        )
    )

fig.update_layout(
    title="Joint Positions over Time",
    xaxis_title="Timestep",
    yaxis_title="Joint Position",
)
if not SMOKE_TEST:
    fig.show()

# Train Policy

# Expected reward:
# * episode_length = 1000 -> 30+
# * episode_length = 500  -> 15+

# dummy params
params = (
    "normalizer_params_dummy",
    {"policy": "policy_params_dummy", "value": "value_params_dummy"},
)

print(type(params[1]))
if isinstance(params[1], dict):
    print(params[1].keys())

POLICY_PARAMS = (
    params[1]["policy"] if isinstance(params[1], dict) and "policy" in params[1] else params[1]
)
print("selected policy_params:", POLICY_PARAMS)

importlib.reload(utils)

train_datetime = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

ENTITY = None
wandb_run = None
if os.environ.get("WANDB_MODE") == "disabled":
    print("WANDB_MODE=disabled, skipping wandb.init().")
else:
    try:
        wandb_run = wandb.init(
            entity=ENTITY,
            project="pupperv3-mjx-rl",
            config=CONFIG.to_dict(),
            save_code=True,
            mode=os.environ.get("WANDB_MODE", "offline"),
            settings={
                "_service_wait": 90,
                "init_timeout": 90,
            },
        )
    except (ConnectionError, OSError, RuntimeError, TimeoutError, ValueError) as exc:
        print(f"wandb init failed ({exc}). Continuing without wandb run object.")

if wandb_run is not None and wandb_run.summary is not None:
    wandb_run.summary["benchmark_physics_steps_per_sec"] = PHYSICS_STEPS_PER_SEC

# Save and reload params.
run_name = wandb_run.name if wandb_run is not None else f"local_{train_datetime}"
OUTPUT_FOLDER = f"output_{run_name}"
if not os.path.exists(OUTPUT_FOLDER):
    os.makedirs(OUTPUT_FOLDER)

# Create and JIT reset and step functions for use in in-training policy
# video creation if they don't already exist from a previous step
if ("jit_reset" in globals() or "jit_reset" in locals()) and (
    "jit_step" in globals() or "jit_step" in locals()
):
    print(
        "JIT'd step and reset functions already defined. "
        "Using them for policy visualization."
    )
else:
    print("Creating and JIT'ing step and reset functions")
    policy_viz_env = envs.get_environment(ENV_NAME, **env_kwargs)
    jit_reset = jax.jit(policy_viz_env.reset)
    jit_step = jax.jit(policy_viz_env.step)

make_networks_factory = functools.partial(
    ppo_networks.make_ppo_networks,
    policy_hidden_layer_sizes=CONFIG.policy.hidden_layer_sizes,
    activation=utils.activation_fn_map(CONFIG.policy.activation)
)
train_fn = functools.partial(
    ppo.train,
    **(CONFIG.training.ppo.to_dict()),
    network_factory=make_networks_factory,
    randomization_fn=functools.partial(
        domain_randomization.domain_randomize,
        friction_range=CONFIG.training.friction_range,
        kp_multiplier_range=CONFIG.training.position_control_kp_multiplier_range,
        kd_multiplier_range=CONFIG.training.position_control_kd_multiplier_range,
        body_com_x_shift_range=CONFIG.training.body_com_x_shift_range,
        body_com_y_shift_range=CONFIG.training.body_com_y_shift_range,
        body_com_z_shift_range=CONFIG.training.body_com_z_shift_range,
        body_mass_scale_range=CONFIG.training.body_mass_scale_range,
        body_inertia_scale_range=CONFIG.training.body_inertia_scale_range,
    ),
    seed=28,
)

x_data = []
y_data = []
ydataerr = []
times = [datetime.now()]

env = envs.get_environment(ENV_NAME, **env_kwargs)
eval_env = envs.get_environment(ENV_NAME, **env_kwargs)

def policy_params_fn(current_step, make_policy, policy_params_local):
    """Save checkpoint and policy visualization artifacts during training."""
    if wandb_run is None:
        return
    utils.visualize_policy(current_step=current_step,
                           make_policy=make_policy,
                           params=policy_params_local,
                           eval_env=eval_env,
                           jit_step=jit_step,
                           jit_reset=jit_reset,
                           output_folder=OUTPUT_FOLDER)
    utils.save_checkpoint(current_step=current_step,
                          make_policy=make_policy,
                          params=policy_params_local,
                          checkpoint_path=OUTPUT_FOLDER)


def progress_no_wandb(num_steps, metrics):
    """Progress callback that avoids wandb logging in disabled mode."""
    times.append(datetime.now())
    reward = metrics.get("eval/episode_reward")
    reward_std = metrics.get("eval/episode_reward_std")
    if reward is not None and reward_std is not None:
        x_data.append(num_steps)
        y_data.append(reward)
        ydataerr.append(reward_std)
        print(
            f"[progress] steps={num_steps} "
            f"reward={reward:.3f} reward_std={reward_std:.3f}"
        )

checkpoint_kwargs = {}
if CONFIG.training.checkpoint_run_number is not None:
    utils.download_checkpoint(
        entity_name=ENTITY,
        project_name="pupperv3-mjx-rl",
        run_number=CONFIG.training.checkpoint_run_number,
        save_path="checkpoint",
    )
    checkpoint_kwargs["restore_checkpoint_path"] = Path("checkpoint").resolve()

make_inference_fn, params, _ = train_fn(
    environment=env,
    progress_fn=(
        functools.partial(
            utils.progress,
            times=times,
            x_data=x_data,
            y_data=y_data,
            ydataerr=ydataerr,
            num_timesteps=CONFIG.training.ppo.num_timesteps,
            min_y=0,
            max_y=40,
        )
        if wandb_run is not None
        else progress_no_wandb
    ),
    eval_env=eval_env,
    policy_params_fn=policy_params_fn,
    **checkpoint_kwargs
)

print(f"time to jit: {times[1] - times[0]}")
print(f"time to train: {times[-1] - times[1]}")
if wandb_run is not None and wandb_run.summary is not None:
    wandb_run.summary["time_to_jit"] = (times[1] - times[0]).total_seconds()
    wandb_run.summary["time_to_train"] = (times[-1] - times[1]).total_seconds()

model_path = os.path.join(OUTPUT_FOLDER, f"mjx_params_{train_datetime}")
model.save_params(model_path, params)
# params = model.load_params(model_path)

inference_fn = make_inference_fn(params)
jit_inference_fn = jax.jit(inference_fn)

# Visualize Policy
# For the Barkour Quadruped, commands are controlled with `x_vel`, `y_vel`,
# and `ang_vel`. `x_vel`/`y_vel` are torso-frame linear velocities, and
# `ang_vel` is torso angular velocity around z.

eval_env = envs.get_environment(ENV_NAME, **env_kwargs)

# @markdown Commands **only used for Pupper Env**:
X_VEL = 0.3  #@param {type: "number"}
Y_VEL = -0.0  #@param {type: "number"}
ANG_VEL = 0.0  #@param {type: "number"}
PITCH_DEGS = 0 #@param {type: "number"}

the_command = jp.array([X_VEL, Y_VEL, ANG_VEL])

# initialize the state
rng = jax.random.PRNGKey(0)
state = jit_reset(rng)
state.info['command'] = the_command
PITCH_RAD = PITCH_DEGS * 3.14 / 180.0
state.info["desired_world_z_in_body_frame"] = jp.array(
    [jp.sin(PITCH_RAD), 0.0, jp.cos(PITCH_RAD)]
)
rollout = [state.pipeline_state]

# grab a trajectory
n_steps = 200
if SMOKE_TEST:
    n_steps = 20
render_every = 2
ctrls = []

for i in range(n_steps):
    act_rng, rng = jax.random.split(rng)
    ctrl, _ = jit_inference_fn(state.obs, act_rng)
    state = jit_step(state, ctrl)
    rollout.append(state.pipeline_state)
    ctrls.append(ctrl)

if not SMOKE_TEST:
    try:
        media.show_video(
            eval_env.render(rollout[::render_every], camera="tracking_cam"),
            fps=1.0 / eval_env.dt / render_every,
        )
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        print(f"Visualization skipped (policy render failed): {exc}")

if not SMOKE_TEST:
    plotting.plot_multi_series(
        data=np.array(ctrls),
        dt=0.02,
        display_axes=[0, 1, 2],
        title="Policy output",
    )

torques = jp.array(
    [rollout[i].qfrc_actuator[6:] for i in range(len(rollout))]
)  # ignore world-body joint
if not SMOKE_TEST:
    plotting.plot_multi_series(
        data=torques,
        dt=0.02,
        display_axes=[0, 1, 2],
        title="Joint torques",
    )

joint_pos = jp.array([rollout[i].q[7:] for i in range(len(rollout))]) # ignore world-body joint
if not SMOKE_TEST:
    plotting.plot_multi_series(
        data=joint_pos,
        dt=0.02,
        display_axes=[0, 1, 2],
        title="Joint Positions",
    )

world_vel = jp.array([rollout[i].qvel[:3] for i in range(len(rollout))])
if not SMOKE_TEST:
    plotting.plot_multi_series(
        data=world_vel,
        dt=0.02,
        display_axes=[0, 1, 2],
        title="World Velocity",
    )

# We can also render the rollout using the Brax renderer.

# HTML(html.render(eval_env.sys.replace(dt=eval_env.dt), rollout))
# something removed changed in the api
# HTML(html.render(eval_env.sys, rollout))

# Export Policy for neural_controller

# After running the following cells, open the files tab on the left and download policy.json.
params_rtneural = export.convert_params(jax.block_until_ready(params),
                                        activation=CONFIG.policy.activation,
                                        action_scale=CONFIG.policy.action_scale,
                                        kp=CONFIG.training.position_control_kp,
                                        kd=CONFIG.training.dof_damping,
                                        default_pose=CONFIG.training.default_pose,
                                        joint_upper_limits=CONFIG.simulation.joint_upper_limits,
                                        joint_lower_limits=CONFIG.simulation.joint_lower_limits,
                                        use_imu=CONFIG.policy.use_imu,
                                        observation_history=CONFIG.policy.observation_history,
                                        maximum_pitch_command=CONFIG.training.maximum_pitch_command,
                                        maximum_roll_command=CONFIG.training.maximum_roll_command,
                                        final_activation="tanh",
                                        )

name = f"policy_{run_name}_max_reward_{y_data[-1]:0.2f}.json"
saved_policy_filename = os.path.join(OUTPUT_FOLDER, name)
with open(saved_policy_filename, "w", encoding="utf-8") as f:
    json.dump(params_rtneural, f)

if wandb_run is not None:
    wandb.log_model(path=saved_policy_filename, name=name)
    wandb.log_model(path=model_path, name=f"mjx_policy_network_{run_name}.pt")

if wandb_run is not None:
    wandb.finish()
