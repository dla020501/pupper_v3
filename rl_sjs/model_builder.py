"""model_builder.py"""
import importlib
import sys
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

from brax import envs
from brax.io import mjcf
from etils import epath
import jax
from jax import numpy as jp
from matplotlib import pyplot as plt
from mujoco.mjx import benchmark
import numpy as np

from pupperv3_mjx import environment
from pupperv3_mjx import obstacles
from pupperv3_mjx import utils

from configs import ConfigBundle
from initial_pose_randomization import configure_initial_pose_randomization

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

@dataclass(frozen=True)
class BuildArtifacts:
    env_name: str
    env_kwargs: dict
    sys: object
    physics_steps_per_sec: float


def build_model_and_env(bundle: ConfigBundle, smoke_test: bool) -> BuildArtifacts:
    config = bundle.config

    xml_str = epath.Path(config.simulation.original_model_path).read_text()
    tree = ET.ElementTree(ET.fromstring(xml_str))

    importlib.reload(utils)
    tree = utils.set_mjx_custom_options(
        tree,
        max_contact_points=config.simulation.max_contact_points,
        max_geom_pairs=config.simulation.max_geom_pairs,
    )

    importlib.reload(obstacles)
    tree = obstacles.add_boxes_to_model(
        tree,
        n_boxes=config.training.n_obstacles,
        x_range=config.training.obstacle_x_range,
        y_range=config.training.obstacle_y_range,
        height=config.training.obstacle_height,
        length=config.training.obstacle_length,
    )

    if config.training.height_field_random or config.training.height_field_steps:
        if config.training.height_field_random:
            noise = np.array(
                jax.random.uniform(
                    jax.random.PRNGKey(0),
                    (
                        config.training.height_field_grid_size,
                        config.training.height_field_grid_size,
                    ),
                )
            )
            area_noise = jax.random.uniform(
                jax.random.PRNGKey(1),
                (
                    int(
                        config.training.height_field_grid_size
                        // config.training.height_field_radius_x
                    ),
                    int(
                        config.training.height_field_grid_size
                        // config.training.height_field_radius_y
                    ),
                ),
            )
            upscaled_area_noise = np.array(
                jax.image.resize(
                    image=area_noise,
                    shape=(
                        config.training.height_field_grid_size,
                        config.training.height_field_grid_size,
                    ),
                    method="nearest",
                )
            )
            scaled_noise = noise * upscaled_area_noise
            _, axs = plt.subplots(1, 3, figsize=(15, 5))
            axs[0].imshow(noise, cmap="viridis")
            axs[0].set_title("High resolution base noise")
            axs[1].imshow(area_noise, cmap="viridis")
            axs[1].set_title("Low resolution noise to make discrete areas")
            axs[2].imshow(scaled_noise, cmap="viridis")
            axs[2].set_title("Final height field noise")
        else:
            steps = jax.random.uniform(
                jax.random.PRNGKey(0),
                (
                    config.training.height_field_grid_size
                    // config.training.height_field_step_size,
                    config.training.height_field_grid_size
                    // config.training.height_field_step_size,
                ),
            )
            scaled_noise = np.array(
                jax.image.resize(
                    image=steps,
                    shape=(
                        config.training.height_field_grid_size,
                        config.training.height_field_grid_size,
                    ),
                    method="nearest",
                )
            )
            _, axs = plt.subplots(1, 2, figsize=(15, 5))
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
            nrow=f"{config.training.height_field_grid_size}",
            ncol=f"{config.training.height_field_grid_size}",
            elevation=" ".join(scaled_noise.astype(str).flatten().tolist()),
            size=(
                f"{config.training.height_field_radius_x} "
                f"{config.training.height_field_radius_y} "
                f"{config.training.height_field_elevation_z} "
                f"{config.training.height_field_base_z}"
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
            group=config.training.height_field_group,
        )

    with open(config.simulation.model_path, "w+", encoding="utf-8") as file:
        tree.write(file, encoding="unicode")

    print(jax.devices())
    jax.config.update("jax_default_matmul_precision", "high")
    sys_model = mjcf.load(config.simulation.model_path)

    physics_steps_per_sec = 0.0
    if not smoke_test:
        _, run_time, steps = benchmark(
            sys_model.mj_model,
            batch_size=config.training.ppo.num_envs,
        )
        physics_steps_per_sec = steps / run_time
    print("Steps per sec:", physics_steps_per_sec)

    configure_initial_pose_randomization(
        joint_noise=config.training.initial_joint_position_noise,
        joint_lower_limits=bundle.joint_lower_limits,
        joint_upper_limits=bundle.joint_upper_limits,
        joint_limit_margin=config.training.initial_joint_limit_margin,
    )

    importlib.reload(environment)
    try:
        envs.register_environment("pupper", environment.PupperV3Env)
    except ValueError:
        pass

    env_kwargs = {
        "path": config.simulation.model_path,
        "action_scale": config.policy.action_scale,
        "observation_history": config.policy.observation_history,
        "joint_lower_limits": bundle.joint_lower_limits,
        "joint_upper_limits": bundle.joint_upper_limits,
        "dof_damping": config.training.dof_damping,
        "position_control_kp": config.training.position_control_kp,
        "foot_site_names": config.simulation.foot_site_names,
        "torso_name": config.simulation.torso_name,
        "upper_leg_body_names": config.simulation.upper_leg_body_names,
        "lower_leg_body_names": config.simulation.lower_leg_body_names,
        "resample_velocity_step": config.training.resample_velocity_step,
        "linear_velocity_x_range": config.training.lin_vel_x_range,
        "linear_velocity_y_range": config.training.lin_vel_y_range,
        "angular_velocity_range": config.training.ang_vel_yaw_range,
        "zero_command_probability": config.training.zero_command_probability,
        "stand_still_command_threshold": config.training.stand_still_command_threshold,
        "maximum_pitch_command": config.training.maximum_pitch_command,
        "maximum_roll_command": config.training.maximum_roll_command,
        "start_position_config": config.training.start_position_config,
        "default_pose": config.training.default_pose,
        "desired_abduction_angles": config.training.desired_abduction_angles,
        "reward_config": config.reward,
        "angular_velocity_noise": config.training.angular_velocity_noise,
        "gravity_noise": config.training.gravity_noise,
        "motor_angle_noise": config.training.motor_angle_noise,
        "last_action_noise": config.training.last_action_noise,
        "kick_vel": config.training.kick_vel,
        "kick_probability": config.training.kick_probability,
        "terminal_body_z": config.training.terminal_body_z,
        "early_termination_step_threshold": (
            config.training.early_termination_step_threshold
        ),
        "terminal_body_angle": config.training.terminal_body_angle,
        "foot_radius": config.simulation.foot_radius,
        "environment_timestep": config.training.environment_dt,
        "physics_timestep": config.simulation.physics_dt,
        "latency_distribution": config.training.latency_distribution,
        "imu_latency_distribution": config.training.imu_latency_distribution,
        "desired_world_z_in_body_frame": jp.array(
            config.training.desired_world_z_in_body_frame
        ),
        "use_imu": config.policy.use_imu,
    }

    return BuildArtifacts(
        env_name="pupper",
        env_kwargs=env_kwargs,
        sys=sys_model,
        physics_steps_per_sec=physics_steps_per_sec,
    )
