"""train.py"""
import functools
import importlib
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from brax import envs
from brax.io import model
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo
import jax
from jax import numpy as jp
import mediapy as media
import numpy as np
import plotly.graph_objects as go
import wandb
from pupperv3_mjx import domain_randomization
from pupperv3_mjx import export
from pupperv3_mjx import plotting
from pupperv3_mjx import utils
from configs import ConfigBundle, RuntimeSettings
from model_builder import BuildArtifacts

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))



@dataclass(frozen=True)
class TrainArtifacts:
    run_name: str
    output_folder: str
    model_path: str | None
    saved_policy_filename: str | None


def _visualization_requested() -> bool:
    mode = os.environ.get("PUPPER_VISUALIZE", "auto").strip().lower()
    if mode in {"0", "false", "off", "no"}:
        return False
    if mode in {"1", "true", "on", "yes"}:
        return True
    if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
        return True
    # Off-screen GL backends (EGL/OSMesa) do not imply interactive browser access. # \vibe
    # In headless/nohup runs, default to non-interactive mode unless explicitly enabled.
    return False


def run_training(
    bundle: ConfigBundle,
    build: BuildArtifacts,
    runtime: RuntimeSettings,
) -> TrainArtifacts:
    config = bundle.config
    smoke_test = runtime.smoke_test
    env_name = build.env_name
    env_kwargs = build.env_kwargs
    sys_model = build.sys
    physics_steps_per_sec = build.physics_steps_per_sec
    visualization_enabled = _visualization_requested()

    env = envs.get_environment(env_name, **env_kwargs)
    if smoke_test:
        smoke_state = env.reset(jax.random.PRNGKey(0))
        smoke_action = jp.zeros((sys_model.nu,))
        _ = env.step(smoke_state, smoke_action)
        print("Smoke test completed successfully.")
        return TrainArtifacts(
            run_name="smoke_test",
            output_folder="",
            model_path=None,
            saved_policy_filename=None,
        )

    visualization_env = envs.get_environment(env_name, **env_kwargs)
    rng = jax.random.PRNGKey(1)
    jit_reset = jax.jit(visualization_env.reset)
    jit_step = jax.jit(visualization_env.step)

    state = jit_reset(rng)
    state.info["command"] = jp.array([0, 0, 0])
    rollout = [state.pipeline_state]
    states = [state]

    n_steps = 200
    render_every = 2
    for i in range(n_steps):
        _, rng = jax.random.split(rng)
        ctrl = (
            jp.ones(shape=(sys_model.nu,))
            * jp.sin(i * visualization_env.dt * 2 * 3.14 * 2)
            * 0.25
        )
        state = jit_step(state, ctrl)
        rollout.append(state.pipeline_state)
        states.append(state)

    if visualization_enabled:
        try:
            media.show_video(
                visualization_env.render(rollout[::render_every], camera="tracking_cam"),
                fps=1.0 / visualization_env.dt / render_every,
            )
        except Exception as exc:
            print(f"Visualization skipped (single env render failed): {exc}")

        _ = states[-1].info["rewards"]
        x_axis = list(range(len(states)))
        y_axis = [s.pipeline_state.qpos for s in states]
        fig = go.Figure()
        for idx in range(y_axis[0].shape[0]):
            fig.add_trace(
                go.Scatter(
                    x=x_axis,
                    y=[qpos[idx] for qpos in y_axis],
                    mode="lines",
                    name=f"Joint {idx}",
                )
            )
        fig.update_layout(
            title="Joint Positions over Time",
            xaxis_title="Timestep",
            yaxis_title="Joint Position",
        )
        try:
            fig.show()
        except Exception as exc:
            print(f"Visualization skipped (joint position plot failed): {exc}")
    else:
        print("Visualization disabled (set PUPPER_VISUALIZE=1 to force).")

    importlib.reload(utils)
    train_datetime = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    entity = None
    wandb_run = None
    if os.environ.get("WANDB_MODE") == "disabled":
        print("WANDB_MODE=disabled, skipping wandb.init().")
    else:
        try:
            wandb_run = wandb.init(
                entity=entity,
                project="pupperv3-mjx-rl",
                config=config.to_dict(),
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
        wandb_run.summary["benchmark_physics_steps_per_sec"] = physics_steps_per_sec

    run_name = wandb_run.name if wandb_run is not None else f"local_{train_datetime}"
    output_folder = config.export.gdrive_save_dir
    os.makedirs(output_folder, exist_ok=True)

    policy_viz_env = envs.get_environment(env_name, **env_kwargs)
    jit_reset = jax.jit(policy_viz_env.reset)
    jit_step = jax.jit(policy_viz_env.step)

    make_networks_factory = functools.partial(
        ppo_networks.make_ppo_networks,
        policy_hidden_layer_sizes=config.policy.hidden_layer_sizes,
        activation=utils.activation_fn_map(config.policy.activation),
    )
    train_fn = functools.partial(
        ppo.train,
        **(config.training.ppo.to_dict()),
        network_factory=make_networks_factory,
        randomization_fn=functools.partial(
            domain_randomization.domain_randomize,
            friction_range=config.training.friction_range,
            kp_multiplier_range=config.training.position_control_kp_multiplier_range,
            kd_multiplier_range=config.training.position_control_kd_multiplier_range,
            body_com_x_shift_range=config.training.body_com_x_shift_range,
            body_com_y_shift_range=config.training.body_com_y_shift_range,
            body_com_z_shift_range=config.training.body_com_z_shift_range,
            body_mass_scale_range=config.training.body_mass_scale_range,
            body_inertia_scale_range=config.training.body_inertia_scale_range,
        ),
        seed=28,
    )

    x_data = []
    y_data = []
    ydataerr = []
    times = [datetime.now()]
    env = envs.get_environment(env_name, **env_kwargs)
    eval_env = envs.get_environment(env_name, **env_kwargs)

    def policy_params_fn(current_step, make_policy, policy_params_local):
        if wandb_run is None:
            return
        utils.visualize_policy(
            current_step=current_step,
            make_policy=make_policy,
            params=policy_params_local,
            eval_env=eval_env,
            jit_step=jit_step,
            jit_reset=jit_reset,
            output_folder=output_folder,
        )
        utils.save_checkpoint(
            current_step=current_step,
            make_policy=make_policy,
            params=policy_params_local,
            checkpoint_path=output_folder,
        )

    def progress_no_wandb(num_steps, metrics):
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
    if config.training.checkpoint_run_number is not None:
        utils.download_checkpoint(
            entity_name=entity,
            project_name="pupperv3-mjx-rl",
            run_number=config.training.checkpoint_run_number,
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
                num_timesteps=config.training.ppo.num_timesteps,
                min_y=0,
                max_y=40,
            )
            if wandb_run is not None
            else progress_no_wandb
        ),
        eval_env=eval_env,
        policy_params_fn=policy_params_fn,
        **checkpoint_kwargs,
    )

    if len(times) >= 2:
        time_to_jit = (times[1] - times[0]).total_seconds()
        time_to_train = (times[-1] - times[1]).total_seconds()
    else:
        time_to_jit = 0.0
        time_to_train = 0.0
    print(f"time to jit: {time_to_jit:.2f}s")
    print(f"time to train: {time_to_train:.2f}s")

    if wandb_run is not None and wandb_run.summary is not None:
        wandb_run.summary["time_to_jit"] = time_to_jit
        wandb_run.summary["time_to_train"] = time_to_train

    model_path = os.path.join(output_folder, f"mjx_params_{train_datetime}")
    model.save_params(model_path, params)
    inference_fn = make_inference_fn(params)
    jit_inference_fn = jax.jit(inference_fn)

    eval_env = envs.get_environment(env_name, **env_kwargs)
    x_vel = 0.3
    y_vel = -0.0
    ang_vel = 0.0
    pitch_degs = 0
    command = jp.array([x_vel, y_vel, ang_vel])

    rng = jax.random.PRNGKey(0)
    state = jit_reset(rng)
    state.info["command"] = command
    pitch_rad = pitch_degs * 3.14 / 180.0
    state.info["desired_world_z_in_body_frame"] = jp.array(
        [jp.sin(pitch_rad), 0.0, jp.cos(pitch_rad)]
    )
    rollout = [state.pipeline_state]
    ctrls = []
    for _ in range(200):
        act_rng, rng = jax.random.split(rng)
        ctrl, _ = jit_inference_fn(state.obs, act_rng)
        state = jit_step(state, ctrl)
        rollout.append(state.pipeline_state)
        ctrls.append(ctrl)

    if visualization_enabled:
        try:
            media.show_video(
                eval_env.render(rollout[::2], camera="tracking_cam"),
                fps=1.0 / eval_env.dt / 2,
            )
        except Exception as exc:
            print(f"Visualization skipped (policy render failed): {exc}")

        try:
            plotting.plot_multi_series(
                data=np.array(ctrls),
                dt=0.02,
                display_axes=[0, 1, 2],
                title="Policy output",
            )
        except Exception as exc:
            print(f"Visualization skipped (policy output plot failed): {exc}")

    torques = jp.array([rollout[i].qfrc_actuator[6:] for i in range(len(rollout))])
    if visualization_enabled:
        try:
            plotting.plot_multi_series(
                data=torques,
                dt=0.02,
                display_axes=[0, 1, 2],
                title="Joint torques",
            )
        except Exception as exc:
            print(f"Visualization skipped (joint torque plot failed): {exc}")

    joint_pos = jp.array([rollout[i].q[7:] for i in range(len(rollout))])
    if visualization_enabled:
        try:
            plotting.plot_multi_series(
                data=joint_pos,
                dt=0.02,
                display_axes=[0, 1, 2],
                title="Joint Positions",
            )
        except Exception as exc:
            print(f"Visualization skipped (joint position plot failed): {exc}")

    world_vel = jp.array([rollout[i].qvel[:3] for i in range(len(rollout))])
    if visualization_enabled:
        try:
            plotting.plot_multi_series(
                data=world_vel,
                dt=0.02,
                display_axes=[0, 1, 2],
                title="World Velocity",
            )
        except Exception as exc:
            print(f"Visualization skipped (world velocity plot failed): {exc}")

    params_rtneural = export.convert_params(
        jax.block_until_ready(params),
        activation=config.policy.activation,
        action_scale=config.policy.action_scale,
        kp=config.training.position_control_kp,
        kd=config.training.dof_damping,
        default_pose=config.training.default_pose,
        joint_upper_limits=config.simulation.joint_upper_limits,
        joint_lower_limits=config.simulation.joint_lower_limits,
        use_imu=config.policy.use_imu,
        observation_history=config.policy.observation_history,
        maximum_pitch_command=config.training.maximum_pitch_command,
        maximum_roll_command=config.training.maximum_roll_command,
        final_activation="tanh",
    )

    max_reward = y_data[-1] if y_data else 0.0
    name = f"policy_{run_name}_max_reward_{max_reward:0.2f}.json"
    saved_policy_filename = os.path.join(output_folder, name)
    with open(saved_policy_filename, "w", encoding="utf-8") as file:
        json.dump(params_rtneural, file)

    if wandb_run is not None:
        wandb.log_model(path=saved_policy_filename, name=name)
        wandb.log_model(path=model_path, name=f"mjx_policy_network_{run_name}.pt")
        wandb.finish()

    return TrainArtifacts(
        run_name=run_name,
        output_folder=output_folder,
        model_path=model_path,
        saved_policy_filename=saved_policy_filename,
    )
