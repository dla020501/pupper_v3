"""Utilities for injecting initial joint pose noise from rl_sjs only."""
from collections.abc import Sequence

import jax
from jax import numpy as jp
import numpy as np
from pupperv3_mjx import domain_randomization


def _normalize_joint_noise(
    joint_noise: float | Sequence[float],
    n_joints: int,
) -> np.ndarray:
    noise = np.asarray(joint_noise, dtype=np.float32)
    if noise.ndim == 0:
        return np.full((n_joints,), float(noise), dtype=np.float32)
    if noise.shape != (n_joints,):
        raise ValueError(
            f"initial_joint_position_noise shape must be ({n_joints},), got {noise.shape}."
        )
    return noise


def configure_initial_pose_randomization(
    joint_noise: float | Sequence[float],
    joint_lower_limits: Sequence[float],
    joint_upper_limits: Sequence[float],
    joint_limit_margin: float = 0.0,
) -> None:
    """Monkey-patch randomize_qpos to add small joint pose noise at reset."""
    if not hasattr(domain_randomization, "_rl_sjs_original_randomize_qpos"):
        domain_randomization._rl_sjs_original_randomize_qpos = (
            domain_randomization.randomize_qpos
        )
    original_randomize_qpos = domain_randomization._rl_sjs_original_randomize_qpos

    lowers = np.asarray(joint_lower_limits, dtype=np.float32)
    uppers = np.asarray(joint_upper_limits, dtype=np.float32)
    if lowers.shape != uppers.shape or lowers.ndim != 1:
        raise ValueError(
            "joint_lower_limits and joint_upper_limits must be 1D arrays with matching shapes."
        )
    n_joints = int(lowers.shape[0])
    joint_noise_np = _normalize_joint_noise(joint_noise, n_joints)

    if float(np.max(np.abs(joint_noise_np))) <= 0.0:
        domain_randomization.randomize_qpos = original_randomize_qpos
        return

    lowers_jp = jp.array(lowers)
    uppers_jp = jp.array(uppers)
    joint_noise_jp = jp.array(joint_noise_np)
    margin = float(joint_limit_margin)

    def randomize_qpos_with_joint_noise(qpos, start_position_config, rng):
        rng, base_rng, joint_rng = jax.random.split(rng, 3)
        randomized_qpos = original_randomize_qpos(
            qpos,
            start_position_config,
            rng=base_rng,
        )
        joint_delta = jax.random.uniform(
            joint_rng,
            shape=(n_joints,),
            minval=-joint_noise_jp,
            maxval=joint_noise_jp,
        )
        joint_q = randomized_qpos[7 : 7 + n_joints] + joint_delta

        # Keep randomized joints within safe limits.
        upper_bound = jp.maximum(uppers_jp - margin, lowers_jp)
        lower_bound = jp.minimum(lowers_jp + margin, upper_bound)
        joint_q = jp.clip(joint_q, lower_bound, upper_bound)
        return randomized_qpos.at[7 : 7 + n_joints].set(joint_q)

    domain_randomization.randomize_qpos = randomize_qpos_with_joint_noise
