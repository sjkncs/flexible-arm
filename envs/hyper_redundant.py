"""Hyper-redundant (snake-like) robot arm environment.

20-segment continuously-articulated arm with 40 joint DoFs (2 per segment:
pitch + yaw).  The task is to navigate the end-effector to a target while
maintaining smooth, wave-like motion and avoiding self-collision.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

import numpy as np

from envs.base_env import FlexibleArmBaseEnv

# Number of rigid segments that make up the snake arm
N_SEGMENTS = 20
# Each segment has 2 hinge joints (pitch, yaw)
JOINTS_PER_SEGMENT = 2
N_JOINTS = N_SEGMENTS * JOINTS_PER_SEGMENT  # 40


class HyperRedundantArmEnv(FlexibleArmBaseEnv):
    """Hyper-redundant 20-segment snake arm reaching environment.

    Observation additions (beyond the base vector):
      * Segment curvatures -- approximated as finite-difference angular
        differences between consecutive segments (``N_SEGMENTS - 1`` values).

    Reward components:
      * Dense distance reward (base)
      * Smoothness penalty -- penalises large curvature differences between
        adjacent segments, encouraging travelling-wave gaits.
      * Self-collision penalty -- derived from MuJoCo contact data.
      * Success bonus on target acquisition.
    """

    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 20,
    }

    def __init__(
        self,
        xml_path: Optional[str] = None,
        n_substeps: int = 20,
        render_mode: Optional[str] = None,
        reward_type: str = "dense",
        target_range: float = 0.4,
        distance_threshold: float = 0.06,
        smoothness_weight: float = 0.1,
        collision_weight: float = 1.0,
        **kwargs: Any,
    ) -> None:
        if xml_path is None:
            xml_path = os.path.join(
                os.path.dirname(__file__), "..", "sim", "mujoco", "hyper_redundant_arm.xml"
            )
        self.smoothness_weight = smoothness_weight
        self.collision_weight = collision_weight

        super().__init__(
            xml_path=xml_path,
            n_substeps=n_substeps,
            render_mode=render_mode,
            reward_type=reward_type,
            target_range=target_range,
            distance_threshold=distance_threshold,
            **kwargs,
        )

    # ------------------------------------------------------------------ #
    # Space overrides                                                     #
    # ------------------------------------------------------------------ #

    @property
    def _extra_obs_dims(self) -> int:
        """Segment curvatures: one curvature value per inter-segment joint."""
        return N_SEGMENTS - 1

    @property
    def _action_dim(self) -> int:
        return N_JOINTS  # 40

    # ------------------------------------------------------------------ #
    # Extra observation: segment curvatures                               #
    # ------------------------------------------------------------------ #

    def _get_extra_obs(self) -> np.ndarray:
        """Compute per-segment curvature from consecutive joint angles.

        For segment *i*, curvature ``k_i = |theta_{i+1} - theta_i|`` where
        theta is the pitch angle of each segment.
        """
        qpos = self.data.qpos[:N_JOINTS]
        # Use pitch joints only (every other joint starting from 0)
        pitches = qpos[0::JOINTS_PER_SEGMENT]  # shape (N_SEGMENTS,)
        curvatures = np.abs(np.diff(pitches))  # shape (N_SEGMENTS - 1,)
        return curvatures.astype(np.float32)

    # ------------------------------------------------------------------ #
    # Reward                                                              #
    # ------------------------------------------------------------------ #

    def _compute_reward(self) -> float:
        """Distance reward + smoothness penalty + self-collision penalty."""
        reward = super()._compute_reward()

        # Smoothness penalty: discourage jagged curvature profile
        curvatures = self._get_extra_obs()
        if len(curvatures) > 1:
            curvature_variation = np.sum(np.diff(curvatures) ** 2)
            reward -= self.smoothness_weight * float(curvature_variation)

        # Self-collision penalty: count arm-arm contacts
        n_contacts = self.data.ncon
        arm_contacts = 0
        for i in range(n_contacts):
            g1 = self.data.contact.geom1[i]
            g2 = self.data.contact.geom2[i]
            body1 = self.model.geom_bodyid[g1]
            body2 = self.model.geom_bodyid[g2]
            # Penalise contacts between non-adjacent arm bodies
            if abs(body1 - body2) > 2:
                arm_contacts += 1
        if arm_contacts > 0:
            reward -= self.collision_weight * arm_contacts

        return float(reward)

    # ------------------------------------------------------------------ #
    # Info                                                                #
    # ------------------------------------------------------------------ #

    def _build_info(self) -> Dict[str, Any]:
        info = super()._build_info()
        curvatures = self._get_extra_obs()
        info["mean_curvature"] = float(np.mean(curvatures))
        info["max_curvature"] = float(np.max(curvatures)) if len(curvatures) else 0.0
        info["n_self_contacts"] = int(self.data.ncon)
        return info
