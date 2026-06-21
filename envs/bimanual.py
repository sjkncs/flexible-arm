"""Bimanual (dual-arm) cooperative manipulation environment.

Two 7-DOF arms (left and right) share a common workspace.  The canonical
task is a handover: pick an object with the left arm and pass it to the
right arm, which then places it in a target zone.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from envs.base_env import FlexibleArmBaseEnv

# Per-arm constants
ARM_DOFS = 7
GRIPPER_DOFS = 2
PER_ARM_JOINTS = ARM_DOFS + GRIPPER_DOFS  # 9

# Dual-arm totals
TOTAL_JOINTS = 2 * PER_ARM_JOINTS  # 18
PER_ARM_OBS = 18  # joint_pos(9) + joint_vel(9)


class BimanualSystemEnv(FlexibleArmBaseEnv):
    """Cooperative dual-arm manipulation environment.

    Observation layout (36 dims from joints + extras):
      * Per arm: 9 joint positions + 9 joint velocities  (18 each -> 36)
      * End-effector positions for both arms (6)
      * Relative arm displacement (right_ee - left_ee) (3)
      * Target position (3) -- already in base
      * Object position (3) -- already in base
      * Handover flag (1)
      * Both-grasping flag (1)

    Action space (18 dims):
      * Left arm: 7 joint torques + 2 gripper commands
      * Right arm: 7 joint torques + 2 gripper commands

    Reward components:
      * Dense distance reward (base, using the *active* arm's EE)
      * Coordination bonus -- when both arms are close to the object
        simultaneously, encouraging cooperative behaviour.
      * Handover bonus -- object transitions from left to right grasp.
      * Placement bonus -- right arm delivers object to target.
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
        target_range: float = 0.3,
        distance_threshold: float = 0.06,
        coordination_weight: float = 5.0,
        handover_bonus: float = 20.0,
        **kwargs: Any,
    ) -> None:
        if xml_path is None:
            xml_path = os.path.join(
                os.path.dirname(__file__), "..", "sim", "mujoco", "bimanual_system.xml"
            )
        self.coordination_weight = coordination_weight
        self.handover_bonus = handover_bonus

        # Handover state machine
        self._left_was_grasping: bool = False
        self._handover_complete: bool = False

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
        # right_ee(3) + left_ee(3) + relative(3) + handover(1) + both_grasp(1)
        return 11

    @property
    def _action_dim(self) -> int:
        return TOTAL_JOINTS  # 18

    # ------------------------------------------------------------------ #
    # End-effector helpers                                                #
    # ------------------------------------------------------------------ #

    def _get_ee_pos(self) -> np.ndarray:
        """Return the *active* arm EE (left if not yet handed over)."""
        if self._handover_complete:
            return self._get_arm_ee("right")
        return self._get_arm_ee("left")

    def _get_arm_ee(self, side: str) -> np.ndarray:
        """Get end-effector position for *side* ('left' or 'right')."""
        import mujoco

        for suffix in (f"_ee_{side}", f"_{side}_ee", f"ee_{side}", f"{side}_gripper"):
            for prefix in ("left", "right"):
                for name in (
                    f"{prefix}_ee",
                    f"{prefix}_gripper_site",
                    f"{prefix}_end_effector",
                ):
                    if side not in name:
                        continue
                    try:
                        sid = mujoco.mj_name2id(
                            self.model, mujoco.mjtObj.mjOBJ_SITE, name
                        )
                        if sid >= 0:
                            return self.data.site_xpos[sid].copy()
                    except Exception:
                        pass
                    try:
                        bid = mujoco.mj_name2id(
                            self.model, mujoco.mjtObj.mjOBJ_BODY, name
                        )
                        if bid >= 0:
                            return self.data.xpos[bid].copy()
                    except Exception:
                        pass

        # Fallback: split xpos heuristically for left/right halves
        n_bodies = self.model.nbody
        mid = n_bodies // 2
        idx = mid + mid // 2 if side == "right" else mid // 2
        idx = max(1, min(idx, n_bodies - 1))
        return self.data.xpos[idx].copy()

    # ------------------------------------------------------------------ #
    # Extra observation                                                   #
    # ------------------------------------------------------------------ #

    def _get_extra_obs(self) -> np.ndarray:
        left_ee = self._get_arm_ee("left")
        right_ee = self._get_arm_ee("right")
        relative = right_ee - left_ee

        left_grasp = self._check_arm_grasp("left")
        right_grasp = self._check_arm_grasp("right")
        handover_flag = 1.0 if self._handover_complete else 0.0
        both_grasp = 1.0 if (left_grasp and right_grasp) else 0.0

        return np.concatenate(
            [
                right_ee.astype(np.float32),
                left_ee.astype(np.float32),
                relative.astype(np.float32),
                np.array([handover_flag, both_grasp], dtype=np.float32),
            ]
        )

    # ------------------------------------------------------------------ #
    # Reset                                                               #
    # ------------------------------------------------------------------ #

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        obs, info = super().reset(seed=seed, options=options)
        self._left_was_grasping = False
        self._handover_complete = False
        return obs, info

    # ------------------------------------------------------------------ #
    # Reward                                                              #
    # ------------------------------------------------------------------ #

    def _compute_reward(self) -> float:
        reward = super()._compute_reward()

        left_ee = self._get_arm_ee("left")
        right_ee = self._get_arm_ee("right")
        left_grasp = self._check_arm_grasp("left")
        right_grasp = self._check_arm_grasp("right")

        # Coordination bonus: both arms near the object at the same time
        left_dist = np.linalg.norm(left_ee - self.object_pos)
        right_dist = np.linalg.norm(right_ee - self.object_pos)
        if left_dist < 0.1 and right_dist < 0.1:
            reward += self.coordination_weight

        # Handover detection: left was grasping, now right is grasping
        if left_grasp:
            self._left_was_grasping = True
        if self._left_was_grasping and right_grasp and not left_grasp:
            if not self._handover_complete:
                reward += self.handover_bonus
                self._handover_complete = True

        # Placement bonus after handover: right arm delivers to target
        if self._handover_complete and right_grasp:
            obj_to_target = np.linalg.norm(self.object_pos - self.target_pos)
            if self.reward_type == "dense":
                reward += 10.0 * max(0.0, 1.0 - obj_to_target / 0.3)
            if obj_to_target < self.distance_threshold:
                reward += 30.0

        return float(reward)

    # ------------------------------------------------------------------ #
    # Info                                                                #
    # ------------------------------------------------------------------ #

    def _build_info(self) -> Dict[str, Any]:
        info = super()._build_info()
        left_grasp = self._check_arm_grasp("left")
        right_grasp = self._check_arm_grasp("right")
        info["left_grasping"] = left_grasp
        info["right_grasping"] = right_grasp
        info["grasp_success"] = left_grasp or right_grasp
        info["handover_complete"] = self._handover_complete
        info["left_ee_pos"] = self._get_arm_ee("left").tolist()
        info["right_ee_pos"] = self._get_arm_ee("right").tolist()
        info["arm_distance"] = float(
            np.linalg.norm(
                self._get_arm_ee("right") - self._get_arm_ee("left")
            )
        )
        return info

    # ------------------------------------------------------------------ #
    # Private helpers                                                     #
    # ------------------------------------------------------------------ #

    def _check_arm_grasp(self, side: str, threshold: float = 0.05) -> bool:
        """Heuristic grasp check for a given arm."""
        ee = self._get_arm_ee(side)
        return bool(np.linalg.norm(ee - self.object_pos) < threshold)
