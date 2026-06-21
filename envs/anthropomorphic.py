"""Anthropomorphic 7-DOF robot arm with a 2-finger gripper.

The arm mimics a human-like kinematic chain (shoulder x3, elbow x1, wrist x3)
plus a parallel-jaw gripper with 2 actuated fingers.  The task is to pick up a
randomly-selected coloured cube and place it in a designated target zone.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from envs.base_env import FlexibleArmBaseEnv

# Kinematic constants
ARM_DOFS = 7
GRIPPER_DOFS = 2
N_JOINTS = ARM_DOFS + GRIPPER_DOFS  # 9

# Colour palette for multi-object episodes (RGBA)
OBJECT_COLOURS: Dict[str, np.ndarray] = {
    "red": np.array([1.0, 0.2, 0.2, 1.0]),
    "blue": np.array([0.2, 0.2, 1.0, 1.0]),
    "green": np.array([0.2, 0.8, 0.2, 1.0]),
    "yellow": np.array([1.0, 1.0, 0.2, 1.0]),
}


class AnthropomorphicArmEnv(FlexibleArmBaseEnv):
    """7-DOF anthropomorphic arm with pick-and-place task.

    Observation additions (beyond the base vector):
      * Gripper finger joint positions (2)
      * Gripper finger joint velocities (2)
      * Binary grasp indicator (1)
      * Target-object one-hot encoding (``len(OBJECT_COLOURS)``)

    Reward components:
      * Dense distance reward (base)
      * Grasp bonus -- when both fingers close around the object
      * Place bonus -- when the grasped object enters the target zone
      * Success bonus (base, on final placement)

    Multi-object support:
      * At the start of each episode a random colour is chosen from
        ``OBJECT_COLOURS``.  The selected colour's geom tint is updated
        in the MuJoCo model so the agent can (in principle) learn
        colour-conditional policies.
    """

    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 25,
    }

    def __init__(
        self,
        xml_path: Optional[str] = None,
        n_substeps: int = 20,
        render_mode: Optional[str] = None,
        reward_type: str = "dense",
        target_range: float = 0.25,
        distance_threshold: float = 0.05,
        grasp_bonus: float = 10.0,
        place_bonus: float = 30.0,
        grasp_dist_threshold: float = 0.04,
        **kwargs: Any,
    ) -> None:
        if xml_path is None:
            xml_path = os.path.join(
                os.path.dirname(__file__), "..", "sim", "mujoco", "anthropomorphic_arm.xml"
            )
        self.grasp_bonus = grasp_bonus
        self.place_bonus = place_bonus
        self.grasp_dist_threshold = grasp_dist_threshold

        # Episode-level state
        self.target_colour: str = "red"
        self._target_colour_idx: int = 0
        self._is_grasping: bool = False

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
        # 2 gripper pos + 2 gripper vel + 1 grasp flag + 4 one-hot colour
        return GRIPPER_DOFS * 2 + 1 + len(OBJECT_COLOURS)

    @property
    def _action_dim(self) -> int:
        # 7 arm joints + 2 gripper fingers = 9
        return N_JOINTS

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

        # Pick a random target object colour
        colour_names = list(OBJECT_COLOURS.keys())
        self._target_colour_idx = int(
            self.np_random.integers(0, len(colour_names))
        )
        self.target_colour = colour_names[self._target_colour_idx]

        # Apply tint to the "target_object" geom if it exists
        self._apply_object_colour(self.target_colour)

        self._is_grasping = False
        info["target_colour"] = self.target_colour
        return obs, info

    # ------------------------------------------------------------------ #
    # Extra observation                                                   #
    # ------------------------------------------------------------------ #

    def _get_extra_obs(self) -> np.ndarray:
        """Gripper state + grasp flag + colour one-hot."""
        parts: List[np.ndarray] = []

        # Gripper joint positions and velocities
        qpos = self.data.qpos
        qvel = self.data.qvel
        n = self._n_joints
        if n >= N_JOINTS:
            gripper_pos = qpos[ARM_DOFS:N_JOINTS].astype(np.float32)
            gripper_vel = qvel[ARM_DOFS:N_JOINTS].astype(np.float32)
        else:
            gripper_pos = np.zeros(GRIPPER_DOFS, dtype=np.float32)
            gripper_vel = np.zeros(GRIPPER_DOFS, dtype=np.float32)
        parts.append(gripper_pos)
        parts.append(gripper_vel)

        # Grasp indicator
        grasp_flag = np.array([1.0 if self._check_grasp() else 0.0], dtype=np.float32)
        parts.append(grasp_flag)

        # One-hot colour encoding
        one_hot = np.zeros(len(OBJECT_COLOURS), dtype=np.float32)
        one_hot[self._target_colour_idx] = 1.0
        parts.append(one_hot)

        return np.concatenate(parts)

    # ------------------------------------------------------------------ #
    # Reward                                                              #
    # ------------------------------------------------------------------ #

    def _compute_reward(self) -> float:
        """Distance + grasp bonus + place bonus + success."""
        reward = super()._compute_reward()

        grasping = self._check_grasp()
        self._is_grasping = grasping

        # Grasp bonus: reward closing the gripper around the object
        if grasping:
            reward += self.grasp_bonus

        # Place bonus: reward bringing a grasped object near the target
        if grasping:
            obj_to_target = np.linalg.norm(self.object_pos - self.target_pos)
            if self.reward_type == "dense":
                reward += self.place_bonus * max(0.0, 1.0 - obj_to_target / 0.3)
            if obj_to_target < self.distance_threshold:
                reward += self.place_bonus  # extra lump sum

        return float(reward)

    # ------------------------------------------------------------------ #
    # Info                                                                #
    # ------------------------------------------------------------------ #

    def _build_info(self) -> Dict[str, Any]:
        info = super()._build_info()
        grasping = self._check_grasp()
        info["grasp_success"] = grasping
        info["is_grasping"] = grasping
        info["target_colour"] = self.target_colour
        info["object_to_target_dist"] = float(
            np.linalg.norm(self.object_pos - self.target_pos)
        )
        return info

    # ------------------------------------------------------------------ #
    # Private helpers                                                     #
    # ------------------------------------------------------------------ #

    def _check_grasp(self) -> bool:
        """Heuristic: object is grasped if both fingers are closed and the
        gripper site is close to the object."""
        ee = self._get_ee_pos()
        gripper_to_obj = np.linalg.norm(ee - self.object_pos)
        if gripper_to_obj > self.grasp_dist_threshold:
            return False

        # Check finger closure (joint position > threshold means closed)
        n = self._n_joints
        if n >= N_JOINTS:
            finger_pos = self.data.qpos[ARM_DOFS:N_JOINTS]
            # Consider fingers "closed" if both exceed a small angle
            closure_threshold = 0.02  # radians
            return bool(np.all(np.abs(finger_pos) > closure_threshold))
        return False

    def _apply_object_colour(self, colour_name: str) -> None:
        """Set the RGBA tint of the 'object' geom to match *colour_name*."""
        rgba = OBJECT_COLOURS.get(colour_name)
        if rgba is None:
            return
        for name in ("object", "cube", "target_object"):
            gid = self._geom_id_by_name(name)
            if gid is not None and gid >= 0:
                self.model.geom_rgba[gid] = rgba
                break

    def _geom_id_by_name(self, name: str) -> Optional[int]:
        import mujoco
        try:
            return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
        except Exception:
            return None
