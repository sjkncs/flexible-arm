"""Soft robotic arm environment with tendon-driven actuation.

A 6-segment continuum arm driven by ~18 tendon actuators (3 tendons per
segment arranged at 120 degree intervals).  The arm exhibits spring-damper
passive dynamics and cable-routing constraints.  The task is to delicately
grasp a fragile object and move it to a target location without exceeding a
safe contact-force threshold.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from envs.base_env import FlexibleArmBaseEnv

# Arm geometry
N_SEGMENTS = 6
TENDONS_PER_SEGMENT = 3
N_TENDONS = N_SEGMENTS * TENDONS_PER_SEGMENT  # 18

# Force safety limits
MAX_SAFE_CONTACT_FORCE = 5.0   # Newtons -- "fragile object" threshold
FORCE_PENALTY_SCALE = 2.0      # reward penalty per Newton above threshold


class SoftRoboticArmEnv(FlexibleArmBaseEnv):
    """Tendon-driven soft arm delicate manipulation environment.

    Observation additions (beyond the base vector):
      * Tendon tensions -- estimated actuator forces for each of the
        ``N_TENDONS`` cables (18 values).
      * Contact forces -- aggregate normal force magnitude at each segment
        (``N_SEGMENTS`` values, 6 total).
      * Segment bending angles -- derived from joint positions (6 values).

    Reward components:
      * Dense distance reward (base)
      * Force penalty -- punishes contact forces exceeding the safe
        threshold ``MAX_SAFE_CONTACT_FORCE``, simulating a fragile object
        that can be damaged.
      * Gentle-grasp bonus -- small reward when the arm holds the object
        with forces below the threshold.
      * Object-break penalty -- large penalty when contact force exceeds
        a catastrophic failure level (2x safe threshold).
      * Success bonus (base, on gentle delivery to target).

    Dynamics notes:
      * The MJCF model is expected to include tendon actuators with
        ``forcerange`` constraints, spring-damper joints, and contact
        geoms with appropriate friction parameters.
      * Tendon routing is encoded in the model's ``<tendon>`` elements;
        this wrapper reads actuator forces via ``data.actuator_force``.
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
        target_range: float = 0.25,
        distance_threshold: float = 0.06,
        max_safe_force: float = MAX_SAFE_CONTACT_FORCE,
        force_penalty_scale: float = FORCE_PENALTY_SCALE,
        gentle_grasp_bonus: float = 5.0,
        break_penalty: float = 50.0,
        **kwargs: Any,
    ) -> None:
        if xml_path is None:
            xml_path = os.path.join(
                os.path.dirname(__file__), "..", "sim", "mujoco", "soft_robotic_arm.xml"
            )
        self.max_safe_force = max_safe_force
        self.force_penalty_scale = force_penalty_scale
        self.gentle_grasp_bonus = gentle_grasp_bonus
        self.break_penalty = break_penalty

        # Episode-level tracking
        self._object_broken: bool = False
        self._peak_contact_force: float = 0.0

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
        # tendon_tensions(N_TENDONS) + contact_forces(N_SEGMENTS) + bend_angles(N_SEGMENTS)
        return N_TENDONS + N_SEGMENTS + N_SEGMENTS

    @property
    def _action_dim(self) -> int:
        # One action per tendon actuator
        return N_TENDONS  # 18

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
        self._object_broken = False
        self._peak_contact_force = 0.0
        return obs, info

    # ------------------------------------------------------------------ #
    # Extra observation                                                   #
    # ------------------------------------------------------------------ #

    def _get_extra_obs(self) -> np.ndarray:
        """Tendon tensions, segment contact forces, and bending angles."""
        parts: List[np.ndarray] = []

        # --- Tendon tensions -----------------------------------------------
        tensions = self._get_tendon_tensions()
        parts.append(tensions)

        # --- Contact forces per segment ------------------------------------
        contact_forces = self._get_segment_contact_forces()
        parts.append(contact_forces)

        # --- Segment bending angles ----------------------------------------
        bend_angles = self._get_bend_angles()
        parts.append(bend_angles)

        return np.concatenate(parts).astype(np.float32)

    # ------------------------------------------------------------------ #
    # Reward                                                              #
    # ------------------------------------------------------------------ #

    def _compute_reward(self) -> float:
        """Distance + force penalty + gentle grasp bonus + break penalty."""
        # If the object is already broken, episode is effectively over
        if self._object_broken:
            return -self.break_penalty

        reward = super()._compute_reward()

        # Contact force analysis
        max_contact = self._get_max_contact_force()
        self._peak_contact_force = max(self._peak_contact_force, max_contact)

        # Force penalty: punish forces above safe threshold
        if max_contact > self.max_safe_force:
            excess = max_contact - self.max_safe_force
            reward -= self.force_penalty_scale * excess

        # Catastrophic break: forces exceed 2x safe threshold
        if max_contact > 2.0 * self.max_safe_force:
            self._object_broken = True
            reward -= self.break_penalty

        # Gentle grasp bonus: arm is near object with safe forces
        ee = self._get_ee_pos()
        dist_to_obj = np.linalg.norm(ee - self.object_pos)
        if dist_to_obj < 0.08 and max_contact <= self.max_safe_force:
            reward += self.gentle_grasp_bonus

        # Placement bonus for gentle delivery
        if not self._object_broken:
            obj_to_target = np.linalg.norm(self.object_pos - self.target_pos)
            if obj_to_target < self.distance_threshold and max_contact <= self.max_safe_force:
                reward += 20.0  # gentle placement bonus

        return float(reward)

    # ------------------------------------------------------------------ #
    # Termination                                                         #
    # ------------------------------------------------------------------ #

    def _is_success(self) -> bool:
        """Success only if the object reaches the target intact."""
        if self._object_broken:
            return False
        ee = self._get_ee_pos()
        return bool(np.linalg.norm(ee - self.target_pos) < self.distance_threshold)

    # ------------------------------------------------------------------ #
    # Info                                                                #
    # ------------------------------------------------------------------ #

    def _build_info(self) -> Dict[str, Any]:
        info = super()._build_info()
        max_force = self._get_max_contact_force()
        tensions = self._get_tendon_tensions()
        info["max_contact_force"] = float(max_force)
        info["peak_contact_force"] = float(self._peak_contact_force)
        info["object_broken"] = self._object_broken
        info["is_success"] = self._is_success()
        info["grasp_success"] = (
            bool(np.linalg.norm(self._get_ee_pos() - self.object_pos) < 0.06)
            and max_force <= self.max_safe_force
        )
        info["mean_tendon_tension"] = float(np.mean(np.abs(tensions)))
        info["max_tendon_tension"] = float(np.max(np.abs(tensions)))
        info["force_within_safe_limit"] = bool(max_force <= self.max_safe_force)
        return info

    # ------------------------------------------------------------------ #
    # Force / tendon / bending helpers                                    #
    # ------------------------------------------------------------------ #

    def _get_tendon_tensions(self) -> np.ndarray:
        """Read actuator forces for the tendon actuators.

        Returns an array of length ``N_TENDONS``.  If the model has fewer
        actuators the remainder is zero-padded.
        """
        n_act = self.model.nu
        if n_act > 0 and hasattr(self.data, "actuator_force"):
            forces = self.data.actuator_force[:min(n_act, N_TENDONS)].copy()
        else:
            forces = np.zeros(min(n_act, N_TENDONS))

        # Pad or truncate to N_TENDONS
        out = np.zeros(N_TENDONS, dtype=np.float32)
        out[: len(forces)] = forces
        return out

    def _get_segment_contact_forces(self) -> np.ndarray:
        """Aggregate normal contact force magnitude per arm segment.

        Returns an array of length ``N_SEGMENTS`` where entry *i* is the
        total normal contact force on segment *i*.
        """
        seg_forces = np.zeros(N_SEGMENTS, dtype=np.float32)
        n_contacts = self.data.ncon

        for ci in range(n_contacts):
            contact = self.data.contact[ci]
            # Determine which body each geom belongs to
            b1 = self.model.geom_bodyid[contact.geom1]
            b2 = self.model.geom_bodyid[contact.geom2]

            # Map body index to segment index (heuristic: divide body range)
            for body_id in (b1, b2):
                seg_idx = self._body_to_segment(body_id)
                if seg_idx is not None:
                    # Compute contact force magnitude in normal direction
                    frame = contact.frame.reshape(3, 3)
                    normal = frame[:, 0]  # first column is contact normal
                    # efc_force gives constraint force magnitude
                    force_mag = abs(contact.efc_address)
                    if isinstance(force_mag, np.ndarray):
                        force_mag = float(force_mag.sum())
                    else:
                        # Use MuJoCo's contact force computation
                        try:
                            import mujoco
                            c_array = np.zeros(6)
                            mujoco.mj_contactForce(
                                self.model, self.data, ci, c_array
                            )
                            force_mag = float(np.linalg.norm(c_array[:3]))
                        except Exception:
                            force_mag = 0.0
                    seg_forces[seg_idx] += force_mag

        return seg_forces

    def _get_max_contact_force(self) -> float:
        """Return the single largest contact force magnitude across all contacts."""
        if self.data.ncon == 0:
            return 0.0

        max_force = 0.0
        try:
            import mujoco
            for ci in range(self.data.ncon):
                c_array = np.zeros(6)
                mujoco.mj_contactForce(self.model, self.data, ci, c_array)
                force_mag = float(np.linalg.norm(c_array[:3]))
                max_force = max(max_force, force_mag)
        except Exception:
            seg_forces = self._get_segment_contact_forces()
            max_force = float(np.max(seg_forces)) if len(seg_forces) else 0.0

        return max_force

    def _get_bend_angles(self) -> np.ndarray:
        """Compute per-segment bending angle from joint positions.

        For each segment the bending angle is approximated as the
        Euclidean norm of that segment's joint angles.
        """
        qpos = self.data.qpos[: self._n_joints]
        # Assume joints are grouped by segment
        joints_per_seg = max(1, self._n_joints // N_SEGMENTS)
        bends = np.zeros(N_SEGMENTS, dtype=np.float32)
        for i in range(N_SEGMENTS):
            start = i * joints_per_seg
            end = min(start + joints_per_seg, len(qpos))
            if start < len(qpos):
                bends[i] = float(np.linalg.norm(qpos[start:end]))
        return bends

    def _body_to_segment(self, body_id: int) -> Optional[int]:
        """Map a MuJoCo body index to a logical segment index [0, N_SEGMENTS).

        Uses a simple proportional mapping based on total body count.
        """
        n_bodies = self.model.nbody
        if n_bodies <= 1:
            return None
        # Bodies 0 is "world"; arm bodies start at 1
        arm_bodies = n_bodies - 1
        if arm_bodies <= 0:
            return None
        # Proportional mapping
        relative = (body_id - 1) / arm_bodies  # 0..1
        seg = int(relative * N_SEGMENTS)
        seg = min(seg, N_SEGMENTS - 1)
        return seg if body_id > 0 else None
