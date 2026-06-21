"""Base environment class for flexible robot arm MuJoCo simulations.

Provides the common infrastructure shared by all four arm variants:
  - MuJoCo model loading and simulation stepping
  - Target randomisation and distance-based reward shaping
  - Observation / action space definitions
  - Rendering support (human viewer and offscreen RGB)
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

import gymnasium
import numpy as np
from gymnasium import spaces

try:
    import mujoco
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "mujoco is required.  Install it with:  pip install mujoco"
    ) from exc


class FlexibleArmBaseEnv(gymnasium.Env):
    """Abstract base class for flexible-arm MuJoCo environments.

    Subclasses must, at minimum, override:
      * ``_extra_obs_dims``  -- number of additional observation floats
      * ``_action_dim``      -- dimensionality of the action vector
      * ``_get_ee_pos()``    -- end-effector Cartesian position
      * (optionally) ``_compute_reward()`` to customise the reward signal

    Parameters
    ----------
    xml_path : str
        Absolute or relative path to the MuJoCo MJCF/XML model file.
    n_substeps : int
        Number of physics sub-steps executed per ``step()`` call.
    render_mode : str | None
        ``"human"`` for an on-screen viewer, ``"rgb_array"`` for offscreen
        rendering, or ``None`` to skip rendering entirely.
    reward_type : str
        ``"dense"`` (default) or ``"sparse"``.  Sparse rewards are only
        emitted on success / failure; dense rewards scale with distance.
    target_range : float
        Half-width of the uniform box from which target positions are sampled.
    distance_threshold : float
        End-effector distance below which the task is considered successful.
    camera_id : int | str
        MuJoCo camera name or integer index used for ``rgb_array`` rendering.
    """

    metadata: Dict[str, Any] = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 20,
    }

    # ------------------------------------------------------------------ #
    # Construction / teardown                                             #
    # ------------------------------------------------------------------ #

    def __init__(
        self,
        xml_path: str,
        n_substeps: int = 20,
        render_mode: Optional[str] = None,
        reward_type: str = "dense",
        target_range: float = 0.3,
        distance_threshold: float = 0.05,
        camera_id: int | str = -1,
    ) -> None:
        assert render_mode is None or render_mode in self.metadata["render_modes"], (
            f"Unsupported render_mode '{render_mode}'. "
            f"Choose from {self.metadata['render_modes']}."
        )
        self.render_mode = render_mode
        self.reward_type = reward_type
        self.target_range = target_range
        self.distance_threshold = distance_threshold
        self.n_substeps = n_substeps
        self.camera_id = camera_id

        # ---- MuJoCo model -------------------------------------------------
        if not os.path.isfile(xml_path):
            raise FileNotFoundError(f"MuJoCo model not found: {xml_path}")
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.model.opt.timestep = 0.002  # 2 ms base step
        self.data = mujoco.MjData(self.model)

        # ---- Renderer (created lazily) ------------------------------------
        self._renderer: Optional[mujoco.Renderer] = None
        self._viewer = None  # for "human" mode (glfw window)

        # ---- Episode state ------------------------------------------------
        self.target_pos: np.ndarray = np.zeros(3)
        self.object_pos: np.ndarray = np.zeros(3)
        self._step_counter: int = 0

        # ---- Spaces -------------------------------------------------------
        self.observation_space = self._build_observation_space()
        self.action_space = self._build_action_space()

    def close(self) -> None:
        """Release rendering resources."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None

    # ------------------------------------------------------------------ #
    # Spaces                                                              #
    # ------------------------------------------------------------------ #

    @property
    def _n_joints(self) -> int:
        """Number of scalar DoFs (hinge / slide) in the model."""
        return self.model.nv

    @property
    def _extra_obs_dims(self) -> int:
        """Override in subclass to add custom observation fields."""
        return 0

    @property
    def _action_dim(self) -> int:
        """Override in subclass if action dim differs from model nv."""
        return self.model.nu if self.model.nu > 0 else self.model.nv

    def _build_observation_space(self) -> spaces.Box:
        """Construct the observation Box.

        Layout (all concatenated into a flat vector):
          [joint_pos (nv)] [joint_vel (nv)] [ee_pos (3)] [target_pos (3)]
          [object_pos (3)] [extra (_extra_obs_dims)]
        """
        dim = self._n_joints * 2 + 3 + 3 + 3 + self._extra_obs_dims
        low = -np.inf * np.ones(dim, dtype=np.float32)
        high = np.inf * np.ones(dim, dtype=np.float32)
        return spaces.Box(low=low, high=high, dtype=np.float32)

    def _build_action_space(self) -> spaces.Box:
        """Normalised action space in [-1, 1]."""
        dim = self._action_dim
        return spaces.Box(
            low=-np.ones(dim, dtype=np.float32),
            high=np.ones(dim, dtype=np.float32),
            dtype=np.float32,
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
        super().reset(seed=seed)

        # Reset physics state to home configuration
        mujoco.mj_resetData(self.model, self.data)

        # Small random perturbation around home joint positions
        home_qpos = self.data.qpos.copy()
        noise_scale = 0.02
        home_qpos[: self._n_joints] += self.np_random.uniform(
            -noise_scale, noise_scale, size=self._n_joints
        )
        self.data.qpos[: len(home_qpos)] = home_qpos
        self.data.qvel[:] = 0.0

        mujoco.mj_forward(self.model, self.data)

        # Randomise target
        self._set_target()

        # Reset object position (if the model has a free joint named "object")
        self._reset_object()

        self._step_counter = 0

        obs = self._get_obs()
        info = self._build_info()
        return obs, info

    # ------------------------------------------------------------------ #
    # Step                                                                #
    # ------------------------------------------------------------------ #

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        action = np.asarray(action, dtype=np.float32).flatten()

        # Clip to action space bounds
        action = np.clip(action, self.action_space.low, self.action_space.high)

        # Map normalised [-1, 1] action to actuator ctrl range
        ctrl = self._action_to_ctrl(action)
        self.data.ctrl[: len(ctrl)] = ctrl

        # Step physics for n_substeps
        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)

        self._step_counter += 1

        obs = self._get_obs()
        reward = self._compute_reward()
        terminated = self._is_success()
        truncated = False  # handled by TimeLimit wrapper (max_episode_steps)
        info = self._build_info()

        if self.render_mode == "human":
            self._render_human()

        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------ #
    # Observation                                                         #
    # ------------------------------------------------------------------ #

    def _get_obs(self) -> np.ndarray:
        """Return the flat observation vector.

        Override ``_get_extra_obs()`` in subclasses to append custom fields.
        """
        joint_pos = self.data.qpos[: self._n_joints].copy().astype(np.float32)
        joint_vel = self.data.qvel[: self._n_joints].copy().astype(np.float32)
        ee_pos = self._get_ee_pos().astype(np.float32)
        target = self.target_pos.astype(np.float32)
        obj = self.object_pos.astype(np.float32)

        parts = [joint_pos, joint_vel, ee_pos, target, obj]

        extra = self._get_extra_obs()
        if extra is not None and len(extra) > 0:
            parts.append(extra.astype(np.float32))

        return np.concatenate(parts).astype(np.float32)

    def _get_extra_obs(self) -> Optional[np.ndarray]:
        """Override in subclass to return additional observation entries."""
        return None

    # ------------------------------------------------------------------ #
    # Reward                                                              #
    # ------------------------------------------------------------------ #

    def _compute_reward(self) -> float:
        """Default reward: distance-based + success bonus.

        Subclasses may override to add grasp bonuses, smoothness penalties,
        coordination terms, force penalties, etc.
        """
        ee = self._get_ee_pos()
        dist = np.linalg.norm(ee - self.target_pos)

        # Distance component
        if self.reward_type == "sparse":
            reward = float(self._is_success())
        else:
            reward = -dist  # dense: negative distance

        # Success bonus
        if self._is_success():
            reward += 50.0

        return float(reward)

    # ------------------------------------------------------------------ #
    # Helpers                                                             #
    # ------------------------------------------------------------------ #

    def _get_ee_pos(self) -> np.ndarray:
        """Return the end-effector Cartesian position.

        The default implementation looks for a site or body named
        ``"ee"`` / ``"end_effector"`` / ``"gripper_site"``.  Override in
        subclasses for more specific logic.
        """
        for name in ("ee", "end_effector", "gripper_site", "EE"):
            try:
                site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, name)
                if site_id >= 0:
                    return self.data.site_xpos[site_id].copy()
            except Exception:
                pass

            try:
                body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
                if body_id >= 0:
                    return self.data.xpos[body_id].copy()
            except Exception:
                pass

        # Fallback: last body in the kinematic tree
        return self.data.xpos[-1].copy()

    def _set_target(self) -> None:
        """Sample a new random target position within the workspace."""
        center = np.array([0.45, 0.0, 0.40])  # typical tabletop workspace centre
        self.target_pos = center + self.np_random.uniform(
            -self.target_range, self.target_range, size=3
        )
        # Clamp target above table surface
        self.target_pos[2] = np.clip(self.target_pos[2], 0.02, 0.80)

        # If the model has a "target" site/body, move it for visualisation
        for name in ("target", "target_site", "goal"):
            try:
                sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, name)
                if sid >= 0:
                    self.data.site_xpos[sid] = self.target_pos
                    break
            except Exception:
                pass

    def _reset_object(self) -> None:
        """Place the manipulated object at a random position near the arm."""
        # Look for a free joint named "object" or similar
        for name in ("object:joint", "object_free", "obj_joint", "object"):
            jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jnt_id >= 0:
                jnt_type = self.model.jnt_type[jnt_id]
                if jnt_type == mujoco.mjtJoint.mjJNT_FREE:  # free joint (7 DoF)
                    adr = self.model.jnt_qposadr[jnt_id]
                    obj_xyz = np.array([0.45, 0.0, 0.05]) + self.np_random.uniform(
                        -0.15, 0.15, size=3
                    )
                    obj_xyz[2] = np.clip(obj_xyz[2], 0.02, 0.30)
                    self.data.qpos[adr: adr + 3] = obj_xyz
                    self.data.qpos[adr + 3: adr + 7] = [1, 0, 0, 0]  # quaternion
                    self.object_pos = obj_xyz.copy()
                    return

        # If no free-joint object found, store a virtual position
        self.object_pos = np.array([0.45, 0.0, 0.05]) + self.np_random.uniform(
            -0.10, 0.10, size=3
        )
        self.object_pos[2] = max(self.object_pos[2], 0.02)

    def _is_success(self) -> bool:
        """Check whether the end-effector has reached the target."""
        ee = self._get_ee_pos()
        return bool(np.linalg.norm(ee - self.target_pos) < self.distance_threshold)

    def _action_to_ctrl(self, action: np.ndarray) -> np.ndarray:
        """Map normalised [-1, 1] action to MuJoCo actuator ctrl range.

        Respects ``ctrlrange`` defined in the MJCF model.  Actuators with
        unbounded ctrl range receive the raw action value.
        """
        n_act = self.model.nu
        if n_act == 0:
            # No actuators -- apply as qfrc (generalised force)
            n = min(len(action), self.model.nv)
            ctrl = np.zeros(self.model.nv)
            ctrl[:n] = action[:n] * 1.0  # scale factor
            return ctrl

        ctrl = np.zeros(n_act)
        for i in range(min(len(action), n_act)):
            lo, hi = self.model.actuator_ctrlrange[i]
            if np.isfinite(lo) and np.isfinite(hi):
                mid = 0.5 * (lo + hi)
                half = 0.5 * (hi - lo)
                ctrl[i] = mid + action[i] * half
            else:
                ctrl[i] = action[i]
        return ctrl

    def _build_info(self) -> Dict[str, Any]:
        """Construct the standard info dict returned every step."""
        ee = self._get_ee_pos()
        dist = float(np.linalg.norm(ee - self.target_pos))
        return {
            "is_success": self._is_success(),
            "distance_to_target": dist,
            "grasp_success": False,  # subclasses override where relevant
            "step": self._step_counter,
        }

    # ------------------------------------------------------------------ #
    # Rendering                                                           #
    # ------------------------------------------------------------------ #

    def render(self) -> Optional[np.ndarray]:
        """Render the current scene.

        Returns an RGB ``numpy`` array when ``render_mode == "rgb_array"``;
        returns ``None`` for ``"human"`` mode (the viewer handles display).
        """
        if self.render_mode == "rgb_array":
            return self._render_rgb()
        elif self.render_mode == "human":
            self._render_human()
        return None

    def _ensure_renderer(self) -> mujoco.Renderer:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=480, width=640)
        return self._renderer

    def _render_rgb(self) -> np.ndarray:
        renderer = self._ensure_renderer()
        renderer.update_scene(self.data, camera=self.camera_id)
        return renderer.render()

    def _render_human(self) -> None:
        """Display an interactive viewer window (requires GLFW)."""
        try:
            import glfw  # noqa: F401
        except ImportError:
            return  # silently skip if glfw unavailable

        if self._viewer is None:
            from mujoco import viewer as mj_viewer

            self._viewer = mj_viewer.launch_passive(self.model, self.data)
        self._viewer.sync()
