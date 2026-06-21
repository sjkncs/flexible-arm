"""Domain Randomization for Sim-to-Real Transfer."""
import numpy as np
import mujoco


class DomainRandomizer:
    """Randomize physical and visual parameters each episode."""

    def __init__(self, randomization_config: dict):
        """
        randomization_config example:
        {
            'joint_damping': (0.01, 0.5),
            'joint_friction': (0.01, 0.2),
            'object_mass': (0.05, 0.5),
            'object_friction': (0.3, 1.5),
            'light_intensity': (0.3, 1.5),
            'camera_position_noise': 0.02,  # meters
            'camera_rotation_noise': 2.0,    # degrees
            'background_color': ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
        }
        """
        self.config = randomization_config

    def randomize(self, model: mujoco.MjModel, data: mujoco.MjData, rng: np.random.Generator = None):
        """Apply randomization to model parameters."""
        if rng is None:
            rng = np.random.default_rng()

        # Randomize joint damping
        if 'joint_damping' in self.config:
            lo, hi = self.config['joint_damping']
            for i in range(model.njnt):
                model.dof_damping[i] = rng.uniform(lo, hi)

        # Randomize joint friction
        if 'joint_friction' in self.config:
            lo, hi = self.config['joint_friction']
            for i in range(model.njnt):
                model.dof_frictionloss[i] = rng.uniform(lo, hi)

        # Randomize object mass
        if 'object_mass' in self.config:
            lo, hi = self.config['object_mass']
            # Find objects by name pattern
            for i in range(model.nbody):
                name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
                if name and ('object' in name or 'cube' in name or 'target' in name):
                    model.body_mass[i] = rng.uniform(lo, hi)

        # Randomize geom friction
        if 'object_friction' in self.config:
            lo, hi = self.config['object_friction']
            for i in range(model.ngeom):
                name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i)
                if name and ('object' in name or 'cube' in name):
                    model.geom_friction[i] = [rng.uniform(lo, hi), 0.005, 0.0001]

        # Randomize lighting
        if 'light_intensity' in self.config:
            lo, hi = self.config['light_intensity']
            for i in range(model.nlight):
                scale = rng.uniform(lo, hi)
                model.light_diffuse[i] *= scale
                model.light_specular[i] *= scale

        # Randomize camera position
        if 'camera_position_noise' in self.config:
            noise = self.config['camera_position_noise']
            for i in range(model.ncam):
                model.cam_pos[i] += rng.uniform(-noise, noise, 3)

        # Randomize background color
        if 'background_color' in self.config:
            lo, hi = self.config['background_color']
            for i in range(model.ngeom):
                name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i)
                if name and ('floor' in name or 'table' in name):
                    model.geom_rgba[i, :3] = rng.uniform(lo[0] if isinstance(lo, tuple) else lo,
                                                          hi[0] if isinstance(hi, tuple) else hi, 3)

        mujoco.mj_forward(model, data)


# Preset randomization configs for different difficulty levels
EASY_RANDOMIZATION = {
    'joint_damping': (0.05, 0.2),
    'object_mass': (0.08, 0.2),
    'light_intensity': (0.6, 1.2),
    'camera_position_noise': 0.005,
}

MEDIUM_RANDOMIZATION = {
    'joint_damping': (0.01, 0.5),
    'joint_friction': (0.01, 0.1),
    'object_mass': (0.05, 0.5),
    'object_friction': (0.3, 1.5),
    'light_intensity': (0.3, 1.5),
    'camera_position_noise': 0.02,
    'camera_rotation_noise': 2.0,
}

HARD_RANDOMIZATION = {
    'joint_damping': (0.005, 1.0),
    'joint_friction': (0.005, 0.3),
    'object_mass': (0.02, 1.0),
    'object_friction': (0.1, 2.0),
    'light_intensity': (0.1, 2.0),
    'camera_position_noise': 0.05,
    'camera_rotation_noise': 5.0,
    'background_color': ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
}
