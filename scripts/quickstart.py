#!/usr/bin/env python3
"""Quick-start script for the flexible-arm embodied AI project.

Installs required packages, trains a PPO agent on the anthropomorphic arm
environment for 10 000 steps, renders one episode, and saves the result as
an animated GIF.
"""
import subprocess
import sys
import os


# ---------------------------------------------------------------------------
# 0. Dependency installation
# ---------------------------------------------------------------------------

REQUIRED_PACKAGES = [
    "mujoco",
    "gymnasium",
    "stable-baselines3[extra]",
    "imageio",
    "numpy",
    "matplotlib",
    "Pillow",
]


def install_dependencies():
    """Install missing Python packages via pip."""
    print("=" * 60)
    print("  Step 1 / 3 : Installing dependencies")
    print("=" * 60)
    for pkg in REQUIRED_PACKAGES:
        print(f"  -> pip install {pkg}")
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "--quiet"] + REQUIRED_PACKAGES
    )
    print("  [OK] All dependencies installed.\n")


# ---------------------------------------------------------------------------
# 1. Training
# ---------------------------------------------------------------------------

def train_agent(total_timesteps: int = 10_000):
    """Train a PPO agent on the anthropomorphic arm environment.

    Returns the trained model.
    """
    print("=" * 60)
    print("  Step 2 / 3 : Training PPO agent")
    print("=" * 60)

    import gymnasium as gym
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env

    # Add project root to sys.path so envs can be registered
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    # Try to register and use our custom environments
    env_id = "AnthropomorphicArm-v0"
    try:
        import envs as _  # noqa: F401 — triggers gymnasium.register()
        env = gym.make(env_id, render_mode="rgb_array")
        env.close()
        print(f"  Using registered env: {env_id}")
    except Exception as e:
        # Fallback: use the built-in MuJoCo Reacher
        env_id = "Reacher-v5"
        print(f"  Env not available ({type(e).__name__}) -- falling back to: {env_id}")

    vec_env = make_vec_env(env_id, n_envs=1, env_kwargs={"render_mode": "rgb_array"})

    model = PPO(
        "MlpPolicy",
        vec_env,
        n_steps=2048,
        batch_size=64,
        learning_rate=3e-4,
        verbose=1,
    )

    print(f"  Training for {total_timesteps:,} steps ...")
    model.learn(total_timesteps=total_timesteps)
    print("  [OK] Training complete.\n")

    return model, vec_env


# ---------------------------------------------------------------------------
# 2. Rendering
# ---------------------------------------------------------------------------

def render_and_save_gif(model, env, save_path: str = "quickstart_demo.gif",
                        n_steps: int = 500, fps: int = 30):
    """Run one episode with the trained model and save a GIF."""
    print("=" * 60)
    print("  Step 3 / 3 : Rendering demo episode")
    print("=" * 60)

    import imageio
    import numpy as np

    obs = env.reset()
    frames = []

    for step in range(n_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, rewards, dones, infos = env.step(action)

        frame = env.render()
        if frame is not None:
            # VecEnv render may return array of frames
            if isinstance(frame, np.ndarray) and frame.ndim == 4:
                frames.append(frame[0].astype(np.uint8))
            elif isinstance(frame, np.ndarray) and frame.ndim == 3:
                frames.append(frame.astype(np.uint8))

        if dones[0]:
            obs = env.reset()

    if not frames:
        print("  [WARN] No frames captured -- cannot create GIF.")
        return None

    duration = 1.0 / fps
    imageio.mimsave(save_path, frames, fps=fps)
    print(f"  [OK] GIF saved to: {save_path}  ({len(frames)} frames)\n")
    return save_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print()
    print("*" * 60)
    print("  Flexible-Arm Embodied AI -- Quick-Start Demo")
    print("*" * 60)
    print()

    install_dependencies()

    model, env = train_agent(total_timesteps=10_000)

    gif_path = os.path.join(os.path.dirname(__file__) or ".", "quickstart_demo.gif")
    render_and_save_gif(model, env, save_path=gif_path)

    env.close()

    print("=" * 60)
    print("  Done!  Here is what you can try next:")
    print("=" * 60)
    print()
    print("  1. Train longer:")
    print("       python scripts/quickstart.py --timesteps 500000")
    print()
    print("  2. Try a different algorithm (SAC, TD3):")
    print("       from stable_baselines3 import SAC")
    print("       model = SAC('MlpPolicy', env, verbose=1)")
    print()
    print("  3. Use domain randomization for sim-to-real transfer:")
    print("       from utils.domain_randomization import (")
    print("           DomainRandomizer, MEDIUM_RANDOMIZATION)")
    print()
    print("  4. Run system identification against real robot data:")
    print("       from utils.system_identification import SystemIdentifier")
    print()
    print("  5. Explore scenario configs:")
    print("       cat scenarios/worker/config.yaml")
    print("       cat scenarios/researcher/config.yaml")
    print("       cat scenarios/doctor/config.yaml")
    print()
    print("  Happy experimenting!")
    print()


if __name__ == "__main__":
    main()
