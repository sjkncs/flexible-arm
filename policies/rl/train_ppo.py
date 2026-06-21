#!/usr/bin/env python3
"""PPO training script for flexible-arm embodied AI environments.

Trains a Proximal Policy Optimization agent using stable-baselines3 on any of
the four flexible-arm environments (single-arm, dual-arm, anthropomorphic,
dexterous-hand).  Supports domain randomization, WandB logging, checkpoint
resumption, and standalone evaluation.

Usage examples
--------------
    # Train on the anthropomorphic arm
    python train_ppo.py --env AnthropomorphicArm-v0

    # Resume from checkpoint with WandB logging
    python train_ppo.py --env DualArm-v0 --resume checkpoints/rl_model_50000.zip --wandb

    # Evaluate a trained model for 20 episodes
    python train_ppo.py --env SingleArm-v0 --eval --resume models/final_model.zip --n-episodes 20
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import gymnasium as gym
import numpy as np

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("train_ppo")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
VALID_ENVS: list[str] = [
    "SingleArm-v0",
    "DualArm-v0",
    "AnthropomorphicArm-v0",
    "DexterousHand-v0",
]

DEFAULT_LOG_DIR = Path("logs/ppo")
DEFAULT_MODEL_DIR = Path("models/ppo")
DEFAULT_CHECKPOINT_DIR = Path("checkpoints/ppo")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for PPO training."""
    parser = argparse.ArgumentParser(
        description="Train a PPO agent on flexible-arm environments.",
    )
    # Environment
    parser.add_argument(
        "--env",
        type=str,
        default="SingleArm-v0",
        choices=VALID_ENVS,
        help="Gymnasium environment id (default: SingleArm-v0).",
    )
    parser.add_argument(
        "--n-envs",
        type=int,
        default=4,
        help="Number of parallel vectorized environments (default: 4).",
    )

    # PPO hyper-parameters
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--n-steps", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-epochs", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.0)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)

    # Training schedule
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=1_000_000,
        help="Total environment steps to train (default: 1 000 000).",
    )
    parser.add_argument(
        "--eval-freq",
        type=int,
        default=50_000,
        help="Evaluate every N environment steps (default: 50 000).",
    )
    parser.add_argument(
        "--n-eval-episodes",
        type=int,
        default=10,
        help="Number of episodes per evaluation (default: 10).",
    )
    parser.add_argument(
        "--save-freq",
        type=int,
        default=50_000,
        help="Checkpoint every N environment steps (default: 50 000).",
    )

    # Domain randomization
    parser.add_argument(
        "--domain-randomization",
        action="store_true",
        help="Wrap environments with domain randomization.",
    )

    # Logging / experiment tracking
    parser.add_argument(
        "--wandb",
        action="store_true",
        help="Enable Weights & Biases logging.",
    )
    parser.add_argument(
        "--wandb-project",
        type=str,
        default="flexible-arm-ppo",
        help="WandB project name.",
    )
    parser.add_argument(
        "--wandb-entity",
        type=str,
        default=None,
        help="WandB entity (user or team).",
    )
    parser.add_argument(
        "--tensorboard-log",
        type=str,
        default=str(DEFAULT_LOG_DIR),
        help="TensorBoard log directory.",
    )

    # Checkpoint / resume
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to a .zip checkpoint to resume training from.",
    )

    # Evaluation mode
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Run evaluation only (requires --resume).",
    )
    parser.add_argument(
        "--n-episodes",
        type=int,
        default=20,
        help="Number of evaluation episodes (default: 20).",
    )

    # Misc
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Torch device: auto, cpu, cuda, mps (default: auto).",
    )

    return parser.parse_args()


def make_env(
    env_id: str,
    rank: int,
    seed: int,
    domain_randomization: bool = False,
) -> Any:
    """Return a thunk that creates and seeds a single gym environment.

    Parameters
    ----------
    env_id : str
        Registered gymnasium environment id.
    rank : int
        Environment index used for seeding.
    seed : int
        Base random seed.
    domain_randomization : bool
        Whether to wrap the env with a domain-randomization wrapper.
    """

    def _init() -> gym.Env:
        env = gym.make(env_id)
        env.reset(seed=seed + rank)

        if domain_randomization:
            try:
                from utils.domain_randomization import DomainRandomizationWrapper

                env = DomainRandomizationWrapper(env)
                logger.info("Applied DomainRandomizationWrapper (rank=%d).", rank)
            except ImportError:
                logger.warning(
                    "DomainRandomizationWrapper not found -- skipping domain "
                    "randomization for rank=%d.",
                    rank,
                )
        return env

    return _init


def build_callbacks(
    args: argparse.Namespace,
    log_dir: Path,
    checkpoint_dir: Path,
) -> list:
    """Build the list of SB3 callbacks.

    Returns
    -------
    list
        Callbacks for evaluation, checkpointing, and TensorBoard.
    """
    from stable_baselines3.common.callbacks import (
        CheckpointCallback,
        EvalCallback,
    )

    callbacks: list = []

    # Evaluation callback
    eval_env = gym.make(args.env)
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(log_dir / "best"),
        log_path=str(log_dir / "eval_results"),
        eval_freq=max(args.eval_freq // args.n_envs, 1),
        n_eval_episodes=args.n_eval_episodes,
        deterministic=True,
        render=False,
    )
    callbacks.append(eval_callback)

    # Checkpoint callback
    checkpoint_callback = CheckpointCallback(
        save_freq=max(args.save_freq // args.n_envs, 1),
        save_path=str(checkpoint_dir),
        name_prefix="rl_model",
    )
    callbacks.append(checkpoint_callback)

    return callbacks


def train(args: argparse.Namespace) -> None:
    """Run the full PPO training loop."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    # Directories
    log_dir = Path(args.tensorboard_log)
    model_dir = DEFAULT_MODEL_DIR
    checkpoint_dir = DEFAULT_CHECKPOINT_DIR
    for d in (log_dir, model_dir, checkpoint_dir):
        d.mkdir(parents=True, exist_ok=True)

    logger.info("Environment: %s", args.env)
    logger.info("Total timesteps: %d", args.total_timesteps)
    logger.info("PPO config: lr=%s, n_steps=%d, batch=%d, epochs=%d",
                args.learning_rate, args.n_steps, args.batch_size, args.n_epochs)

    # Create vectorized training environment
    env_fns = [
        make_env(args.env, rank=i, seed=args.seed,
                 domain_randomization=args.domain_randomization)
        for i in range(args.n_envs)
    ]
    vec_env = DummyVecEnv(env_fns)
    vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    # Callbacks
    callbacks = build_callbacks(args, log_dir, checkpoint_dir)

    # WandB integration (optional)
    if args.wandb:
        try:
            from wandb.integration.sb3 import WandbCallback  # type: ignore[import-untyped]
            import wandb  # type: ignore[import-untyped]

            run = wandb.init(
                project=args.wandb_project,
                entity=args.wandb_entity,
                config=vars(args),
                sync_tensorboard=True,
                monitor_gym=True,
                save_code=True,
            )
            wandb_callback = WandbCallback(
                gradient_save_freq=1000,
                model_save_path=str(model_dir / "wandb_models"),
                verbose=2,
            )
            callbacks.append(wandb_callback)
            logger.info("WandB run initialised: %s", run.name)
        except ImportError:
            logger.warning("wandb package not found -- disabling WandB logging.")

    # Build or resume model
    ppo_kwargs: Dict[str, Any] = dict(
        learning_rate=args.learning_rate,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_range=args.clip_range,
        ent_coef=args.ent_coef,
        vf_coef=args.vf_coef,
        max_grad_norm=args.max_grad_norm,
        tensorboard_log=str(log_dir),
        device=args.device,
        verbose=1,
        seed=args.seed,
    )

    if args.resume is not None:
        logger.info("Resuming from checkpoint: %s", args.resume)
        model = PPO.load(args.resume, env=vec_env, **ppo_kwargs)
    else:
        model = PPO("MlpPolicy", vec_env, **ppo_kwargs)

    # ---- Training loop with progress logging ----
    logger.info("Starting PPO training ...")
    t_start = time.time()

    model.learn(
        total_timesteps=args.total_timesteps,
        callback=callbacks,
        progress_bar=True,
    )

    elapsed = time.time() - t_start
    logger.info("Training complete in %.1f seconds.", elapsed)

    # Save final model and normalisation stats
    final_model_path = model_dir / "final_model"
    model.save(str(final_model_path))
    vec_norm_path = model_dir / "vec_normalize.pkl"
    vec_env.save(str(vec_norm_path))
    logger.info("Saved final model to %s.zip", final_model_path)
    logger.info("Saved VecNormalize stats to %s", vec_norm_path)

    vec_env.close()


def evaluate(args: argparse.Namespace) -> None:
    """Evaluate a saved PPO model and print episode statistics."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    if args.resume is None:
        logger.error("Evaluation mode requires --resume <path_to_checkpoint>.")
        sys.exit(1)

    logger.info("Loading model from %s", args.resume)

    # Build a single eval env
    env = DummyVecEnv([make_env(args.env, rank=0, seed=args.seed)])
    vec_norm_path = DEFAULT_MODEL_DIR / "vec_normalize.pkl"
    if vec_norm_path.exists():
        env = VecNormalize.load(str(vec_norm_path), env)
        env.training = False
        env.norm_reward = False
        logger.info("Loaded VecNormalize stats from %s", vec_norm_path)
    else:
        env = VecNormalize(env, norm_obs=True, norm_reward=True)

    model = PPO.load(args.resume, env=env)

    # Run episodes
    rewards: list[float] = []
    successes: list[float] = []

    obs = env.reset()
    ep_reward = 0.0
    ep_count = 0

    while ep_count < args.n_episodes:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, infos = env.step(action)
        ep_reward += reward[0]

        if done[0]:
            ep_count += 1
            rewards.append(ep_reward)
            success = float(infos[0].get("is_success", False))
            successes.append(success)
            logger.info(
                "Episode %d/%d | reward=%.2f | success=%s",
                ep_count, args.n_episodes, ep_reward, bool(success),
            )
            obs = env.reset()
            ep_reward = 0.0

    mean_r = float(np.mean(rewards))
    std_r = float(np.std(rewards))
    success_rate = float(np.mean(successes))
    logger.info(
        "Evaluation complete (%d episodes): mean_reward=%.2f (+/- %.2f), "
        "success_rate=%.1f%%",
        args.n_episodes, mean_r, std_r, success_rate * 100,
    )

    env.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Entry point."""
    args = parse_args()

    if args.eval:
        evaluate(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
