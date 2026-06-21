#!/usr/bin/env python3
"""SAC training script for flexible-arm embodied AI environments.

Trains a Soft Actor-Critic agent using stable-baselines3 with a Hindsight
Experience Replay (HER) buffer for goal-conditioned learning.  Supports all
four flexible-arm environments, domain randomization, WandB logging,
checkpoint resumption, and standalone evaluation.

Usage examples
--------------
    python train_sac.py --env DexterousHand-v0

    python train_sac.py --env DualArm-v0 --resume checkpoints/rl_model_100000.zip --wandb

    python train_sac.py --env SingleArm-v0 --eval --resume models/final_model.zip --n-episodes 20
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
logger = logging.getLogger("train_sac")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
VALID_ENVS: list[str] = [
    "SingleArm-v0",
    "DualArm-v0",
    "AnthropomorphicArm-v0",
    "DexterousHand-v0",
]

DEFAULT_LOG_DIR = Path("logs/sac")
DEFAULT_MODEL_DIR = Path("models/sac")
DEFAULT_CHECKPOINT_DIR = Path("checkpoints/sac")


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for SAC training."""
    parser = argparse.ArgumentParser(
        description="Train a SAC agent on flexible-arm environments.",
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
        default=1,
        help="Number of parallel environments for data collection (default: 1). "
             "SAC with HER typically uses a single env with off-policy replay.",
    )

    # SAC hyper-parameters
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--buffer-size", type=int, default=1_000_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument(
        "--ent-coef",
        type=str,
        default="auto",
        help="Entropy coefficient; 'auto' for automatic tuning (default: auto).",
    )
    parser.add_argument(
        "--target-entropy",
        type=str,
        default="auto",
        help="Target entropy for auto-tuning; 'auto' uses -dim(A) (default: auto).",
    )
    parser.add_argument(
        "--learning-starts",
        type=int,
        default=10_000,
        help="Steps before gradient updates begin (default: 10 000).",
    )
    parser.add_argument(
        "--train-freq",
        type=int,
        default=1,
        help="Update model every N env steps (default: 1).",
    )
    parser.add_argument(
        "--gradient-steps",
        type=int,
        default=1,
        help="Number of gradient steps per training update (default: 1).",
    )

    # HER
    parser.add_argument(
        "--use-her",
        action="store_true",
        default=True,
        help="Use Hindsight Experience Replay buffer (default: True).",
    )
    parser.add_argument(
        "--n-sample-goals",
        type=int,
        default=4,
        help="Number of HER goals to sample per transition (default: 4).",
    )
    parser.add_argument(
        "--her-strategy",
        type=str,
        default="future",
        choices=["future", "final", "episode", "random"],
        help="HER goal-selection strategy (default: future).",
    )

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
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", type=str, default="flexible-arm-sac")
    parser.add_argument("--wandb-entity", type=str, default=None)
    parser.add_argument(
        "--tensorboard-log",
        type=str,
        default=str(DEFAULT_LOG_DIR),
    )

    # Checkpoint / resume
    parser.add_argument("--resume", type=str, default=None)

    # Evaluation mode
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--n-episodes", type=int, default=20)

    # Misc
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_env(
    env_id: str,
    rank: int,
    seed: int,
    domain_randomization: bool = False,
) -> Any:
    """Return a callable that creates and seeds a single gym environment.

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
    """Build the list of SB3 callbacks for evaluation and checkpointing.

    Returns
    -------
    list
        Callbacks for evaluation, checkpointing, and progress monitoring.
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
        eval_freq=max(args.eval_freq, 1),
        n_eval_episodes=args.n_eval_episodes,
        deterministic=True,
        render=False,
    )
    callbacks.append(eval_callback)

    # Checkpoint callback
    checkpoint_callback = CheckpointCallback(
        save_freq=max(args.save_freq, 1),
        save_path=str(checkpoint_dir),
        name_prefix="rl_model",
    )
    callbacks.append(checkpoint_callback)

    return callbacks


def _try_parse_float(value: str) -> float | str:
    """Attempt to parse *value* as float; return original string on failure."""
    try:
        return float(value)
    except ValueError:
        return value


def train(args: argparse.Namespace) -> None:
    """Run the full SAC training loop with optional HER buffer."""
    from stable_baselines3 import SAC
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from stable_baselines3.her import HerReplayBuffer

    # Directories
    log_dir = Path(args.tensorboard_log)
    model_dir = DEFAULT_MODEL_DIR
    checkpoint_dir = DEFAULT_CHECKPOINT_DIR
    for d in (log_dir, model_dir, checkpoint_dir):
        d.mkdir(parents=True, exist_ok=True)

    logger.info("Environment: %s", args.env)
    logger.info("Total timesteps: %d", args.total_timesteps)
    logger.info(
        "SAC config: lr=%s, buffer=%d, batch=%d, tau=%.4f, ent_coef=%s",
        args.learning_rate, args.buffer_size, args.batch_size,
        args.tau, args.ent_coef,
    )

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

    # Resolve entropy coefficient
    ent_coef: float | str = _try_parse_float(args.ent_coef)
    target_entropy: float | str = _try_parse_float(args.target_entropy)

    # Build SAC kwargs
    sac_kwargs: Dict[str, Any] = dict(
        learning_rate=args.learning_rate,
        buffer_size=args.buffer_size,
        batch_size=args.batch_size,
        tau=args.tau,
        gamma=args.gamma,
        ent_coef=ent_coef,
        target_entropy=target_entropy,
        learning_starts=args.learning_starts,
        train_freq=args.train_freq,
        gradient_steps=args.gradient_steps,
        tensorboard_log=str(log_dir),
        device=args.device,
        verbose=1,
        seed=args.seed,
    )

    # HER replay buffer configuration
    if args.use_her:
        logger.info(
            "Using HerReplayBuffer: strategy=%s, n_sample_goals=%d",
            args.her_strategy, args.n_sample_goals,
        )
        sac_kwargs["replay_buffer_class"] = HerReplayBuffer
        sac_kwargs["replay_buffer_kwargs"] = dict(
            n_sampled_goal=args.n_sample_goals,
            goal_selection_strategy=args.her_strategy,
        )

    # Build or resume model
    if args.resume is not None:
        logger.info("Resuming from checkpoint: %s", args.resume)
        model = SAC.load(args.resume, env=vec_env, **sac_kwargs)
    else:
        model = SAC("MlpPolicy", vec_env, **sac_kwargs)

    # ---- Training loop with progress logging ----
    logger.info("Starting SAC training ...")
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
    """Evaluate a saved SAC model and print episode statistics."""
    from stable_baselines3 import SAC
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

    model = SAC.load(args.resume, env=env)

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
