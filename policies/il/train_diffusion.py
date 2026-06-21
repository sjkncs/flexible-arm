#!/usr/bin/env python3
"""Diffusion Policy training script for flexible-arm embodied AI environments.

Implements a simplified but runnable Diffusion Policy with a 1-D UNet backbone,
DDPM noise scheduler, and observation conditioning.  Generates synthetic
demonstrations via a scripted move-to-target heuristic, trains the denoising
network, and evaluates the learned policy by rollout.

The data format is compatible with LeRobot Hub datasets.

Usage examples
--------------
    python train_diffusion.py --env AnthropomorphicArm-v0

    python train_diffusion.py --env DualArm-v0 --epochs 200 --lr 5e-5

    python train_diffusion.py --env SingleArm-v0 --eval-only --model-path models/diffusion/final.pt
"""

from __future__ import annotations

import argparse
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("train_diffusion")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
VALID_ENVS: list[str] = [
    "SingleArm-v0",
    "DualArm-v0",
    "AnthropomorphicArm-v0",
    "DexterousHand-v0",
]

DEFAULT_MODEL_DIR = Path("models/diffusion")
DEFAULT_DATA_DIR = Path("data/demonstrations")


# ===================================================================== #
#  DDPM Noise Scheduler                                                  #
# ===================================================================== #

class DDPMScheduler:
    """Minimal DDPM noise scheduler for diffusion policy training.

    Parameters
    ----------
    num_train_timesteps : int
        Number of diffusion steps during training.
    beta_start : float
        Starting value of the linear beta schedule.
    beta_end : float
        Ending value of the linear beta schedule.
    """

    def __init__(
        self,
        num_train_timesteps: int = 100,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
    ) -> None:
        self.num_train_timesteps = num_train_timesteps
        betas = torch.linspace(beta_start, beta_end, num_train_timesteps)
        alphas = 1.0 - betas
        self.alphas_cumprod = torch.cumprod(alphas, dim=0)

    def add_noise(
        self,
        x: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        """Add noise to *x* at the given *timesteps*.

        Parameters
        ----------
        x : torch.Tensor
            Clean data of shape ``(B, ...)``.
        noise : torch.Tensor
            Gaussian noise of the same shape as *x*.
        timesteps : torch.Tensor
            Integer timestep indices of shape ``(B,)``.

        Returns
        -------
        torch.Tensor
            Noisy data.
        """
        sqrt_alpha = self.alphas_cumprod[timesteps].sqrt()
        sqrt_one_minus_alpha = (1.0 - self.alphas_cumprod[timesteps]).sqrt()
        # Reshape for broadcasting
        while sqrt_alpha.ndim < x.ndim:
            sqrt_alpha = sqrt_alpha.unsqueeze(-1)
            sqrt_one_minus_alpha = sqrt_one_minus_alpha.unsqueeze(-1)
        return sqrt_alpha * x + sqrt_one_minus_alpha * noise

    def step(
        self,
        model_output: torch.Tensor,
        timestep: int,
        sample: torch.Tensor,
    ) -> torch.Tensor:
        """Single reverse diffusion step.

        Parameters
        ----------
        model_output : torch.Tensor
            Predicted noise from the denoising network.
        timestep : int
            Current diffusion timestep (counting down).
        sample : torch.Tensor
            Current noisy sample.

        Returns
        -------
        torch.Tensor
            Denoised sample at ``timestep - 1``.
        """
        t = timestep
        alpha_bar = self.alphas_cumprod[t]
        alpha_bar_prev = self.alphas_cumprod[t - 1] if t > 0 else torch.tensor(1.0)
        beta = 1.0 - alpha_bar / alpha_bar_prev if t > 0 else 1.0 - alpha_bar

        # Predicted x0 from noise prediction parameterisation
        pred_x0 = (sample - (1.0 - alpha_bar).sqrt() * model_output) / alpha_bar.sqrt()
        pred_x0 = pred_x0.clamp(-1.0, 1.0)

        # Mean of q(x_{t-1} | x_t, x_0)
        coeff1 = (alpha_bar_prev.sqrt() * beta) / (1.0 - alpha_bar)
        coeff2 = ((1.0 - alpha_bar_prev) * (1.0 - beta).sqrt()) / (1.0 - alpha_bar)
        mean = coeff1 * pred_x0 + coeff2 * sample

        if t > 0:
            noise = torch.randn_like(sample)
            variance = beta * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar)
            sample = mean + variance.sqrt() * noise
        else:
            sample = mean

        return sample


# ===================================================================== #
#  UNet 1-D Backbone                                                     #
# ===================================================================== #

class SinusoidalTimestepEmbedding(nn.Module):
    """Sinusoidal positional encoding for the diffusion timestep."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ResidualBlock1D(nn.Module):
    """1-D residual block with optional timestep conditioning."""

    def __init__(self, channels: int, cond_dim: int | None = None) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv1 = nn.Conv1d(channels, channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv1d(channels, channels, 3, padding=1)
        self.act = nn.SiLU()

        self.cond_proj: nn.Module | None = None
        if cond_dim is not None:
            self.cond_proj = nn.Linear(cond_dim, channels)

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        if cond is not None and self.cond_proj is not None:
            h = h + self.cond_proj(cond).unsqueeze(-1)
        h = self.act(self.norm2(self.conv2(h)))
        return x + h


class UNet1D(nn.Module):
    """Simplified 1-D UNet for action sequence denoising.

    The network operates on sequences of shape ``(B, action_dim, T)`` and
    conditions on a flat observation embedding injected via FiLM-style
    additive projections in each residual block.

    Parameters
    ----------
    action_dim : int
        Dimensionality of the action space.
    obs_dim : int
        Dimensionality of the (flat) observation.
    hidden_dim : int
        Width of the intermediate feature channels.
    num_timesteps : int
        Total number of diffusion timesteps (for sinusoidal embedding).
    """

    def __init__(
        self,
        action_dim: int = 7,
        obs_dim: int = 20,
        hidden_dim: int = 128,
        num_timesteps: int = 100,
    ) -> None:
        super().__init__()
        self.action_dim = action_dim

        # Timestep embedding
        self.time_embed = nn.Sequential(
            SinusoidalTimestepEmbedding(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )

        # Observation projection
        self.obs_proj = nn.Linear(obs_dim, hidden_dim)

        # Encoder
        self.down1 = nn.Conv1d(action_dim, hidden_dim, 3, padding=1)
        self.res_down1 = ResidualBlock1D(hidden_dim, cond_dim=hidden_dim)
        self.down2 = nn.Conv1d(hidden_dim, hidden_dim * 2, 3, stride=2, padding=1)
        self.res_down2 = ResidualBlock1D(hidden_dim * 2, cond_dim=hidden_dim)

        # Bottleneck
        self.mid = ResidualBlock1D(hidden_dim * 2, cond_dim=hidden_dim)

        # Decoder
        self.up1 = nn.ConvTranspose1d(hidden_dim * 2, hidden_dim, 4, stride=2, padding=1)
        self.res_up1 = ResidualBlock1D(hidden_dim, cond_dim=hidden_dim)
        self.out_conv = nn.Conv1d(hidden_dim, action_dim, 3, padding=1)

    def forward(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        obs: torch.Tensor,
    ) -> torch.Tensor:
        """Predict noise given noisy action sequence, timestep, and observation.

        Parameters
        ----------
        x : torch.Tensor
            Noisy action sequence ``(B, action_dim, T)``.
        timestep : torch.Tensor
            Diffusion timestep indices ``(B,)``.
        obs : torch.Tensor
            Observation conditioning ``(B, obs_dim)``.

        Returns
        -------
        torch.Tensor
            Predicted noise ``(B, action_dim, T)``.
        """
        t_emb = self.time_embed(timestep)  # (B, hidden)
        o_emb = self.obs_proj(obs)  # (B, hidden)
        cond = t_emb + o_emb  # (B, hidden)

        # Encoder
        h1 = F.silu(self.down1(x))
        h1 = self.res_down1(h1, cond)
        h2 = F.silu(self.down2(h1))
        h2 = self.res_down2(h2, cond)

        # Bottleneck
        h = self.mid(h2, cond)

        # Decoder
        h = F.silu(self.up1(h))
        # Handle length mismatch from stride/transpose
        if h.shape[-1] != h1.shape[-1]:
            h = F.interpolate(h, size=h1.shape[-1], mode="linear", align_corners=False)
        h = h + h1
        h = self.res_up1(h, cond)

        return self.out_conv(h)


# ===================================================================== #
#  Diffusion Policy                                                      #
# ===================================================================== #

class DiffusionPolicy:
    """Diffusion Policy wrapping UNet1D + DDPM scheduler.

    Parameters
    ----------
    action_dim : int
        Continuous action dimension.
    obs_dim : int
        Flat observation dimension.
    action_horizon : int
        Number of future action steps to predict.
    num_diffusion_steps : int
        Number of DDPM noise levels.
    device : str
        Torch device.
    """

    def __init__(
        self,
        action_dim: int = 7,
        obs_dim: int = 20,
        action_horizon: int = 16,
        num_diffusion_steps: int = 100,
        device: str = "cpu",
    ) -> None:
        self.action_dim = action_dim
        self.obs_dim = obs_dim
        self.action_horizon = action_horizon
        self.num_diffusion_steps = num_diffusion_steps
        self.device = torch.device(device)

        self.model = UNet1D(
            action_dim=action_dim,
            obs_dim=obs_dim,
            hidden_dim=128,
            num_timesteps=num_diffusion_steps,
        ).to(self.device)

        self.scheduler = DDPMScheduler(
            num_train_timesteps=num_diffusion_steps,
        )
        # Move scheduler tensors to device
        self.scheduler.alphas_cumprod = self.scheduler.alphas_cumprod.to(self.device)

    def compute_loss(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the DDPM training loss.

        Parameters
        ----------
        obs : torch.Tensor
            Observations ``(B, obs_dim)``.
        actions : torch.Tensor
            Action sequences ``(B, action_horizon, action_dim)``.

        Returns
        -------
        torch.Tensor
            Scalar MSE loss between predicted and true noise.
        """
        B = obs.shape[0]
        # Transpose actions to (B, action_dim, action_horizon) for 1-D conv
        x = actions.transpose(1, 2)

        t = torch.randint(0, self.num_diffusion_steps, (B,), device=self.device)
        noise = torch.randn_like(x)
        noisy_x = self.scheduler.add_noise(x, noise, t)
        pred_noise = self.model(noisy_x, t, obs)

        return F.mse_loss(pred_noise, noise)

    @torch.no_grad()
    def sample_actions(
        self,
        obs: torch.Tensor,
        num_inference_steps: int | None = None,
    ) -> torch.Tensor:
        """Sample an action sequence by iterative denoising.

        Parameters
        ----------
        obs : torch.Tensor
            Observation ``(B, obs_dim)``.
        num_inference_steps : int, optional
            Override the default number of inference steps.

        Returns
        -------
        torch.Tensor
            Denoised action sequence ``(B, action_horizon, action_dim)``.
        """
        B = obs.shape[0]
        steps = num_inference_steps or self.num_diffusion_steps

        x = torch.randn(
            B, self.action_dim, self.action_horizon, device=self.device,
        )

        for t in reversed(range(steps)):
            t_batch = torch.full((B,), t, device=self.device, dtype=torch.long)
            pred_noise = self.model(x, t_batch, obs)
            x = self.scheduler.step(pred_noise, t, x)

        return x.transpose(1, 2)  # (B, action_horizon, action_dim)


# ===================================================================== #
#  Demonstration generation                                                #
# ===================================================================== #

def generate_demonstrations(
    env_id: str,
    num_demos: int = 200,
    action_horizon: int = 16,
    max_episode_steps: int = 200,
) -> Dict[str, np.ndarray]:
    """Generate synthetic demonstrations using a scripted move-to-target policy.

    The scripted policy computes a simple proportional control toward the
    target position extracted from the observation (last 3 dims assumed to
    be relative target position).

    Parameters
    ----------
    env_id : str
        Gymnasium environment id.
    num_demos : int
        Number of demonstration episodes to collect.
    action_horizon : int
        Number of consecutive actions grouped as one training sample.
    max_episode_steps : int
        Maximum steps per episode before truncation.

    Returns
    -------
    dict
        Dictionary with keys ``obs``, ``actions`` (numpy arrays).
    """
    logger.info(
        "Generating %d demonstrations for %s (horizon=%d) ...",
        num_demos, env_id, action_horizon,
    )
    env = gym.make(env_id)

    all_obs: List[np.ndarray] = []
    all_actions: List[np.ndarray] = []

    action_dim = env.action_space.shape[0]

    for demo_idx in range(num_demos):
        obs, _ = env.reset()
        obs_dim = obs.shape[0] if isinstance(obs, np.ndarray) else len(obs)
        episode_obs: List[np.ndarray] = []
        episode_actions: List[np.ndarray] = []

        for step in range(max_episode_steps):
            obs_flat = np.asarray(obs, dtype=np.float32).flatten()

            # Scripted policy: proportional control toward target
            # Assume last 3 dims of observation are relative target position
            if obs_flat.shape[0] >= 3:
                target = obs_flat[-3:]
                gain = 0.5
                action = np.clip(gain * target, -1.0, 1.0)
                # Pad or trim to action_dim
                if action.shape[0] < action_dim:
                    action = np.concatenate(
                        [action, np.zeros(action_dim - action.shape[0])]
                    )
                action = action[:action_dim]
            else:
                action = np.zeros(action_dim, dtype=np.float32)

            obs_next, reward, terminated, truncated, info = env.step(action)

            episode_obs.append(obs_flat)
            episode_actions.append(action.astype(np.float32))

            if terminated or truncated:
                break
            obs = obs_next

        # Chunk into action_horizon-length windows
        T = len(episode_actions)
        if T < action_horizon:
            # Pad short episodes
            pad_obs = [episode_obs[-1]] * (action_horizon - T)
            pad_act = [np.zeros(action_dim, dtype=np.float32)] * (action_horizon - T)
            episode_obs.extend(pad_obs)
            episode_actions.extend(pad_act)
            T = action_horizon

        for i in range(0, T - action_horizon + 1, action_horizon):
            window_obs = episode_obs[i]
            window_actions = np.stack(episode_actions[i: i + action_horizon])
            all_obs.append(window_obs)
            all_actions.append(window_actions)

        if (demo_idx + 1) % 50 == 0:
            logger.info("  collected %d / %d demonstrations", demo_idx + 1, num_demos)

    env.close()

    result = {
        "obs": np.array(all_obs, dtype=np.float32),
        "actions": np.array(all_actions, dtype=np.float32),
    }
    logger.info(
        "Generated %d samples | obs shape: %s, actions shape: %s",
        len(all_obs), result["obs"].shape, result["actions"].shape,
    )
    return result


# ===================================================================== #
#  Dataset                                                               #
# ===================================================================== #

class DemonstrationDataset(Dataset):
    """Simple dataset wrapping observation-action pairs.

    Parameters
    ----------
    obs : np.ndarray
        Observations ``(N, obs_dim)``.
    actions : np.ndarray
        Action sequences ``(N, action_horizon, action_dim)``.
    """

    def __init__(self, obs: np.ndarray, actions: np.ndarray) -> None:
        self.obs = torch.from_numpy(obs)
        self.actions = torch.from_numpy(actions)

    def __len__(self) -> int:
        return self.obs.shape[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.obs[idx], self.actions[idx]


# ===================================================================== #
#  Training                                                              #
# ===================================================================== #

def train(args: argparse.Namespace) -> None:
    """Run the full Diffusion Policy training pipeline."""
    model_dir = Path(args.model_dir)
    data_dir = Path(args.data_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    device = args.device if args.device != "auto" else (
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    logger.info("Device: %s", device)

    # --- Generate or load demonstrations ---
    data_path = data_dir / f"{args.env}_demos.npz"
    if data_path.exists() and not args.force_regenerate:
        logger.info("Loading demonstrations from %s", data_path)
        data = np.load(data_path)
        obs_np, actions_np = data["obs"], data["actions"]
    else:
        demo_data = generate_demonstrations(
            env_id=args.env,
            num_demos=args.num_demos,
            action_horizon=args.action_horizon,
        )
        obs_np, actions_np = demo_data["obs"], demo_data["actions"]
        np.savez(data_path, obs=obs_np, actions=actions_np)
        logger.info("Saved demonstrations to %s", data_path)

    obs_dim = obs_np.shape[1] if obs_np.ndim == 2 else obs_np.shape[-1]
    action_dim = actions_np.shape[-1]

    logger.info("obs_dim=%d, action_dim=%d, action_horizon=%d",
                obs_dim, action_dim, args.action_horizon)

    # --- Build dataset and dataloader ---
    dataset = DemonstrationDataset(obs_np, actions_np)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=0,
    )

    # --- Build policy ---
    policy = DiffusionPolicy(
        action_dim=action_dim,
        obs_dim=obs_dim,
        action_horizon=args.action_horizon,
        num_diffusion_steps=args.num_diffusion_steps,
        device=device,
    )
    optimizer = torch.optim.Adam(policy.model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # --- Training loop ---
    logger.info("Starting Diffusion Policy training for %d epochs ...", args.epochs)
    t_start = time.time()
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        epoch_loss = 0.0
        num_batches = 0

        for batch_obs, batch_actions in dataloader:
            batch_obs = batch_obs.to(device)
            batch_actions = batch_actions.to(device)

            loss = policy.compute_loss(batch_obs, batch_actions)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1
            global_step += 1

        scheduler.step()
        avg_loss = epoch_loss / max(num_batches, 1)

        if epoch % args.log_interval == 0 or epoch == 1:
            logger.info(
                "Epoch %d/%d | loss=%.5f | lr=%.2e",
                epoch, args.epochs, avg_loss, scheduler.get_last_lr()[0],
            )

    elapsed = time.time() - t_start
    logger.info("Training complete in %.1f seconds (%d steps).", elapsed, global_step)

    # --- Save model ---
    save_path = model_dir / "final.pt"
    torch.save(
        {
            "model_state_dict": policy.model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "obs_dim": obs_dim,
            "action_dim": action_dim,
            "action_horizon": args.action_horizon,
            "num_diffusion_steps": args.num_diffusion_steps,
            "args": vars(args),
        },
        save_path,
    )
    logger.info("Saved model to %s", save_path)

    # --- Quick evaluation ---
    _evaluate_policy(policy, args.env, n_episodes=args.eval_episodes, device=device)


def _evaluate_policy(
    policy: DiffusionPolicy,
    env_id: str,
    n_episodes: int = 20,
    device: str = "cpu",
) -> None:
    """Roll out the diffusion policy and compute success rate.

    Parameters
    ----------
    policy : DiffusionPolicy
        Trained diffusion policy.
    env_id : str
        Environment to evaluate on.
    n_episodes : int
        Number of evaluation episodes.
    device : str
        Torch device.
    """
    logger.info("Evaluating diffusion policy over %d episodes ...", n_episodes)
    env = gym.make(env_id)

    rewards: list[float] = []
    successes: list[float] = []

    for ep in range(n_episodes):
        obs, _ = env.reset()
        ep_reward = 0.0
        done = False

        while not done:
            obs_flat = np.asarray(obs, dtype=np.float32).flatten()
            obs_tensor = torch.from_numpy(obs_flat).unsqueeze(0).to(device)

            # Sample action sequence and execute the first action
            action_seq = policy.sample_actions(obs_tensor, num_inference_steps=20)
            action = action_seq[0, 0].cpu().numpy()

            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            done = terminated or truncated

        rewards.append(ep_reward)
        success = float(info.get("is_success", False))
        successes.append(success)
        logger.info(
            "  Episode %d/%d | reward=%.2f | success=%s",
            ep + 1, n_episodes, ep_reward, bool(success),
        )

    env.close()

    mean_r = float(np.mean(rewards))
    success_rate = float(np.mean(successes))
    logger.info(
        "Evaluation: mean_reward=%.2f (+/- %.2f), success_rate=%.1f%%",
        mean_r, float(np.std(rewards)), success_rate * 100,
    )


# ===================================================================== #
#  Argument parsing & main                                               #
# ===================================================================== #

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train a Diffusion Policy on flexible-arm environments.",
    )
    parser.add_argument("--env", type=str, default="SingleArm-v0", choices=VALID_ENVS)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--action-horizon", type=int, default=16)
    parser.add_argument("--num-diffusion-steps", type=int, default=100)
    parser.add_argument("--num-demos", type=int, default=200)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--log-interval", type=int, default=5)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--model-dir", type=str, default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--force-regenerate",
        action="store_true",
        help="Force regeneration of demonstrations even if cached.",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training and evaluate a saved model.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to saved model for --eval-only mode.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point."""
    args = parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.eval_only:
        if args.model_path is None:
            logger.error("--eval-only requires --model-path.")
            return

        device = args.device if args.device != "auto" else (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        ckpt = torch.load(args.model_path, map_location=device)

        policy = DiffusionPolicy(
            action_dim=ckpt["action_dim"],
            obs_dim=ckpt["obs_dim"],
            action_horizon=ckpt["action_horizon"],
            num_diffusion_steps=ckpt["num_diffusion_steps"],
            device=device,
        )
        policy.model.load_state_dict(ckpt["model_state_dict"])
        policy.model.eval()

        _evaluate_policy(policy, args.env, n_episodes=args.eval_episodes, device=device)
    else:
        train(args)


if __name__ == "__main__":
    main()
