#!/usr/bin/env python3
"""ACT (Action Chunking with Transformers) training script for flexible-arm
embodied AI environments.

Implements a simplified but runnable ACT model consisting of a Conditional
Variational Autoencoder (CVAE) encoder and a Transformer decoder that
predicts action chunks (100 steps ahead).  Temporal ensembling smooths the
executed trajectory.  Synthetic demonstrations are generated via a scripted
move-to-target heuristic.

Usage examples
--------------
    python train_act.py --env AnthropomorphicArm-v0

    python train_act.py --env DualArm-v0 --epochs 200 --lr 5e-5

    python train_act.py --env SingleArm-v0 --eval-only --model-path models/act/final.pt
"""

from __future__ import annotations

import argparse
import logging
import time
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
logger = logging.getLogger("train_act")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
VALID_ENVS: list[str] = [
    "SingleArm-v0",
    "DualArm-v0",
    "AnthropomorphicArm-v0",
    "DexterousHand-v0",
]

DEFAULT_MODEL_DIR = Path("models/act")
DEFAULT_DATA_DIR = Path("data/demonstrations")


# ===================================================================== #
#  CVAE Encoder                                                          #
# ===================================================================== #

class CVAEEncoder(nn.Module):
    """Conditional Variational Autoencoder encoder for ACT.

    Encodes the observation and (optionally) the future action sequence into
    a latent distribution ``q(z | obs, actions)``.

    Parameters
    ----------
    obs_dim : int
        Flat observation dimension.
    action_dim : int
        Continuous action dimension.
    chunk_size : int
        Number of future action steps encoded.
    latent_dim : int
        Latent space dimension.
    hidden_dim : int
        MLP hidden dimension.
    """

    def __init__(
        self,
        obs_dim: int = 20,
        action_dim: int = 7,
        chunk_size: int = 100,
        latent_dim: int = 32,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.chunk_size = chunk_size
        self.action_dim = action_dim

        input_dim = obs_dim + action_dim * chunk_size
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

    def forward(
        self, obs: torch.Tensor, actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode observation + action chunk into latent moments.

        Parameters
        ----------
        obs : torch.Tensor
            ``(B, obs_dim)``
        actions : torch.Tensor
            ``(B, chunk_size, action_dim)``

        Returns
        -------
        mu : torch.Tensor
            ``(B, latent_dim)``
        logvar : torch.Tensor
            ``(B, latent_dim)``
        """
        B = obs.shape[0]
        actions_flat = actions.reshape(B, -1)
        x = torch.cat([obs, actions_flat], dim=-1)
        h = self.net(x)
        return self.fc_mu(h), self.fc_logvar(h)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterisation trick: ``z = mu + std * eps``."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps


# ===================================================================== #
#  Transformer Decoder                                                   #
# ===================================================================== #

class ACTDecoder(nn.Module):
    """Transformer decoder that predicts an action chunk conditioned on
    observation and a latent vector *z*.

    The decoder uses a learned positional embedding for each step in the
    chunk and queries the encoder output through causal self-attention.

    Parameters
    ----------
    obs_dim : int
        Flat observation dimension.
    action_dim : int
        Continuous action dimension.
    chunk_size : int
        Number of future action steps to predict.
    latent_dim : int
        Latent vector dimension (from CVAE).
    hidden_dim : int
        Transformer model dimension.
    n_heads : int
        Number of attention heads.
    n_layers : int
        Number of transformer decoder layers.
    """

    def __init__(
        self,
        obs_dim: int = 20,
        action_dim: int = 7,
        chunk_size: int = 100,
        latent_dim: int = 32,
        hidden_dim: int = 256,
        n_heads: int = 8,
        n_layers: int = 4,
    ) -> None:
        super().__init__()
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim

        # Observation + latent conditioning token
        self.obs_proj = nn.Linear(obs_dim + latent_dim, hidden_dim)

        # Learned positional embeddings for each action step
        self.pos_embed = nn.Embedding(chunk_size, hidden_dim)

        # Action query initialisation (learnable)
        self.action_query = nn.Parameter(torch.randn(1, chunk_size, hidden_dim) * 0.02)

        # Transformer decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            batch_first=True,
        )
        self.transformer = nn.TransformerDecoder(decoder_layer, num_layers=n_layers)

        # Output projection
        self.head = nn.Linear(hidden_dim, action_dim)

    def forward(
        self, obs: torch.Tensor, z: torch.Tensor,
    ) -> torch.Tensor:
        """Predict action chunk from observation and latent vector.

        Parameters
        ----------
        obs : torch.Tensor
            ``(B, obs_dim)``
        z : torch.Tensor
            ``(B, latent_dim)``

        Returns
        -------
        torch.Tensor
            Predicted actions ``(B, chunk_size, action_dim)``.
        """
        B = obs.shape[0]

        # Memory (conditioning): single token from obs + z
        cond = self.obs_proj(torch.cat([obs, z], dim=-1)).unsqueeze(1)  # (B, 1, H)

        # Queries: action_query + positional embeddings
        positions = torch.arange(self.chunk_size, device=obs.device)
        pos = self.pos_embed(positions).unsqueeze(0).expand(B, -1, -1)  # (B, T, H)
        queries = self.action_query.expand(B, -1, -1) + pos

        # Decode
        out = self.transformer(tgt=queries, memory=cond)  # (B, T, H)
        return self.head(out)  # (B, T, action_dim)


# ===================================================================== #
#  Full ACT Model                                                        #
# ===================================================================== #

class ACTModel(nn.Module):
    """Action Chunking with Transformers model.

    Combines the CVAE encoder (used during training for KL regularisation)
    and the Transformer decoder (used at both train and inference time).

    Parameters
    ----------
    obs_dim, action_dim, chunk_size, latent_dim, hidden_dim, n_heads, n_layers
        Forwarded to encoder and decoder constructors.
    """

    def __init__(
        self,
        obs_dim: int = 20,
        action_dim: int = 7,
        chunk_size: int = 100,
        latent_dim: int = 32,
        hidden_dim: int = 256,
        n_heads: int = 8,
        n_layers: int = 4,
    ) -> None:
        super().__init__()
        self.encoder = CVAEEncoder(
            obs_dim=obs_dim,
            action_dim=action_dim,
            chunk_size=chunk_size,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
        )
        self.decoder = ACTDecoder(
            obs_dim=obs_dim,
            action_dim=action_dim,
            chunk_size=chunk_size,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            n_heads=n_heads,
            n_layers=n_layers,
        )
        self.latent_dim = latent_dim

    def forward(
        self, obs: torch.Tensor, actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Training forward pass: encode, sample *z*, decode.

        Parameters
        ----------
        obs : torch.Tensor
            ``(B, obs_dim)``
        actions : torch.Tensor
            ``(B, chunk_size, action_dim)``

        Returns
        -------
        pred_actions : torch.Tensor
            ``(B, chunk_size, action_dim)``
        mu : torch.Tensor
            ``(B, latent_dim)``
        logvar : torch.Tensor
            ``(B, latent_dim)``
        """
        mu, logvar = self.encoder(obs, actions)
        z = self.encoder.reparameterize(mu, logvar)
        pred_actions = self.decoder(obs, z)
        return pred_actions, mu, logvar

    @torch.no_grad()
    def predict_actions(
        self, obs: torch.Tensor,
    ) -> torch.Tensor:
        """Inference: sample *z* from prior N(0, I) and decode.

        Parameters
        ----------
        obs : torch.Tensor
            ``(B, obs_dim)``

        Returns
        -------
        torch.Tensor
            ``(B, chunk_size, action_dim)``
        """
        B = obs.shape[0]
        z = torch.randn(B, self.latent_dim, device=obs.device)
        return self.decoder(obs, z)


# ===================================================================== #
#  Temporal Ensembling                                                   #
# ===================================================================== #

class TemporalEnsembler:
    """Exponentially-weighted temporal ensembling for smooth action execution.

    Maintains a buffer of overlapping predicted action chunks and blends them
    with exponential weights favouring the most recent prediction for each
    time step.

    Parameters
    ----------
    chunk_size : int
        Number of steps in each predicted chunk.
    decay : float
        Exponential decay factor in ``(0, 1]``.  Larger values weight older
        predictions more; smaller values weight the newest prediction more.
    """

    def __init__(self, chunk_size: int = 100, decay: float = 0.99) -> None:
        self.chunk_size = chunk_size
        self.decay = decay
        self.buffer: List[np.ndarray] = []
        self.weights: List[np.ndarray] = []

    def reset(self) -> None:
        """Clear the ensemble buffer."""
        self.buffer.clear()
        self.weights.clear()

    def update(self, action_chunk: np.ndarray) -> np.ndarray:
        """Add a new action chunk and return the ensembled next action.

        Parameters
        ----------
        action_chunk : np.ndarray
            ``(chunk_size, action_dim)`` predicted action chunk.

        Returns
        -------
        np.ndarray
            ``(action_dim,)`` ensembled action for the next step.
        """
        self.buffer.append(action_chunk)
        T = action_chunk.shape[0]
        w = np.array([self.decay ** (T - 1 - i) for i in range(T)], dtype=np.float32)
        self.weights.append(w)

        # Only keep enough chunks to cover the current step
        max_history = min(len(self.buffer), self.chunk_size)
        self.buffer = self.buffer[-max_history:]
        self.weights = self.weights[-max_history:]

        # The "current" step is the first action of the newest chunk
        # Blend with overlapping previous chunks
        step_idx = 0  # index into each chunk for the current step
        total_weight = 0.0
        weighted_action = np.zeros(action_chunk.shape[1], dtype=np.float32)

        for k, (chunk, weight) in enumerate(zip(self.buffer, self.weights)):
            # How many steps ago this chunk was added
            age = len(self.buffer) - 1 - k
            idx = age  # the action for "now" in that chunk
            if idx < chunk.shape[0]:
                w = weight[min(idx, len(weight) - 1)]
                weighted_action += w * chunk[idx]
                total_weight += w

        if total_weight > 0:
            weighted_action /= total_weight
        return weighted_action


# ===================================================================== #
#  Demonstration generation                                              #
# ===================================================================== #

def generate_demonstrations(
    env_id: str,
    num_demos: int = 200,
    chunk_size: int = 100,
    max_episode_steps: int = 200,
) -> Dict[str, np.ndarray]:
    """Generate synthetic demonstrations using a scripted move-to-target policy.

    Parameters
    ----------
    env_id : str
        Gymnasium environment id.
    num_demos : int
        Number of demonstration episodes.
    chunk_size : int
        Number of consecutive actions grouped per training sample.
    max_episode_steps : int
        Maximum steps per episode.

    Returns
    -------
    dict
        ``obs`` and ``actions`` numpy arrays.
    """
    logger.info(
        "Generating %d demonstrations for %s (chunk=%d) ...",
        num_demos, env_id, chunk_size,
    )
    env = gym.make(env_id)

    all_obs: List[np.ndarray] = []
    all_actions: List[np.ndarray] = []

    action_dim = env.action_space.shape[0]

    for demo_idx in range(num_demos):
        obs, _ = env.reset()
        episode_obs: List[np.ndarray] = []
        episode_actions: List[np.ndarray] = []

        for step in range(max_episode_steps):
            obs_flat = np.asarray(obs, dtype=np.float32).flatten()

            if obs_flat.shape[0] >= 3:
                target = obs_flat[-3:]
                gain = 0.5
                action = np.clip(gain * target, -1.0, 1.0)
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

        # Chunk
        T = len(episode_actions)
        if T < chunk_size:
            pad_obs = [episode_obs[-1]] * (chunk_size - T)
            pad_act = [np.zeros(action_dim, dtype=np.float32)] * (chunk_size - T)
            episode_obs.extend(pad_obs)
            episode_actions.extend(pad_act)
            T = chunk_size

        for i in range(0, T - chunk_size + 1, chunk_size):
            all_obs.append(episode_obs[i])
            all_actions.append(np.stack(episode_actions[i: i + chunk_size]))

        if (demo_idx + 1) % 50 == 0:
            logger.info("  collected %d / %d demos", demo_idx + 1, num_demos)

    env.close()

    result = {
        "obs": np.array(all_obs, dtype=np.float32),
        "actions": np.array(all_actions, dtype=np.float32),
    }
    logger.info(
        "Generated %d samples | obs: %s, actions: %s",
        len(all_obs), result["obs"].shape, result["actions"].shape,
    )
    return result


# ===================================================================== #
#  Dataset                                                               #
# ===================================================================== #

class ACTDataset(Dataset):
    """Dataset for ACT training.

    Parameters
    ----------
    obs : np.ndarray
        ``(N, obs_dim)``
    actions : np.ndarray
        ``(N, chunk_size, action_dim)``
    """

    def __init__(self, obs: np.ndarray, actions: np.ndarray) -> None:
        self.obs = torch.from_numpy(obs)
        self.actions = torch.from_numpy(actions)

    def __len__(self) -> int:
        return self.obs.shape[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.obs[idx], self.actions[idx]


# ===================================================================== #
#  Loss                                                                  #
# ===================================================================== #

def act_loss(
    pred_actions: torch.Tensor,
    target_actions: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    kl_weight: float = 10.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the combined ACT training loss (MSE + KL divergence).

    Parameters
    ----------
    pred_actions : torch.Tensor
        ``(B, chunk_size, action_dim)``
    target_actions : torch.Tensor
        ``(B, chunk_size, action_dim)``
    mu : torch.Tensor
        ``(B, latent_dim)``
    logvar : torch.Tensor
        ``(B, latent_dim)``
    kl_weight : float
        Weight for the KL divergence term.

    Returns
    -------
    total_loss, mse_loss, kl_loss : torch.Tensor
        Scalar losses.
    """
    mse = F.mse_loss(pred_actions, target_actions)

    # KL divergence: q(z|x,a) || p(z) = N(0,I)
    kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())

    total = mse + kl_weight * kl
    return total, mse, kl


# ===================================================================== #
#  Training                                                              #
# ===================================================================== #

def train(args: argparse.Namespace) -> None:
    """Run the full ACT training pipeline."""
    model_dir = Path(args.model_dir)
    data_dir = Path(args.data_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    device = args.device if args.device != "auto" else (
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    logger.info("Device: %s", device)

    # --- Generate or load demonstrations ---
    data_path = data_dir / f"{args.env}_act_demos.npz"
    if data_path.exists() and not args.force_regenerate:
        logger.info("Loading demonstrations from %s", data_path)
        data = np.load(data_path)
        obs_np, actions_np = data["obs"], data["actions"]
    else:
        demo_data = generate_demonstrations(
            env_id=args.env,
            num_demos=args.num_demos,
            chunk_size=args.chunk_size,
        )
        obs_np, actions_np = demo_data["obs"], demo_data["actions"]
        np.savez(data_path, obs=obs_np, actions=actions_np)
        logger.info("Saved demonstrations to %s", data_path)

    obs_dim = obs_np.shape[1] if obs_np.ndim == 2 else obs_np.shape[-1]
    action_dim = actions_np.shape[-1]

    logger.info("obs_dim=%d, action_dim=%d, chunk_size=%d",
                obs_dim, action_dim, args.chunk_size)

    # --- Build dataset and dataloader ---
    dataset = ACTDataset(obs_np, actions_np)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=0,
    )

    # --- Build model ---
    model = ACTModel(
        obs_dim=obs_dim,
        action_dim=action_dim,
        chunk_size=args.chunk_size,
        latent_dim=args.latent_dim,
        hidden_dim=args.hidden_dim,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # --- Training loop ---
    logger.info("Starting ACT training for %d epochs ...", args.epochs)
    t_start = time.time()
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        epoch_total = 0.0
        epoch_mse = 0.0
        epoch_kl = 0.0
        num_batches = 0

        for batch_obs, batch_actions in dataloader:
            batch_obs = batch_obs.to(device)
            batch_actions = batch_actions.to(device)

            pred, mu, logvar = model(batch_obs, batch_actions)
            total_loss, mse_loss, kl_loss = act_loss(
                pred, batch_actions, mu, logvar, kl_weight=args.kl_weight,
            )

            optimizer.zero_grad()
            total_loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_total += total_loss.item()
            epoch_mse += mse_loss.item()
            epoch_kl += kl_loss.item()
            num_batches += 1
            global_step += 1

        scheduler.step()
        avg_total = epoch_total / max(num_batches, 1)
        avg_mse = epoch_mse / max(num_batches, 1)
        avg_kl = epoch_kl / max(num_batches, 1)

        if epoch % args.log_interval == 0 or epoch == 1:
            logger.info(
                "Epoch %d/%d | total=%.5f | mse=%.5f | kl=%.5f | lr=%.2e",
                epoch, args.epochs, avg_total, avg_mse, avg_kl,
                scheduler.get_last_lr()[0],
            )

    elapsed = time.time() - t_start
    logger.info("Training complete in %.1f seconds (%d steps).", elapsed, global_step)

    # --- Save model ---
    save_path = model_dir / "final.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "obs_dim": obs_dim,
            "action_dim": action_dim,
            "chunk_size": args.chunk_size,
            "latent_dim": args.latent_dim,
            "hidden_dim": args.hidden_dim,
            "n_heads": args.n_heads,
            "n_layers": args.n_layers,
            "args": vars(args),
        },
        save_path,
    )
    logger.info("Saved model to %s", save_path)

    # --- Quick evaluation ---
    _evaluate_act(model, args.env, n_episodes=args.eval_episodes, device=device)


def _evaluate_act(
    model: ACTModel,
    env_id: str,
    n_episodes: int = 20,
    device: str = "cpu",
) -> None:
    """Roll out the ACT model with temporal ensembling and compute success rate.

    Parameters
    ----------
    model : ACTModel
        Trained ACT model.
    env_id : str
        Environment to evaluate on.
    n_episodes : int
        Number of evaluation episodes.
    device : str
        Torch device.
    """
    logger.info("Evaluating ACT with temporal ensembling over %d episodes ...", n_episodes)
    env = gym.make(env_id)

    rewards: list[float] = []
    successes: list[float] = []

    ensembler = TemporalEnsembler(
        chunk_size=model.decoder.chunk_size,
        decay=0.99,
    )

    for ep in range(n_episodes):
        obs, _ = env.reset()
        ep_reward = 0.0
        done = False
        step_count = 0
        ensembler.reset()

        while not done:
            obs_flat = np.asarray(obs, dtype=np.float32).flatten()
            obs_tensor = torch.from_numpy(obs_flat).unsqueeze(0).to(device)

            # Predict chunk every chunk_size steps, reuse otherwise
            if step_count % model.decoder.chunk_size == 0:
                chunk = model.predict_actions(obs_tensor)
                current_chunk = chunk[0].cpu().numpy()

            action = ensembler.update(current_chunk)

            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            done = terminated or truncated
            step_count += 1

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
        description="Train ACT (Action Chunking with Transformers) on flexible-arm environments.",
    )
    parser.add_argument("--env", type=str, default="SingleArm-v0", choices=VALID_ENVS)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--chunk-size", type=int, default=100, help="Action chunk length.")
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--kl-weight", type=float, default=10.0, help="KL divergence weight.")
    parser.add_argument("--num-demos", type=int, default=200)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--log-interval", type=int, default=5)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--model-dir", type=str, default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-regenerate", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--model-path", type=str, default=None)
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

        model = ACTModel(
            obs_dim=ckpt["obs_dim"],
            action_dim=ckpt["action_dim"],
            chunk_size=ckpt["chunk_size"],
            latent_dim=ckpt["latent_dim"],
            hidden_dim=ckpt["hidden_dim"],
            n_heads=ckpt["n_heads"],
            n_layers=ckpt["n_layers"],
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        _evaluate_act(model, args.env, n_episodes=args.eval_episodes, device=device)
    else:
        train(args)


if __name__ == "__main__":
    main()
