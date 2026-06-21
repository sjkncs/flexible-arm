#!/usr/bin/env python3
"""VLA (Vision-Language-Action) inference script for flexible-arm environments.

Loads a pretrained VLA model (OpenVLA or Pi0) from HuggingFace, converts
robot observations into the model's expected input format (image + language
instruction), predicts actions, and executes them in the environment.

If the model download fails (e.g. no network access), the script falls
back to mock random predictions so the evaluation loop can still be
demonstrated end-to-end.

Usage examples
--------------
    # Pick up a red cube in the single-arm env
    python run_vla.py --env SingleArm-v0 --task "Pick up the red cube"

    # Place an object using the anthropomorphic arm
    python run_vla.py --env AnthropomorphicArm-v0 --task "Place the object on the shelf"

    # Hand-over task with mock fallback
    python run_vla.py --env DualArm-v0 --task "Hand over the tool to the left hand" --mock

    # Custom model and number of episodes
    python run_vla.py --env DexterousHand-v0 --task "Pick up the red cube" \
        --model openvla/openvla-7b --n-episodes 5 --max-steps 300
"""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
logger = logging.getLogger("run_vla")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
VALID_ENVS: list[str] = [
    "SingleArm-v0",
    "DualArm-v0",
    "AnthropomorphicArm-v0",
    "DexterousHand-v0",
]

# Pre-defined language-conditioned tasks
TASK_PRESETS: Dict[str, str] = {
    "pick_red_cube": "Pick up the red cube",
    "place_on_shelf": "Place the object on the shelf",
    "hand_over": "Hand over the tool to the left hand",
    "open_drawer": "Open the top drawer and take out the bottle",
    "stack_blocks": "Stack the blue block on top of the green block",
}

DEFAULT_RESULTS_DIR = Path("results/vla")


# ===================================================================== #
#  VLA Model Wrapper                                                     #
# ===================================================================== #

@dataclass
class VLAConfig:
    """Configuration for a VLA model."""

    model_id: str = "openvla/openvla-7b"
    image_size: Tuple[int, int] = (224, 224)
    action_dim: int = 7
    max_action_norm: float = 1.0
    use_mock: bool = False


class VLAModelWrapper:
    """Wrapper around a pretrained VLA model (OpenVLA / Pi0) for action
    prediction in flexible-arm environments.

    The wrapper handles:
    - Loading the model from HuggingFace Hub
    - Converting raw observations (state vector + optional RGB) to VLA inputs
    - Producing continuous action vectors in ``[-1, 1]``

    If the model cannot be loaded, the wrapper transparently falls back to
    a mock predictor that returns random actions (useful for CI/demo).

    Parameters
    ----------
    config : VLAConfig
        Model configuration.
    """

    def __init__(self, config: VLAConfig) -> None:
        self.config = config
        self.model: Any = None
        self.processor: Any = None
        self.tokenizer: Any = None
        self._is_mock = config.use_mock
        self._action_rng = np.random.default_rng(seed=0)

        if not self._is_mock:
            self._load_model()

    def _load_model(self) -> None:
        """Attempt to download and initialise the VLA model."""
        try:
            from transformers import AutoModelForVision2Seq, AutoProcessor  # type: ignore

            logger.info("Downloading VLA model: %s ...", self.config.model_id)
            self.processor = AutoProcessor.from_pretrained(
                self.config.model_id, trust_remote_code=True,
            )
            self.model = AutoModelForVision2Seq.from_pretrained(
                self.config.model_id,
                trust_remote_code=True,
                low_cpu_mem_usage=True,
            )
            self.model.eval()
            logger.info("VLA model loaded successfully.")
        except Exception as exc:
            logger.warning(
                "Failed to load VLA model (%s). "
                "Falling back to mock predictions. Error: %s",
                self.config.model_id, exc,
            )
            self._is_mock = True

    @property
    def is_mock(self) -> bool:
        """Whether the wrapper is using mock (random) predictions."""
        return self._is_mock

    def _prepare_image(self, obs: np.ndarray) -> Optional[Any]:
        """Extract or synthesise an RGB image from the observation.

        If the observation contains image-like data (3-D array), it is
        resized to ``config.image_size``.  Otherwise a synthetic image is
        generated from the state vector so the pipeline still runs.

        Parameters
        ----------
        obs : np.ndarray
            Raw observation from the environment.

        Returns
        -------
        PIL.Image.Image or None
            Prepared image, or ``None`` if no image modality is needed.
        """
        try:
            from PIL import Image  # type: ignore
        except ImportError:
            return None

        if obs.ndim == 3:
            # Observation is already image-like (H, W, C)
            img = Image.fromarray(obs.astype(np.uint8))
            img = img.resize(self.config.image_size)
            return img

        # Synthesise a simple visualisation from the state vector
        H, W = self.config.image_size
        img_array = np.zeros((H, W, 3), dtype=np.uint8)
        state = obs.flatten()[:min(6, obs.size)]
        if state.size >= 3:
            # Map first 3 state dims to RGB intensity
            for c in range(3):
                val = int(np.clip((state[c] + 1.0) * 127.5, 0, 255))
                img_array[:, :, c] = val
        img = Image.fromarray(img_array)
        return img

    def predict_action(
        self,
        obs: np.ndarray,
        instruction: str,
    ) -> np.ndarray:
        """Predict a continuous action vector given observation + instruction.

        Parameters
        ----------
        obs : np.ndarray
            Current environment observation.
        instruction : str
            Natural-language task instruction.

        Returns
        -------
        np.ndarray
            Action vector of shape ``(action_dim,)`` in ``[-1, 1]``.
        """
        if self._is_mock:
            return self._mock_predict(obs)

        return self._model_predict(obs, instruction)

    def _mock_predict(self, obs: np.ndarray) -> np.ndarray:
        """Return a random action vector (mock fallback)."""
        action = self._action_rng.uniform(-1.0, 1.0, size=self.config.action_dim)
        return action.astype(np.float32)

    def _model_predict(
        self, obs: np.ndarray, instruction: str,
    ) -> np.ndarray:
        """Run the real VLA model forward pass."""
        import torch  # type: ignore

        image = self._prepare_image(obs)
        if image is None:
            logger.warning("Could not prepare image -- falling back to mock.")
            return self._mock_predict(obs)

        # Build VLA prompt
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": f"Task: {instruction}\nAction:"},
                ],
            }
        ]

        try:
            inputs = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_tensors="pt",
            )

            with torch.no_grad():
                output_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=32,
                    do_sample=False,
                )

            # Parse predicted action tokens
            action_text = self.processor.tokenizer.decode(
                output_ids[0, inputs["input_ids"].shape[-1]:],
                skip_special_tokens=True,
            )

            action = self._parse_action_text(action_text)
            return action
        except Exception as exc:
            logger.warning("Model inference failed (%s) -- using mock.", exc)
            return self._mock_predict(obs)

    def _parse_action_text(self, text: str) -> np.ndarray:
        """Parse a comma/space-separated action string into a numpy vector.

        Parameters
        ----------
        text : str
            Raw text output from the VLA model.

        Returns
        -------
        np.ndarray
            Parsed action vector clipped to ``[-max_norm, max_norm]``.
        """
        import re

        numbers = re.findall(r"-?\d+\.?\d*", text)
        if not numbers:
            logger.warning("No numbers found in action text: '%s' -- using mock.", text)
            return self._mock_predict(np.zeros(self.config.action_dim))

        action = np.array([float(n) for n in numbers[: self.config.action_dim]], dtype=np.float32)

        # Pad if too short
        if action.shape[0] < self.config.action_dim:
            action = np.concatenate(
                [action, np.zeros(self.config.action_dim - action.shape[0], dtype=np.float32)]
            )

        norm = self.config.max_action_norm
        action = np.clip(action, -norm, norm)
        return action


# ===================================================================== #
#  Observation conversion                                                  #
# ===================================================================== #

def obs_to_vla_input(
    obs: Any,
    env: gym.Env,
) -> np.ndarray:
    """Convert a raw environment observation to a flat numpy array suitable
    for the VLA wrapper.

    Handles common observation formats: dict (with ``state``, ``image``
    keys), tuple, or plain numpy array.

    Parameters
    ----------
    obs : Any
        Raw observation from ``env.reset()`` or ``env.step()``.
    env : gym.Env
        The environment (unused but available for introspection).

    Returns
    -------
    np.ndarray
        Flattened observation array.
    """
    if isinstance(obs, dict):
        # Prefer the state vector; fall back to image
        if "state" in obs:
            return np.asarray(obs["state"], dtype=np.float32).flatten()
        if "image" in obs:
            return np.asarray(obs["image"], dtype=np.float32)
        # Concatenate all values
        parts = [np.asarray(v, dtype=np.float32).flatten() for v in obs.values()]
        return np.concatenate(parts) if parts else np.zeros(1, dtype=np.float32)

    return np.asarray(obs, dtype=np.float32).flatten()


# ===================================================================== #
#  Inference loop                                                        #
# ===================================================================== #

def run_vla_inference(
    env_id: str,
    instruction: str,
    config: VLAConfig,
    n_episodes: int = 10,
    max_steps: int = 200,
    render: bool = False,
) -> Dict[str, Any]:
    """Execute the VLA inference loop and collect results.

    Parameters
    ----------
    env_id : str
        Gymnasium environment id.
    instruction : str
        Natural-language task description.
    config : VLAConfig
        VLA model configuration.
    n_episodes : int
        Number of episodes to run.
    max_steps : int
        Maximum steps per episode.
    render : bool
        Whether to render the environment.

    Returns
    -------
    dict
        Summary with keys ``rewards``, ``successes``, ``steps``, ``is_mock``.
    """
    logger.info("=" * 60)
    logger.info("VLA Inference | env=%s | task='%s'", env_id, instruction)
    logger.info("=" * 60)

    vla = VLAModelWrapper(config)
    if vla.is_mock:
        logger.warning("Running with MOCK predictions (model not available).")
    else:
        logger.info("Using real VLA model: %s", config.model_id)

    env = gym.make(env_id, render_mode="human" if render else None)

    rewards: List[float] = []
    successes: List[float] = []
    steps_list: List[int] = []

    for ep in range(n_episodes):
        obs, info = env.reset()
        obs_flat = obs_to_vla_input(obs, env)
        ep_reward = 0.0
        done = False

        for step in range(max_steps):
            action = vla.predict_action(obs_flat, instruction)

            obs, reward, terminated, truncated, info = env.step(action)
            obs_flat = obs_to_vla_input(obs, env)
            ep_reward += float(reward)
            done = terminated or truncated

            if done:
                break

        successes.append(float(info.get("is_success", False)))
        rewards.append(ep_reward)
        steps_list.append(step + 1)

        logger.info(
            "  Episode %d/%d | steps=%d | reward=%.2f | success=%s",
            ep + 1, n_episodes, step + 1, ep_reward,
            bool(info.get("is_success", False)),
        )

    env.close()

    results: Dict[str, Any] = {
        "env_id": env_id,
        "instruction": instruction,
        "is_mock": vla.is_mock,
        "rewards": rewards,
        "successes": successes,
        "steps": steps_list,
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "success_rate": float(np.mean(successes)),
        "mean_steps": float(np.mean(steps_list)),
    }

    logger.info("-" * 60)
    logger.info(
        "Summary: mean_reward=%.2f (+/- %.2f) | success_rate=%.1f%% | "
        "mean_steps=%.0f",
        results["mean_reward"], results["std_reward"],
        results["success_rate"] * 100, results["mean_steps"],
    )
    if vla.is_mock:
        logger.info("(Results are from MOCK predictions -- not meaningful.)")
    logger.info("-" * 60)

    return results


# ===================================================================== #
#  Argument parsing & main                                               #
# ===================================================================== #

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run VLA inference (OpenVLA / Pi0) on flexible-arm environments.",
    )
    parser.add_argument("--env", type=str, default="SingleArm-v0", choices=VALID_ENVS)
    parser.add_argument(
        "--task",
        type=str,
        default="Pick up the red cube",
        help="Natural-language task instruction.",
    )
    parser.add_argument(
        "--task-preset",
        type=str,
        default=None,
        choices=list(TASK_PRESETS.keys()),
        help="Use a pre-defined task instead of --task.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="openvla/openvla-7b",
        help="HuggingFace model id (default: openvla/openvla-7b).",
    )
    parser.add_argument("--action-dim", type=int, default=7)
    parser.add_argument("--n-episodes", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--render", action="store_true")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Force mock (random) predictions regardless of model availability.",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=str(DEFAULT_RESULTS_DIR),
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    """Entry point."""
    args = parse_args()

    np.random.seed(args.seed)

    # Resolve task
    if args.task_preset is not None:
        instruction = TASK_PRESETS[args.task_preset]
    else:
        instruction = args.task

    config = VLAConfig(
        model_id=args.model,
        action_dim=args.action_dim,
        use_mock=args.mock,
    )

    results = run_vla_inference(
        env_id=args.env,
        instruction=instruction,
        config=config,
        n_episodes=args.n_episodes,
        max_steps=args.max_steps,
        render=args.render,
    )

    # Save results
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    import json

    save_path = results_dir / f"vla_{args.env}_{int(time.time())}.json"
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("Results saved to %s", save_path)


if __name__ == "__main__":
    main()
