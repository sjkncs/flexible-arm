"""Visualization Utilities for Flexible-Arm Embodied AI Project.

Provides plotting helpers for training analysis, trajectory inspection,
episode rendering, and multi-method comparison.
"""
import os
from typing import Optional, Sequence
import numpy as np

import matplotlib

matplotlib.use('Agg')  # non-interactive backend -- safe for servers
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 -- registers 3D projection


# ---------------------------------------------------------------------------
# 1. Learning curves
# ---------------------------------------------------------------------------

def plot_learning_curves(
    rewards: np.ndarray | list,
    success_rates: Optional[np.ndarray | list] = None,
    eval_steps: Optional[np.ndarray | list] = None,
    window: int = 10,
    title: str = "Learning Curves",
    save_path: Optional[str] = None,
):
    """Plot reward (and optionally success rate) over training steps.

    Parameters
    ----------
    rewards : 1-D array of episodic returns.
    success_rates : 1-D array of success-rate values (0-1), same length as
        *eval_steps*.
    eval_steps : x-axis values for success-rate curve.  If ``None`` the
        evaluation indices are used.
    window : smoothing window (running mean).
    title : figure title.
    save_path : if given, save figure to this path.
    """
    rewards = np.asarray(rewards, dtype=float)

    # Running mean smoother
    def _smooth(x, w):
        if len(x) < w:
            return x
        kernel = np.ones(w) / w
        return np.convolve(x, kernel, mode='valid')

    smoothed = _smooth(rewards, window)

    has_success = success_rates is not None
    fig, ax1 = plt.subplots(figsize=(10, 5))

    ax1.plot(rewards, alpha=0.15, color='steelblue', label='Raw reward')
    ax1.plot(np.arange(window - 1, window - 1 + len(smoothed)),
             smoothed, color='steelblue', linewidth=2,
             label=f'Smoothed (w={window})')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Reward', color='steelblue')
    ax1.tick_params(axis='y', labelcolor='steelblue')

    if has_success:
        success_rates = np.asarray(success_rates, dtype=float)
        if eval_steps is None:
            eval_steps = np.arange(len(success_rates))
        ax2 = ax1.twinx()
        ax2.plot(eval_steps, success_rates, color='crimson', linewidth=2,
                 label='Success rate')
        ax2.set_ylabel('Success rate', color='crimson')
        ax2.tick_params(axis='y', labelcolor='crimson')
        ax2.set_ylim(0, 1.05)
        ax2.legend(loc='lower right')

    ax1.legend(loc='upper left')
    ax1.set_title(title)
    ax1.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[viz] Learning curves saved to {save_path}")

    plt.close(fig)
    return fig


# ---------------------------------------------------------------------------
# 2. 3-D end-effector trajectories
# ---------------------------------------------------------------------------

def plot_trajectories(
    trajectories: np.ndarray | list[np.ndarray],
    labels: Optional[list[str]] = None,
    targets: Optional[np.ndarray] = None,
    title: str = "End-Effector Trajectories",
    save_path: Optional[str] = None,
):
    """Plot one or more 3-D end-effector trajectories.

    Parameters
    ----------
    trajectories : (T, 3) array **or** list of such arrays.
    labels : one label per trajectory.
    targets : (N, 3) array of goal positions to mark with stars.
    title : figure title.
    save_path : if given, save figure to this path.
    """
    if isinstance(trajectories, np.ndarray) and trajectories.ndim == 2:
        trajectories = [trajectories]
    if labels is None:
        labels = [f"Traj {i}" for i in range(len(trajectories))]

    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111, projection='3d')
    colours = cm.tab10(np.linspace(0, 1, max(len(trajectories), 1)))

    for idx, traj in enumerate(trajectories):
        traj = np.asarray(traj)
        ax.plot(traj[:, 0], traj[:, 1], traj[:, 2],
                color=colours[idx], label=labels[idx], linewidth=1.5)
        # Start marker
        ax.scatter(*traj[0], c=[colours[idx]], s=60, marker='o',
                   edgecolor='k', linewidths=0.5)
        # End marker
        ax.scatter(*traj[-1], c=[colours[idx]], s=60, marker='s',
                   edgecolor='k', linewidths=0.5)

    if targets is not None:
        targets = np.asarray(targets)
        ax.scatter(targets[:, 0], targets[:, 1], targets[:, 2],
                   c='red', s=150, marker='*', label='Target',
                   edgecolor='k', linewidths=0.5)

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(title)
    ax.legend(fontsize=9)
    fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[viz] Trajectory plot saved to {save_path}")

    plt.close(fig)
    return fig


# ---------------------------------------------------------------------------
# 3. Render episode as GIF
# ---------------------------------------------------------------------------

def render_episode(
    env,
    policy=None,
    n_steps: int = 500,
    fps: int = 30,
    save_path: str = "episode.gif",
    camera_id: Optional[int] = None,
):
    """Render one policy rollout and save as an animated GIF.

    Parameters
    ----------
    env : Gymnasium environment with a ``render()`` method.
    policy : callable ``policy(obs) -> action``.  If ``None`` random actions
        are used.
    n_steps : max steps per episode.
    fps : frames per second in the GIF.
    save_path : output GIF path.
    camera_id : MuJoCo camera id (if applicable).
    """
    from PIL import Image

    obs, _ = env.reset()
    frames = []

    for _ in range(n_steps):
        if policy is not None:
            action = policy(obs)
        else:
            action = env.action_space.sample()

        obs, reward, terminated, truncated, info = env.step(action)

        # Collect RGB frame
        render_kwargs = {}
        if camera_id is not None:
            render_kwargs['camera_id'] = camera_id
        frame = env.render(**render_kwargs) if render_kwargs else env.render()
        if frame is not None:
            frames.append(Image.fromarray(np.asarray(frame, dtype=np.uint8)))

        if terminated or truncated:
            break

    if not frames:
        print("[viz] Warning: no frames captured -- skipping GIF creation.")
        return None

    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
    duration_ms = int(1000 / fps)
    frames[0].save(
        save_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
    )
    print(f"[viz] Episode GIF saved to {save_path} ({len(frames)} frames)")
    return save_path


# ---------------------------------------------------------------------------
# 4. Multi-method comparison
# ---------------------------------------------------------------------------

def plot_comparison(
    results: dict[str, dict],
    metrics: Sequence[str] = ("reward", "success_rate"),
    title: str = "Method Comparison",
    save_path: Optional[str] = None,
):
    """Compare multiple methods side by side using bar charts.

    Parameters
    ----------
    results : ``{method_name: {metric_name: value, ...}, ...}``
    metrics : which metrics to plot (must be keys in each method dict).
    title : figure title.
    save_path : if given, save figure to this path.
    """
    methods = list(results.keys())
    n_metrics = len(metrics)
    fig, axes = plt.subplots(1, n_metrics, figsize=(5 * n_metrics, 5))
    if n_metrics == 1:
        axes = [axes]

    colours = cm.Set2(np.linspace(0, 1, max(len(methods), 1)))

    for ax, metric in zip(axes, metrics):
        values = [results[m].get(metric, 0.0) for m in methods]
        stds = [results[m].get(f"{metric}_std", 0.0) for m in methods]
        bars = ax.bar(methods, values, yerr=stds, color=colours[:len(methods)],
                      edgecolor='k', linewidth=0.5, capsize=4)
        ax.set_ylabel(metric.replace('_', ' ').title())
        ax.set_title(metric.replace('_', ' ').title())
        ax.tick_params(axis='x', rotation=25)
        ax.grid(axis='y', alpha=0.3)

        # Value labels on bars
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f'{val:.3f}', ha='center', va='bottom', fontsize=9)

    fig.suptitle(title, fontsize=14)
    fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[viz] Comparison plot saved to {save_path}")

    plt.close(fig)
    return fig
