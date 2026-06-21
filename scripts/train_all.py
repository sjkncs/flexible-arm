#!/usr/bin/env python3
"""Master training script -- runs all methods on all environments.

Orchestrates sequential training of RL (PPO, SAC), IL (Diffusion Policy, ACT),
and VLA inference for every flexible-arm environment, then aggregates results
into a comparison CSV and generates learning-curve plots.

Usage examples
--------------
    # Run everything with defaults
    python scripts/train_all.py

    # Run only specific methods
    python scripts/train_all.py --methods ppo sac

    # Run only specific environments
    python scripts/train_all.py --envs SingleArm-v0 DualArm-v0

    # Reduce timesteps for quick smoke test
    python scripts/train_all.py --total-timesteps 50000 --il-epochs 10
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import subprocess
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("train_all")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
ALL_ENVS: list[str] = [
    "SingleArm-v0",
    "DualArm-v0",
    "AnthropomorphicArm-v0",
    "DexterousHand-v0",
]

ALL_METHODS: list[str] = ["ppo", "sac", "diffusion", "act", "vla"]

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = Path("results")


# ===================================================================== #
#  Data classes                                                          #
# ===================================================================== #

@dataclass
class ExperimentResult:
    """Result of a single (method, env) training run."""

    method: str = ""
    env_id: str = ""
    status: str = "pending"  # pending | success | failed | skipped
    wall_time_s: float = 0.0
    mean_reward: float = 0.0
    std_reward: float = 0.0
    success_rate: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)


# ===================================================================== #
#  Subprocess runners                                                    #
# ===================================================================== #

def _run_script(
    script_path: Path,
    extra_args: List[str],
    env_id: str,
    method: str,
    timeout: int = 7200,
) -> ExperimentResult:
    """Execute a training script as a subprocess and capture the result.

    Parameters
    ----------
    script_path : Path
        Absolute path to the training script.
    extra_args : list[str]
        Additional CLI arguments.
    env_id : str
        Environment name (for logging).
    method : str
        Method name (for logging).
    timeout : int
        Maximum wall-clock seconds before the process is killed.

    Returns
    -------
    ExperimentResult
    """
    cmd = [sys.executable, str(script_path), "--env", env_id] + extra_args
    logger.info("Running: %s", " ".join(cmd))

    t0 = time.time()
    result = ExperimentResult(method=method, env_id=env_id)

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(BASE_DIR),
        )
        elapsed = time.time() - t0
        result.wall_time_s = elapsed

        if proc.returncode == 0:
            result.status = "success"
            logger.info(
                "[%s / %s] Completed in %.1f s", method, env_id, elapsed,
            )
        else:
            result.status = "failed"
            logger.error(
                "[%s / %s] FAILED (returncode=%d)\n  stdout: %s\n  stderr: %s",
                method, env_id, proc.returncode,
                proc.stdout[-500:] if proc.stdout else "",
                proc.stderr[-500:] if proc.stderr else "",
            )
    except subprocess.TimeoutExpired:
        elapsed = time.time() - t0
        result.wall_time_s = elapsed
        result.status = "failed"
        logger.error(
            "[%s / %s] TIMED OUT after %.1f s", method, env_id, elapsed,
        )
    except FileNotFoundError:
        result.status = "skipped"
        logger.warning(
            "[%s / %s] Script not found: %s", method, env_id, script_path,
        )

    return result


# ===================================================================== #
#  Method runners                                                        #
# ===================================================================== #

def run_ppo(env_id: str, args: argparse.Namespace) -> ExperimentResult:
    """Train PPO on the given environment.

    Parameters
    ----------
    env_id : str
        Environment id.
    args : argparse.Namespace
        Global arguments.

    Returns
    -------
    ExperimentResult
    """
    script = BASE_DIR / "policies" / "rl" / "train_ppo.py"
    extra = [
        "--total-timesteps", str(args.total_timesteps),
        "--learning-rate", str(args.ppo_lr),
        "--n-steps", str(args.ppo_n_steps),
        "--batch-size", str(args.ppo_batch_size),
        "--n-epochs", str(args.ppo_n_epochs),
        "--seed", str(args.seed),
    ]
    if args.wandb:
        extra.append("--wandb")
    if args.domain_randomization:
        extra.append("--domain-randomization")
    return _run_script(script, extra, env_id, "ppo", timeout=args.timeout)


def run_sac(env_id: str, args: argparse.Namespace) -> ExperimentResult:
    """Train SAC on the given environment.

    Parameters
    ----------
    env_id : str
        Environment id.
    args : argparse.Namespace
        Global arguments.

    Returns
    -------
    ExperimentResult
    """
    script = BASE_DIR / "policies" / "rl" / "train_sac.py"
    extra = [
        "--total-timesteps", str(args.total_timesteps),
        "--learning-rate", str(args.sac_lr),
        "--batch-size", str(args.sac_batch_size),
        "--seed", str(args.seed),
    ]
    if args.wandb:
        extra.append("--wandb")
    if args.domain_randomization:
        extra.append("--domain-randomization")
    return _run_script(script, extra, env_id, "sac", timeout=args.timeout)


def run_diffusion(env_id: str, args: argparse.Namespace) -> ExperimentResult:
    """Train Diffusion Policy on the given environment.

    Parameters
    ----------
    env_id : str
        Environment id.
    args : argparse.Namespace
        Global arguments.

    Returns
    -------
    ExperimentResult
    """
    script = BASE_DIR / "policies" / "il" / "train_diffusion.py"
    extra = [
        "--epochs", str(args.il_epochs),
        "--lr", str(args.il_lr),
        "--batch-size", str(args.il_batch_size),
        "--num-demos", str(args.num_demos),
        "--seed", str(args.seed),
    ]
    return _run_script(script, extra, env_id, "diffusion", timeout=args.timeout)


def run_act(env_id: str, args: argparse.Namespace) -> ExperimentResult:
    """Train ACT on the given environment.

    Parameters
    ----------
    env_id : str
        Environment id.
    args : argparse.Namespace
        Global arguments.

    Returns
    -------
    ExperimentResult
    """
    script = BASE_DIR / "policies" / "il" / "train_act.py"
    extra = [
        "--epochs", str(args.il_epochs),
        "--lr", str(args.il_lr),
        "--batch-size", str(args.il_batch_size),
        "--num-demos", str(args.num_demos),
        "--seed", str(args.seed),
    ]
    return _run_script(script, extra, env_id, "act", timeout=args.timeout)


def run_vla(env_id: str, args: argparse.Namespace) -> ExperimentResult:
    """Run VLA inference on the given environment.

    Parameters
    ----------
    env_id : str
        Environment id.
    args : argparse.Namespace
        Global arguments.

    Returns
    -------
    ExperimentResult
    """
    script = BASE_DIR / "policies" / "vla" / "run_vla.py"
    extra = [
        "--task", args.vla_task,
        "--n-episodes", str(args.vla_episodes),
        "--seed", str(args.seed),
    ]
    if args.vla_mock:
        extra.append("--mock")
    return _run_script(script, extra, env_id, "vla", timeout=args.timeout)


# Dispatch table
RUNNERS: Dict[str, Any] = {
    "ppo": run_ppo,
    "sac": run_sac,
    "diffusion": run_diffusion,
    "act": run_act,
    "vla": run_vla,
}


# ===================================================================== #
#  Results aggregation                                                   #
# ===================================================================== #

def save_results_csv(
    results: List[ExperimentResult],
    output_path: Path,
) -> None:
    """Write experiment results to a CSV comparison table.

    Parameters
    ----------
    results : list[ExperimentResult]
        Collected results from all runs.
    output_path : Path
        Destination CSV path.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "method", "env_id", "status", "wall_time_s",
        "mean_reward", "std_reward", "success_rate",
    ]

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow({
                "method": r.method,
                "env_id": r.env_id,
                "status": r.status,
                "wall_time_s": f"{r.wall_time_s:.1f}",
                "mean_reward": f"{r.mean_reward:.4f}",
                "std_reward": f"{r.std_reward:.4f}",
                "success_rate": f"{r.success_rate:.4f}",
            })

    logger.info("Results saved to %s", output_path)


def print_comparison_table(results: List[ExperimentResult]) -> None:
    """Print a formatted comparison table to stdout.

    Parameters
    ----------
    results : list[ExperimentResult]
        Collected results from all runs.
    """
    header = f"{'Method':<12} {'Environment':<25} {'Status':<10} {'Time (s)':<10} {'Reward':<12} {'Success':<10}"
    separator = "-" * len(header)

    logger.info("")
    logger.info("=" * 80)
    logger.info("COMPARISON TABLE")
    logger.info("=" * 80)
    print(separator)
    print(header)
    print(separator)

    for r in results:
        print(
            f"{r.method:<12} {r.env_id:<25} {r.status:<10} "
            f"{r.wall_time_s:<10.1f} {r.mean_reward:<12.4f} "
            f"{r.success_rate * 100:<10.1f}%"
        )

    print(separator)
    logger.info("")


# ===================================================================== #
#  Learning curves plot                                                  #
# ===================================================================== #

def generate_learning_curves_plot(
    results: List[ExperimentResult],
    output_path: Path,
) -> None:
    """Generate a matplotlib bar chart comparing methods across environments.

    Parameters
    ----------
    results : list[ExperimentResult]
        Collected experiment results.
    output_path : Path
        Destination image path (PNG).
    """
    try:
        import matplotlib
        matplotlib.use("Agg")  # Non-interactive backend
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not available -- skipping plot generation.")
        return

    # Organise data: {method: {env: success_rate}}
    methods_seen: list[str] = []
    envs_seen: list[str] = []
    data: Dict[str, Dict[str, float]] = {}

    for r in results:
        if r.method not in methods_seen:
            methods_seen.append(r.method)
        if r.env_id not in envs_seen:
            envs_seen.append(r.env_id)
        data.setdefault(r.method, {})[r.env_id] = r.success_rate

    if not methods_seen or not envs_seen:
        logger.warning("No results to plot.")
        return

    n_methods = len(methods_seen)
    n_envs = len(envs_seen)
    bar_width = 0.8 / n_methods
    x = range(n_envs)

    fig, ax = plt.subplots(figsize=(14, 6))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

    for i, method in enumerate(methods_seen):
        rates = [data.get(method, {}).get(env, 0.0) * 100 for env in envs_seen]
        offset = (i - n_methods / 2 + 0.5) * bar_width
        bars = ax.bar(
            [xi + offset for xi in x],
            rates,
            width=bar_width,
            label=method.upper(),
            color=colors[i % len(colors)],
            edgecolor="white",
        )
        # Annotate bars
        for bar, rate in zip(bars, rates):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.5,
                f"{rate:.0f}%",
                ha="center", va="bottom", fontsize=8,
            )

    ax.set_xlabel("Environment")
    ax.set_ylabel("Success Rate (%)")
    ax.set_title("Flexible-Arm Policy Comparison: Success Rate by Method & Environment")
    ax.set_xticks(list(x))
    ax.set_xticklabels(envs_seen, rotation=15, ha="right")
    ax.set_ylim(0, 105)
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Learning curves plot saved to %s", output_path)


def generate_wall_time_plot(
    results: List[ExperimentResult],
    output_path: Path,
) -> None:
    """Generate a wall-clock time comparison chart.

    Parameters
    ----------
    results : list[ExperimentResult]
        Collected experiment results.
    output_path : Path
        Destination image path (PNG).
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not available -- skipping wall-time plot.")
        return

    methods_seen: list[str] = []
    envs_seen: list[str] = []
    data: Dict[str, Dict[str, float]] = {}

    for r in results:
        if r.method not in methods_seen:
            methods_seen.append(r.method)
        if r.env_id not in envs_seen:
            envs_seen.append(r.env_id)
        data.setdefault(r.method, {})[r.env_id] = r.wall_time_s

    if not methods_seen or not envs_seen:
        return

    n_methods = len(methods_seen)
    n_envs = len(envs_seen)
    bar_width = 0.8 / n_methods
    x = range(n_envs)

    fig, ax = plt.subplots(figsize=(14, 6))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

    for i, method in enumerate(methods_seen):
        times = [data.get(method, {}).get(env, 0.0) for env in envs_seen]
        offset = (i - n_methods / 2 + 0.5) * bar_width
        ax.bar(
            [xi + offset for xi in x],
            times,
            width=bar_width,
            label=method.upper(),
            color=colors[i % len(colors)],
            edgecolor="white",
        )

    ax.set_xlabel("Environment")
    ax.set_ylabel("Wall-clock Time (s)")
    ax.set_title("Flexible-Arm Training: Wall-clock Time by Method & Environment")
    ax.set_xticks(list(x))
    ax.set_xticklabels(envs_seen, rotation=15, ha="right")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Wall-time plot saved to %s", output_path)


# ===================================================================== #
#  Orchestration                                                         #
# ===================================================================== #

def run_all(args: argparse.Namespace) -> List[ExperimentResult]:
    """Run all selected methods on all selected environments sequentially.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.

    Returns
    -------
    list[ExperimentResult]
        All collected results.
    """
    all_results: List[ExperimentResult] = []

    for env_id in args.envs:
        logger.info("=" * 60)
        logger.info("ENVIRONMENT: %s", env_id)
        logger.info("=" * 60)

        for method in args.methods:
            runner = RUNNERS.get(method)
            if runner is None:
                logger.warning("Unknown method '%s' -- skipping.", method)
                continue

            logger.info("  --> %s", method.upper())
            result = runner(env_id, args)
            all_results.append(result)

    return all_results


# ===================================================================== #
#  Argument parsing & main                                               #
# ===================================================================== #

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the master training script."""
    parser = argparse.ArgumentParser(
        description="Run all training methods on all flexible-arm environments.",
    )

    # Selection
    parser.add_argument(
        "--envs",
        nargs="+",
        default=ALL_ENVS,
        help=f"Environments to train on (default: all {len(ALL_ENVS)}).",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=ALL_METHODS,
        choices=ALL_METHODS,
        help="Methods to run (default: all).",
    )

    # RL shared
    parser.add_argument("--total-timesteps", type=int, default=500_000)
    parser.add_argument("--domain-randomization", action="store_true")
    parser.add_argument("--wandb", action="store_true")

    # PPO
    parser.add_argument("--ppo-lr", type=float, default=3e-4)
    parser.add_argument("--ppo-n-steps", type=int, default=2048)
    parser.add_argument("--ppo-batch-size", type=int, default=64)
    parser.add_argument("--ppo-n-epochs", type=int, default=10)

    # SAC
    parser.add_argument("--sac-lr", type=float, default=3e-4)
    parser.add_argument("--sac-batch-size", type=int, default=256)

    # IL shared
    parser.add_argument("--il-epochs", type=int, default=100)
    parser.add_argument("--il-lr", type=float, default=1e-4)
    parser.add_argument("--il-batch-size", type=int, default=32)
    parser.add_argument("--num-demos", type=int, default=200)

    # VLA
    parser.add_argument(
        "--vla-task",
        type=str,
        default="Pick up the red cube",
    )
    parser.add_argument("--vla-episodes", type=int, default=10)
    parser.add_argument(
        "--vla-mock",
        action="store_true",
        default=True,
        help="Use mock VLA predictions (default: True for safety).",
    )

    # Misc
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--timeout",
        type=int,
        default=7200,
        help="Max seconds per method-env run (default: 7200).",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=str(RESULTS_DIR),
    )

    return parser.parse_args()


def main() -> None:
    """Entry point."""
    args = parse_args()
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 80)
    logger.info("FLEXIBLE-ARM MASTER TRAINING SCRIPT")
    logger.info("=" * 80)
    logger.info("Environments: %s", args.envs)
    logger.info("Methods:      %s", args.methods)
    logger.info("RL timesteps: %d", args.total_timesteps)
    logger.info("IL epochs:    %d", args.il_epochs)
    logger.info("")

    t_start = time.time()
    results = run_all(args)
    total_elapsed = time.time() - t_start

    # Print comparison table
    print_comparison_table(results)

    # Save CSV
    csv_path = results_dir / "comparison_table.csv"
    save_results_csv(results, csv_path)

    # Save full JSON
    json_path = results_dir / "comparison_table.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            [asdict(r) for r in results],
            f,
            indent=2,
            default=str,
        )
    logger.info("Full results saved to %s", json_path)

    # Generate plots
    plot_path = results_dir / "comparison_bar_chart.png"
    generate_learning_curves_plot(results, plot_path)

    time_path = results_dir / "wall_time_chart.png"
    generate_wall_time_plot(results, time_path)

    # Summary
    n_success = sum(1 for r in results if r.status == "success")
    n_failed = sum(1 for r in results if r.status == "failed")
    n_skipped = sum(1 for r in results if r.status == "skipped")

    logger.info("=" * 80)
    logger.info("ALL DONE in %.1f seconds.", total_elapsed)
    logger.info(
        "  Success: %d | Failed: %d | Skipped: %d | Total: %d",
        n_success, n_failed, n_skipped, len(results),
    )
    logger.info("  CSV:  %s", csv_path)
    logger.info("  JSON: %s", json_path)
    logger.info("  Plot: %s", plot_path)
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
