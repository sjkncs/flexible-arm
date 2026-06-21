"""System Identification for Sim-to-Real Matching.

Optimize simulation parameters to minimize trajectory error between
real robot recordings and simulated robot behaviour.
"""
import numpy as np
import mujoco
from scipy.optimize import minimize
from typing import Optional
import json
import os


# ---------------------------------------------------------------------------
# Real-robot trajectory recording helpers
# ---------------------------------------------------------------------------

def load_real_trajectories(path: str) -> list[dict]:
    """Load real robot trajectories from CSV files.

    Expected CSV columns: time, qpos_0, qpos_1, ..., qvel_0, qvel_1, ...,
    (one pair per DOF).  Each file in *path* ending in ``.csv`` is treated
    as one trajectory.

    Returns
    -------
    list[dict]
        Each dict has keys ``'time'``, ``'qpos'`` (T x n_dof),
        ``'qvel'`` (T x n_dof).
    """
    import csv
    trajectories = []
    csv_files = sorted(f for f in os.listdir(path) if f.endswith('.csv'))

    for fname in csv_files:
        with open(os.path.join(path, fname), newline='') as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)

        if not rows:
            continue

        fieldnames = list(rows[0].keys())
        qpos_cols = sorted(c for c in fieldnames if c.startswith('qpos_'))
        qvel_cols = sorted(c for c in fieldnames if c.startswith('qvel_'))

        time = np.array([float(r['time']) for r in rows])
        qpos = np.array([[float(r[c]) for c in qpos_cols] for r in rows])
        qvel = np.array([[float(r[c]) for c in qvel_cols] for r in rows])

        trajectories.append({'time': time, 'qpos': qpos, 'qvel': qvel})

    return trajectories


def record_simulation_trajectory(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    action_sequence: np.ndarray,
    n_steps: int,
) -> dict:
    """Run *action_sequence* in the simulator and return the trajectory.

    Parameters
    ----------
    model : mujoco.MjModel
    data  : mujoco.MjData
    action_sequence : (n_steps, n_act) array of control inputs
    n_steps : int

    Returns
    -------
    dict with ``'time'``, ``'qpos'``, ``'qvel'`` arrays.
    """
    time_list, qpos_list, qvel_list = [], [], []

    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)

    for t in range(min(n_steps, len(action_sequence))):
        data.ctrl[:] = action_sequence[t]
        mujoco.mj_step(model, data)

        time_list.append(data.time)
        qpos_list.append(data.qpos.copy())
        qvel_list.append(data.qvel.copy())

    return {
        'time': np.array(time_list),
        'qpos': np.array(qpos_list),
        'qvel': np.array(qvel_list),
    }


# ---------------------------------------------------------------------------
# Parameter identification via optimization
# ---------------------------------------------------------------------------

class SystemIdentifier:
    """Identify simulation parameters to match real robot behaviour.

    The optimizer varies the parameters listed in *param_bounds* and
    minimises the mean squared error between simulated and real joint
    trajectories.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        real_trajectories: list[dict],
        action_sequences: list[np.ndarray],
        param_bounds: Optional[dict] = None,
    ):
        """
        Parameters
        ----------
        model / data : MuJoCo model and data objects.
        real_trajectories : list of dicts as returned by ``load_real_trajectories``.
        action_sequences  : list of (T, n_act) arrays -- one per trajectory.
        param_bounds : dict mapping parameter name to (lo, hi) tuples.
            Supported names: ``'damping'``, ``'friction'``, ``'mass_scale'``.
        """
        self.model = model
        self.data = data
        self.real_traj = real_trajectories
        self.actions = action_sequences
        self.param_bounds = param_bounds or {
            'damping': (0.001, 2.0),
            'friction': (0.001, 1.0),
            'mass_scale': (0.5, 2.0),
        }

        # Store original values so we can restore them
        self._orig_damping = model.dof_damping.copy()
        self._orig_friction = model.dof_frictionloss.copy()
        self._orig_mass = model.body_mass.copy()

        self.param_names = sorted(self.param_bounds.keys())
        self.bounds = [self.param_bounds[k] for k in self.param_names]

        self.history: list[dict] = []  # optimisation log

    # ------------------------------------------------------------------
    def _apply_params(self, params: np.ndarray):
        """Write *params* into the MuJoCo model."""
        for name, value in zip(self.param_names, params):
            if name == 'damping':
                self.model.dof_damping[:] = value
            elif name == 'friction':
                self.model.dof_frictionloss[:] = value
            elif name == 'mass_scale':
                self.model.body_mass[:] = self._orig_mass * value

    def _cost(self, params: np.ndarray) -> float:
        """Mean squared trajectory error across all trajectories."""
        self._apply_params(params)
        total_err = 0.0

        for real, actions in zip(self.real_traj, self.actions):
            sim = record_simulation_trajectory(
                self.model, self.data, actions, n_steps=len(real['time'])
            )
            # Align lengths
            n = min(len(sim['qpos']), len(real['qpos']))
            err = np.mean((sim['qpos'][:n] - real['qpos'][:n]) ** 2)
            total_err += err

        cost = total_err / max(len(self.real_traj), 1)
        self.history.append({
            'params': dict(zip(self.param_names, params.tolist())),
            'cost': float(cost),
        })
        return cost

    # ------------------------------------------------------------------
    def identify(
        self,
        method: str = 'L-BFGS-B',
        maxiter: int = 200,
        verbose: bool = True,
    ) -> dict:
        """Run the optimisation and return identified parameters.

        Parameters
        ----------
        method : scipy minimiser method (default ``'L-BFGS-B'``).
        maxiter : maximum iterations.
        verbose : print progress.

        Returns
        -------
        dict with identified parameter values and final cost.
        """
        x0 = np.array([np.mean(b) for b in self.bounds])

        if verbose:
            print(f"[SystemIdentifier] Starting optimisation ({method}, "
                  f"maxiter={maxiter}, params={self.param_names})")

        result = minimize(
            self._cost,
            x0,
            method=method,
            bounds=self.bounds,
            options={'maxiter': maxiter, 'disp': verbose},
        )

        identified = dict(zip(self.param_names, result.x.tolist()))
        if verbose:
            print(f"[SystemIdentifier] Optimisation finished: {result.message}")
            print(f"[SystemIdentifier] Identified params: {identified}")
            print(f"[SystemIdentifier] Final cost: {result.fun:.6f}")

        return {
            'identified_params': identified,
            'final_cost': float(result.fun),
            'success': bool(result.success),
            'n_evals': int(result.nfev),
        }

    # ------------------------------------------------------------------
    def apply_identified(self, params: dict):
        """Permanently apply identified parameters to the model."""
        values = np.array([params[k] for k in self.param_names])
        self._apply_params(values)
        mujoco.mj_forward(self.model, self.data)


# ---------------------------------------------------------------------------
# Comparison plotting
# ---------------------------------------------------------------------------

def plot_trajectory_comparison(
    real_traj: dict,
    sim_traj: dict,
    dof_names: Optional[list[str]] = None,
    save_path: Optional[str] = None,
):
    """Plot real vs. simulated joint trajectories side by side.

    Parameters
    ----------
    real_traj, sim_traj : dicts with 'time' and 'qpos' arrays.
    dof_names : optional labels for each DOF.
    save_path : if given, save the figure to this path.
    """
    import matplotlib.pyplot as plt

    n_dof = real_traj['qpos'].shape[1]
    if dof_names is None:
        dof_names = [f"DOF {i}" for i in range(n_dof)]

    fig, axes = plt.subplots(n_dof, 1, figsize=(10, 2.5 * n_dof), sharex=True)
    if n_dof == 1:
        axes = [axes]

    for i, ax in enumerate(axes):
        n_real = min(len(real_traj['time']), len(real_traj['qpos']))
        n_sim = min(len(sim_traj['time']), len(sim_traj['qpos']))
        ax.plot(real_traj['time'][:n_real], real_traj['qpos'][:n_real, i],
                label='Real', linewidth=1.5)
        ax.plot(sim_traj['time'][:n_sim], sim_traj['qpos'][:n_sim, i],
                label='Sim (identified)', linewidth=1.5, linestyle='--')
        ax.set_ylabel(dof_names[i])
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel('Time (s)')
    fig.suptitle('System Identification: Real vs. Simulated Trajectories',
                 fontsize=13)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[SystemIdentifier] Comparison plot saved to {save_path}")

    plt.close(fig)
    return fig


def save_identification_report(result: dict, save_path: str):
    """Write identification results to a JSON file."""
    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
    with open(save_path, 'w') as fh:
        json.dump(result, fh, indent=2)
    print(f"[SystemIdentifier] Report saved to {save_path}")
