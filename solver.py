"""
solver.py - Numerical machinery shared by the simulation engines:
simulation-control specification, sparse linear solves, Jacobian assembly
helpers, adaptive time-step control and run-control (progress / stop).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict
from typing import Callable, List, Optional

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


@dataclass
class SolverSpec:
    start_date: str = "2026-01-01"
    duration_days: float = 730.0
    dt_init: float = 1.0
    dt_min: float = 1e-3
    dt_max: float = 30.0
    max_newton: int = 12
    tol_cnv: float = 1e-3        # max local normalised residual (saturation units)
    tol_mb: float = 1e-7         # normalised global material-balance residual
    tol_well: float = 1e-4       # relative well-equation residual
    report_every_days: float = 30.0
    extra_report_days: List[float] = field(default_factory=lambda: [0, 30, 90, 180, 365, 730])
    ds_target: float = 0.15      # target max saturation change per step
    dp_target: float = 30.0      # target max pressure change per step [bar]
    max_ds_iter: float = 0.2     # Appleyard chop of saturation updates per Newton iteration
    max_dp_iter: float = 60.0    # bar
    dt_growth_max: float = 2.0
    linear_solver: str = "auto"     # auto | direct | cpr

    @staticmethod
    def from_dict(d):
        return SolverSpec(**d)


class SimulationStopped(Exception):
    pass


class RunControl:
    """Thread-safe-enough progress/stop channel between a worker and the UI."""

    def __init__(self):
        self.stop_requested = False
        self.progress = 0.0
        self.message = ""
        self.t = 0.0
        self.log: List[str] = []
        self.live = {}      # small live diagnostics for the UI

    def stop(self):
        self.stop_requested = True

    def report(self, frac, msg=None, **live):
        self.progress = float(min(max(frac, 0.0), 1.0))
        if msg:
            self.message = msg
        if live:
            self.live.update(live)

    def add_log(self, line):
        self.log.append(line)
        if len(self.log) > 400:
            del self.log[:100]


def report_times(spec: SolverSpec):
    T = spec.duration_days
    t = list(np.arange(0.0, T + 1e-9, spec.report_every_days)) if spec.report_every_days > 0 else []
    t += [x for x in spec.extra_report_days if 0 <= x <= T]
    t.append(T)
    return np.unique(np.round(np.array(t, float), 9))


class LinearSolver:
    """Sparse linear solver for the Newton system.

    * ``direct``  : SuperLU (exact; best for small systems)
    * ``cpr``     : GMRES preconditioned by a two-stage Constrained-Pressure-
      Residual (CPR) preconditioner: quasi-IMPES pressure reduction solved by
      algebraic multigrid (pyamg, falls back to sparse LU), followed by a
      block-Jacobi smoother on the full system (applied as a left block scaling,
      i.e. true-IMPES decoupling).  This is the standard
      preconditioner family of commercial fully-implicit simulators.
    * ``auto``    : direct below 2,500 unknowns, CPR above.
    Any failure of the iterative path falls back to the direct solver.
    """

    def __init__(self, kind="auto"):
        self.kind = kind
        self.n_solves = 0
        self.time = 0.0
        self.last_iters = 0
        self.total_iters = 0
        self.fallbacks = 0

    def solve(self, J, rhs, nv=None, ncell=None):
        t0 = time.perf_counter()
        self.n_solves += 1
        kind = self.kind
        if kind == "gmres-ilu":
            kind = "cpr"
        if kind == "auto":
            kind = "cpr" if (J.shape[0] > 2500 and nv is not None) else "direct"
        x = None
        if kind == "cpr" and nv is not None:
            try:
                x = self._cpr(J.tocsr(), rhs, nv, ncell)
            except Exception:
                x = None
            if x is None:
                self.fallbacks += 1
        if x is None:
            x = np.asarray(spla.spsolve(J.tocsc(), rhs, permc_spec="COLAMD"))
            self.last_iters = 1
        self.total_iters += self.last_iters
        self.time += time.perf_counter() - t0
        return x

    def _cpr(self, J, rhs, nv, n):
        """Two-stage CPR with true-IMPES decoupling.

        The system is first left-multiplied by the inverse of its cell block diagonal (and the
        well rows by their diagonal), so every cell block becomes the identity. In this scaled
        system the pressure sub-matrix is the exact IMPES-decoupled pressure operator; it is
        solved with Ruge–Stüben AMG and the remainder is smoothed by (now trivial) block Jacobi.
        """
        N = J.shape[0]
        nw = N - nv * n
        Jc = J[:nv * n, :nv * n].tocoo()
        blk = (Jc.row // nv) == (Jc.col // nv)
        D = np.zeros((n, nv, nv))
        np.add.at(D, (Jc.row[blk] // nv, Jc.row[blk] % nv, Jc.col[blk] % nv), Jc.data[blk])
        D += np.eye(nv)[None] * 1e-14
        Dinv = np.linalg.inv(D)
        dw = J.diagonal()[nv * n:]
        dw = np.where(np.abs(dw) > 0, dw, 1.0)
        base = np.arange(nv * n).reshape(n, nv)
        rows = np.repeat(base, nv, axis=1).ravel()
        cols = np.tile(base, (1, nv)).ravel()
        S = sp.block_diag([sp.csr_matrix((Dinv.ravel(), (rows, cols)), shape=(nv * n, nv * n)),
                           sp.diags(1.0 / dw)]).tocsr()
        A = (S @ J).tocsr()
        b = S @ rhs
        pidx = np.r_[nv * np.arange(n), nv * n + np.arange(nw)]
        Ap = A[pidx][:, pidx].tocsr()
        try:
            import pyamg
            ml = pyamg.ruge_stuben_solver(Ap, max_coarse=200)
            psolve = lambda r: ml.solve(r, tol=1e-6, maxiter=2, cycle="V")
        except Exception:
            lu = spla.splu(Ap.tocsc())
            psolve = lu.solve

        def M(r):
            x1 = np.zeros_like(r)
            x1[pidx] = psolve(r[pidx])
            return x1 + (r - A @ x1)          # block Jacobi on the scaled system = identity

        its = [0]

        def cb(_):
            its[0] += 1
        x, info = spla.gmres(A, b, M=spla.LinearOperator(A.shape, M), rtol=1e-8, atol=0.0,
                             restart=80, maxiter=4, callback=cb, callback_type="pr_norm")
        self.last_iters = its[0]
        if info != 0 or not np.all(np.isfinite(x)):
            return None
        if np.linalg.norm(J @ x - rhs) > 1e-6 * max(np.linalg.norm(rhs), 1e-300):
            return None
        return x


class TripletBuilder:
    """Accumulates COO triplets for a sparse Jacobian."""

    def __init__(self, size):
        self.size = size
        self.rows, self.cols, self.vals = [], [], []

    def add(self, r, c, v):
        r = np.asarray(r).ravel()
        c = np.asarray(c).ravel()
        v = np.asarray(v, dtype=float).ravel()
        if v.size:
            self.rows.append(r)
            self.cols.append(c)
            self.vals.append(v)

    def tocsr(self):
        if not self.rows:
            return sp.csr_matrix((self.size, self.size))
        r = np.concatenate(self.rows)
        c = np.concatenate(self.cols)
        v = np.concatenate(self.vals)
        return sp.csr_matrix((v, (r, c)), shape=(self.size, self.size))


def next_dt(dt, spec: SolverSpec, ds_max, dp_max, newton_its):
    """Adaptive step from the observed changes of the accepted step."""
    f = spec.dt_growth_max
    if ds_max > 1e-12:
        f = min(f, spec.ds_target / ds_max)
    if dp_max > 1e-12:
        f = min(f, spec.dp_target / dp_max)
    if newton_its > 0.7 * spec.max_newton:
        f = min(f, 0.8)
    f = max(f, 0.3)
    return float(np.clip(dt * f, spec.dt_min, spec.dt_max))
