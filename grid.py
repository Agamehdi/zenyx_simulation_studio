"""
grid.py - Structured 3D corner-aligned grid, geological properties and TPFA
transmissibilities.

Units (metric, consistent throughout the simulator)
---------------------------------------------------
length m, area m2, volume m3, permeability mD, pressure bar, time day,
viscosity cP, rate m3/day (surface or reservoir as stated).

Darcy constant: q[m3/d] = C_DARCY * k[mD] * A[m2] / (mu[cP] * L[m]) * dp[bar]
with C_DARCY = 9.869233e-16 m2/mD / 1e-3 Pa.s/cP * 1e5 Pa/bar * 86400 s/d.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field, asdict
from typing import List, Optional

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

C_DARCY = 9.869233e-16 / 1e-3 * 1e5 * 86400.0      # = 8.5270e-3
GRAVITY = 9.80665                                   # m/s2
BAR_PER_PA = 1e-5


def _layer_list(v, nz):
    v = np.atleast_1d(np.asarray(v, dtype=float))
    if v.size == 1:
        return np.full(nz, v[0])
    if v.size != nz:
        raise ValueError(f"Expected {nz} layer values, got {v.size}")
    return v


@dataclass
class FaultSpec:
    name: str = "F1"
    axis: str = "x"           # 'x': plane between column i and i+1 ; 'y': between row j and j+1
    index: int = 4            # 0-based column/row index on the low side of the fault
    start: int = 0            # 0-based range along the fault trace (j for x-faults, i for y-faults)
    end: int = -1             # inclusive, -1 = to the end
    k_top: int = 0
    k_bottom: int = -1
    multiplier: float = 0.0   # transmissibility multiplier (0 = sealing)


@dataclass
class BoxSpec:
    """Inclusive 0-based index box, used for inactive regions."""
    i0: int = 0
    i1: int = 0
    j0: int = 0
    j1: int = 0
    k0: int = 0
    k1: int = 0


@dataclass
class HeterogeneitySpec:
    enabled: bool = False
    log_perm_std: float = 0.8     # standard deviation of ln(k)
    corr_length_x: float = 3.0    # correlation length in cells
    corr_length_y: float = 3.0
    poro_perm_coupling: float = 0.25  # relative porosity variation per unit field
    seed: int = 7


@dataclass
class GridSpec:
    nx: int = 10
    ny: int = 10
    nz: int = 3
    dx: float = 50.0
    dy: float = 50.0
    dz: List[float] = field(default_factory=lambda: [8.0, 6.0, 10.0])
    top_depth: float = 2000.0
    dip_x_deg: float = 0.0
    dip_y_deg: float = 0.0
    porosity: List[float] = field(default_factory=lambda: [0.22, 0.18, 0.25])
    kx: List[float] = field(default_factory=lambda: [200.0, 80.0, 350.0])
    ky: List[float] = field(default_factory=lambda: [200.0, 80.0, 350.0])
    kz: List[float] = field(default_factory=lambda: [20.0, 8.0, 35.0])
    ntg: List[float] = field(default_factory=lambda: [1.0, 0.9, 1.0])
    rock_compressibility: float = 4.5e-5   # 1/bar
    p_ref: float = 250.0                   # bar, reference pressure for porosity
    heterogeneity: HeterogeneitySpec = field(default_factory=HeterogeneitySpec)
    faults: List[FaultSpec] = field(default_factory=list)
    inactive: List[BoxSpec] = field(default_factory=list)
    # optional full-field overrides (flattened natural order, len nx*ny*nz)
    overrides: dict = field(default_factory=dict)

    @staticmethod
    def from_dict(d: dict) -> "GridSpec":
        d = dict(d)
        d["heterogeneity"] = HeterogeneitySpec(**d.get("heterogeneity", {}))
        d["faults"] = [FaultSpec(**f) for f in d.get("faults", [])]
        d["inactive"] = [BoxSpec(**b) for b in d.get("inactive", [])]
        return GridSpec(**d)

    def to_dict(self):
        return asdict(self)


def gaussian_random_field(shape, corr_x, corr_y, seed):
    """Zero-mean, unit-variance correlated field, independent per layer."""
    rng = np.random.default_rng(seed)
    nz, ny, nx = shape
    out = np.empty(shape)
    for k in range(nz):
        w = rng.standard_normal((ny, nx))
        f = gaussian_filter(w, sigma=(max(corr_y, 1e-6) / 2.0, max(corr_x, 1e-6) / 2.0),
                            mode="reflect")
        s = f.std()
        out[k] = (f - f.mean()) / (s if s > 0 else 1.0)
    return out


class Grid:
    """Processed grid: active-cell geometry, properties and connections."""

    def __init__(self, spec: GridSpec):
        self.spec = spec
        nx, ny, nz = spec.nx, spec.ny, spec.nz
        if min(nx, ny, nz) < 1:
            raise ValueError("Grid dimensions must be >= 1")
        self.nx, self.ny, self.nz = nx, ny, nz
        self.n_total = nx * ny * nz
        dz = _layer_list(spec.dz, nz)
        self.dz_layer = dz

        # natural ordering: g = i + nx*(j + ny*k), k = 0 is the top layer
        k3, j3, i3 = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
        I, J, K = i3.ravel(), j3.ravel(), k3.ravel()
        self.I_all, self.J_all, self.K_all = I, J, K

        # ---- geometry ---------------------------------------------------
        self.DX = np.full(self.n_total, float(spec.dx))
        self.DY = np.full(self.n_total, float(spec.dy))
        self.DZ = dz[K]
        x_c = (I + 0.5) * spec.dx
        y_c = (J + 0.5) * spec.dy
        z_top_layer = np.concatenate([[0.0], np.cumsum(dz)])
        tx, ty = np.tan(np.radians(spec.dip_x_deg)), np.tan(np.radians(spec.dip_y_deg))
        self.depth_all = (spec.top_depth + x_c * tx + y_c * ty
                          + z_top_layer[K] + 0.5 * dz[K])
        self.X_all, self.Y_all = x_c, y_c
        self.bulk_all = self.DX * self.DY * self.DZ

        # ---- properties -------------------------------------------------
        poro = _layer_list(spec.porosity, nz)[K].copy()
        kx = _layer_list(spec.kx, nz)[K].copy()
        ky = _layer_list(spec.ky, nz)[K].copy()
        kz = _layer_list(spec.kz, nz)[K].copy()
        ntg = _layer_list(spec.ntg, nz)[K].copy()
        h = spec.heterogeneity
        if h.enabled:
            f = gaussian_random_field((nz, ny, nx), h.corr_length_x, h.corr_length_y, h.seed).ravel()
            mult = np.exp(h.log_perm_std * f - 0.5 * h.log_perm_std ** 2)
            kx *= mult
            ky *= mult
            kz *= mult
            poro *= np.clip(1.0 + h.poro_perm_coupling * h.log_perm_std * f / 2.0, 0.3, 1.7)
        for key, arr in (spec.overrides or {}).items():
            arr = np.asarray(arr, dtype=float)
            if arr.size != self.n_total:
                raise ValueError(f"Override '{key}' has {arr.size} values, expected {self.n_total}")
            tgt = {"PORO": poro, "PERMX": kx, "PERMY": ky, "PERMZ": kz, "NTG": ntg}.get(key.upper())
            if tgt is None:
                raise ValueError(f"Unknown property override '{key}'")
            tgt[:] = arr
        poro = np.clip(poro, 0.0, 0.6)
        self.poro_all, self.kx_all, self.ky_all, self.kz_all, self.ntg_all = poro, kx, ky, kz, ntg

        # ---- activity ---------------------------------------------------
        active = (poro > 1e-4) & (ntg > 1e-4) & ((kx > 0) | (kz > 0))
        for b in spec.inactive:
            m = ((I >= b.i0) & (I <= b.i1) & (J >= b.j0) & (J <= b.j1)
                 & (K >= b.k0) & (K <= b.k1))
            active &= ~m
        self.active_all = active
        self.act2g = np.flatnonzero(active)
        self.g2act = -np.ones(self.n_total, dtype=int)
        self.g2act[self.act2g] = np.arange(self.act2g.size)
        self.n = self.act2g.size
        if self.n == 0:
            raise ValueError("Grid has no active cells")

        a = self.act2g
        self.I, self.J, self.K = I[a], J[a], K[a]
        self.depth = self.depth_all[a]
        self.bulk = self.bulk_all[a]
        self.poro = poro[a]
        self.ntg = ntg[a]
        self.kx, self.ky, self.kz = kx[a], ky[a], kz[a]
        self.pv_ref = self.bulk * self.poro * self.ntg      # pore volume at p_ref
        self.cr = spec.rock_compressibility
        self.p_ref = spec.p_ref

        self._build_connections()

    # ------------------------------------------------------------------
    def gidx(self, i, j, k):
        return i + self.nx * (j + self.ny * k)

    def active_index(self, i, j, k):
        if not (0 <= i < self.nx and 0 <= j < self.ny and 0 <= k < self.nz):
            return -1
        return int(self.g2act[self.gidx(i, j, k)])

    def pore_volume(self, p):
        """Pore volume and derivative (linearised exponential rock compressibility)."""
        x = self.cr * (p - self.p_ref)
        pv = self.pv_ref * (1.0 + x + 0.5 * x * x)
        dpv = self.pv_ref * self.cr * (1.0 + x)
        return pv, dpv

    def _fault_multiplier(self, axis, i, j, k):
        mult = np.ones(i.size)
        for f in self.spec.faults:
            if f.axis != axis:
                continue
            kb = self.nz - 1 if f.k_bottom < 0 else f.k_bottom
            if axis == "x":
                e = self.ny - 1 if f.end < 0 else f.end
                m = (i == f.index) & (j >= f.start) & (j <= e) & (k >= f.k_top) & (k <= kb)
            else:
                e = self.nx - 1 if f.end < 0 else f.end
                m = (j == f.index) & (i >= f.start) & (i <= e) & (k >= f.k_top) & (k <= kb)
            mult[m] *= f.multiplier
        return mult

    def _build_connections(self):
        """Two-point flux approximation (harmonic averaging of half transmissibilities)."""
        L_list, R_list, T_list, D_list = [], [], [], []
        I, J, K = self.I_all, self.J_all, self.K_all
        act = self.active_all
        for axis, (di, dj, dk) in (("x", (1, 0, 0)), ("y", (0, 1, 0)), ("z", (0, 0, 1))):
            ok = act & (I + di < self.nx) & (J + dj < self.ny) & (K + dk < self.nz)
            ga = np.flatnonzero(ok)
            gb = self.gidx(I[ga] + di, J[ga] + dj, K[ga] + dk)
            keep = act[gb]
            ga, gb = ga[keep], gb[keep]
            if ga.size == 0:
                continue
            if axis == "x":
                A_a = self.DY[ga] * self.DZ[ga] * self.ntg_all[ga]
                A_b = self.DY[gb] * self.DZ[gb] * self.ntg_all[gb]
                t_a = self.kx_all[ga] * A_a / (0.5 * self.DX[ga])
                t_b = self.kx_all[gb] * A_b / (0.5 * self.DX[gb])
            elif axis == "y":
                A_a = self.DX[ga] * self.DZ[ga] * self.ntg_all[ga]
                A_b = self.DX[gb] * self.DZ[gb] * self.ntg_all[gb]
                t_a = self.ky_all[ga] * A_a / (0.5 * self.DY[ga])
                t_b = self.ky_all[gb] * A_b / (0.5 * self.DY[gb])
            else:
                A = self.DX[ga] * self.DY[ga]
                t_a = self.kz_all[ga] * A / (0.5 * self.DZ[ga])
                t_b = self.kz_all[gb] * A / (0.5 * self.DZ[gb])
            with np.errstate(divide="ignore"):
                T = C_DARCY / (1.0 / t_a + 1.0 / t_b)
            T = np.where(np.isfinite(T), T, 0.0)
            if axis in ("x", "y"):
                T = T * self._fault_multiplier(axis, I[ga], J[ga], K[ga])
            pos = T > 0
            L_list.append(self.g2act[ga[pos]])
            R_list.append(self.g2act[gb[pos]])
            T_list.append(T[pos])
            D_list.append(np.full(pos.sum(), "xyz".index(axis)))
        if L_list:
            self.L = np.concatenate(L_list).astype(int)
            self.R = np.concatenate(R_list).astype(int)
            self.T = np.concatenate(T_list)
            self.conn_dir = np.concatenate(D_list)
        else:
            self.L = self.R = np.zeros(0, dtype=int)
            self.T = np.zeros(0)
            self.conn_dir = np.zeros(0, dtype=int)
        self.dD = self.depth[self.L] - self.depth[self.R]   # depth difference across faces

    # ------------------------------------------------------------------
    def to_full(self, values, fill=np.nan):
        """Scatter active-cell values into a full (nz, ny, nx) array."""
        out = np.full(self.n_total, fill, dtype=float)
        out[self.act2g] = values
        return out.reshape(self.nz, self.ny, self.nx)

    def corner_depths(self):
        """Depth of the top surface at the (nx+1, ny+1) corner nodes (dip plane)."""
        s = self.spec
        xs = np.arange(self.nx + 1) * s.dx
        ys = np.arange(self.ny + 1) * s.dy
        X, Y = np.meshgrid(xs, ys)
        return (s.top_depth + X * np.tan(np.radians(s.dip_x_deg))
                + Y * np.tan(np.radians(s.dip_y_deg)))

    def summary(self):
        return {
            "Cells (total)": self.n_total,
            "Active cells": self.n,
            "Connections": int(self.L.size),
            "Bulk volume [m³]": float(self.bulk.sum()),
            "Pore volume [m³]": float(self.pv_ref.sum()),
            "Mean porosity": float(np.average(self.poro, weights=self.bulk)),
            "Mean kx [mD]": float(np.average(self.kx, weights=self.bulk)),
            "Depth range [m]": (float(self.depth.min()), float(self.depth.max())),
        }


def read_property_csv(text_or_file, nx, ny, nz) -> dict:
    """Read a geological property CSV.

    Accepted layouts:
      * columns ``I,J,K`` (1-based) plus any of PORO, PERMX, PERMY, PERMZ, NTG
      * no index columns: one row per cell in natural order (I fastest, then J, then K)
    Returns a dict of flattened arrays suitable for ``GridSpec.overrides``.
    """
    if isinstance(text_or_file, str):
        df = pd.read_csv(io.StringIO(text_or_file))
    else:
        df = pd.read_csv(text_or_file)
    df.columns = [c.strip().upper() for c in df.columns]
    props = [c for c in df.columns if c in ("PORO", "PERMX", "PERMY", "PERMZ", "NTG")]
    if not props:
        raise ValueError("CSV must contain at least one of PORO, PERMX, PERMY, PERMZ, NTG")
    n = nx * ny * nz
    out = {}
    if {"I", "J", "K"}.issubset(df.columns):
        i = df["I"].to_numpy(int) - 1
        j = df["J"].to_numpy(int) - 1
        k = df["K"].to_numpy(int) - 1
        if (i.min() < 0 or j.min() < 0 or k.min() < 0
                or i.max() >= nx or j.max() >= ny or k.max() >= nz):
            raise ValueError("I/J/K indices outside grid dimensions")
        g = i + nx * (j + ny * k)
        if np.unique(g).size != n:
            raise ValueError(f"CSV must define every cell exactly once ({n} cells)")
        for p in props:
            arr = np.empty(n)
            arr[g] = df[p].to_numpy(float)
            out[p] = arr.tolist()
    else:
        if len(df) != n:
            raise ValueError(f"CSV without I,J,K must have exactly {n} rows")
        for p in props:
            out[p] = df[p].to_numpy(float).tolist()
    return out
