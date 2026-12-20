"""
compositional.py - Peng-Robinson EOS, phase-stability analysis, isothermal
flash, LBC viscosity, PVT laboratory experiments and a coupled compositional
flow simulator (IMPEC, volume-balance formulation).

EOS / flash
-----------
* Peng & Robinson (1976) with the 1978 kappa for omega > 0.49, van der Waals
  mixing rules with binary interaction coefficients, optional Peneloux shift.
* Michelsen (1982) tangent-plane stability test (vapour- and liquid-like trials).
* Two-phase flash by successive substitution on K-values with a safeguarded
  Newton Rachford-Rice solver.  All routines are vectorised over many cells.
* Single-phase labelling (oil/gas) by the Li pseudo-critical temperature.
* Lohrenz-Bray-Clark (1964) viscosity.

Flow (separate engine, *not* a black-oil approximation)
------------------------------------------------------
Volume-balance IMPEC (Acs, Doleschall & Farkas 1985; Watts 1986):
  pressure:   (dVp/dp - dVt/dp) Δp + dt Σ_c Vbar_c (Σ_f F_c - Q_c) = Vt^n - Vp^n
  transport:  N_c^{n+1} = N_c^n + dt (Q_c - Σ_f F_c)        (exactly conservative)
with partial molar volumes Vbar_c and dVt/dp from the EOS, an immiscible water
phase, three-phase relative permeability and CFL-limited time steps.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from grid import Grid, GridSpec, GRAVITY
from pvt import RelPerm, RelPermSpec, P_SC, T_SC_C
from solver import RunControl, report_times
from wells import Well, WellSpec, build_wells

R_GAS = 0.08314462618          # m3 bar / (kmol K)
G_BAR = GRAVITY * 1e-5
MW_WATER = 18.015

# -----------------------------------------------------------------------------
#  Component library   Tc [K], Pc [bar], omega, MW [kg/kmol], Vc [m3/kmol]
# -----------------------------------------------------------------------------
COMPONENT_DB = {
    "CO2": (304.13, 73.77, 0.2250, 44.010, 0.0940),
    "N2":  (126.20, 33.98, 0.0370, 28.014, 0.0901),
    "C1":  (190.56, 45.99, 0.0110, 16.043, 0.0986),
    "C2":  (305.32, 48.72, 0.0990, 30.070, 0.1455),
    "C3":  (369.83, 42.48, 0.1520, 44.097, 0.2000),
    "iC4": (407.80, 36.40, 0.1860, 58.123, 0.2627),
    "nC4": (425.12, 37.96, 0.2000, 58.123, 0.2550),
    "C5":  (469.70, 33.70, 0.2520, 72.150, 0.3110),
    "C6":  (507.60, 30.25, 0.3010, 86.177, 0.3680),
    "C7+": (680.00, 21.50, 0.5200, 180.00, 0.7000),
}
DEFAULT_COMPONENTS = list(COMPONENT_DB)


def default_bip(names):
    nc = len(names)
    k = np.zeros((nc, nc))
    for a in range(nc):
        for b in range(nc):
            if a == b:
                continue
            na, nb = names[a], names[b]
            s = {na, nb}
            if "CO2" in s and "N2" in s:
                v = -0.017
            elif "CO2" in s:
                other = nb if na == "CO2" else na
                v = 0.105 if other == "C1" else 0.13
            elif "N2" in s:
                other = nb if na == "N2" else na
                v = 0.025 if other == "C1" else (0.01 if other == "C2" else 0.09)
            elif "C1" in s and "C7+" in s:
                v = 0.035
            elif "C7+" in s:
                v = 0.005
            else:
                v = 0.0
            k[a, b] = v
    return k


@dataclass
class CompFluidSpec:
    components: List[str] = field(default_factory=lambda: list(DEFAULT_COMPONENTS))
    z_init: List[float] = field(default_factory=lambda: [0.02, 0.005, 0.40, 0.08, 0.06, 0.015,
                                                          0.03, 0.03, 0.04, 0.32])
    temperature_C: float = 90.0
    # optional per-component overrides: {name: [Tc, Pc, omega, MW, Vc]}
    overrides: Dict[str, List[float]] = field(default_factory=dict)
    bip: Optional[List[List[float]]] = None
    volume_shift: Optional[List[float]] = None       # Peneloux c_i, m3/kmol
    inj_gas: Dict[str, float] = field(default_factory=lambda: {"CO2": 1.0})
    water_density: float = 1030.0
    water_compressibility: float = 4.5e-5
    water_viscosity: float = 0.42
    water_p_ref: float = 250.0

    @staticmethod
    def from_dict(d):
        return CompFluidSpec(**d)


class PengRobinson:
    def __init__(self, spec: CompFluidSpec):
        self.spec = spec
        self.names = list(spec.components)
        nc = len(self.names)
        props = []
        for nm in self.names:
            if nm in spec.overrides:
                props.append(spec.overrides[nm])
            elif nm in COMPONENT_DB:
                props.append(COMPONENT_DB[nm])
            else:
                raise ValueError(f"Unknown component '{nm}' and no override given")
        props = np.array(props, float)
        self.Tc, self.Pc, self.w, self.MW, self.Vc = props.T
        self.nc = nc
        self.kij = np.array(spec.bip, float) if spec.bip is not None else default_bip(self.names)
        if self.kij.shape != (nc, nc):
            raise ValueError("BIP matrix has wrong shape")
        self.c = np.array(spec.volume_shift, float) if spec.volume_shift else np.zeros(nc)
        w = self.w
        self.kappa = np.where(w <= 0.49, 0.37464 + 1.54226 * w - 0.26992 * w ** 2,
                              0.379642 + 1.48503 * w - 0.164423 * w ** 2 + 0.016666 * w ** 3)
        self.b = 0.07780 * R_GAS * self.Tc / self.Pc
        self.T_default = spec.temperature_C + 273.15

    # ----------------------------------------------------------------- core
    def _a(self, T):
        T = np.atleast_1d(np.asarray(T, float))
        alpha = (1 + self.kappa[None, :] * (1 - np.sqrt(T[:, None] / self.Tc[None, :]))) ** 2
        ai = 0.45724 * R_GAS ** 2 * self.Tc ** 2 / self.Pc * alpha       # (nT, nc)
        aij = np.sqrt(ai[:, :, None] * ai[:, None, :]) * (1 - self.kij)[None]
        return aij

    def _AB(self, x, p, T):
        n = x.shape[0]
        T = np.broadcast_to(np.atleast_1d(np.asarray(T, float)), (n,)) if np.ndim(T) else np.full(n, float(T))
        if np.all(T == T[0]):
            aij = np.broadcast_to(self._a(T[:1]), (n, self.nc, self.nc))
        else:
            aij = self._a(T)
        sa = np.einsum("nij,nj->ni", aij, x)           # Σ_j x_j a_ij
        am = np.einsum("ni,ni->n", x, sa)
        bm = x @ self.b
        RT = R_GAS * T
        A = am * p / RT ** 2
        B = bm * p / RT
        return A, B, am, bm, sa, T

    @staticmethod
    def cubic_roots(A, B):
        """Real roots of the PR cubic; returns (zmin, zmax) (equal when one root)."""
        a2 = -(1 - B)
        a1 = A - 3 * B ** 2 - 2 * B
        a0 = -(A * B - B ** 2 - B ** 3)
        q = (3 * a1 - a2 ** 2) / 9
        r = (9 * a2 * a1 - 27 * a0 - 2 * a2 ** 3) / 54
        D = q ** 3 + r ** 2
        zmin = np.empty_like(A)
        zmax = np.empty_like(A)
        one = D > 0
        if np.any(one):
            sD = np.sqrt(D[one])
            S = np.cbrt(r[one] + sD)
            Tt = np.cbrt(r[one] - sD)
            z = S + Tt - a2[one] / 3
            zmin[one] = z
            zmax[one] = z
        three = ~one
        if np.any(three):
            qq = np.minimum(q[three], -1e-300)
            th = np.arccos(np.clip(r[three] / np.sqrt(-qq ** 3), -1, 1))
            sq = 2 * np.sqrt(-qq)
            z1 = sq * np.cos(th / 3) - a2[three] / 3
            z2 = sq * np.cos((th + 2 * np.pi) / 3) - a2[three] / 3
            z3 = sq * np.cos((th + 4 * np.pi) / 3) - a2[three] / 3
            zs = np.sort(np.stack([z1, z2, z3], 1), axis=1)
            Bt = B[three]
            lo = np.where(zs[:, 0] > Bt, zs[:, 0], np.where(zs[:, 1] > Bt, zs[:, 1], zs[:, 2]))
            zmin[three] = lo
            zmax[three] = zs[:, 2]
        # one Newton polish
        for zz in (zmin, zmax):
            f = zz ** 3 + a2 * zz ** 2 + a1 * zz + a0
            df = 3 * zz ** 2 + 2 * a2 * zz + a1
            ok = np.abs(df) > 1e-14
            zz[ok] -= f[ok] / df[ok]
        zmin = np.maximum(zmin, B + 1e-12)
        zmax = np.maximum(zmax, B + 1e-12)
        return zmin, zmax

    def _lnphi_z(self, Z, A, B, am, bm, sa):
        s2 = np.sqrt(2.0)
        bi_b = self.b[None, :] / bm[:, None]
        t = A / (2 * s2 * B)
        lg = np.log((Z + (1 + s2) * B) / (Z + (1 - s2) * B))
        return (bi_b * (Z - 1)[:, None] - np.log(Z - B)[:, None]
                - (t * lg)[:, None] * (2 * sa / am[:, None] - bi_b))

    def lnphi(self, x, p, T=None, phase="G"):
        """ln fugacity coefficients. phase: 'L' (smallest Z), 'V' (largest Z), 'G' (min Gibbs)."""
        T = self.T_default if T is None else T
        x = np.asarray(x, float)
        p = np.broadcast_to(np.asarray(p, float), (x.shape[0],))
        A, B, am, bm, sa, Tv = self._AB(x, p, T)
        zmin, zmax = self.cubic_roots(A, B)
        if phase == "L":
            Z = zmin
            return self._lnphi_z(Z, A, B, am, bm, sa), Z
        if phase == "V":
            Z = zmax
            return self._lnphi_z(Z, A, B, am, bm, sa), Z
        l1 = self._lnphi_z(zmin, A, B, am, bm, sa)
        l2 = self._lnphi_z(zmax, A, B, am, bm, sa)
        g1 = np.sum(x * l1, axis=1)
        g2 = np.sum(x * l2, axis=1)
        pick = g1 <= g2
        Z = np.where(pick, zmin, zmax)
        return np.where(pick[:, None], l1, l2), Z

    def molar_density(self, x, Z, p, T=None):
        """kmol/m3 with Peneloux volume shift."""
        T = self.T_default if T is None else T
        v = Z * R_GAS * T / p - x @ self.c
        return 1.0 / v

    def wilson_k(self, p, T=None):
        T = self.T_default if T is None else T
        p = np.atleast_1d(p)
        T = np.atleast_1d(T)
        return (self.Pc[None, :] / p[:, None]) * np.exp(5.373 * (1 + self.w[None, :])
                                                         * (1 - self.Tc[None, :] / T[:, None]))

    def pseudo_tc(self, z):
        """Li's pseudo-critical temperature, used to label single-phase fluids."""
        num = z @ (self.Vc * self.Tc)
        den = z @ self.Vc
        return num / den

    # -------------------------------------------------------------- viscosity
    def lbc_viscosity(self, x, xi, T=None):
        """Lohrenz-Bray-Clark viscosity [cP]; xi = molar density [kmol/m3]."""
        T = self.T_default if T is None else T
        T = np.atleast_1d(T)[:, None] if np.ndim(T) else T
        Pc_atm = self.Pc / 1.01325
        zeta_i = self.Tc ** (1 / 6) / (np.sqrt(self.MW) * Pc_atm ** (2 / 3))
        Tr = T / self.Tc
        mu_i = np.where(Tr <= 1.5, 34e-5 * Tr ** 0.94, 17.78e-5 * (4.58 * Tr - 1.67) ** 0.625) / zeta_i
        sm = np.sqrt(self.MW)
        mu0 = (x * mu_i * sm).sum(1) / (x @ sm)
        Tpc = x @ self.Tc
        Ppc = x @ Pc_atm
        Mm = x @ self.MW
        zeta = Tpc ** (1 / 6) / (np.sqrt(Mm) * Ppc ** (2 / 3))
        rr = xi * (x @ self.Vc)
        poly = (0.1023 + 0.023364 * rr + 0.058533 * rr ** 2 - 0.040758 * rr ** 3
                + 0.0093324 * rr ** 4)
        return mu0 + (poly ** 4 - 1e-4) / zeta


# =============================================================================
#  Stability and flash
# =============================================================================
def rachford_rice(z, K, beta0=None, iters=60):
    """Safeguarded Newton solution of Σ z(K-1)/(1+β(K-1)) = 0 (negative flash allowed)."""
    Km1 = K - 1.0
    Kmax = K.max(1)
    Kmin = K.min(1)
    lo = 1.0 / (1.0 - Kmax) + 1e-12
    hi = 1.0 / (1.0 - Kmin) - 1e-12
    lo = np.where(Kmax <= 1.0, -1e3, lo)
    hi = np.where(Kmin >= 1.0, 1e3, hi)
    b = np.clip(0.5 if beta0 is None else beta0, lo, hi)
    b = np.where(np.isfinite(b), b, 0.5 * (lo + hi))
    for _ in range(iters):
        den = 1.0 + b[:, None] * Km1
        f = np.sum(z * Km1 / den, 1)
        df = -np.sum(z * Km1 ** 2 / den ** 2, 1)
        # f is decreasing in beta: update bracket
        lo = np.where(f > 0, b, lo)
        hi = np.where(f < 0, b, hi)
        bn = b - f / np.where(df != 0, df, -1e-30)
        bad = (bn <= lo) | (bn >= hi) | ~np.isfinite(bn)
        bn = np.where(bad, 0.5 * (lo + hi), bn)
        if np.max(np.abs(bn - b)) < 1e-13:
            b = bn
            break
        b = bn
    return b


def stability_test(eos: PengRobinson, z, p, T=None, K0=None, iters=120):
    """Michelsen tangent-plane test. Returns (unstable mask, K estimate)."""
    n = z.shape[0]
    zc = np.maximum(z, 1e-20)
    lnphi_z, _ = eos.lnphi(zc, p, T, "G")
    d = np.log(zc) + lnphi_z
    K = eos.wilson_k(p, T) if K0 is None else K0
    K = np.broadcast_to(K, z.shape)
    unstable = np.zeros(n, bool)
    Kout = np.array(K, copy=True)
    best = np.zeros(n)
    for trial in ("V", "L"):
        W = zc * K if trial == "V" else zc / K
        active = np.ones(n, bool)
        for _ in range(iters):
            if not np.any(active):
                break
            idx = np.flatnonzero(active)
            Wa = W[idx]
            w = Wa / Wa.sum(1, keepdims=True)
            lp, _ = eos.lnphi(w, p[idx] if np.ndim(p) else p,
                              T[idx] if (T is not None and np.ndim(T)) else T, "G")
            lnW = d[idx] - lp
            Wn = np.exp(np.clip(lnW, -700, 700))
            err = np.max(np.abs(np.log(Wn) - np.log(np.maximum(Wa, 1e-300))), 1)
            W[idx] = Wn
            triv = np.sum((np.log(Wn / Wn.sum(1, keepdims=True)) - np.log(zc[idx])) ** 2, 1) < 1e-8
            done = (err < 1e-10) | triv
            active[idx[done]] = False
        S = W.sum(1)
        triv = np.sum((np.log(W / S[:, None]) - np.log(zc)) ** 2, 1) < 1e-6
        uns = (S > 1.0 + 1e-8) & ~triv
        take = uns & (S > best)
        w = W / S[:, None]
        Ktrial = w / zc if trial == "V" else zc / w
        Kout[take] = Ktrial[take]
        best = np.where(take, S, best)
        unstable |= uns
    return unstable, Kout


@dataclass
class FlashResult:
    beta: np.ndarray        # vapour mole fraction (0 liquid ... 1 vapour)
    x: np.ndarray           # liquid composition
    y: np.ndarray           # vapour composition
    K: np.ndarray
    ZL: np.ndarray
    ZV: np.ndarray
    two_phase: np.ndarray
    iterations: int
    converged: np.ndarray


def flash(eos: PengRobinson, z, p, T=None, K0=None, check_stability=True, iters=400, tol=1e-12):
    """Isothermal two-phase flash, vectorised over rows of ``z``.

    Cells deemed stable are returned as single phase (β = 0 for oil-like, 1 for
    gas-like by Li's criterion).  ``K0`` (e.g. previous time step) is used as
    the initial guess; a stability test is run for rows without a usable guess
    or whose flash collapses to a single phase.
    """
    z = np.asarray(z, float)
    n, nc = z.shape
    p = np.broadcast_to(np.asarray(p, float), (n,)).copy()
    Tarr = None if T is None else np.broadcast_to(np.asarray(T, float), (n,)).copy()
    Tv = eos.T_default if T is None else Tarr
    zc = np.maximum(z, 1e-20)
    zc = zc / zc.sum(1, keepdims=True)

    have_k = np.zeros(n, bool)
    K = eos.wilson_k(p, Tv) * np.ones((n, nc))
    if K0 is not None:
        K0 = np.asarray(K0, float)
        good = np.all(np.isfinite(K0), 1) & (np.max(np.abs(np.log(np.maximum(K0, 1e-300))), 1) > 1e-3)
        K[good] = K0[good]
        have_k = good
    two = have_k.copy()
    need = ~have_k
    if check_stability and np.any(need):
        idx = np.flatnonzero(need)
        uns, Ks = stability_test(eos, zc[idx], p[idx], None if Tarr is None else Tarr[idx])
        two[idx[uns]] = True
        K[idx[uns]] = Ks[uns]
    beta = np.full(n, np.nan)
    conv = np.ones(n, bool)
    it_total = 0
    for attempt in range(2):
        idx = np.flatnonzero(two & ~np.isfinite(beta))
        if idx.size == 0:
            break
        Ki = K[idx]
        zi = zc[idx]
        pi = p[idx]
        Ti = None if Tarr is None else Tarr[idx]
        b = rachford_rice(zi, Ki)
        active = np.ones(idx.size, bool)
        cv = np.zeros(idx.size, bool)
        for it in range(iters):
            a = np.flatnonzero(active)
            if a.size == 0:
                break
            it_total = max(it_total, it + 1)
            b[a] = rachford_rice(zi[a], Ki[a], b[a])
            den = 1.0 + b[a, None] * (Ki[a] - 1.0)
            x = zi[a] / den
            y = Ki[a] * x
            x /= x.sum(1, keepdims=True)
            y /= y.sum(1, keepdims=True)
            lpl, _ = eos.lnphi(x, pi[a], None if Ti is None else Ti[a], "L")
            lpv, _ = eos.lnphi(y, pi[a], None if Ti is None else Ti[a], "V")
            lnKn = lpl - lpv
            err = np.sum((lnKn - np.log(Ki[a])) ** 2, 1)
            Ki[a] = np.exp(lnKn)
            trivial = np.max(np.abs(lnKn), 1) < 1e-4
            done = (err < tol) | trivial
            cv[a[done & ~trivial]] = True
            # trivial solution -> single phase
            tr = a[trivial]
            if tr.size:
                b[tr] = np.nan
            active[a[done]] = False
        bfin = rachford_rice(zi, Ki, np.where(np.isfinite(b), b, 0.5))
        bfin = np.where(np.isfinite(b), bfin, np.nan)
        K[idx] = Ki
        conv[idx] = cv | ~np.isfinite(b)
        beta[idx] = bfin
        # rows whose flash left (0,1): single phase -> verify by stability once
        out = idx[~((bfin > 0) & (bfin < 1))]
        if out.size and check_stability and attempt == 0:
            uns, Ks = stability_test(eos, zc[out], p[out], None if Tarr is None else Tarr[out])
            two[out] = uns
            K[out[uns]] = Ks[uns]
            beta[out[uns]] = np.nan
            two[out[~uns]] = False
        else:
            two[out] = False
    two &= np.isfinite(beta) & (beta > 0) & (beta < 1)
    # single phase labelling
    sp_rows = ~two
    Tpc = eos.pseudo_tc(zc)
    Tcmp = eos.T_default if Tarr is None else Tarr
    is_gas = Tcmp > Tpc
    beta = np.where(two, beta, np.where(is_gas, 1.0, 0.0))
    den = 1.0 + beta[:, None] * (K - 1.0)
    x = np.where(two[:, None], zc / den, zc)
    y = np.where(two[:, None], K * x, zc)
    x /= x.sum(1, keepdims=True)
    y /= y.sum(1, keepdims=True)
    _, ZL = eos.lnphi(x, p, Tarr, "L")
    _, ZV = eos.lnphi(y, p, Tarr, "V")
    # a single-phase fluid uses the minimum-Gibbs root
    if np.any(sp_rows):
        _, Zg = eos.lnphi(zc[sp_rows], p[sp_rows], None if Tarr is None else Tarr[sp_rows], "G")
        ZL[sp_rows] = Zg
        ZV[sp_rows] = Zg
    return FlashResult(beta, x, y, K, ZL, ZV, two, it_total, conv)


# =============================================================================
#  PVT laboratory experiments (standalone tool)
# =============================================================================
def saturation_pressure(eos, z, T=None, p_hi=700.0, p_lo=1.0, n_scan=120):
    """Upper saturation pressure (bubble or dew) by stability scan + bisection."""
    z = np.asarray(z, float)[None, :]
    ps = np.linspace(p_hi, p_lo, n_scan)
    Z = np.repeat(z, n_scan, 0)
    Tarr = None if T is None else np.full(n_scan, T)
    uns, _ = stability_test(eos, Z, ps, Tarr)
    if not np.any(uns):
        return np.nan, "single phase"
    i = int(np.argmax(uns))
    if i == 0:
        return np.nan, "two-phase at p_hi"
    a, b = ps[i], ps[i - 1]          # a unstable, b stable
    for _ in range(40):
        m = 0.5 * (a + b)
        u, _ = stability_test(eos, z, np.array([m]), None if T is None else np.array([T]))
        if u[0]:
            a = m
        else:
            b = m
        if b - a < 1e-4:
            break
    psat = 0.5 * (a + b)
    fr = flash(eos, z, np.array([psat - 0.05]), None if T is None else np.array([T]))
    kind = "bubble point" if fr.beta[0] < 0.5 else "dew point"
    return psat, kind


def phase_diagram(eos, z, T_range_C=(0.0, 400.0), p_range=(1.0, 600.0), nT=45, nP=60):
    """Vapour mole fraction on a (T, p) grid; NaN outside the two-phase region."""
    Ts = np.linspace(T_range_C[0], T_range_C[1], nT) + 273.15
    Ps = np.linspace(p_range[0], p_range[1], nP)
    TT, PP = np.meshgrid(Ts, Ps)
    Z = np.repeat(np.asarray(z, float)[None, :], TT.size, 0)
    fr = flash(eos, Z, PP.ravel(), TT.ravel())
    beta = np.where(fr.two_phase, fr.beta, np.nan).reshape(PP.shape)
    # liquid volume fraction
    xiL = eos.molar_density(fr.x, fr.ZL, PP.ravel(), TT.ravel())
    xiV = eos.molar_density(fr.y, fr.ZV, PP.ravel(), TT.ravel())
    vl = (1 - fr.beta) / xiL
    vv = fr.beta / xiV
    lvf = np.where(fr.two_phase, vl / (vl + vv), np.nan).reshape(PP.shape)
    single_gas = (~fr.two_phase & (fr.beta > 0.5)).reshape(PP.shape)
    return Ts - 273.15, Ps, beta, lvf, single_gas


def cce_experiment(eos, z, T=None, p_values=None):
    """Constant-composition expansion: relative volume, liquid dropout, Z, densities."""
    z = np.asarray(z, float)
    psat, kind = saturation_pressure(eos, z, T)
    if p_values is None:
        top = (psat if np.isfinite(psat) else 300.0) * 1.6
        p_values = np.linspace(top, 10.0, 60)
    p_values = np.asarray(p_values, float)
    Z = np.repeat(z[None, :], p_values.size, 0)
    fr = flash(eos, Z, p_values, None if T is None else np.full(p_values.size, T))
    xiL = eos.molar_density(fr.x, fr.ZL, p_values, T)
    xiV = eos.molar_density(fr.y, fr.ZV, p_values, T)
    vL = (1 - fr.beta) / xiL
    vV = fr.beta / xiV
    vt = vL + vV
    if np.isfinite(psat):
        fs = flash(eos, z[None, :], np.array([psat + 1e-3]), None if T is None else np.array([T]))
        xs = eos.molar_density(fs.x, fs.ZL, np.array([psat + 1e-3]), T)
        xv = eos.molar_density(fs.y, fs.ZV, np.array([psat + 1e-3]), T)
        vsat = float(((1 - fs.beta) / xs + fs.beta / xv)[0])
    else:
        vsat = float(vt[0])
    rhoL = xiL * (fr.x @ eos.MW)
    rhoV = xiV * (fr.y @ eos.MW)
    muL = eos.lbc_viscosity(fr.x, xiL, T)
    muV = eos.lbc_viscosity(fr.y, xiV, T)
    df = pd.DataFrame({"p": p_values, "rel_volume": vt / vsat,
                       "liquid_volume_frac": np.where(fr.two_phase, vL / vt, np.where(fr.beta < 0.5, 1.0, 0.0)),
                       "vapor_mole_frac": fr.beta, "rho_L": np.where(fr.beta < 1, rhoL, np.nan),
                       "rho_V": np.where(fr.beta > 0, rhoV, np.nan),
                       "mu_L": np.where(fr.beta < 1, muL, np.nan), "mu_V": np.where(fr.beta > 0, muV, np.nan),
                       "two_phase": fr.two_phase})
    return df, psat, kind


def separator_flash(eos, z, p=P_SC, T_C=T_SC_C):
    """Single-stage flash to standard conditions: returns (liquid kmol, vapour kmol,
    stock-tank oil volume per kmol feed [m3], gas volume per kmol feed [sm3])."""
    z = np.atleast_2d(z)
    T = T_C + 273.15
    fr = flash(eos, z, np.full(z.shape[0], p), np.full(z.shape[0], T))
    xiL = eos.molar_density(fr.x, fr.ZL, p, T)
    vo = (1 - fr.beta) / xiL
    vg = fr.beta * R_GAS * T / p          # ideal gas at standard conditions
    return fr.beta, vo, vg


# =============================================================================
#  Compositional flow model
# =============================================================================
@dataclass
class CompInitSpec:
    p_datum: float = 300.0
    datum_depth: float = 2000.0
    sw: List[float] = field(default_factory=lambda: [0.20])

    @staticmethod
    def from_dict(d):
        return CompInitSpec(**d)


@dataclass
class CompSolverSpec:
    start_date: str = "2026-01-01"
    duration_days: float = 365.0
    dt_init: float = 0.2
    dt_max: float = 10.0
    cfl: float = 0.5
    dp_target: float = 20.0
    report_every_days: float = 30.0
    extra_report_days: List[float] = field(default_factory=lambda: [0, 30, 90, 180, 365])
    max_steps: int = 20000

    @staticmethod
    def from_dict(d):
        return CompSolverSpec(**d)


@dataclass
class CompModelSpec:
    name: str = "Compositional Gas Injection"
    description: str = ""
    grid: GridSpec = field(default_factory=lambda: GridSpec(nx=10, ny=10, nz=3))
    fluid: CompFluidSpec = field(default_factory=CompFluidSpec)
    relperm: RelPermSpec = field(default_factory=RelPermSpec)
    init: CompInitSpec = field(default_factory=CompInitSpec)
    wells: List[WellSpec] = field(default_factory=list)
    solver: CompSolverSpec = field(default_factory=CompSolverSpec)

    def to_dict(self):
        d = asdict(self)
        d["mode"] = "compositional"
        return d

    @staticmethod
    def from_dict(d):
        d = dict(d)
        d.pop("mode", None)
        return CompModelSpec(
            name=d.get("name", "Compositional"), description=d.get("description", ""),
            grid=GridSpec.from_dict(d.get("grid", {})),
            fluid=CompFluidSpec.from_dict(d.get("fluid", {})),
            relperm=RelPermSpec.from_dict(d.get("relperm", {})),
            init=CompInitSpec.from_dict(d.get("init", {})),
            wells=[WellSpec.from_dict(w) for w in d.get("wells", [])],
            solver=CompSolverSpec.from_dict(d.get("solver", {})))

    def copy(self):
        return CompModelSpec.from_dict(copy.deepcopy(self.to_dict()))


class CompositionalModel:
    def __init__(self, spec: CompModelSpec):
        self.spec = spec
        self.grid = Grid(spec.grid)
        self.eos = PengRobinson(spec.fluid)
        self.kr = RelPerm(spec.relperm)
        self.wells = build_wells(spec.wells, self.grid)
        for w in self.wells:
            if not w.is_injector and w.spec.control != "BHP":
                raise ValueError(f"{w.name}: compositional producers run on BHP control "
                                 f"(rate control is available in the black-oil engine)")
        self.n = self.grid.n
        self.nc = self.eos.nc
        z = np.asarray(spec.fluid.z_init, float)
        if z.size != self.nc:
            raise ValueError("z_init length must equal number of components")
        if abs(z.sum() - 1) > 1e-6:
            raise ValueError(f"Initial mole fractions sum to {z.sum():.4f}, not 1")
        self.z0 = z / z.sum()
        inj = np.zeros(self.nc)
        for k, v in spec.fluid.inj_gas.items():
            if k not in self.eos.names:
                raise ValueError(f"Injection gas component {k} not in component list")
            inj[self.eos.names.index(k)] = v
        if inj.sum() <= 0:
            raise ValueError("Injection gas composition is empty")
        self.z_inj = inj / inj.sum()
        self.T = self.eos.T_default
        self.T_sc = T_SC_C + 273.15

    # ------------------------------------------------------------ water
    def water_xi(self, p):
        f = self.spec.fluid
        rho = f.water_density * np.exp(f.water_compressibility * (p - f.water_p_ref))
        return rho / MW_WATER, rho

    # ------------------------------------------------------------ state eval
    def evaluate(self, p, N, Nw, K0=None, tol=1e-14):
        """Phase split and volumes of every cell."""
        Nh = N.sum(1)
        z = N / Nh[:, None]
        fr = flash(self.eos, z, p, K0=K0, tol=tol)
        xiL = self.eos.molar_density(fr.x, fr.ZL, p)
        xiV = self.eos.molar_density(fr.y, fr.ZV, p)
        VL = Nh * (1 - fr.beta) / xiL
        VV = Nh * fr.beta / xiV
        xiw, rhow = self.water_xi(p)
        Vw = Nw / xiw
        Vt = VL + VV + Vw
        return dict(fr=fr, z=z, Nh=Nh, xiL=xiL, xiV=xiV, VL=VL, VV=VV, Vw=Vw, Vt=Vt,
                    xiw=xiw, rhow=rhow)

    def full_props(self, p, N, Nw, K0=None):
        ev = self.evaluate(p, N, Nw, K0)
        fr = ev["fr"]
        so = ev["VL"] / ev["Vt"]
        sg = ev["VV"] / ev["Vt"]
        sw = ev["Vw"] / ev["Vt"]
        ev.update(so=so, sg=sg, sw=sw)
        ev["rhoL"] = ev["xiL"] * (fr.x @ self.eos.MW)
        ev["rhoV"] = ev["xiV"] * (fr.y @ self.eos.MW)
        ev["muL"] = self.eos.lbc_viscosity(fr.x, ev["xiL"])
        ev["muV"] = self.eos.lbc_viscosity(fr.y, ev["xiV"])
        krw, kro, krg = self.kr.evaluate(sw, sg)
        ev.update(krw=krw, kro=kro, krg=krg)
        ev["lamL"] = kro / ev["muL"]
        ev["lamV"] = krg / ev["muV"]
        ev["lamW"] = krw / self.spec.fluid.water_viscosity
        return ev

    def derivatives(self, p, N, Nw, ev):
        """dVt/dp and partial molar volumes Vbar_c (numerical, warm-started, batched)."""
        n, nc = N.shape
        K = ev["fr"].K
        dp = 1e-4 * np.maximum(p, 1.0)
        eps = 1e-5 * ev["Nh"]
        # batch: [p + dp] + nc perturbations of N
        Pb = [p, p + dp]
        Nb = [N, N]
        for c in range(nc):
            Pb.append(p)
            Nc = N.copy()
            Nc[:, c] += eps
            Nb.append(Nc)
        Pb = np.concatenate(Pb)
        Nb = np.concatenate(Nb)
        Kb = np.tile(K, (nc + 2, 1))
        two = np.tile(ev["fr"].two_phase, nc + 2)
        Kb[~two] = np.nan        # single-phase rows: full stability path
        evb = self.evaluate(Pb, Nb, np.tile(Nw, nc + 2), K0=Kb, tol=1e-24)
        Vhc_b = (evb["VL"] + evb["VV"]).reshape(nc + 2, n)
        Vhc0 = Vhc_b[0]
        dVt_dp = (Vhc_b[1] - Vhc0) / dp - ev["Vw"] * self.spec.fluid.water_compressibility
        Vbar = ((Vhc_b[2:] - Vhc0[None, :]) / eps[None, :]).T      # (n, nc)
        Vbar_w = 1.0 / ev["xiw"]
        return dVt_dp, Vbar, Vbar_w

    def initial_state(self):
        g = self.grid
        ini = self.spec.init
        sw = np.atleast_1d(np.asarray(ini.sw, float))
        sw = np.full(g.n, sw[0]) if sw.size == 1 else sw[g.K]
        p = np.full(g.n, ini.p_datum)
        z = np.repeat(self.z0[None, :], g.n, 0)
        for _ in range(20):
            fr = flash(self.eos, z, p)
            xiL = self.eos.molar_density(fr.x, fr.ZL, p)
            xiV = self.eos.molar_density(fr.y, fr.ZV, p)
            rhoL = xiL * (fr.x @ self.eos.MW)
            rhoV = xiV * (fr.y @ self.eos.MW)
            vl = (1 - fr.beta) / xiL
            vv = fr.beta / xiV
            rho = (rhoL * vl + rhoV * vv) / (vl + vv)
            p_new = ini.p_datum + rho * G_BAR * (g.depth - ini.datum_depth)
            if np.max(np.abs(p_new - p)) < 1e-6:
                p = p_new
                break
            p = p_new
        pv, _ = g.pore_volume(p)
        fr = flash(self.eos, z, p)
        xiL = self.eos.molar_density(fr.x, fr.ZL, p)
        xiV = self.eos.molar_density(fr.y, fr.ZV, p)
        v_per_mol = (1 - fr.beta) / xiL + fr.beta / xiV
        Nh = pv * (1 - sw) / v_per_mol
        N = Nh[:, None] * z
        xiw, _ = self.water_xi(p)
        Nw = pv * sw * xiw
        return p, N, Nw


class CompResults:
    def __init__(self, model: CompositionalModel):
        self.mode = "compositional"
        self.model_name = model.spec.name
        self.spec_dict = model.spec.to_dict()
        self.grid = model.grid
        self.components = model.eos.names
        self.well_names = [w.name for w in model.wells]
        self.well_kinds = {w.name: ("injector" if w.is_injector else "producer") for w in model.wells}
        self.well_fluid = {w.name: w.spec.inj_fluid for w in model.wells}
        self.well_cells = {w.name: w.cells.tolist() for w in model.wells}
        self.report_t = []
        self.snap = {k: [] for k in ("p", "sw", "sg", "so", "zC1", "zinj", "xiL")}
        self.steps, self.field, self.wells, self.events = [], [], [], []
        self.status = "running"
        self.message = ""

    def add_snapshot(self, t, p, ev, model):
        self.report_t.append(float(t))
        self.snap["p"].append(p.astype(np.float32).copy())
        self.snap["sw"].append(ev["sw"].astype(np.float32))
        self.snap["sg"].append(ev["sg"].astype(np.float32))
        self.snap["so"].append(ev["so"].astype(np.float32))
        names = model.eos.names
        c1 = names.index("C1") if "C1" in names else 0
        self.snap["zC1"].append(ev["z"][:, c1].astype(np.float32))
        main_inj = int(np.argmax(model.z_inj))
        self.snap["zinj"].append(ev["z"][:, main_inj].astype(np.float32))
        self.snap["xiL"].append(ev["xiL"].astype(np.float32))

    @property
    def steps_df(self):
        return pd.DataFrame(self.steps)

    @property
    def field_df(self):
        return pd.DataFrame(self.field)

    @property
    def wells_df(self):
        return pd.DataFrame(self.wells)


def run_compositional(spec: CompModelSpec, control: Optional[RunControl] = None) -> CompResults:
    control = control or RunControl()
    t0w = time.perf_counter()
    model = CompositionalModel(spec)
    g, eos, sv = model.grid, model.eos, spec.solver
    n, nc = model.n, model.nc
    res = CompResults(model)
    L, R, T, dD = g.L, g.R, g.T, g.dD

    p, N, Nw = model.initial_state()
    ev = model.full_props(p, N, Nw)
    res.add_snapshot(0.0, p, ev, model)
    N0_tot = N.sum(0).copy()
    Nw0 = Nw.sum()
    # surface volumes in place (separator flash of every cell's fluid)
    bsep, vo_sep, vg_sep = separator_flash(eos, N / N.sum(1, keepdims=True))
    res.ooip = float(np.sum(N.sum(1) * vo_sep))
    res.ogip = float(np.sum(N.sum(1) * vg_sep))
    res.owip = float(Nw.sum() * MW_WATER / spec.fluid.water_density)
    res.in_place0 = np.array([res.owip, res.ooip, res.ogip])
    cum_prod = np.zeros(nc)
    cum_inj = np.zeros(nc)
    cum_w_prod = 0.0
    cum_w_inj = 0.0
    cumv = {w.name: np.zeros(5) for w in model.wells}
    cum_field = np.zeros(5)
    rho_w_sc = spec.fluid.water_density
    # standard molar volume of injection gas
    vm_sc = R_GAS * model.T_sc / P_SC

    rep = report_times(sv)
    rep_iter = iter(rep[1:])
    next_rep = next(rep_iter, None)
    t, dt = 0.0, sv.dt_init
    step = 0
    controls = {w.name: w.spec.control for w in model.wells}
    res.field.append(dict(t=0.0, qo=0.0, qw=0.0, qg=0.0, ql=0.0, wi=0.0, gi=0.0, wc=0.0, gor=np.nan,
                          cum_o=0.0, cum_w=0.0, cum_g=0.0, cum_wi=0.0, cum_gi=0.0,
                          p_avg=float(np.average(p, weights=g.pv_ref)), rf=0.0,
                          mbe=0.0, mbe_w=0.0, mbe_o=0.0, mbe_g=0.0))
    try:
        while t < sv.duration_days - 1e-9:
            if control.stop_requested:
                res.status, res.message = "stopped", f"Stopped by user at day {t:.2f}"
                break
            if step >= sv.max_steps:
                raise RuntimeError(f"Maximum number of steps ({sv.max_steps}) reached at day {t:.2f}")
            ts = time.perf_counter()
            fr = ev["fr"]
            x, y = fr.x, fr.y
            dVt_dp, Vbar, Vbar_w = model.derivatives(p, N, Nw, ev)
            pv, dpv = g.pore_volume(p)

            # ---- face mobilities (upwind on potentials at p^n)
            rhoL, rhoV, rhoW = ev["rhoL"], ev["rhoV"], ev["rhow"]
            pcow = model.kr.pcow(ev["sw"])
            pcgo = model.kr.pcgo(ev["sg"])
            def face(rho, pc_sign_term):
                ravg = 0.5 * (rho[L] + rho[R])
                const = -ravg * G_BAR * dD + (pc_sign_term[L] - pc_sign_term[R])
                return const
            cL = face(rhoL, np.zeros(n))
            cV = face(rhoV, pcgo)
            cW = face(rhoW, -pcow)
            dp_face = p[L] - p[R]
            phases = []
            for lam, xi, comp, cst in ((ev["lamL"], ev["xiL"], x, cL),
                                       (ev["lamV"], ev["xiV"], y, cV)):
                up = (dp_face + cst) >= 0
                u = np.where(up, L, R)
                mob = T * lam[u] * xi[u]                    # kmol/(d bar)
                phases.append((mob, comp[u], cst))
            upw = (dp_face + cW) >= 0
            uw = np.where(upw, L, R)
            mobw = T * ev["lamW"][uw] * ev["xiw"][uw]

            # ---- build the pressure system  A dp = b  (dp = p^{n+1} - p^n)
            # component flux on face (out of L):  F_c = Σ_α mob_α x_cα (Δp + cst_α)
            # coefficient of (p_L - p_R) for the volume-weighted flux, per side
            A_face_c = sum(mob[:, None] * comp for mob, comp, _ in phases)   # (nf, nc)
            B_face_c = sum((mob * cst)[:, None] * comp for mob, comp, cst in phases)
            Fw_A = mobw
            Fw_B = mobw * cW
            volL = dt * (np.einsum("fc,fc->f", A_face_c, Vbar[L]) + Fw_A * Vbar_w[L])
            volR = dt * (np.einsum("fc,fc->f", A_face_c, Vbar[R]) + Fw_A * Vbar_w[R])
            bL = dt * (np.einsum("fc,fc->f", B_face_c + A_face_c * dp_face[:, None], Vbar[L])
                       + (Fw_B + Fw_A * dp_face) * Vbar_w[L])
            bR = dt * (np.einsum("fc,fc->f", B_face_c + A_face_c * dp_face[:, None], Vbar[R])
                       + (Fw_B + Fw_A * dp_face) * Vbar_w[R])
            diag = (dpv - dVt_dp).copy()
            rhs = ev["Vt"] - pv
            rows = [L, L, R, R]
            cols = [L, R, R, L]
            vals = [volL, -volL, volR, -volR]
            rhs -= np.bincount(L, weights=bL, minlength=n)
            rhs += np.bincount(R, weights=bR, minlength=n)
            # ---- wells
            well_info = []
            for w in model.wells:
                c = w.cells
                if not w.is_open(t + dt):
                    well_info.append(None)
                    continue
                head = w.head()
                if w.is_injector:
                    lt = ev["krw"][c] / spec.fluid.water_viscosity + ev["kro"][c] / ev["muL"][c] + ev["krg"][c] / ev["muV"][c]
                    if w.spec.inj_fluid == "water":
                        xi_inj = ev["xiw"][c]
                        vb = Vbar_w[c]
                    else:
                        zi = np.repeat(model.z_inj[None, :], c.size, 0)
                        fi = flash(eos, zi, p[c])
                        Zi = np.where(fi.beta > 0.5, fi.ZV, fi.ZL)
                        xi_inj = eos.molar_density(zi, Zi, p[c])
                        vb = Vbar[c] @ model.z_inj
                    coef = w.WI * lt * xi_inj                        # kmol/(d bar)
                    ctrl = controls[w.name]
                    if ctrl == "RATE":
                        # molar target
                        if w.spec.inj_fluid == "water":
                            q_tot = w.spec.target_rate * rho_w_sc / MW_WATER
                        else:
                            q_tot = w.spec.target_rate / vm_sc
                        alloc = coef / coef.sum()
                        qk = q_tot * alloc
                        bhp_needed = np.max(p[c] + qk / coef - head)
                        if bhp_needed > w.spec.bhp_limit:
                            ctrl = "BHP"
                            controls[w.name] = "BHP"
                            res.events.append(f"Day {t:.1f}: {w.name}: RATE → BHP ({w.spec.bhp_limit:.0f} bar limit)")
                    if ctrl == "RATE":
                        # fixed source: volume added = dt * vb * qk
                        np.add.at(rhs, c, dt * vb * qk)
                        well_info.append(dict(kind="rate", q=qk, vb=vb, coef=coef, head=head))
                    else:
                        pwb = w.spec.bhp_limit + head
                        # q = coef (pwb - p - dp)  (only if positive)
                        act = (pwb - p[c]) > 0
                        k_ = coef * act
                        np.add.at(diag, c, dt * vb * k_)
                        np.add.at(rhs, c, dt * vb * k_ * (pwb - p[c]))
                        well_info.append(dict(kind="bhp", coef=k_, pwb=pwb, vb=vb, head=head))
                else:
                    pwb = w.spec.bhp_limit + head
                    act = (p[c] - pwb) > 0
                    mL = w.WI * ev["lamL"][c] * ev["xiL"][c] * act
                    mV = w.WI * ev["lamV"][c] * ev["xiV"][c] * act
                    mW = w.WI * ev["lamW"][c] * ev["xiw"][c] * act
                    # production (kmol/d) of comp: (mL x + mV y)(p + dp - pwb)
                    comp_mob = mL[:, None] * x[c] + mV[:, None] * y[c]
                    vol_coef = np.einsum("kc,kc->k", comp_mob, Vbar[c]) + mW * Vbar_w[c]
                    np.add.at(diag, c, dt * vol_coef)
                    np.add.at(rhs, c, -dt * vol_coef * (p[c] - pwb))
                    well_info.append(dict(kind="prod", comp_mob=comp_mob, mW=mW, pwb=pwb, head=head))
            A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                              shape=(n, n)) + sp.diags(diag)
            dpn = spla.spsolve(A.tocsc(), rhs)
            if not np.all(np.isfinite(dpn)):
                raise RuntimeError(f"Pressure solve failed at day {t:.3f}")
            p_new = p + dpn
            if np.max(np.abs(dpn)) > 3 * sv.dp_target and dt > 1e-3:
                dt *= 0.5
                continue

            # ---- explicit transport with p^{n+1}
            dpf = p_new[L] - p_new[R]
            Fc = sum(mob[:, None] * comp * (dpf + cst)[:, None] for mob, comp, cst in phases)
            Fw = mobw * (dpf + cW)
            dN = np.zeros((n, nc))
            for c_ in range(nc):
                dN[:, c_] = -np.bincount(L, weights=Fc[:, c_], minlength=n) + np.bincount(R, weights=Fc[:, c_], minlength=n)
            dNw = -np.bincount(L, weights=Fw, minlength=n) + np.bincount(R, weights=Fw, minlength=n)
            wq = []
            for w, info in zip(model.wells, well_info):
                c = w.cells
                if info is None:
                    wq.append(None)
                    continue
                if info["kind"] == "rate" or info["kind"] == "bhp":
                    if info["kind"] == "rate":
                        qk = info["q"]
                    else:
                        qk = info["coef"] * np.maximum(info["pwb"] - p_new[c], 0.0)
                    bhp = (float(np.max(p_new[c] + qk / np.maximum(info["coef"], 1e-30) - info["head"]))
                           if info["kind"] == "rate" else w.spec.bhp_limit)
                    if w.spec.inj_fluid == "water":
                        np.add.at(dNw, c, qk)
                        wq.append(dict(inj=True, qw=qk.sum(), qc=np.zeros(nc), bhp=bhp))
                    else:
                        qc = qk[:, None] * model.z_inj[None, :]
                        np.add.at(dN, c, qc)
                        wq.append(dict(inj=True, qw=0.0, qc=qc.sum(0), bhp=bhp))
                else:
                    dd = np.maximum(p_new[c] - info["pwb"], 0.0)
                    qc = info["comp_mob"] * dd[:, None]
                    qw = info["mW"] * dd
                    np.add.at(dN, c, -qc)
                    np.add.at(dNw, c, -qw)
                    wq.append(dict(inj=False, qw=qw.sum(), qc=qc.sum(0), bhp=w.spec.bhp_limit))
            N_new = N + dt * dN
            Nw_new = Nw + dt * dNw
            # CFL / positivity
            if np.any(N_new < -1e-9 * N.sum(1, keepdims=True)) or np.any(Nw_new < -1e-9 * np.maximum(Nw, 1)):
                dt *= 0.5
                if dt < 1e-6:
                    raise RuntimeError(f"Negative component mass at day {t:.3f} even with dt < 1e-6 d")
                continue
            N_new = np.maximum(N_new, 1e-14 * N.sum(1, keepdims=True))
            Nw_new = np.maximum(Nw_new, 0.0)
            ev_new = model.full_props(p_new, N_new, Nw_new, K0=np.where(ev["fr"].two_phase[:, None], ev["fr"].K, np.nan))
            ds = max(np.max(np.abs(ev_new["sg"] - ev["sg"])), np.max(np.abs(ev_new["sw"] - ev["sw"])))
            if ds > 0.3 and dt > 1e-3:
                dt *= 0.5
                continue
            # ---- accept
            step += 1
            t_new = t + dt
            # outflow-based CFL for the next step
            out_vol = np.zeros(n)
            qL = phases[0][0] / np.maximum(ev["xiL"][np.where((dp_face + phases[0][2]) >= 0, L, R)], 1e-12) * np.abs(dpf + phases[0][2])
            qV = phases[1][0] / np.maximum(ev["xiV"][np.where((dp_face + phases[1][2]) >= 0, L, R)], 1e-12) * np.abs(dpf + phases[1][2])
            qWv = mobw / np.maximum(ev["xiw"][uw], 1e-12) * np.abs(dpf + cW)
            thr = qL + qV + qWv
            up_cells = np.where(dpf >= 0, L, R)
            out_vol += np.bincount(up_cells, weights=thr, minlength=n)
            for w, info in zip(model.wells, well_info):
                if info is not None and info["kind"] == "prod":
                    out_vol[w.cells] += np.maximum(p_new[w.cells] - info["pwb"], 0) * (
                        info["comp_mob"].sum(1) / np.maximum(ev["xiL"][w.cells], 1e-9))
            ratio = np.max(out_vol / pv)
            dt_cfl = sv.cfl / ratio if ratio > 0 else sv.dt_max
            dpmax = np.max(np.abs(dpn))
            dt_next = min(sv.dt_max, dt_cfl, dt * 2.0,
                          dt * sv.dp_target / max(dpmax, 1e-9) if dpmax > 0 else sv.dt_max,
                          dt * 0.2 / max(ds, 1e-9) if ds > 0 else sv.dt_max)
            # ---- bookkeeping
            f = np.zeros(5)
            for w, q in zip(model.wells, wq):
                if q is None:
                    res.wells.append(dict(t=t_new, well=w.name, kind=res.well_kinds[w.name], qo=0, qw=0, qg=0,
                                          wi=0, gi=0, bhp=np.nan, control="SHUT",
                                          cum_o=cumv[w.name][0], cum_w=cumv[w.name][1], cum_g=cumv[w.name][2],
                                          cum_wi=cumv[w.name][3], cum_gi=cumv[w.name][4], wc=0, gor=np.nan))
                    continue
                if q["inj"]:
                    wi = q["qw"] * MW_WATER / rho_w_sc
                    gi = q["qc"].sum() * vm_sc
                    v = np.array([0, 0, 0, wi, gi])
                    cum_inj += q["qc"] * dt
                    cum_w_inj += q["qw"] * dt
                else:
                    tot = q["qc"].sum()
                    if tot > 0:
                        b_, vo, vg = separator_flash(eos, q["qc"] / tot)
                        qo, qg = tot * vo[0], tot * vg[0]
                    else:
                        qo = qg = 0.0
                    qwv = q["qw"] * MW_WATER / rho_w_sc
                    v = np.array([qo, qwv, qg, 0, 0])
                    cum_prod += q["qc"] * dt
                    cum_w_prod += q["qw"] * dt
                cumv[w.name] += v * dt
                f += v
                res.wells.append(dict(t=t_new, well=w.name, kind=res.well_kinds[w.name],
                                      qo=v[0], qw=v[1], qg=v[2], wi=v[3], gi=v[4], bhp=q["bhp"],
                                      control=controls[w.name],
                                      cum_o=cumv[w.name][0], cum_w=cumv[w.name][1], cum_g=cumv[w.name][2],
                                      cum_wi=cumv[w.name][3], cum_gi=cumv[w.name][4],
                                      wc=v[1] / (v[0] + v[1]) if v[0] + v[1] > 0 else 0.0,
                                      gor=v[2] / v[0] if v[0] > 1e-12 else np.nan))
            cum_field += f * dt
            # component mass balance
            mb_c = (N_new.sum(0) - N0_tot - cum_inj + cum_prod) / np.maximum(N0_tot.sum(), 1e-12)
            mb_w = (Nw_new.sum() - Nw0 - cum_w_inj + cum_w_prod) / max(Nw0, 1e-12)
            pv_new, _ = g.pore_volume(p_new)
            vol_err = np.max(np.abs(ev_new["Vt"] - pv_new) / pv_new)
            hc = pv_new * (1 - ev_new["sw"])
            res.field.append(dict(t=t_new, qo=f[0], qw=f[1], qg=f[2], ql=f[0] + f[1], wi=f[3], gi=f[4],
                                  wc=f[1] / (f[0] + f[1]) if f[0] + f[1] > 0 else 0.0,
                                  gor=f[2] / f[0] if f[0] > 1e-12 else np.nan,
                                  cum_o=cum_field[0], cum_w=cum_field[1], cum_g=cum_field[2],
                                  cum_wi=cum_field[3], cum_gi=cum_field[4],
                                  p_avg=float(np.sum(p_new * hc) / np.sum(hc)),
                                  rf=cum_field[0] / res.ooip if res.ooip > 0 else 0.0,
                                  mbe=float(np.max(np.abs(mb_c))), mbe_w=float(mb_w),
                                  mbe_o=float(np.max(np.abs(mb_c))), mbe_g=float(np.max(np.abs(mb_c))),
                                  vol_err=float(vol_err)))
            res.steps.append(dict(step=step, t=t_new, dt=dt, newton=1, cuts=0, cnv=float(vol_err),
                                  mb=float(np.max(np.abs(mb_c))), ds_max=float(ds), dp_max=float(dpmax),
                                  cfl_dt=float(dt_cfl), flash_iters=int(ev_new["fr"].iterations),
                                  two_phase_cells=int(ev_new["fr"].two_phase.sum()),
                                  wall=time.perf_counter() - ts))
            p, N, Nw, ev, t = p_new, N_new, Nw_new, ev_new, t_new
            if next_rep is not None and abs(t - next_rep) < 1e-7:
                res.add_snapshot(t, p, ev, model)
                next_rep = next(rep_iter, None)
            dt = max(dt_next, 1e-4)
            if next_rep is not None:
                if t + dt > next_rep - 1e-9 or next_rep - (t + dt) < 0.05 * dt:
                    dt = next_rep - t
            dt = min(dt, sv.duration_days - t) if sv.duration_days - t > 1e-9 else dt
            fr_ = res.field[-1]
            control.report(t / sv.duration_days,
                           f"Day {t:,.2f} / {sv.duration_days:,.0f} · step {step} · dt {res.steps[-1]['dt']:.3g} d",
                           t=t, qo=fr_["qo"], p_avg=fr_["p_avg"], wc=fr_["wc"], dt=res.steps[-1]["dt"])
        else:
            res.status = "completed"
            res.message = f"Completed {step} IMPEC steps"
    except RuntimeError as e:
        res.status, res.message = "failed", str(e)
        control.add_log(str(e))
    if res.report_t[-1] < t - 1e-9:
        res.add_snapshot(t, p, ev, model)
    res.wall_time = time.perf_counter() - t0w
    res.n_steps = step
    res.final = dict(p=p, N=N, Nw=Nw)
    control.report(1.0 if res.status == "completed" else control.progress, res.message)
    return res


def validate_comp_model(spec: CompModelSpec):
    out = []
    try:
        m = CompositionalModel(spec)
    except Exception as e:     # noqa: BLE001
        return [("error", f"Model cannot be built: {e}")]
    g = m.grid
    out.append(("ok", f"Grid {g.nx}×{g.ny}×{g.nz}: {g.n} active cells; {m.nc} components"))
    if g.n * m.nc > 30000:
        out.append(("warn", "Large compositional model: IMPEC with a Python EOS is slow beyond ~3,000 cells × 10 components."))
    psat, kind = saturation_pressure(m.eos, m.z0)
    out.append(("ok", f"Reservoir fluid: {kind} {psat:.1f} bar at {spec.fluid.temperature_C:.0f} °C"
                if np.isfinite(psat) else f"Reservoir fluid: {kind}"))
    p, N, Nw = m.initial_state()
    out.append(("ok", f"Initial pressure {p.min():.1f}–{p.max():.1f} bar"))
    for w in m.wells:
        pc = p[w.cells]
        if w.is_injector and w.spec.bhp_limit <= pc.min():
            out.append(("warn", f"{w.name}: max BHP below reservoir pressure"))
        if not w.is_injector and w.spec.bhp_limit >= pc.max():
            out.append(("warn", f"{w.name}: min BHP above reservoir pressure"))
    return out


def pure_vapor_pressure(eos: PengRobinson, T_K, comp=0, p0=None):
    """Vapour pressure of a pure component from equal liquid/vapour fugacity."""
    x = np.zeros((1, eos.nc))
    x[0, comp] = 1.0
    Tc, Pc, w = eos.Tc[comp], eos.Pc[comp], eos.w[comp]
    if T_K >= Tc:
        return np.nan
    p = p0 or Pc * 10 ** (7 / 3 * (1 + w) * (1 - Tc / T_K))       # Lee-Kesler-like start
    for _ in range(100):
        lL, ZL = eos.lnphi(x, np.array([p]), np.array([T_K]), "L")
        lV, ZV = eos.lnphi(x, np.array([p]), np.array([T_K]), "V")
        if abs(ZL[0] - ZV[0]) < 1e-9:
            p *= 0.9 if ZL[0] > 0.3 else 1.1
            continue
        f = lL[0, comp] - lV[0, comp]
        # d(lnphiL - lnphiV)/dlnp = (ZL - ZV)
        step = f / (ZL[0] - ZV[0])
        p *= np.exp(-np.clip(step, -0.5, 0.5))
        if abs(step) < 1e-12:
            break
    return p


def envelope_boundary(eos, z, T_C, P, two_phase, n_bisect=22):
    """Refine the two-phase boundary located on a (T, p) grid by batched bisection.

    Transitions are bracketed along both the pressure and temperature directions and refined
    with flash calculations, so the returned outline is accurate to well below the grid
    spacing. Points are ordered by polar angle around the centroid of the two-phase region
    (phase envelopes are star-shaped about that point), which gives a closed smooth polyline.
    """
    z = np.asarray(z, float)
    two = np.asarray(two_phase, bool)
    T_C = np.asarray(T_C, float)
    P = np.asarray(P, float)
    if not two.any():
        return np.array([]), np.array([])
    lo_list, hi_list, fixed_list, axis_list = [], [], [], []
    # brackets along pressure (columns of constant T)
    for j, t in enumerate(T_C):
        col = two[:, j]
        for i in np.nonzero(col[1:] != col[:-1])[0]:
            lo_list.append(P[i]); hi_list.append(P[i + 1]); fixed_list.append(t); axis_list.append(0)
    # brackets along temperature (rows of constant p)
    for i, p in enumerate(P):
        row = two[i, :]
        for j in np.nonzero(row[1:] != row[:-1])[0]:
            lo_list.append(T_C[j]); hi_list.append(T_C[j + 1]); fixed_list.append(p); axis_list.append(1)
    lo = np.array(lo_list); hi = np.array(hi_list)
    fixed = np.array(fixed_list); axis = np.array(axis_list)
    if lo.size == 0:
        return np.array([]), np.array([])
    Z = np.repeat(z[None, :], lo.size, 0)

    def is_two(x):
        p = np.where(axis == 0, x, fixed)
        t = np.where(axis == 0, fixed, x) + 273.15
        return flash(eos, Z, p, t).two_phase

    s_lo = is_two(lo)
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        s_mid = is_two(mid)
        same = s_mid == s_lo
        lo = np.where(same, mid, lo)
        hi = np.where(same, hi, mid)
    x = 0.5 * (lo + hi)
    Tb = np.where(axis == 0, fixed, x)
    Pb = np.where(axis == 0, x, fixed)
    # order around the centroid of the two-phase cells (in normalised coordinates)
    TT, PP = np.meshgrid(T_C, P)
    tc, pc = TT[two].mean(), PP[two].mean()
    sT = max(np.ptp(T_C), 1e-9); sP = max(np.ptp(P), 1e-9)
    ang = np.arctan2((Pb - pc) / sP, (Tb - tc) / sT)
    order = np.argsort(ang)
    Tb, Pb = Tb[order], Pb[order]
    # drop near-duplicates produced by bracketing the same point in both directions
    keep = np.ones(Tb.size, bool)
    d = np.hypot(np.diff(Tb) / sT, np.diff(Pb) / sP)
    keep[1:] = d > 1e-4
    return Tb[keep], Pb[keep]
