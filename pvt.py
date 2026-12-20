"""
pvt.py - Black-oil PVT (correlation-generated or user tables), water properties,
relative permeability (Corey + Stone II / Baker) and capillary pressure.

All property functions accept ``ad.CV`` objects and return exact derivatives,
so they can be used directly inside the fully-implicit Newton solver.  Plain
NumPy arrays are accepted as well (handy for plotting).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import List, Optional

import numpy as np

from ad import CV, interp

P_SC = 1.01325          # bar
T_SC_C = 15.56          # deg C
RS_SCF_STB_TO_SM3 = 0.1781076   # scf/STB -> sm3/sm3
PSI_PER_BAR = 14.503774


# =============================================================================
#  Specifications
# =============================================================================
@dataclass
class BlackOilSpec:
    api: float = 35.0
    gas_gravity: float = 0.75           # air = 1
    temperature_C: float = 90.0
    bubble_point: float = 180.0         # bar, of the initial reservoir oil
    oil_compressibility: float = 1.6e-4  # 1/bar, undersaturated
    oil_visc_slope: float = 6.0e-4      # 1/bar, d ln(mu_o)/dp undersaturated
    water_density_sc: float = 1030.0    # kg/m3
    water_fvf_ref: float = 1.012        # rm3/sm3 at p_ref
    water_compressibility: float = 4.5e-5  # 1/bar
    water_viscosity: float = 0.42       # cP
    water_p_ref: float = 250.0          # bar
    p_table_max: float = 600.0          # bar, upper limit of the generated table
    n_table: int = 90
    # Optional user table (list of dict rows with keys p, Rs, Bo, mu_o, Bg, mu_g).
    # When given it replaces the correlation-generated saturated table.
    user_table: Optional[List[dict]] = None

    @staticmethod
    def from_dict(d):
        return BlackOilSpec(**d)


@dataclass
class RelPermSpec:
    swc: float = 0.20
    sorw: float = 0.25
    sorg: float = 0.15
    sgc: float = 0.05
    krw_max: float = 0.35
    kro_max: float = 0.90
    krg_max: float = 0.80
    n_w: float = 2.5
    n_ow: float = 2.0
    n_g: float = 2.0
    n_og: float = 2.5
    pc_ow_max: float = 0.0     # bar, water-oil capillary pressure at Swc
    pc_ow_exp: float = 3.0
    pc_go_max: float = 0.0     # bar, gas-oil capillary pressure at max Sg
    three_phase: str = "Stone II"   # or "Baker"

    @staticmethod
    def from_dict(d):
        return RelPermSpec(**d)


# =============================================================================
#  Correlations (field units internally)
# =============================================================================
def _gamma_oil(api):
    return 141.5 / (131.5 + api)


def standing_rs(p_bar, api, gg, T_C):
    """Standing (1947) solution GOR, sm3/sm3, zero at standard pressure."""
    T_F = T_C * 9 / 5 + 32
    def rs_scf(p_psia):
        return gg * ((p_psia / 18.2 + 1.4) * 10 ** (0.0125 * api - 0.00091 * T_F)) ** 1.2048
    p_psia = np.asarray(p_bar) * PSI_PER_BAR
    rs = rs_scf(p_psia) - rs_scf(P_SC * PSI_PER_BAR)
    return np.maximum(rs, 0.0) * RS_SCF_STB_TO_SM3


def standing_bo(rs_sm3, api, gg, T_C):
    T_F = T_C * 9 / 5 + 32
    rs = np.asarray(rs_sm3) / RS_SCF_STB_TO_SM3
    go = _gamma_oil(api)
    return 0.9759 + 0.00012 * (rs * np.sqrt(gg / go) + 1.25 * T_F) ** 1.2


def beggs_robinson_mu(rs_sm3, api, T_C):
    T_F = T_C * 9 / 5 + 32
    z = 3.0324 - 0.02023 * api
    x = 10 ** z * T_F ** -1.163
    mu_dead = 10 ** x - 1.0
    rs = np.asarray(rs_sm3) / RS_SCF_STB_TO_SM3
    A = 10.715 * (rs + 100.0) ** -0.515
    B = 5.44 * (rs + 150.0) ** -0.338
    return A * mu_dead ** B


def dak_z(p_bar, T_C, gg):
    """Dranchuk & Abou-Kassem (1975) Z factor with Sutton pseudo-criticals."""
    T_R = (T_C + 273.15) * 1.8
    Tpc = 169.2 + 349.5 * gg - 74.0 * gg ** 2
    Ppc = 756.8 - 131.07 * gg - 3.6 * gg ** 2
    Tr = T_R / Tpc
    Pr = np.asarray(p_bar, dtype=float) * PSI_PER_BAR / Ppc
    A = [0.3265, -1.0700, -0.5339, 0.01569, -0.05165, 0.5475, -0.7361, 0.1844, 0.1056, 0.6134, 0.7210]
    c1 = A[0] + A[1] / Tr + A[2] / Tr ** 3 + A[3] / Tr ** 4 + A[4] / Tr ** 5
    c2 = A[5] + A[6] / Tr + A[7] / Tr ** 2
    c3 = A[8] * (A[6] / Tr + A[7] / Tr ** 2)
    def F(rho):
        c4 = A[9] * (1 + A[10] * rho ** 2) * rho ** 2 / Tr ** 3 * np.exp(-A[10] * rho ** 2)
        z = 1 + c1 * rho + c2 * rho ** 2 - c3 * rho ** 5 + c4
        return z - 0.27 * Pr / (rho * Tr), z
    rho = 0.27 * Pr / Tr
    rho = np.maximum(rho, 1e-8)
    for _ in range(60):
        f, _ = F(rho)
        h = 1e-7 * np.maximum(rho, 1e-6)
        f2, _ = F(rho + h)
        step = f / ((f2 - f) / h)
        rho = np.maximum(rho - step, 1e-10)
        if np.max(np.abs(step)) < 1e-12:
            break
    return 0.27 * Pr / (rho * Tr)


def lee_gas_viscosity(p_bar, T_C, gg, Z):
    T_R = (T_C + 273.15) * 1.8
    M = 28.967 * gg
    rho = np.asarray(p_bar) * PSI_PER_BAR * M / (Z * 10.7316 * T_R) / 62.428  # g/cc
    K = (9.379 + 0.01607 * M) * T_R ** 1.5 / (209.2 + 19.26 * M + T_R)
    X = 3.448 + 986.4 / T_R + 0.01009 * M
    Y = 2.447 - 0.2224 * X
    return 1e-4 * K * np.exp(X * rho ** Y)


# =============================================================================
#  Black-oil fluid model
# =============================================================================
class BlackOilPVT:
    """Saturated table + undersaturated extensions.

    Saturated table (function of pressure):  Rs_sat, Bo_sat, mu_o_sat, Bg, mu_g.
    Undersaturated oil (Rs < Rs_sat(p)) is evaluated at its bubble point
    pb(Rs) and extended with constant compressibility / viscosity slope:
        Bo = Bo_sat(pb) * exp(-co (p - pb)),  mu_o = mu_o_sat(pb) * exp(cmu (p - pb))
    """

    def __init__(self, spec: BlackOilSpec):
        self.spec = spec
        s = spec
        self.rho_o_sc = _gamma_oil(s.api) * 999.016
        self.rho_g_sc = s.gas_gravity * 1.2232
        self.rho_w_sc = s.water_density_sc
        if s.user_table:
            rows = sorted(s.user_table, key=lambda r: r["p"])
            p = np.array([r["p"] for r in rows], float)
            self.p_tab = p
            self.rs_tab = np.array([r["Rs"] for r in rows], float)
            self.bo_tab = np.array([r["Bo"] for r in rows], float)
            self.muo_tab = np.array([r["mu_o"] for r in rows], float)
            self.bg_tab = np.array([r["Bg"] for r in rows], float)
            self.mug_tab = np.array([r["mu_g"] for r in rows], float)
            self.source = "User table"
        else:
            p = np.unique(np.concatenate([
                np.geomspace(P_SC, 20.0, 12),
                np.linspace(20.0, s.p_table_max, s.n_table)]))
            self.p_tab = p
            self.rs_tab = standing_rs(p, s.api, s.gas_gravity, s.temperature_C)
            self.bo_tab = standing_bo(self.rs_tab, s.api, s.gas_gravity, s.temperature_C)
            self.muo_tab = beggs_robinson_mu(self.rs_tab, s.api, s.temperature_C)
            z = dak_z(p, s.temperature_C, s.gas_gravity)
            self.z_tab = z
            T_K = s.temperature_C + 273.15
            self.bg_tab = z * T_K / (T_SC_C + 273.15) * P_SC / p
            self.mug_tab = lee_gas_viscosity(p, s.temperature_C, s.gas_gravity, z)
            self.source = "Correlations: Standing Rs/Bo, Beggs-Robinson μo, DAK Z, Lee μg"
            # Standing's Bo extrapolated far above typical bubble points can imply a
            # negative total compressibility (dBo/dp > Bg dRs/dp).  Where that happens
            # the Bo slope is limited to 90 % of Bg dRs/dp and the change is reported.
            self.bo_limited_above = None
            for i in range(1, p.size):
                dp_ = p[i] - p[i - 1]
                lim = 0.9 * 0.5 * (self.bg_tab[i] + self.bg_tab[i - 1]) * (self.rs_tab[i] - self.rs_tab[i - 1])
                if self.bo_tab[i] - self.bo_tab[i - 1] > lim:
                    if self.bo_limited_above is None:
                        self.bo_limited_above = float(p[i - 1])
                    shift = (self.bo_tab[i - 1] + lim) - self.bo_tab[i]
                    self.bo_tab[i:] += shift
            if self.bo_limited_above is not None:
                self.source += (f" · Bo slope limited above {self.bo_limited_above:.0f} bar "
                                f"for thermodynamic consistency")
        # bubble-point lookup must be strictly monotone
        rs = np.maximum.accumulate(self.rs_tab)
        rs = rs + np.arange(rs.size) * 1e-9
        self._rs_mono = rs
        self.validate()

    # --------------------------------------------------------------- checks
    def validate(self):
        problems = []
        if np.any(np.diff(self.p_tab) <= 0):
            problems.append("Pressure column must be strictly increasing.")
        if np.any(self.bo_tab <= 0) or np.any(self.bg_tab <= 0):
            problems.append("Formation volume factors must be positive.")
        if np.any(self.muo_tab <= 0) or np.any(self.mug_tab <= 0):
            problems.append("Viscosities must be positive.")
        if np.any(np.diff(self.rs_tab) < -1e-9):
            problems.append("Rs must be non-decreasing with pressure.")
        if np.any(np.diff(self.bg_tab) > 1e-12):
            problems.append("Bg must decrease with pressure.")
        dBo = np.diff(self.bo_tab) / np.diff(self.p_tab)
        dRs = np.diff(self.rs_tab) / np.diff(self.p_tab)
        bg_mid = 0.5 * (self.bg_tab[1:] + self.bg_tab[:-1])
        bad = dBo - bg_mid * dRs >= 0
        if np.any(bad):
            problems.append(f"Negative total compressibility (dBo/dp ≥ Bg·dRs/dp) in "
                            f"{bad.sum()} table interval(s).")
        self.problems = problems
        return problems

    def consistency_margin(self):
        dBo = np.diff(self.bo_tab) / np.diff(self.p_tab)
        dRs = np.diff(self.rs_tab) / np.diff(self.p_tab)
        bg_mid = 0.5 * (self.bg_tab[1:] + self.bg_tab[:-1])
        return 0.5 * (self.p_tab[1:] + self.p_tab[:-1]), bg_mid * dRs - dBo

    # ------------------------------------------------------------ evaluators
    def rs_sat(self, p):
        return interp(p, self.p_tab, self.rs_tab)

    def pb_of_rs(self, rs):
        return interp(rs, self._rs_mono, self.p_tab)

    def oil(self, p, rs, saturated):
        """Return (Bo, mu_o) for oil pressure p and dissolved GOR rs.

        ``saturated`` is a boolean mask; in saturated cells pb = p.
        """
        if isinstance(p, CV):
            pb = CV.where(saturated, p, self.pb_of_rs(rs))
        else:
            pb = np.where(saturated, p, self.pb_of_rs(rs))
        bo_b = interp(pb, self.p_tab, self.bo_tab)
        mu_b = interp(pb, self.p_tab, self.muo_tab)
        dp = p - pb
        if isinstance(dp, CV):
            bo = bo_b * (dp * (-self.spec.oil_compressibility)).exp()
            mu = mu_b * (dp * self.spec.oil_visc_slope).exp()
        else:
            bo = bo_b * np.exp(-self.spec.oil_compressibility * dp)
            mu = mu_b * np.exp(self.spec.oil_visc_slope * dp)
        return bo, mu

    def gas(self, p):
        # interpolate 1/Bg (smoother, nearly linear in p)
        bg = 1.0 / interp(p, self.p_tab, 1.0 / self.bg_tab)
        mu = interp(p, self.p_tab, self.mug_tab)
        return bg, mu

    def water(self, p):
        s = self.spec
        x = (p - s.water_p_ref) * (-s.water_compressibility)
        if isinstance(x, CV):
            bw = s.water_fvf_ref * x.exp()
            mu = CV.const(np.full(len(p), s.water_viscosity), p.m)
        else:
            bw = s.water_fvf_ref * np.exp(x)
            mu = np.full(np.shape(p), s.water_viscosity)
        return bw, mu

    def densities(self, bo, rs, bg, bw):
        rho_o = (self.rho_o_sc + rs * self.rho_g_sc) / bo
        rho_g = self.rho_g_sc / bg
        rho_w = self.rho_w_sc / bw
        return rho_o, rho_g, rho_w

    def table_frame(self):
        import pandas as pd
        return pd.DataFrame({"p": self.p_tab, "Rs": self.rs_tab, "Bo": self.bo_tab,
                             "mu_o": self.muo_tab, "Bg": self.bg_tab, "mu_g": self.mug_tab})


# =============================================================================
#  Rock-fluid interaction
# =============================================================================
def _cv(x):
    if isinstance(x, CV):
        return x, True
    x = np.atleast_1d(np.asarray(x, dtype=float))
    return CV.const(x, 1), False


class RelPerm:
    def __init__(self, spec: RelPermSpec):
        self.s = spec
        if spec.swc + spec.sorw >= 1 or spec.swc + spec.sorg + spec.sgc >= 1:
            raise ValueError("End-point saturations leave no mobile range.")

    def krw_krow(self, sw):
        s = self.s
        swn = ((sw - s.swc) / (1.0 - s.swc - s.sorw)).clip(0.0, 1.0)
        krw = (swn ** s.n_w) * s.krw_max
        krow = ((1.0 - swn) ** s.n_ow) * s.kro_max
        return krw, krow

    def krg_krog(self, sg):
        s = self.s
        sgn = ((sg - s.sgc) / (1.0 - s.swc - s.sorg - s.sgc)).clip(0.0, 1.0)
        krg = (sgn ** s.n_g) * s.krg_max
        son = ((1.0 - s.swc - s.sorg - sg) / (1.0 - s.swc - s.sorg)).clip(0.0, 1.0)
        krog = (son ** s.n_og) * s.kro_max
        return krg, krog

    def evaluate(self, sw, sg):
        """Three-phase (krw, kro, krg)."""
        (sw, isad), (sg, _) = _cv(sw), _cv(sg)
        s = self.s
        krw, krow = self.krw_krow(sw)
        krg, krog = self.krg_krog(sg)
        kc = s.kro_max
        if s.three_phase == "Baker":
            # saturation-weighted interpolation (Baker, 1988)
            a = (sw - s.swc).maximum(0.0)
            b = (sg).maximum(0.0)
            den = a + b + 1e-12
            kro = (krow * a + krog * b) / den
            kro = CV.where((a.v + b.v) < 1e-10, krow, kro)
        else:
            # Stone II (normalised by kro at connate water)
            kro = ((krow / kc + krw) * (krog / kc + krg) - (krw + krg)) * kc
            kro = kro.maximum(0.0)
        if not isad:
            return krw.v, kro.v, krg.v
        return krw, kro, krg

    def pcow(self, sw):
        s = self.s
        sw, isad = _cv(sw)
        if s.pc_ow_max == 0.0:
            out = sw * 0.0
        else:
            swn = ((sw - s.swc) / (1.0 - s.swc)).clip(0.0, 1.0)
            out = ((1.0 - swn) ** s.pc_ow_exp) * s.pc_ow_max
        return out if isad else out.v

    def pcgo(self, sg):
        s = self.s
        sg, isad = _cv(sg)
        if s.pc_go_max == 0.0:
            out = sg * 0.0
        else:
            out = (sg / (1.0 - s.swc - s.sorg)).clip(0.0, 1.0) * s.pc_go_max
        return out if isad else out.v

    # ----------------------------------------------------- 2-phase helpers
    def two_phase_ow(self, sw):
        krw, krow = self.krw_krow(_cv(sw)[0])
        return krw.v, krow.v

    def two_phase_go(self, sg):
        krg, krog = self.krg_krog(_cv(sg)[0])
        return krg.v, krog.v


def buckley_leverett_profile(relperm: RelPerm, mu_w, mu_o, pvi, n=400):
    """Analytical Buckley-Leverett saturation profile (Welge tangent construction).

    Returns (xD, Sw) for dimensionless distance xD in [0, 1] at ``pvi`` pore
    volumes injected (incompressible, horizontal, no capillarity, initial Sw = Swc).
    """
    s = relperm.s
    sw = np.linspace(s.swc, 1 - s.sorw, 4001)
    krw, kro = relperm.two_phase_ow(sw)
    fw = (krw / mu_w) / (krw / mu_w + kro / mu_o)
    dfw = np.gradient(fw, sw)
    # Welge tangent from (Swc, 0)
    slope = fw / np.maximum(sw - s.swc, 1e-12)
    slope[0] = 0
    i_f = int(np.argmax(slope))
    swf = sw[i_f]
    xd_front = pvi * dfw[i_f]
    xs = np.linspace(0, 1, n)
    out = np.full(n, s.swc)
    # behind the front: Sw(x) such that x = pvi * dfw(Sw), for Sw >= Swf
    seg_sw = sw[i_f:][::-1]           # decreasing x as Sw increases -> reverse
    seg_x = pvi * dfw[i_f:][::-1]
    order = np.argsort(seg_x)
    seg_x, seg_sw = seg_x[order], seg_sw[order]
    behind = xs <= xd_front
    out[behind] = np.interp(xs[behind], seg_x, seg_sw)
    return xs, out, swf, xd_front
