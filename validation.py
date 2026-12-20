"""
validation.py - Automated verification suite with analytical benchmarks and
explicit numerical acceptance criteria.

Every check returns a ``ValidationResult`` carrying the measured metric, the
acceptance criterion, pass/fail and plot data used by the "Model Validation"
tab.  The same functions are executed by ``pytest`` (tests/test_validation.py).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List

import numpy as np
from scipy.special import erfc

from black_oil import BlackOilModel, BlackOilModelSpec, InitSpec, run_black_oil, NV
from compositional import (CompFluidSpec, CompModelSpec, PengRobinson, flash, pure_vapor_pressure,
                           run_compositional, CompositionalModel, saturation_pressure)
from grid import C_DARCY, Grid, GridSpec, FaultSpec
from pvt import BlackOilPVT, BlackOilSpec, RelPerm, RelPermSpec, buckley_leverett_profile
from solver import SolverSpec
from wells import WellSpec, peaceman_r0, peaceman_wi


@dataclass
class ValidationResult:
    key: str
    title: str
    passed: bool
    metric: str
    criterion: str
    detail: str = ""
    plots: Dict = field(default_factory=dict)
    seconds: float = 0.0


def G(**kw):
    """GridSpec with single-valued layer properties unless given."""
    base = dict(dz=[6.0], porosity=[0.2], kx=[150.0], ky=[150.0], kz=[15.0], ntg=[1.0])
    base.update(kw)
    return GridSpec(**base)


def _line_spec(nx, dx=10.0, k=100.0, poro=0.2, dz=10.0, dy=10.0):
    g = GridSpec(nx=nx, ny=1, nz=1, dx=dx, dy=dy, dz=[dz], porosity=[poro], kx=[k], ky=[k], kz=[k],
                 ntg=[1.0], top_depth=2000.0)
    return g


# -----------------------------------------------------------------------------
def v01_single_cell_material_balance():
    """Single cell, undersaturated oil, rate-controlled producer.

    Reference: independent scalar material balance
        PV(p) * (1 - Sw(p)) / Bo(p) = N_i - Np,   Sw(p) = (Nw_i - Wp) Bw(p) / PV(p)
    solved by bisection (no simulator code involved besides PVT evaluation).
    """
    spec = BlackOilModelSpec(name="v01")
    spec.grid = GridSpec(nx=1, ny=1, nz=1, dx=100, dy=100, dz=[10.0], porosity=[0.2],
                         kx=[100], ky=[100], kz=[10], ntg=[1.0])
    spec.init = InitSpec(p_datum=300.0, datum_depth=2005.0, hydrostatic=False, sw=[0.25], sg=[0.0])
    spec.fluid.bubble_point = 150.0
    spec.wells = [WellSpec(name="P", kind="producer", i=0, j=0, control="ORAT", target_rate=2.0,
                           bhp_limit=20.0)]
    spec.solver = SolverSpec(duration_days=200.0, dt_init=5.0, dt_max=20.0, report_every_days=20.0,
                             extra_report_days=[])
    res = run_black_oil(spec)
    m = BlackOilModel(spec)
    st0 = m.initial_state()
    ip0, pr0 = m.in_place(st0)
    Nw = ip0[0]
    rs0 = float(np.asarray(pr0["rs"])[0])
    fd = res.field_df
    p_sim, p_ref = [], []
    for _, row in fd.iloc[1:].iterrows():
        target = ip0[1] - row.cum_o
        lo, hi = 100.0, 300.0 + 1e-6
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            pv, _ = m.grid.pore_volume(np.array([mid]))
            bw, _ = m.pvt.water(np.array([mid]))
            bo, _ = m.pvt.oil(np.array([mid]), np.array([rs0]), np.array([False]))
            sw = (Nw - row.cum_w) * bw[0] / pv[0]
            oil = pv[0] * (1 - sw) / bo[0]
            if oil > target:
                hi = mid         # too much oil in place -> pressure must be lower
            else:
                lo = mid
            if hi - lo < 1e-10:
                break
        p_ref.append(0.5 * (lo + hi))
        p_sim.append(row.p_avg)
    p_sim, p_ref = np.array(p_sim), np.array(p_ref)
    err_p = float(np.max(np.abs(p_sim - p_ref)))
    mbe = float(np.max(np.abs(fd[["mbe_w", "mbe_o", "mbe_g"]].to_numpy())))
    ok = res.status == "completed" and err_p < 1e-3 and mbe < 1e-6
    return ValidationResult(
        "v01", "Single-cell material balance", ok,
        f"max |p_sim − p_MB| = {err_p:.2e} bar; max MB error = {mbe:.1e}",
        "|Δp| < 1e-3 bar and MB error < 1e-6",
        "Undersaturated oil cell depleted at 2 sm³/d; reference pressure from an independent "
        "scalar material balance including water and rock compressibility.",
        plots=dict(kind="lines", x=fd.t.iloc[1:].tolist(), series={"Simulator": p_sim.tolist(),
                                                                   "Material balance": p_ref.tolist()},
                   xtitle="Time [day]", ytitle="Pressure [bar]"))


# -----------------------------------------------------------------------------
def v02_pressure_diffusion():
    """1D constant-rate line source, compared with the semi-infinite analytical solution
        p(x,t) = p_i − (q B μ / (C k A)) [ 2 sqrt(ηt/π) e^{−x²/4ηt} − x erfc(x / 2sqrt(ηt)) ]"""
    nx, dx = 240, 4.0
    spec = BlackOilModelSpec(name="v02")
    spec.grid = _line_spec(nx, dx=dx, k=50.0, poro=0.2)
    spec.grid.rock_compressibility = 5e-5
    spec.fluid.bubble_point = 100.0
    spec.fluid.oil_visc_slope = 0.0
    spec.init = InitSpec(p_datum=300.0, datum_depth=2005.0, hydrostatic=False, sw=[0.2], sg=[0.0])
    spec.relperm.swc = 0.2
    q = 5.0
    spec.wells = [WellSpec(name="P", kind="producer", i=0, j=0, control="ORAT", target_rate=q,
                           bhp_limit=10.0)]
    t_end = 1.0
    spec.solver = SolverSpec(duration_days=t_end, dt_init=0.002, dt_max=0.01, report_every_days=0.25,
                             extra_report_days=[], dp_target=1.0)
    res = run_black_oil(spec)
    m = BlackOilModel(spec)
    st0 = m.initial_state()
    pr = m.props(st0, ad=False)
    bo, muo = float(pr["bo"][0]), float(pr["muo"][0])
    co = spec.fluid.oil_compressibility
    cw = spec.fluid.water_compressibility
    x0 = spec.grid.rock_compressibility * (st0.p[0] - spec.grid.p_ref)
    cr = spec.grid.rock_compressibility * (1 + x0) / (1 + x0 + 0.5 * x0 * x0)
    sw = 0.2
    ct = cr + (1 - sw) * co + sw * cw
    kro = float(pr["kro"][0])
    k = 50.0 * kro
    eta = C_DARCY * k / (0.2 * muo * ct)
    A = 10.0 * 10.0
    x = (np.arange(nx) + 0.5) * dx
    tt = res.report_t[-1]
    amp = q * bo * muo / (C_DARCY * k * A)
    s = np.sqrt(eta * tt)
    dp_ana = amp * (2 * s / np.sqrt(np.pi) * np.exp(-x ** 2 / (4 * s * s)) - x * erfc(x / (2 * s)))
    # cell-averaged analytical for the first (source) cell is better represented by the centre value
    dp_sim = st0.p - res.snap["p"][-1]
    # remove hydrostatic-free baseline (horizontal line => none)
    mask = x < 4 * s
    rel = float(np.linalg.norm(dp_sim[mask] - dp_ana[mask]) / np.linalg.norm(dp_ana[mask]))
    ok = res.status == "completed" and rel < 0.03
    return ValidationResult(
        "v02", "Single-phase pressure diffusion", ok,
        f"relative L2 error = {rel * 100:.2f} % (η = {eta:.0f} m²/d, t = {tt:g} d)",
        "relative L2 error < 3 %",
        "Constant-rate producer at the end of a 960 m line (240 cells); oil single phase above Pb, "
        "immobile connate water; compared with the semi-infinite analytical solution.",
        plots=dict(kind="profile", x=x[mask].tolist(),
                   series={"Simulator Δp": dp_sim[mask].tolist(), "Analytical Δp": dp_ana[mask].tolist()},
                   xtitle="Distance from well [m]", ytitle="Pressure drawdown [bar]"))


# -----------------------------------------------------------------------------
def v03_buckley_leverett():
    nx, dx = 200, 2.5
    spec = BlackOilModelSpec(name="v03")
    spec.grid = _line_spec(nx, dx=dx, k=500.0, poro=0.25, dz=5.0, dy=5.0)
    spec.grid.rock_compressibility = 1e-7
    spec.fluid.bubble_point = 50.0
    spec.fluid.oil_compressibility = 1e-7
    spec.fluid.water_compressibility = 1e-7
    spec.fluid.oil_visc_slope = 0.0
    spec.fluid.water_viscosity = 0.5
    spec.relperm = RelPermSpec(swc=0.2, sorw=0.2, krw_max=0.6, kro_max=1.0, n_w=2.0, n_ow=2.0,
                               sorg=0.1, sgc=0.05)
    spec.init = InitSpec(p_datum=200.0, datum_depth=2002.5, hydrostatic=False, sw=[0.2], sg=[0.0])
    pv = nx * dx * 5.0 * 5.0 * 0.25
    q_res = 0.01 * pv          # 1 % PV per day
    spec.wells = [WellSpec(name="I", kind="injector", i=0, j=0, control="RATE", target_rate=q_res / 1.0,
                           bhp_limit=900.0, inj_fluid="water"),
                  WellSpec(name="P", kind="producer", i=nx - 1, j=0, control="BHP", bhp_limit=200.0)]
    t_end = 30.0
    spec.solver = SolverSpec(duration_days=t_end, dt_init=0.05, dt_max=0.1, report_every_days=10.0,
                             extra_report_days=[], ds_target=0.5)
    res = run_black_oil(spec)
    m = BlackOilModel(spec)
    st0 = m.initial_state()
    pr = m.props(st0, ad=False)
    mu_o = float(pr["muo"][0])
    bw = float(pr["bw"][0])
    fd = res.field_df
    wi_res = float(fd.cum_wi.iloc[-1]) * bw
    pvi = wi_res / pv
    # injection is in the first cell (not at x=0): shift by half a cell
    xs_ana, sw_ana, swf, xf = buckley_leverett_profile(RelPerm(spec.relperm), spec.fluid.water_viscosity,
                                                       mu_o, pvi)
    x = (np.arange(nx) + 0.5) / nx
    sw_sim = res.snap["sw"][-1]
    sw_ana_x = np.interp(x, xs_ana, sw_ana)
    l1 = float(np.mean(np.abs(sw_sim - sw_ana_x)))
    # front position: where Sw crosses the mid-shock saturation
    mid = 0.5 * (swf + spec.relperm.swc)
    i_front = int(np.argmax(sw_sim < mid))
    x_front_sim = x[i_front]
    fe = abs(x_front_sim - xf) / xf
    ok = res.status == "completed" and l1 < 0.03 and fe < 0.05
    return ValidationResult(
        "v03", "Two-phase Buckley–Leverett displacement", ok,
        f"mean |ΔSw| = {l1:.4f}; front position error = {fe * 100:.1f} % (PVI = {pvi:.3f})",
        "mean |ΔSw| < 0.03 and front error < 5 %",
        f"1D waterflood, 200 cells, μw = 0.5 cP, μo = {mu_o:.3f} cP, Corey n = 2; analytical solution "
        f"by Welge tangent (shock Sw = {swf:.3f}).",
        plots=dict(kind="profile", x=x.tolist(),
                   series={"Simulator Sw": sw_sim.tolist(), "Buckley–Leverett": sw_ana_x.tolist()},
                   xtitle="Dimensionless distance x/L", ytitle="Water saturation"))


# -----------------------------------------------------------------------------
def _depletion_spec(nx=6, dt_max=30.0, duration=360.0):
    spec = BlackOilModelSpec(name="depletion")
    spec.grid = GridSpec(nx=nx, ny=nx, nz=2, dx=60, dy=60, dz=[8.0, 8.0], porosity=[0.22], kx=[150],
                         ky=[150], kz=[15], ntg=[1.0])
    spec.init = InitSpec(p_datum=220.0, datum_depth=2000.0, sw=[0.2], sg=[0.0])
    spec.fluid.bubble_point = 190.0
    spec.wells = [WellSpec(name="P", kind="producer", i=nx // 2, j=nx // 2, control="ORAT",
                           target_rate=120.0, bhp_limit=50.0)]
    spec.solver = SolverSpec(duration_days=duration, dt_init=min(5.0, dt_max), dt_max=dt_max,
                             report_every_days=30.0, extra_report_days=[])
    return spec


def v04_three_phase_closure():
    spec = _depletion_spec()
    res = run_black_oil(spec)
    worst_sum, worst_neg, max_sg = 0.0, 0.0, 0.0
    for sw, sg, so in zip(res.snap["sw"], res.snap["sg"], res.snap["so"]):
        sw, sg, so = (np.asarray(a, float) for a in (sw, sg, so))
        worst_sum = max(worst_sum, float(np.max(np.abs(sw + sg + so - 1.0))))
        worst_neg = min(worst_neg, float(min(sw.min(), sg.min(), so.min())))
        max_sg = max(max_sg, float(sg.max()))
    ok = res.status == "completed" and worst_sum < 1e-6 and worst_neg > -1e-8 and max_sg > 0.01
    return ValidationResult(
        "v04", "Three-phase saturation closure", ok,
        f"max |So+Sw+Sg−1| = {worst_sum:.1e}; min saturation = {worst_neg:.1e}; max Sg = {max_sg:.3f}",
        "closure < 1e-6, all saturations ≥ −1e-8, free gas liberated (Sg > 0.01)",
        "Depletion below the bubble point with gas liberation and variable switching.",
        plots=dict(kind="lines", x=res.report_t,
                   series={"max Sg": [float(np.max(s)) for s in res.snap["sg"]],
                           "min So": [float(np.min(s)) for s in res.snap["so"]],
                           "mean Sw": [float(np.mean(s)) for s in res.snap["sw"]]},
                   xtitle="Time [day]", ytitle="Saturation"))


def v05_pvt_consistency():
    pvt = BlackOilPVT(BlackOilSpec())
    probs = pvt.validate()
    pm, margin = pvt.consistency_margin()
    # continuity of the undersaturated branch at the bubble point
    pb = 180.0
    rs_b = float(pvt.rs_sat(np.array([pb]))[0])
    bo_sat, _ = pvt.oil(np.array([pb]), np.array([rs_b]), np.array([True]))
    bo_un, _ = pvt.oil(np.array([pb + 1e-6]), np.array([rs_b]), np.array([False]))
    jump = float(abs(bo_sat[0] - bo_un[0]))
    ok = not probs and np.all(margin > 0) and jump < 1e-6
    return ValidationResult(
        "v05", "Black-oil PVT consistency", ok,
        f"min (Bg·dRs/dp − dBo/dp) = {margin.min():.2e} 1/bar; Bo jump at Pb = {jump:.1e}",
        "Rs↑, Bg↓, Bo>0, μ>0, total compressibility > 0 everywhere, continuous Bo at Pb",
        pvt.source,
        plots=dict(kind="lines", x=pm.tolist(), series={"Bg·dRs/dp − dBo/dp": margin.tolist()},
                   xtitle="Pressure [bar]", ytitle="Consistency margin [1/bar]", logy=True))


def v06_eos_flash():
    # NIST vapour pressures: propane 300 K -> 9.9742 bar; CO2 273.15 K -> 34.851 bar;
    # n-butane 350 K -> 9.4573 bar
    checks = []
    for comp, T, ref in (("C3", 300.0, 9.9742), ("CO2", 273.15, 34.851), ("nC4", 350.0, 9.4573)):
        eos = PengRobinson(CompFluidSpec(components=[comp], z_init=[1.0], temperature_C=T - 273.15))
        ps = pure_vapor_pressure(eos, T)
        checks.append((comp, T, ps, ref, abs(ps - ref) / ref))
    eos = PengRobinson(CompFluidSpec())
    z = np.array(CompFluidSpec().z_init)[None, :]
    fr = flash(eos, z, np.array([120.0]))
    lpl, _ = eos.lnphi(fr.x, np.array([120.0]), None, "L")
    lpv, _ = eos.lnphi(fr.y, np.array([120.0]), None, "V")
    fug_err = float(np.max(np.abs(np.log(fr.x) + lpl - np.log(fr.y) - lpv)))
    mb_err = float(np.max(np.abs((1 - fr.beta) * fr.x + fr.beta * fr.y - z / z.sum())))
    # Euler homogeneity of the partial molar volumes
    spec = CompModelSpec()
    spec.grid = G(nx=2, ny=1, nz=1)
    m = CompositionalModel(spec)
    p = np.array([150.0, 260.0])
    N = np.array([z[0] * 10.0, z[0] * 12.0])
    Nw = np.array([1.0, 1.0])
    ev = m.full_props(p, N, Nw)
    _, Vbar, Vbar_w = m.derivatives(p, N, Nw, ev)
    euler = float(np.max(np.abs((N * Vbar).sum(1) + Nw * Vbar_w - ev["Vt"]) / ev["Vt"]))
    worst_ps = max(c[4] for c in checks)
    ok = worst_ps < 0.02 and fug_err < 1e-5 and mb_err < 1e-10 and euler < 1e-4 and fr.two_phase[0]
    return ValidationResult(
        "v06", "EOS flash (Peng–Robinson)", ok,
        f"max vapour-pressure error {worst_ps * 100:.2f} %; fugacity mismatch {fug_err:.1e}; "
        f"flash mass balance {mb_err:.1e}; Euler ΣNᵢV̄ᵢ = Vt error {euler:.1e}",
        "Psat vs NIST < 2 %; |ln fᴸ − ln fⱽ| < 1e-5; |z − (1−β)x − βy| < 1e-10; Euler < 1e-4",
        "; ".join(f"{c} {T:.1f} K: PR {ps:.3f} vs NIST {ref:.3f} bar" for c, T, ps, ref, _ in checks),
        plots=dict(kind="bars", x=[c[0] for c in checks],
                   series={"PR EOS": [c[2] for c in checks], "NIST": [c[3] for c in checks]},
                   xtitle="Component", ytitle="Vapour pressure [bar]"))


def v07_well_productivity():
    # (a) Peaceman equivalent radius for a square isotropic block: 0.1985 Δx (Peaceman 1978)
    r0 = float(peaceman_r0(100.0, 100.0, 50.0, 50.0))
    r0_err = abs(r0 / 50.0 - 0.198) / 0.198
    # (b) simulated well rate equals the connection law q = WI λ (p_cell − p_wf)
    spec = BlackOilModelSpec(name="v07")
    spec.grid = GridSpec(nx=1, ny=1, nz=1, dx=50, dy=50, dz=[10.0], porosity=[0.2], kx=[100], ky=[100],
                         kz=[10], ntg=[1.0])
    spec.init = InitSpec(p_datum=250.0, datum_depth=2005.0, hydrostatic=False, sw=[0.2], sg=[0.0])
    spec.wells = [WellSpec(name="P", kind="producer", i=0, j=0, control="BHP", bhp_limit=200.0,
                           radius=0.1, skin=2.0)]
    spec.solver = SolverSpec(duration_days=1.0, dt_init=1.0, dt_max=1.0, report_every_days=1.0,
                             extra_report_days=[])
    res = run_black_oil(spec)
    m = BlackOilModel(spec)
    st = res.final_state
    pr = m.props(st, ad=False)
    wi = float(peaceman_wi(100.0, 100.0, 50.0, 50.0, 10.0, 0.1, 2.0))
    q_expected = wi * pr["kro"][0] / (pr["muo"][0] * pr["bo"][0]) * (st.p[0] - 200.0)
    q_sim = float(res.wells_df.qo.iloc[-1])
    rel = abs(q_sim - q_expected) / q_expected
    ok = r0_err < 0.01 and rel < 1e-6
    return ValidationResult(
        "v07", "Well productivity index (Peaceman)", ok,
        f"r0/Δx = {r0 / 50:.4f} (Peaceman 0.198); rate vs connection law rel. error {rel:.1e}",
        "r0/Δx within 1 % of 0.198; q = WI·λ·Δp to 1e-6",
        f"WI = {wi:.3f} m³·cP/(d·bar) for k = 100 mD, h = 10 m, rw = 0.1 m, skin = 2.",
        plots=dict(kind="bars", x=["r0/Δx", "q_sim/q_law"], series={"Computed": [r0 / 50, q_sim / q_expected],
                                                                   "Reference": [0.198, 1.0]},
                   xtitle="", ytitle="Value"))


def v08_transmissibility():
    g = Grid(GridSpec(nx=2, ny=1, nz=1, dx=20, dy=10, dz=[5.0], porosity=[0.2], kx=[100], ky=[100],
                      kz=[10], ntg=[0.8], overrides={"PERMX": [100.0, 400.0]}))
    t_a = 100.0 * 10 * 5 * 0.8 / 10.0
    t_b = 400.0 * 10 * 5 * 0.8 / 10.0
    T_ref = C_DARCY / (1 / t_a + 1 / t_b)
    err = abs(g.T[0] - T_ref) / T_ref
    gf = Grid(G(nx=4, ny=2, nz=1, faults=[FaultSpec(axis="x", index=1, multiplier=0.0)]))
    n_x_conn = int(np.sum(gf.conn_dir == 0))
    g2 = Grid(G(nx=4, ny=2, nz=1, faults=[FaultSpec(axis="x", index=1, multiplier=0.25)]))
    g0 = Grid(G(nx=4, ny=2, nz=1))
    sel = (g0.I[g0.L] == 1) & (g0.conn_dir == 0)
    sel2 = (g2.I[g2.L] == 1) & (g2.conn_dir == 0)
    mult_ratio = float(np.mean(g2.T[sel2] / g0.T[sel]))
    ok = err < 1e-12 and n_x_conn == 4 and abs(mult_ratio - 0.25) < 1e-12
    return ValidationResult(
        "v08", "Grid transmissibility (TPFA)", ok,
        f"harmonic T error {err:.1e}; sealing fault leaves {n_x_conn}/6 x-connections; "
        f"multiplier ratio {mult_ratio:.3f}",
        "exact harmonic average; sealing fault removes its 2 connections; multiplier applied exactly",
        f"T = {T_ref:.4f} m³·cP/(d·bar) for kx = 100 | 400 mD, NTG = 0.8.",
        plots=dict(kind="bars", x=["T (code)", "T (hand)"], series={"Transmissibility": [float(g.T[0]), T_ref]},
                   xtitle="", ytitle="m³·cP/(d·bar)"))


def v09_timestep_convergence():
    dts = [40.0, 20.0, 10.0, 5.0, 2.5]
    vals = []
    for dt in dts:
        spec = _depletion_spec(nx=5, dt_max=dt, duration=200.0)
        spec.solver.dt_init = dt
        spec.solver.ds_target = 10.0
        spec.solver.dp_target = 1e4
        spec.solver.report_every_days = 40.0
        res = run_black_oil(spec)
        fd = res.field_df
        vals.append(float(fd.p_avg.iloc[-1]))
    ref = vals[-1] + (vals[-1] - vals[-2])          # Richardson extrapolation (first order)
    errs = np.abs(np.array(vals[:-1]) - ref)
    orders = np.log(errs[:-1] / errs[1:]) / np.log(2)
    ok = bool(np.all(np.diff(errs) < 0)) and 0.6 < float(np.median(orders)) < 1.4
    return ValidationResult(
        "v09", "Time-step convergence", ok,
        f"errors {', '.join(f'{e:.3f}' for e in errs)} bar; observed order ≈ {np.median(orders):.2f}",
        "error decreases monotonically with Δt; observed order in (0.6, 1.4) (backward Euler = 1)",
        "Average pressure after 200 d of depletion with fixed Δt = 40 … 2.5 d.",
        plots=dict(kind="loglog", x=dts[:-1], series={"|p − p_ref|": errs.tolist(),
                                                       "1st-order slope": (errs[0] * np.array(dts[:-1]) / dts[0]).tolist()},
                   xtitle="Δt [day]", ytitle="Error in average pressure [bar]"))


def v10_mass_conservation():
    spec = BlackOilModelSpec(name="v10")
    spec.grid = G(nx=8, ny=8, nz=3, dx=40, dy=40, dz=[5, 5, 5], porosity=[0.2], kx=[100, 300, 50],
                         ky=[100, 300, 50], kz=[10, 30, 5], ntg=[1.0], dip_x_deg=2.0)
    spec.wells = [WellSpec(name="P", kind="producer", i=7, j=7, control="LRAT", target_rate=250,
                           bhp_limit=60),
                  WellSpec(name="I", kind="injector", i=0, j=0, control="RATE", target_rate=300,
                           bhp_limit=400, inj_fluid="water"),
                  WellSpec(name="G", kind="injector", i=0, j=7, control="RATE", target_rate=15000,
                           bhp_limit=400, inj_fluid="gas", k_top=0, k_bottom=0)]
    spec.solver = SolverSpec(duration_days=400, report_every_days=50, extra_report_days=[])
    res = run_black_oil(spec)
    fd = res.field_df
    mbe = fd[["mbe_w", "mbe_o", "mbe_g"]].abs().max().max()
    cspec = CompModelSpec()
    cspec.grid = G(nx=6, ny=6, nz=2, dz=[6, 6])
    cspec.wells = [WellSpec(name="P", kind="producer", i=5, j=5, control="BHP", bhp_limit=150),
                   WellSpec(name="G", kind="injector", i=0, j=0, control="RATE", target_rate=40000,
                            bhp_limit=380, inj_fluid="gas")]
    cspec.solver.duration_days = 120
    cres = run_compositional(cspec)
    cmb = cres.field_df.mbe.abs().max()
    ok = res.status == "completed" and cres.status == "completed" and mbe < 1e-6 and cmb < 1e-10
    return ValidationResult(
        "v10", "Conservation of mass", ok,
        f"black-oil max cumulative MB error {mbe:.1e}; compositional component MB error {cmb:.1e}",
        "black-oil < 1e-6 (Newton tolerance), compositional < 1e-10 (exact by construction)",
        "Dipping 3-layer model with water + gas injection (black-oil) and CO₂ injection (compositional).",
        plots=dict(kind="lines", x=fd.t.tolist(),
                   series={"water": fd.mbe_w.abs().clip(lower=1e-18).tolist(),
                           "oil": fd.mbe_o.abs().clip(lower=1e-18).tolist(),
                           "gas": fd.mbe_g.abs().clip(lower=1e-18).tolist()},
                   xtitle="Time [day]", ytitle="|cumulative MB error|", logy=True))


ALL_CHECKS: List[Callable[[], ValidationResult]] = [
    v01_single_cell_material_balance, v02_pressure_diffusion, v03_buckley_leverett,
    v04_three_phase_closure, v05_pvt_consistency, v06_eos_flash, v07_well_productivity,
    v08_transmissibility, v09_timestep_convergence, v10_mass_conservation,
]


def run_all(callback=None) -> List[ValidationResult]:
    out = []
    for i, fn in enumerate(ALL_CHECKS):
        t0 = time.perf_counter()
        try:
            r = fn()
        except Exception as e:      # noqa: BLE001 - a crash is a failed check, never silent
            r = ValidationResult(fn.__name__[:3], fn.__name__, False, "exception", "must run",
                                 detail=f"{type(e).__name__}: {e}")
        r.seconds = time.perf_counter() - t0
        out.append(r)
        if callback:
            callback(i + 1, len(ALL_CHECKS), r)
    return out


if __name__ == "__main__":
    for r in run_all():
        print(f"[{'PASS' if r.passed else 'FAIL'}] {r.key} {r.title}: {r.metric}  ({r.seconds:.1f}s)")
