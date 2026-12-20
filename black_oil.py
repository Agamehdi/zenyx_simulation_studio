"""
black_oil.py - Fully-implicit three-phase, three-component black-oil simulator.

Formulation
-----------
Components (surface volumes): water, oil, gas (free + dissolved, Rs).
Primary variables per cell: oil pressure p, water saturation Sw and the
switching variable X:

    saturated cell   (free gas present):  X = Sg,  Rs = Rs_sat(p)
    undersaturated   (no free gas):        X = Rs,  Sg = 0

Conservation equations, residual form (units sm3/day):

  R_w = [ (PV Sw/Bw)^{n+1} - (PV Sw/Bw)^n ] / dt + sum_f T λw ΔΦw            + q_w
  R_o = [ (PV So/Bo)^{n+1} - ... ] / dt          + sum_f T λo ΔΦo            + q_o
  R_g = [ (PV (Sg/Bg + Rs So/Bo))^{n+1} - ...]/dt + sum_f T (λg ΔΦg + Rs λo ΔΦo) + q_g

with λα = krα / (μα Bα), single-point upstream weighting, phase potentials
Φα = pα - ρα g D (D = depth) and capillary pressures pw = p - Pcow, pg = p + Pcgo.
Each well adds one unknown (reference-depth BHP) and one control equation.

Newton-Raphson with an analytic Jacobian (local AD, see ad.py), Appleyard
saturation chopping, variable switching, adaptive time steps, time-step cuts
on non-convergence and explicit failure reporting.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field, asdict
from typing import List, Optional

import numpy as np
import pandas as pd

from ad import CV, FV
from grid import Grid, GridSpec, GRAVITY
from pvt import BlackOilPVT, BlackOilSpec, RelPerm, RelPermSpec
from solver import (SolverSpec, RunControl, LinearSolver, TripletBuilder,
                    report_times, next_dt)
from wells import Well, WellSpec, build_wells

G_BAR = GRAVITY * 1e-5      # bar per (kg/m3 * m)
NV = 3                      # primary variables per cell


# =============================================================================
#  Model specification
# =============================================================================
@dataclass
class InitSpec:
    p_datum: float = 250.0          # bar
    datum_depth: float = 2000.0     # m
    hydrostatic: bool = True
    sw: List[float] = field(default_factory=lambda: [0.20])   # per layer (or one value)
    sg: List[float] = field(default_factory=lambda: [0.0])

    @staticmethod
    def from_dict(d):
        return InitSpec(**d)


@dataclass
class BlackOilModelSpec:
    name: str = "Base Case"
    description: str = ""
    grid: GridSpec = field(default_factory=GridSpec)
    fluid: BlackOilSpec = field(default_factory=BlackOilSpec)
    relperm: RelPermSpec = field(default_factory=RelPermSpec)
    init: InitSpec = field(default_factory=InitSpec)
    wells: List[WellSpec] = field(default_factory=list)
    solver: SolverSpec = field(default_factory=SolverSpec)

    def to_dict(self):
        d = asdict(self)
        d["mode"] = "black-oil"
        return d

    @staticmethod
    def from_dict(d):
        d = dict(d)
        d.pop("mode", None)
        return BlackOilModelSpec(
            name=d.get("name", "Scenario"),
            description=d.get("description", ""),
            grid=GridSpec.from_dict(d.get("grid", {})),
            fluid=BlackOilSpec.from_dict(d.get("fluid", {})),
            relperm=RelPermSpec.from_dict(d.get("relperm", {})),
            init=InitSpec.from_dict(d.get("init", {})),
            wells=[WellSpec.from_dict(w) for w in d.get("wells", [])],
            solver=SolverSpec.from_dict(d.get("solver", {})),
        )

    def copy(self):
        return BlackOilModelSpec.from_dict(copy.deepcopy(self.to_dict()))


# =============================================================================
#  State
# =============================================================================
@dataclass
class State:
    p: np.ndarray
    sw: np.ndarray
    x: np.ndarray            # Sg (saturated) or Rs (undersaturated)
    sat: np.ndarray          # bool mask: True = saturated (gas present)
    bhp: np.ndarray          # per well

    def copy(self):
        return State(self.p.copy(), self.sw.copy(), self.x.copy(), self.sat.copy(), self.bhp.copy())


def _layer_vals(v, grid):
    v = np.atleast_1d(np.asarray(v, float))
    if v.size == 1:
        return np.full(grid.n, v[0])
    if v.size != grid.nz:
        raise ValueError(f"Initial saturation list needs 1 or {grid.nz} values")
    return v[grid.K]


class BlackOilModel:
    def __init__(self, spec: BlackOilModelSpec):
        self.spec = spec
        self.grid = Grid(spec.grid)
        self.pvt = BlackOilPVT(spec.fluid)
        self.kr = RelPerm(spec.relperm)
        self.wells: List[Well] = build_wells(spec.wells, self.grid)
        self.n = self.grid.n
        self.nw = len(self.wells)
        self.nunk = NV * self.n + self.nw

    # ------------------------------------------------------------------ init
    def initial_state(self) -> State:
        g, ini = self.grid, self.spec.init
        sw = _layer_vals(ini.sw, g)
        sg = _layer_vals(ini.sg, g)
        if np.any(sw + sg > 1.0) or np.any(sw < 0) or np.any(sg < 0):
            raise ValueError("Initial saturations must satisfy Sw, Sg ≥ 0 and Sw + Sg ≤ 1")
        pb = self.spec.fluid.bubble_point
        rs_init = float(self.pvt.rs_sat(np.array([pb]))[0])
        p = np.full(g.n, ini.p_datum, float)
        if ini.hydrostatic:
            # oil-phase hydrostatic equilibrium, solved by fixed-point iteration
            for _ in range(30):
                rs = np.minimum(rs_init, self.pvt.rs_sat(p))
                sat = (sg > 0) | (p <= pb)
                bo, _ = self.pvt.oil(p, rs, sat)
                rho_o = (self.pvt.rho_o_sc + rs * self.pvt.rho_g_sc) / bo
                p_new = ini.p_datum + rho_o * G_BAR * (g.depth - ini.datum_depth)
                if np.max(np.abs(p_new - p)) < 1e-8:
                    p = p_new
                    break
                p = p_new
        rs_sat_p = self.pvt.rs_sat(p)
        sat = (sg > 0) | (rs_sat_p <= rs_init)
        x = np.where(sat, sg, rs_init)
        bhp = np.zeros(self.nw)
        for w_i, w in enumerate(self.wells):
            pc = p[w.cells]
            if w.is_injector:
                bhp[w_i] = min(pc.max() + 10.0, w.spec.bhp_limit) if w.spec.control != "BHP" else w.spec.bhp_limit
            else:
                bhp[w_i] = max(pc.min() - 10.0, w.spec.bhp_limit) if w.spec.control != "BHP" else w.spec.bhp_limit
        return State(p, sw, x, sat, bhp)

    # ------------------------------------------------------------ properties
    def props(self, st: State, ad=True):
        """Evaluate all cell properties (as CV when ad=True)."""
        n = self.n
        if ad:
            p = CV.var(st.p, NV, 0)
            sw = CV.var(st.sw, NV, 1)
            X = CV.var(st.x, NV, 2)
            zero = CV.const(np.zeros(n), NV)
            sg = CV.where(st.sat, X, zero)
            rs = CV.where(st.sat, self.pvt.rs_sat(p), X)
        else:
            p, sw = st.p, st.sw
            sg = np.where(st.sat, st.x, 0.0)
            rs = np.where(st.sat, self.pvt.rs_sat(p), st.x)
        so = 1.0 - sw - sg
        bo, muo = self.pvt.oil(p, rs, st.sat)
        bg, mug = self.pvt.gas(p)
        bw, muw = self.pvt.water(p)
        pv_val, dpv = self.grid.pore_volume(st.p)
        if ad:
            d = np.zeros((n, NV))
            d[:, 0] = dpv
            pv = CV(pv_val, d)
        else:
            pv = pv_val
        krw, kro, krg = self.kr.evaluate(sw, sg)
        pcow = self.kr.pcow(sw)
        pcgo = self.kr.pcgo(sg)
        rho_o, rho_g, rho_w = self.pvt.densities(bo, rs, bg, bw)
        return dict(p=p, sw=sw, sg=sg, so=so, rs=rs, bo=bo, bg=bg, bw=bw, muo=muo, mug=mug,
                    muw=muw, pv=pv, krw=krw, kro=kro, krg=krg, pcow=pcow, pcgo=pcgo,
                    rho_o=rho_o, rho_g=rho_g, rho_w=rho_w)

    def accumulation(self, pr):
        mw = pr["pv"] * pr["sw"] / pr["bw"]
        mo = pr["pv"] * pr["so"] / pr["bo"]
        mg = pr["pv"] * (pr["sg"] / pr["bg"] + pr["rs"] * pr["so"] / pr["bo"])
        return mw, mo, mg

    def in_place(self, st: State):
        pr = self.props(st, ad=False)
        mw, mo, mg = self.accumulation(pr)
        return np.array([mw.sum(), mo.sum(), mg.sum()]), pr

    # ----------------------------------------------------------------- wells
    def update_wellbore_density(self, st: State, pr_np):
        for w_i, w in enumerate(self.wells):
            c = w.cells
            if w.is_injector:
                w.rho_wb = (pr_np["rho_w"][c].mean() if w.spec.inj_fluid == "water"
                            else pr_np["rho_g"][c].mean())
            else:
                lam_o = pr_np["kro"][c] / pr_np["muo"][c]
                lam_w = pr_np["krw"][c] / pr_np["muw"][c]
                lam_g = pr_np["krg"][c] / pr_np["mug"][c]
                lt = lam_o + lam_w + lam_g + 1e-30
                rho = (lam_o * pr_np["rho_o"][c] + lam_w * pr_np["rho_w"][c]
                       + lam_g * pr_np["rho_g"][c]) / lt
                w.rho_wb = float(np.average(rho, weights=w.WI * lt))

    def well_terms(self, st: State, pr, t):
        """Perforation sources (CV with NV+1 columns; last column = d/dBHP)."""
        out = []
        for w_i, w in enumerate(self.wells):
            c = w.cells
            npf = c.size
            bhp_d = np.zeros((npf, NV + 1))
            bhp_d[:, NV] = 1.0
            bhp = CV(np.full(npf, st.bhp[w_i]), bhp_d)
            p_wb = bhp + w.head()
            p = pr["p"][c].pad(1)
            if not w.is_open(t):
                zero = CV.const(np.zeros(npf), NV + 1)
                out.append(dict(qw=zero, qo=zero, qg=zero, open=False))
                continue
            if w.is_injector:
                lt = (pr["krw"][c] / pr["muw"][c] + pr["kro"][c] / pr["muo"][c]
                      + pr["krg"][c] / pr["mug"][c]).pad(1)
                dd = (p_wb - p).maximum(0.0)
                zero = CV.const(np.zeros(npf), NV + 1)
                if w.spec.inj_fluid == "water":
                    qw = -(lt / pr["bw"][c].pad(1) * dd * w.WI)
                    out.append(dict(qw=qw, qo=zero, qg=zero, open=True))
                else:
                    qg = -(lt / pr["bg"][c].pad(1) * dd * w.WI)
                    out.append(dict(qw=zero, qo=zero, qg=qg, open=True))
            else:
                dd = (p - p_wb).maximum(0.0)
                lw = (pr["krw"][c] / (pr["muw"][c] * pr["bw"][c])).pad(1)
                lo = (pr["kro"][c] / (pr["muo"][c] * pr["bo"][c])).pad(1)
                lg = (pr["krg"][c] / (pr["mug"][c] * pr["bg"][c])).pad(1)
                qw = lw * dd * w.WI
                qo = lo * dd * w.WI
                qg = lg * dd * w.WI + pr["rs"][c].pad(1) * qo
                out.append(dict(qw=qw, qo=qo, qg=qg, open=True))
        return out

    def well_equation(self, w_i, w: Well, st: State, wt, t):
        """Control equation (CV of length npf summed later) -> (value, dcell(npf,NV), dbhp)."""
        npf = w.cells.size
        if not wt["open"]:
            # shut well: BHP is a dummy unknown fixed to its current value
            return 0.0, np.zeros((npf, NV)), 1.0
        ctrl = w.control
        if ctrl == "BHP":
            return st.bhp[w_i] - w.spec.bhp_limit, np.zeros((npf, NV)), 1.0
        if w.is_injector:
            q = -(wt["qw"] if w.spec.inj_fluid == "water" else wt["qg"])
        else:
            q = {"ORAT": wt["qo"], "WRAT": wt["qw"], "GRAT": wt["qg"],
                 "LRAT": wt["qo"] + wt["qw"]}[ctrl]
        val = q.v.sum() - w.spec.target_rate
        return val, q.d[:, :NV], q.d[:, NV].sum()

    # ---------------------------------------------------------------- assemble
    def assemble(self, st: State, acc_old, dt, t, want_jac=True):
        g, n = self.grid, self.n
        pr = self.props(st, ad=True)
        mw, mo, mg = self.accumulation(pr)
        accs = [(mw - acc_old[0]) / dt, (mo - acc_old[1]) / dt, (mg - acc_old[2]) / dt]

        L, R, T = g.L, g.R, g.T
        # --- phase potentials across faces
        pw = pr["p"] - pr["pcow"]
        pg = pr["p"] + pr["pcgo"]
        dD = g.dD
        dphi_o = FV.diff(pr["p"], L, R) - FV.avg(pr["rho_o"], L, R) * (G_BAR * dD)
        dphi_w = FV.diff(pw, L, R) - FV.avg(pr["rho_w"], L, R) * (G_BAR * dD)
        dphi_g = FV.diff(pg, L, R) - FV.avg(pr["rho_g"], L, R) * (G_BAR * dD)
        lam_w = pr["krw"] / (pr["muw"] * pr["bw"])
        lam_o = pr["kro"] / (pr["muo"] * pr["bo"])
        lam_g = pr["krg"] / (pr["mug"] * pr["bg"])
        up_w, up_o, up_g = dphi_w.v >= 0, dphi_o.v >= 0, dphi_g.v >= 0
        Fw = FV.upwind(lam_w, L, R, up_w) * dphi_w * T
        Fo = FV.upwind(lam_o, L, R, up_o) * dphi_o * T
        Fg = (FV.upwind(lam_g, L, R, up_g) * dphi_g + FV.upwind(pr["rs"] * lam_o, L, R, up_o) * dphi_o) * T
        fluxes = [Fw, Fo, Fg]

        wts = self.well_terms(st, pr, t)

        Rv = np.zeros(self.nunk)
        tb = TripletBuilder(self.nunk) if want_jac else None
        cell_rows = NV * np.arange(n)
        kk = np.arange(NV)
        for e in range(NV):
            rows = cell_rows + e
            Rv[rows] += accs[e].v
            F = fluxes[e]
            Rv[rows] += np.bincount(L, weights=F.v, minlength=n) - np.bincount(R, weights=F.v, minlength=n)
            if want_jac:
                tb.add(np.repeat(rows, NV), (cell_rows[:, None] + kk).ravel(), accs[e].d)
                rL = np.repeat(NV * L + e, NV)
                rR = np.repeat(NV * R + e, NV)
                cL = (NV * L[:, None] + kk).ravel()
                cR = (NV * R[:, None] + kk).ravel()
                tb.add(rL, cL, F.dl)
                tb.add(rL, cR, F.dr)
                tb.add(rR, cL, -F.dl)
                tb.add(rR, cR, -F.dr)
        # --- wells
        for w_i, (w, wt) in enumerate(zip(self.wells, wts)):
            wrow = NV * n + w_i
            c = w.cells
            for e, key in enumerate(("qw", "qo", "qg")):
                q = wt[key]
                np.add.at(Rv, NV * c + e, q.v)
                if want_jac:
                    tb.add(np.repeat(NV * c + e, NV), (NV * c[:, None] + kk).ravel(), q.d[:, :NV])
                    tb.add(NV * c + e, np.full(c.size, wrow), q.d[:, NV])
            val, dcell, dbhp = self.well_equation(w_i, w, st, wt, t)
            Rv[wrow] = val
            if want_jac:
                tb.add(np.repeat(np.full(c.size, wrow), NV), (NV * c[:, None] + kk).ravel(), dcell)
                tb.add([wrow], [wrow], [dbhp if dbhp != 0 else 1.0])
        J = tb.tocsr() if want_jac else None
        return Rv, J, pr, wts

    # --------------------------------------------------------- convergence
    def convergence(self, Rv, pr, dt):
        n = self.n
        Rc = Rv[:NV * n].reshape(n, NV)
        pv = pr["pv"].v
        B = np.column_stack([pr["bw"].v, pr["bo"].v, pr["bg"].v])
        cnv = np.max(np.abs(Rc) * B * dt / pv[:, None], axis=0)
        mb = np.abs((Rc * B).sum(axis=0)) * dt / pv.sum()
        werr = 0.0
        for w_i, w in enumerate(self.wells):
            r = Rv[NV * n + w_i]
            scale = 1.0 if w.control == "BHP" else max(abs(w.spec.target_rate), 1.0)
            werr = max(werr, abs(r) / scale)
        return cnv, mb, werr

    # ---------------------------------------------------------------- update
    def apply_update(self, st: State, dx, spec: SolverSpec):
        n = self.n
        d = dx[:NV * n].reshape(n, NV)
        dp = np.clip(d[:, 0], -spec.max_dp_iter, spec.max_dp_iter)
        dsw = d[:, 1]
        dX = d[:, 2]
        dsg = np.where(st.sat, dX, 0.0)
        mx = np.maximum(np.abs(dsw), np.abs(dsg))
        chop = np.where(mx > spec.max_ds_iter, spec.max_ds_iter / np.maximum(mx, 1e-30), 1.0)
        st.p = st.p + dp
        st.sw = st.sw + dsw * chop
        st.x = np.where(st.sat, st.x + dsg * chop, np.maximum(st.x + dX, 0.0))
        st.bhp = st.bhp + np.clip(dx[NV * n:], -spec.max_dp_iter, spec.max_dp_iter)
        st.p = np.maximum(st.p, 1.05)
        # physical bounds
        st.sw = np.clip(st.sw, 0.0, 1.0)
        sg = np.where(st.sat, np.clip(st.x, 0.0, 1.0), 0.0)
        over = st.sw + sg > 1.0
        if np.any(over):
            tot = st.sw[over] + sg[over]
            st.sw[over] /= tot
            sg[over] /= tot
        # variable switching
        rs_sat = self.pvt.rs_sat(st.p)
        to_unsat = st.sat & (np.where(st.sat, st.x, 0.0) < 0.0)
        to_sat = (~st.sat) & (st.x > rs_sat)
        x = np.where(st.sat, sg, st.x)
        x = np.where(to_unsat, rs_sat, x)
        x = np.where(to_sat, 0.0, x)
        st.sat = (st.sat & ~to_unsat) | to_sat
        st.x = x
        return int(to_unsat.sum() + to_sat.sum())

    def prepare_controls(self, st: State, t):
        """Start-of-step check: a well switched to BHP returns to its rate target
        when, at the limiting BHP, it would exceed that target."""
        msgs = []
        if not any(w.switched for w in self.wells):
            return msgs
        pr = self.props(st, ad=True)
        trial = st.copy()
        for w_i, w in enumerate(self.wells):
            if w.switched:
                trial.bhp[w_i] = w.spec.bhp_limit
        wts = self.well_terms(trial, pr, t)
        for w_i, (w, wt) in enumerate(zip(self.wells, wts)):
            if not w.switched or not wt["open"]:
                continue
            if w.is_injector:
                q = -(wt["qw"] if w.spec.inj_fluid == "water" else wt["qg"]).v.sum()
            else:
                q = {"ORAT": wt["qo"].v.sum(), "WRAT": wt["qw"].v.sum(), "GRAT": wt["qg"].v.sum(),
                     "LRAT": wt["qo"].v.sum() + wt["qw"].v.sum()}[w.spec.control]
            if q > w.spec.target_rate * 1.0001:
                w.control = w.spec.control
                w.switched = False
                msgs.append(f"{w.name}: BHP → {w.spec.control} (target {w.spec.target_rate:g} sm³/d achievable again)")
        return msgs

    def check_controls(self, st: State, wts, t):
        changed = []
        for w_i, (w, wt) in enumerate(zip(self.wells, wts)):
            if not wt["open"]:
                continue
            pc = st.p[w.cells]
            if w.is_injector:
                if w.control == "RATE" and st.bhp[w_i] > w.spec.bhp_limit:
                    w.control = "BHP"
                    w.switched = True
                    st.bhp[w_i] = w.spec.bhp_limit
                    changed.append(f"{w.name}: RATE → BHP ({w.spec.bhp_limit:.0f} bar limit)")
                elif w.control == "RATE":
                    # keep a positive drawdown so the rate equation is well posed
                    lo = (pc - w.head()).min()
                    if st.bhp[w_i] <= lo:
                        st.bhp[w_i] = lo + 0.5
            else:
                if w.control != "BHP" and st.bhp[w_i] < w.spec.bhp_limit:
                    w.control = "BHP"
                    w.switched = True
                    st.bhp[w_i] = w.spec.bhp_limit
                    changed.append(f"{w.name}: {w.spec.control} → BHP ({w.spec.bhp_limit:.0f} bar limit)")
                elif w.control != "BHP":
                    hi = (pc - w.head()).max()
                    if st.bhp[w_i] >= hi:
                        st.bhp[w_i] = hi - 0.5
        return changed

    # ------------------------------------------------------------- reporting
    def well_rates(self, st: State, t):
        pr = self.props(st, ad=True)
        wts = self.well_terms(st, pr, t)
        out = []
        for w_i, (w, wt) in enumerate(zip(self.wells, wts)):
            qw, qo, qg = wt["qw"].v, wt["qo"].v, wt["qg"].v
            out.append(dict(qw=qw, qo=qo, qg=qg, open=wt["open"]))
        return out


# =============================================================================
#  Results container
# =============================================================================
class SimResults:
    def __init__(self, model: BlackOilModel):
        self.mode = "black-oil"
        self.model_name = model.spec.name
        self.spec_dict = model.spec.to_dict()
        self.grid = model.grid
        self.well_names = [w.name for w in model.wells]
        self.well_kinds = {w.name: ("injector" if w.is_injector else "producer") for w in model.wells}
        self.well_fluid = {w.name: w.spec.inj_fluid for w in model.wells}
        self.well_cells = {w.name: w.cells.tolist() for w in model.wells}
        self.report_t: List[float] = []
        self.snap = {k: [] for k in ("p", "sw", "sg", "so", "rs")}
        self.steps: List[dict] = []
        self.field: List[dict] = []
        self.wells: List[dict] = []
        self.events: List[str] = []
        self.status = "running"
        self.message = ""
        self.wall_time = 0.0
        self.in_place0 = None
        self.linear_time = 0.0
        self.assembly_time = 0.0

    def add_snapshot(self, t, st: State, pr):
        self.report_t.append(float(t))
        self.snap["p"].append(st.p.astype(np.float32).copy())
        self.snap["sw"].append(np.asarray(pr["sw"]).astype(np.float32).copy())
        self.snap["sg"].append(np.asarray(pr["sg"]).astype(np.float32).copy())
        self.snap["so"].append(np.asarray(pr["so"]).astype(np.float32).copy())
        self.snap["rs"].append(np.asarray(pr["rs"]).astype(np.float32).copy())

    @property
    def steps_df(self):
        return pd.DataFrame(self.steps)

    @property
    def field_df(self):
        return pd.DataFrame(self.field)

    @property
    def wells_df(self):
        return pd.DataFrame(self.wells)


# =============================================================================
#  Simulation driver
# =============================================================================
def run_black_oil(spec: BlackOilModelSpec, control: Optional[RunControl] = None,
                  model: Optional[BlackOilModel] = None) -> SimResults:
    control = control or RunControl()
    t_wall0 = time.perf_counter()
    model = model or BlackOilModel(spec)
    sv = spec.solver
    res = SimResults(model)
    lin = LinearSolver(sv.linear_solver)
    for w in model.wells:
        w.reset_control()
        if w.spec.control == "BHP":
            w.control = "BHP"

    st = model.initial_state()
    ip0, pr0 = model.in_place(st)
    res.in_place0 = ip0
    res.ooip = float(ip0[1])
    res.ogip = float(ip0[2])
    res.owip = float(ip0[0])
    res.add_snapshot(0.0, st, pr0)
    pr_np = pr0

    rep = report_times(sv)
    rep_iter = iter(rep[1:])
    next_rep = next(rep_iter, None)
    T_end = sv.duration_days
    t = 0.0
    dt = sv.dt_init
    cum = {w.name: np.zeros(5) for w in model.wells}     # qo, qw, qg, wi, gi
    cum_field = np.zeros(5)
    n_cuts_total = 0
    step_no = 0

    def record_rates(t_now, dt_step, rates, st_now, pr_now, its, cuts, cnv, mb):
        nonlocal cum_field
        f = np.zeros(5)
        for w_i, (w, r) in enumerate(zip(model.wells, rates)):
            qo, qw, qg = r["qo"].sum(), r["qw"].sum(), r["qg"].sum()
            if w.is_injector:
                v = np.array([0.0, 0.0, 0.0, -qw, -qg])
            else:
                v = np.array([qo, qw, qg, 0.0, 0.0])
            cum[w.name] += v * dt_step
            f += v
            wc = qw / (qo + qw) if (qo + qw) > 1e-12 and not w.is_injector else 0.0
            gor = qg / qo if qo > 1e-12 and not w.is_injector else np.nan
            res.wells.append(dict(t=t_now, well=w.name, kind=res.well_kinds[w.name],
                                  qo=v[0], qw=v[1], qg=v[2], wi=v[3], gi=v[4],
                                  bhp=float(st_now.bhp[w_i]) if r["open"] else np.nan,
                                  control=w.control if r["open"] else "SHUT",
                                  cum_o=cum[w.name][0], cum_w=cum[w.name][1], cum_g=cum[w.name][2],
                                  cum_wi=cum[w.name][3], cum_gi=cum[w.name][4],
                                  wc=wc, gor=gor))
        cum_field = cum_field + f * dt_step
        ip, _ = model.in_place(st_now)
        # material balance: in-place change + net production = 0 (per component)
        net_out = np.array([cum_field[1] - cum_field[3], cum_field[0], cum_field[2] - cum_field[4]])
        mb_err = (ip - ip0 + net_out) / np.maximum(ip0, 1e-12)
        pv = pr_now["pv"]
        hcpv = pv * (1 - pr_now["sw"])
        p_avg = float(np.sum(st_now.p * hcpv) / np.sum(hcpv)) if np.sum(hcpv) > 0 else float(np.mean(st_now.p))
        qo, qw, qg = f[0], f[1], f[2]
        res.field.append(dict(t=t_now, qo=qo, qw=qw, qg=qg, ql=qo + qw, wi=f[3], gi=f[4],
                              wc=qw / (qo + qw) if qo + qw > 1e-12 else 0.0,
                              gor=qg / qo if qo > 1e-12 else np.nan,
                              cum_o=cum_field[0], cum_w=cum_field[1], cum_g=cum_field[2],
                              cum_wi=cum_field[3], cum_gi=cum_field[4],
                              p_avg=p_avg, rf=cum_field[0] / ip0[1] if ip0[1] > 0 else 0.0,
                              vrr=(cum_field[3] * 1.0) / max(1e-12, cum_field[0] * 1.2 + cum_field[1]),
                              mbe_w=mb_err[0], mbe_o=mb_err[1], mbe_g=mb_err[2],
                              oip=ip[1], gip=ip[2], wip=ip[0]))

    # initial field row (t=0, zero rates)
    res.field.append(dict(t=0.0, qo=0.0, qw=0.0, qg=0.0, ql=0.0, wi=0.0, gi=0.0, wc=0.0, gor=np.nan,
                          cum_o=0.0, cum_w=0.0, cum_g=0.0, cum_wi=0.0, cum_gi=0.0,
                          p_avg=float(np.sum(st.p * pr0["pv"] * (1 - pr0["sw"])) / np.sum(pr0["pv"] * (1 - pr0["sw"]))),
                          rf=0.0, vrr=0.0, mbe_w=0.0, mbe_o=0.0, mbe_g=0.0,
                          oip=ip0[1], gip=ip0[2], wip=ip0[0]))

    try:
        while t < T_end - 1e-9:
            if control.stop_requested:
                res.status = "stopped"
                res.message = f"Stopped by user at day {t:.2f}"
                break
            dt = min(dt, sv.dt_max)
            if next_rep is not None:
                dt = min(dt, next_rep - t)
                # avoid tiny trailing steps
                if next_rep - t - dt < 0.05 * dt:
                    dt = next_rep - t
            st_old = st.copy()
            acc_old = [a for a in model.accumulation(model.props(st_old, ad=False))]
            model.update_wellbore_density(st_old, model.props(st_old, ad=False))
            cuts = 0
            for msg in model.prepare_controls(st_old, t + dt):
                res.events.append(f"Day {t:.1f}: {msg}")
            ctrl0 = [(w.control, w.switched) for w in model.wells]
            while True:
                for w, (c0, s0) in zip(model.wells, ctrl0):
                    w.control, w.switched = c0, s0
                st = st_old.copy()
                t_new = t + dt
                converged = False
                its = 0
                cnv = mb = None
                werr = 0.0
                hist = []
                switches = 0
                for its in range(sv.max_newton + 1):
                    ta = time.perf_counter()
                    Rv, J, pr, wts = model.assemble(st, acc_old, dt, t_new)
                    res.assembly_time += time.perf_counter() - ta
                    cnv, mb, werr = model.convergence(Rv, pr, dt)
                    hist.append(float(max(cnv.max(), werr)))
                    if not np.all(np.isfinite(Rv)):
                        break
                    if its > 0 or np.any(Rv[:NV * model.n] != 0):
                        if cnv.max() < sv.tol_cnv and mb.max() < sv.tol_mb and werr < sv.tol_well:
                            converged = True
                            break
                    if its == sv.max_newton:
                        break
                    tl = time.perf_counter()
                    try:
                        dx = lin.solve(J, -Rv, NV, model.n)
                    except Exception:
                        dx = np.full_like(Rv, np.nan)
                    res.linear_time += time.perf_counter() - tl
                    if not np.all(np.isfinite(dx)):
                        break
                    switches += model.apply_update(st, dx, sv)
                    step_events = model.check_controls(st, wts, t_new)
                if converged:
                    for w, (c0, _) in zip(model.wells, ctrl0):
                        if w.control != c0:
                            res.events.append(f"Day {t_new:.1f}: {w.name}: {c0} → {w.control}"
                                              + (f" (BHP limit {w.spec.bhp_limit:.0f} bar reached)"
                                                 if w.control == "BHP" else ""))
                if converged:
                    break
                cuts += 1
                n_cuts_total += 1
                control.add_log(f"Day {t:.2f}: Newton failed (dt={dt:.4g} d, residual={hist[-1] if hist else float('nan'):.2e}); cutting step")
                dt *= 0.4
                if dt < sv.dt_min:
                    raise RuntimeError(
                        f"Non-convergence at day {t:.3f}: time step fell below dt_min = {sv.dt_min} d "
                        f"after {cuts} cuts. Last normalised residual {hist[-1] if hist else float('nan'):.3e}.")
            # ---- accepted step
            step_no += 1
            pr_np = model.props(st, ad=False)
            ds = max(np.max(np.abs(st.sw - st_old.sw)),
                     np.max(np.abs(np.asarray(pr_np["sg"]) - np.where(st_old.sat, st_old.x, 0.0))))
            dpm = float(np.max(np.abs(st.p - st_old.p)))
            rates = model.well_rates(st, t_new)
            record_rates(t_new, dt, rates, st, pr_np, its, cuts, cnv, mb)
            res.steps.append(dict(step=step_no, t=t_new, dt=dt, newton=its, cuts=cuts,
                                  cnv=float(cnv.max()), mb=float(mb.max()), well_res=float(werr),
                                  ds_max=float(ds), dp_max=dpm, switches=switches,
                                  linear_solves=lin.n_solves,
                                  newton_hist=hist))
            t = t_new
            if next_rep is not None and abs(t - next_rep) < 1e-7:
                res.add_snapshot(t, st, pr_np)
                next_rep = next(rep_iter, None)
            dt = next_dt(dt, sv, ds, dpm, its)
            fr = res.field[-1]
            control.report(t / T_end, f"Day {t:,.1f} / {T_end:,.0f} · step {step_no} · {its} Newton its",
                           t=t, qo=fr["qo"], p_avg=fr["p_avg"], wc=fr["wc"], dt=res.steps[-1]["dt"])
        else:
            res.status = "completed"
            res.message = f"Completed {step_no} time steps ({n_cuts_total} cuts)"
    except RuntimeError as e:
        res.status = "failed"
        res.message = str(e)
        control.add_log(str(e))
    res.final_state = st
    res.wall_time = time.perf_counter() - t_wall0
    res.n_steps = step_no
    res.n_cuts = n_cuts_total
    res.n_linear = lin.n_solves
    if res.report_t[-1] < t - 1e-9:
        res.add_snapshot(t, st, model.props(st, ad=False))
    control.report(1.0 if res.status == "completed" else control.progress, res.message)
    return res


# =============================================================================
#  Model validation (pre-run checks)
# =============================================================================
def validate_model(spec: BlackOilModelSpec):
    """Return a list of (level, message) with level in {'ok','warn','error'}."""
    out = []
    try:
        model = BlackOilModel(spec)
    except Exception as e:      # noqa: BLE001
        return [("error", f"Model cannot be built: {e}")]
    g = model.grid
    out.append(("ok", f"Grid {g.nx}×{g.ny}×{g.nz}: {g.n} active cells, {g.L.size} connections"))
    if g.n > 12000:
        out.append(("warn", f"{g.n} active cells: run time may be long in this pure-Python engine "
                            f"(direct sparse solver, ~{NV * g.n:,} unknowns)."))
    probs = model.pvt.problems
    out.extend(("error", p) for p in probs) if probs else out.append(("ok", "PVT table passes consistency checks"))
    try:
        st = model.initial_state()
        out.append(("ok", f"Initial pressure {st.p.min():.1f}–{st.p.max():.1f} bar"))
        if st.p.min() < 1.5:
            out.append(("error", "Initial pressure below 1.5 bar"))
        if np.any(st.sat):
            out.append(("ok", f"{int(st.sat.sum())} cells initially saturated (free gas or p ≤ Pb)"))
    except Exception as e:      # noqa: BLE001
        out.append(("error", f"Initialisation failed: {e}"))
        return out
    rp = spec.relperm
    sw_init = _layer_vals(spec.init.sw, g)
    if np.any(sw_init < rp.swc - 1e-9):
        out.append(("warn", "Initial Sw below connate water saturation Swc"))
    if not model.wells:
        out.append(("warn", "No wells defined: the run will only show re-equilibration."))
    for w_i, w in enumerate(model.wells):
        pc = st.p[w.cells]
        tag = "injector" if w.is_injector else "producer"
        out.append(("ok", f"{w.name} ({tag}): {w.cells.size} perforation(s), "
                          f"WI = {w.WI.sum():.3g} m³·cP/(d·bar)"))
        if w.is_injector and w.spec.bhp_limit <= pc.min():
            out.append(("warn", f"{w.name}: max BHP {w.spec.bhp_limit:.0f} bar ≤ reservoir pressure — it cannot inject"))
        if not w.is_injector and w.spec.bhp_limit >= pc.max():
            out.append(("warn", f"{w.name}: min BHP {w.spec.bhp_limit:.0f} bar ≥ reservoir pressure — it cannot produce"))
    locs = [(w.spec.i, w.spec.j) for w in model.wells]
    if len(set(locs)) != len(locs):
        out.append(("warn", "Two wells share the same (I, J) column"))
    sv = spec.solver
    if sv.dt_min >= sv.dt_max or sv.dt_init > sv.dt_max:
        out.append(("error", "Time-step bounds inconsistent (need dt_min < dt_init ≤ dt_max)"))
    ip, _ = model.in_place(st)
    out.append(("ok", f"STOIIP {ip[1] / 1e6:.3f} MMsm³ · GIIP {ip[2] / 1e6:.2f} MMsm³ (incl. dissolved)"))
    return out
