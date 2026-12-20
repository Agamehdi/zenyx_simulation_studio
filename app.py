"""
ResSim 3D - interactive 3D reservoir simulation platform.

    streamlit run app.py

Black-oil (fully implicit, Newton-Raphson) and EOS compositional (Peng-Robinson,
IMPEC) engines with 3D visualisation, playback, scenario comparison and an
automated validation suite.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import visualization as V
from black_oil import BlackOilModel, BlackOilModelSpec, run_black_oil, validate_model
from compositional import (COMPONENT_DB, CompFluidSpec, CompModelSpec, CompositionalModel, PengRobinson,
                           cce_experiment, default_bip, flash, phase_diagram, run_compositional,
                           envelope_boundary, saturation_pressure, separator_flash, validate_comp_model)
from grid import BoxSpec, FaultSpec, read_property_csv
from pvt import BlackOilPVT, RelPerm
from scenarios import (comparison_variants, depletion_vs_injection, preset_scenarios, results_to_hdf5,
                       scenario_json, spec_from_dict)
from ui_helpers import Job, chk, fmt, inject_css, kpi_cards, num, pill, plot, sel
from validation import ALL_CHECKS, run_all
from wells import INJECTOR_CONTROLS, PRODUCER_CONTROLS, WellSpec, peaceman_r0

st.set_page_config(page_title="ResSim 3D · Reservoir Simulation Platform", page_icon="🛢️", layout="wide",
                   initial_sidebar_state="expanded")
inject_css()

TABS = ["Dashboard", "3D Reservoir Model", "Rock & Fluid Properties", "PVT & EOS", "Well Configuration",
        "Simulation Controls", "3D Results Playback", "Production Forecast", "Scenario Comparison",
        "Model Validation"]
TAB_ICONS = ["◎", "▦", "◍", "⚗", "⊥", "▶", "◷", "↗", "⇄", "✓"]

ss = st.session_state


# =============================================================================
#  State
# =============================================================================
def init_state():
    if "spec" not in ss:
        ss.spec = preset_scenarios()["Base Case — 3D waterflood 20×20×5"]
        ss.spec_ver = 0
        ss.results = None
        ss.results_hash = None
        ss.scenarios = {}
        ss.job = None
        ss.validation = None
        ss.model_checks = None
        ss.comparison = None
        ss.waterflood = None
        ss.init_info = None
        ss.eos_fluid = CompFluidSpec()
        ss.model_cache = {}
        ss.selected_cell = None


init_state()


def is_comp(spec=None):
    return isinstance(spec or ss.spec, CompModelSpec)


def spec_hash(spec):
    return hashlib.md5(json.dumps(spec.to_dict(), sort_keys=True, default=str).encode()).hexdigest()


def get_model(spec=None):
    spec = spec or ss.spec
    h = spec_hash(spec)
    cache = ss.model_cache
    if h in cache:
        return cache[h], None
    try:
        m = CompositionalModel(spec) if is_comp(spec) else BlackOilModel(spec)
    except Exception as e:      # noqa: BLE001
        return None, str(e)
    if len(cache) > 6:
        cache.clear()
    cache[h] = m
    return m, None


def load_spec(spec):
    ss.spec = spec
    ss.spec_ver += 1
    ss.results = None
    ss.init_info = None
    ss.model_checks = None
    ss.waterflood = None
    ss.comparison = None
    ss.selected_cell = None


def bump():
    ss.spec_ver += 1


def editor(name, build_df, **kw):
    """data_editor whose base frame is rebuilt only when the spec version changes."""
    token = f"ed_{name}_{ss.spec_ver}_{ss.get(name + '_ver', 0)}"
    base_key = f"base_{token}"
    if base_key not in ss:
        ss[base_key] = build_df()
    return st.data_editor(ss[base_key], key=token, **kw)


def reset_editor(name):
    ss[name + "_ver"] = ss.get(name + "_ver", 0) + 1


# =============================================================================
#  Background jobs
# =============================================================================
def run_spec(spec):
    return (lambda ctl: run_compositional(spec, ctl)) if is_comp(spec) else (lambda ctl: run_black_oil(spec, ctl))


def start_job(kind, tasks, meta=None):
    if ss.job is not None and not ss.job.done:
        st.toast("A computation is already running — stop it first.", icon="⏳")
        return
    ss.job = Job(kind, tasks, meta).start()


def consume_job():
    j = ss.job
    if j is None or not j.done or j.consumed:
        return
    j.consumed = True
    if j.kind == "simulation":
        r = next(iter(j.results.values()), None)
        if r is not None:
            ss.results = r
            ss.results_hash = j.meta.get("hash")
    elif j.kind == "waterflood":
        ss.waterflood = j.results
    elif j.kind == "comparison":
        ss.comparison = j.results
    elif j.kind == "validation":
        ss.validation = next(iter(j.results.values()), None)


def job_status_panel():
    j = ss.job
    if j is None:
        st.markdown(pill("idle", "mute") + '<span class="caption">No computation running</span>',
                    unsafe_allow_html=True)
        return
    if not j.done:
        label = j.current or j.kind
        st.markdown(pill("running", "info") + f'<span class="caption">{label}</span>', unsafe_allow_html=True)
        st.progress(j.overall_progress, text=j.control.message or "starting…")
        live = j.control.live
        if live:
            c1, c2 = st.columns(2)
            c1.metric("Day", f"{live.get('t', 0):,.1f}")
            c2.metric("Avg p [bar]", f"{live.get('p_avg', float('nan')):.1f}")
        if st.button("■ Stop", key="stop_side", width="stretch"):
            j.control.stop()
    else:
        if not j.consumed:
            consume_job()
            st.rerun()
        nerr = len(j.errors)
        kind = "err" if nerr else "ok"
        st.markdown(pill("finished" if not nerr else f"{nerr} error(s)", kind)
                    + f'<span class="caption">{j.kind} · {j.elapsed:.1f} s</span>', unsafe_allow_html=True)
        for lab, e in j.errors.items():
            st.error(f"{lab}: {e.splitlines()[0]}")


def job_monitor():
    running = ss.job is not None and not ss.job.done

    if running:
        @st.fragment(run_every=0.8)
        def _live():
            job_status_panel()
        _live()
    else:
        job_status_panel()


# =============================================================================
#  Sidebar
# =============================================================================
with st.sidebar:
    st.markdown(
        '<div style="display:flex;align-items:center;gap:10px;margin:2px 0 6px 0">'
        '<div style="width:38px;height:38px;border-radius:11px;background:linear-gradient(135deg,#7c9cff,#22d3ee);'
        'display:flex;align-items:center;justify-content:center;font-weight:800;color:#0a0f1e">R3</div>'
        '<div><div style="font-weight:700;font-size:1.12rem;color:#f2f5ff">ResSim 3D</div>'
        '<div class="caption">Reservoir simulation platform</div></div></div>', unsafe_allow_html=True)
    mode_txt = "Compositional · Peng–Robinson" if is_comp() else "Black-oil · fully implicit"
    st.markdown(pill(mode_txt, "info"), unsafe_allow_html=True)
    st.markdown(f"**{ss.spec.name}**")

    st.markdown('<div class="section-title">Model library</div>', unsafe_allow_html=True)
    presets = preset_scenarios()
    choice = st.selectbox("Preset", list(presets), label_visibility="collapsed")
    c1, c2 = st.columns(2)
    if c1.button("Load preset", width="stretch", type="primary"):
        load_spec(presets[choice])
        st.rerun()
    c2.download_button("Save JSON", scenario_json(ss.spec), file_name=f"{ss.spec.name.replace(' ', '_')}.json",
                       mime="application/json", width="stretch")
    up = st.file_uploader("Load scenario (.json)", type=["json"], key=f"upl_{ss.spec_ver}")
    if up is not None:
        try:
            load_spec(spec_from_dict(json.loads(up.getvalue().decode())))
            st.success("Scenario loaded")
            st.rerun()
        except Exception as e:      # noqa: BLE001
            st.error(f"Could not load scenario: {e}")

    st.markdown('<div class="section-title">Computation</div>', unsafe_allow_html=True)
    job_monitor()

    st.markdown('<div class="section-title">Capability status</div>', unsafe_allow_html=True)
    st.markdown(
        "<table class='cap-table'>"
        "<tr><td>Black-oil 3-phase, fully implicit</td><td>" + pill("ready", "ok") + "</td></tr>"
        "<tr><td>Compositional flow (PR EOS, IMPEC)</td><td>" + pill("ready", "ok") + "</td></tr>"
        "<tr><td>Standalone PVT / flash tool</td><td>" + pill("ready", "ok") + "</td></tr>"
        "<tr><td>Deviated / horizontal wells</td><td>" + pill("n/a", "mute") + "</td></tr>"
        "<tr><td>Corner-point grids, NNC faults</td><td>" + pill("n/a", "mute") + "</td></tr>"
        "<tr><td>Vaporised oil (Rv), thermal</td><td>" + pill("n/a", "mute") + "</td></tr>"
        "</table>", unsafe_allow_html=True)

model, model_err = get_model()
spec = ss.spec
results = ss.results
results_stale = results is not None and ss.results_hash is not None and ss.results_hash != spec_hash(spec)

# =============================================================================
#  Header
# =============================================================================
status = (pill("results ready", "ok") if results is not None and results.status == "completed"
          else pill(results.status, "warn" if results.status == "stopped" else "err") if results is not None
          else pill("not run", "mute"))
stale = pill("model edited since run", "warn") if results_stale else ""
g = model.grid if model is not None else None
dims = f"{g.nx}×{g.ny}×{g.nz} · {g.n:,} active cells" if g else "invalid model"
st.markdown(f"""<div class="hero"><h1>{spec.name}</h1>
<p>{spec.description or 'Custom scenario'}</p>
<div style="margin-top:10px">{pill(mode_txt, 'info')}{pill(dims, 'mute')}{status}{stale}</div></div>""",
            unsafe_allow_html=True)
if model_err:
    st.error(f"The model cannot be built: {model_err}")

tabs = st.tabs([f"{ic}  {t}" for ic, t in zip(TAB_ICONS, TABS)], key="main_tabs", on_change="rerun")
_active_raw = ss.get("main_tabs") or f"{TAB_ICONS[0]}  {TABS[0]}"
ACTIVE = next((t for t in TABS if _active_raw.endswith(t)), TABS[0])


# =============================================================================
#  Shared helpers
# =============================================================================
def view_controls(prefix, grid, default_exag=6.0, with_threshold=True):
    with st.expander("View controls · filters, exaggeration, transparency", expanded=False):
        c = st.columns(4)
        ir = c[0].slider("I range", 1, grid.nx, (1, grid.nx), key=f"{prefix}_ir")
        jr = c[1].slider("J range", 1, grid.ny, (1, grid.ny), key=f"{prefix}_jr")
        kr = c[2].slider("Layers (K)", 1, grid.nz, (1, grid.nz), key=f"{prefix}_kr") if grid.nz > 1 else (1, 1)
        ex = c[3].slider("Vertical exaggeration", 1.0, 40.0, default_exag, 0.5, key=f"{prefix}_ex")
        c = st.columns(4)
        op = c[0].slider("Opacity", 0.15, 1.0, 1.0, 0.05, key=f"{prefix}_op")
        edges = c[1].toggle("Cell edges", True, key=f"{prefix}_ed")
        thr = c[2].toggle("Value threshold", False, key=f"{prefix}_th") if with_threshold else False
        labels = c[3].toggle("Well labels", True, key=f"{prefix}_wl")
    vis = ((grid.I >= ir[0] - 1) & (grid.I <= ir[1] - 1) & (grid.J >= jr[0] - 1) & (grid.J <= jr[1] - 1)
           & (grid.K >= kr[0] - 1) & (grid.K <= kr[1] - 1))
    return dict(vis=vis, exag=ex, opacity=op, edges=edges, threshold=thr, labels=labels)


def threshold_filter(prefix, values, vis):
    lo, hi = float(np.nanmin(values)), float(np.nanmax(values))
    if hi - lo < 1e-12:
        return vis
    r = st.slider("Show cells with value in", lo, hi, (lo, hi), key=f"{prefix}_thr_rng")
    return vis & (values >= r[0]) & (values <= r[1])


def static_property(model, prop):
    g = model.grid
    if prop in ("poro", "kx", "ky", "kz", "ntg", "depth"):
        return getattr(g, prop)
    st0 = initial_arrays(model)
    return st0[prop]


def initial_arrays(model):
    key = ("init", spec_hash(ss.spec))
    if ss.get("_init_key") == key:
        return ss._init_arrays
    if isinstance(model, BlackOilModel):
        s0 = model.initial_state()
        pr = model.props(s0, ad=False)
        arr = dict(p=s0.p, sw=np.asarray(pr["sw"]), so=np.asarray(pr["so"]), sg=np.asarray(pr["sg"]),
                   rs=np.asarray(pr["rs"]))
    else:
        p, N, Nw = model.initial_state()
        ev = model.full_props(p, N, Nw)
        arr = dict(p=p, sw=ev["sw"], so=ev["so"], sg=ev["sg"], zC1=ev["z"][:, model.eos.names.index("C1")]
                   if "C1" in model.eos.names else ev["z"][:, 0])
    ss._init_key = key
    ss._init_arrays = arr
    return arr


def wells_of(spec):
    return spec.wells


def date_of(day):
    try:
        d0 = dt.date.fromisoformat(spec.solver.start_date)
    except Exception:      # noqa: BLE001
        d0 = dt.date(2026, 1, 1)
    return d0 + dt.timedelta(days=float(day))


# =============================================================================
#  TAB 1 · Dashboard
# =============================================================================
def tab_dashboard():
    if model is None:
        return
    g = model.grid
    if results is not None:
        fd = results.field_df
        last = fd.iloc[-1]
        ooip = results.in_place0[1]
        mbe = (fd[["mbe_w", "mbe_o", "mbe_g"]].abs().max().max() if "mbe_w" in fd else fd.mbe.abs().max())
        kpi_cards([
            dict(label="STOIIP", value=fmt(ooip / 1e6, 3), unit="MMsm³", color=V.OIL,
                 sub=f"GIIP {results.in_place0[2] / 1e6:.1f} MMsm³"),
            dict(label="Cumulative oil", value=fmt(last.cum_o / 1e3), unit="10³ sm³", color=V.OIL,
                 sub=f"at day {last.t:,.0f} · {date_of(last.t):%d %b %Y}"),
            dict(label="Recovery factor", value=f"{100 * last.rf:.1f}", unit="%", color=V.OIL),
            dict(label="Oil rate", value=fmt(last.qo), unit="sm³/d", color=V.OIL,
                 sub=f"peak {fmt(fd.qo.max())} sm³/d"),
            dict(label="Water cut", value=f"{100 * last.wc:.1f}", unit="%", color=V.WATER),
            dict(label="Avg pressure", value=f"{last.p_avg:.1f}", unit="bar", color=V.PRESSURE,
                 sub=f"initial {fd.p_avg.iloc[0]:.1f} bar"),
            dict(label="Material balance", value=f"{mbe:.1e}", color=V.GOOD if mbe < 1e-5 else V.CRIT,
                 sub="max |relative error|"),
            dict(label="Run time", value=f"{results.wall_time:.1f}", unit="s", color=V.ACCENT,
                 sub=f"{results.n_steps} steps"),
        ])
        c1, c2 = st.columns([1.15, 1])
        with c1:
            prop = st.radio("3D property (final state)", ["so", "sw", "sg", "p"], horizontal=True,
                            format_func=lambda p: V.PROPERTY_META[p][0], key="dash_prop")
            vals = np.asarray(results.snap[prop][-1], float)
            fig = V.reservoir_3d(g, vals, prop, wells_of(spec), z_exag=6.0, height=560,
                                 title=f"{V.PROPERTY_META[prop][0]} · day {results.report_t[-1]:,.0f}",
                                 cmin=0 if prop != "p" else None, cmax=1 if prop != "p" else None)
            plot(fig, key="dash3d")
        with c2:
            fig = go.Figure()
            V._line(fig, fd.t, fd.qo, "Oil", V.OIL, fill="tozeroy", unit="sm³/d")
            V._line(fig, fd.t, fd.qw, "Water", V.WATER, fill="tozeroy", unit="sm³/d")
            if fd.wi.max() > 0:
                V._line(fig, fd.t, fd.wi, "Water injection", V.INJECTOR, dash="dash", unit="sm³/d")
            V.base_layout(fig, "Field rates [sm³/d]", 290)
            plot(fig, key="dash_rates")
            fig = go.Figure()
            V._line(fig, fd.t, fd.p_avg, "Avg pressure", V.PRESSURE, unit="bar")
            V.base_layout(fig, "Average reservoir pressure [bar]", 250, legend=False)
            fig.update_xaxes(title="Time [day]")
            plot(fig, key="dash_p")
        if results.status != "completed":
            st.warning(f"Run status: **{results.status}** — {results.message}")
    else:
        ip = None
        try:
            if isinstance(model, BlackOilModel):
                ip, _ = model.in_place(model.initial_state())
        except Exception:      # noqa: BLE001
            pass
        kpi_cards([
            dict(label="Active cells", value=f"{g.n:,}", sub=f"{g.nx}×{g.ny}×{g.nz} grid", color=V.ACCENT),
            dict(label="Pore volume", value=fmt(g.pv_ref.sum() / 1e6, 3), unit="MMm³", color=V.ACCENT),
            dict(label="STOIIP", value=fmt(ip[1] / 1e6, 3) if ip is not None else "–", unit="MMsm³", color=V.OIL),
            dict(label="Wells", value=str(len(spec.wells)),
                 sub=f"{sum(w.kind == 'producer' for w in spec.wells)} producers · "
                     f"{sum(w.kind == 'injector' for w in spec.wells)} injectors", color=V.INJECTOR),
            dict(label="Forecast", value=f"{spec.solver.duration_days:,.0f}", unit="days", color=V.PRESSURE),
        ])
        c1, c2 = st.columns([1.3, 1])
        with c1:
            vals = static_property(model, "kx")
            fig = V.reservoir_3d(g, vals, "kx", wells_of(spec), z_exag=6.0, log_scale=True, height=560,
                                 title="Permeability model and wells")
            plot(fig, key="dash3d_static")
        with c2:
            st.markdown('<div class="card"><h4>Workflow</h4>'
                        '<div class="caption">1 · Build or load a model (sidebar presets, 3D Reservoir Model tab)<br>'
                        '2 · Review rock, fluid, PVT/EOS and wells<br>'
                        '3 · <b>Simulation Controls → Validate → Run</b><br>'
                        '4 · Explore 3D playback, forecasts and scenario comparisons<br>'
                        '5 · Check the automated Model Validation suite</div></div>', unsafe_allow_html=True)
            if st.button("▶ Run simulation now", type="primary", width="stretch", key="dash_run"):
                start_job("simulation", [(spec.name, run_spec(spec.copy()))], meta=dict(hash=spec_hash(spec)))
                st.rerun()
            st.markdown('<div class="card"><h4>Engines</h4><div class="caption">'
                        '<b>Black-oil</b>: 3-phase, 3-component, fully implicit finite volume (TPFA), '
                        'Newton–Raphson with analytic Jacobian, variable switching (Sg ↔ Rs), Appleyard chop, '
                        'CPR-AMG / direct sparse solvers, Peaceman wells with automatic control switching.<br><br>'
                        '<b>Compositional</b>: Peng–Robinson EOS with Michelsen stability and SS flash, LBC '
                        'viscosity, volume-balance IMPEC with exact component conservation.</div></div>',
                        unsafe_allow_html=True)


# =============================================================================
#  TAB 2 · 3D Reservoir Model
# =============================================================================
def layer_frame():
    gs = spec.grid
    nz = gs.nz

    def L(v):
        v = list(np.atleast_1d(v))
        return (v + [v[-1]] * nz)[:nz] if len(v) != nz else v
    df = pd.DataFrame({"Layer": np.arange(1, nz + 1), "DZ [m]": L(gs.dz), "Porosity": L(gs.porosity),
                       "kx [mD]": L(gs.kx), "ky [mD]": L(gs.ky), "kz [mD]": L(gs.kz), "NTG": L(gs.ntg),
                       "Sw init": L(spec.init.sw)})
    if not is_comp():
        df["Sg init"] = L(spec.init.sg)
    return df


def tab_model():
    gs = spec.grid
    left, right = st.columns([0.95, 2.05], gap="large")
    with left:
        st.markdown('<div class="section-title">Grid & geology</div>', unsafe_allow_html=True)
        with st.expander("Dimensions & structure", expanded=True):
            c = st.columns(3)
            nx = num("NX", gs, "nx", "g.nx", integer=True, minv=1, maxv=80, container=c[0])
            ny = num("NY", gs, "ny", "g.ny", integer=True, minv=1, maxv=80, container=c[1])
            old_nz = len(np.atleast_1d(gs.dz))
            nz = num("NZ", gs, "nz", "g.nz", integer=True, minv=1, maxv=30, container=c[2])
            c = st.columns(2)
            num("DX [m]", gs, "dx", "g.dx", step=5.0, minv=0.1, container=c[0])
            num("DY [m]", gs, "dy", "g.dy", step=5.0, minv=0.1, container=c[1])
            c = st.columns(3)
            num("Top depth [m]", gs, "top_depth", "g.top", step=10.0, container=c[0])
            num("Dip X [°]", gs, "dip_x_deg", "g.dipx", step=0.5, minv=-30.0, maxv=30.0, container=c[1])
            num("Dip Y [°]", gs, "dip_y_deg", "g.dipy", step=0.5, minv=-30.0, maxv=30.0, container=c[2])
            c = st.columns(2)
            num("Rock compressibility [1/bar]", gs, "rock_compressibility", "g.cr", step=1e-5, fmt_="%.2e",
                minv=0.0, container=c[0])
            num("Reference pressure [bar]", gs, "p_ref", "g.pref", step=10.0, container=c[1])
            st.caption(f"Total thickness {float(np.sum(np.atleast_1d(gs.dz)[:gs.nz])) if len(np.atleast_1d(gs.dz)) >= gs.nz else float('nan'):.1f} m "
                       f"· areal extent {gs.nx * gs.dx:,.0f} × {gs.ny * gs.dy:,.0f} m")
        if nz != old_nz:
            df = layer_frame()
            gs.dz, gs.porosity = df["DZ [m]"].tolist(), df["Porosity"].tolist()
            gs.kx, gs.ky, gs.kz, gs.ntg = df["kx [mD]"].tolist(), df["ky [mD]"].tolist(), df["kz [mD]"].tolist(), df["NTG"].tolist()
            spec.init.sw = df["Sw init"].tolist()
            if not is_comp():
                spec.init.sg = df["Sg init"].tolist()
            gs.overrides = {}
            reset_editor("layers")
            st.rerun()
        with st.expander("Layer properties & initial saturations", expanded=True):
            ed = editor("layers", layer_frame, hide_index=True, num_rows="fixed", disabled=["Layer"],
                        column_config={"Porosity": st.column_config.NumberColumn(format="%.3f", min_value=0.0, max_value=0.6),
                                       "NTG": st.column_config.NumberColumn(format="%.2f", min_value=0.0, max_value=1.0),
                                       "Sw init": st.column_config.NumberColumn(format="%.3f", min_value=0.0, max_value=1.0),
                                       "Sg init": st.column_config.NumberColumn(format="%.3f", min_value=0.0, max_value=1.0)})
            gs.dz = ed["DZ [m]"].astype(float).tolist()
            gs.porosity = ed["Porosity"].astype(float).tolist()
            gs.kx = ed["kx [mD]"].astype(float).tolist()
            gs.ky = ed["ky [mD]"].astype(float).tolist()
            gs.kz = ed["kz [mD]"].astype(float).tolist()
            gs.ntg = ed["NTG"].astype(float).tolist()
            spec.init.sw = ed["Sw init"].astype(float).tolist()
            if not is_comp():
                spec.init.sg = ed["Sg init"].astype(float).tolist()
        with st.expander("Heterogeneity (correlated log-normal field)"):
            h = gs.heterogeneity
            chk("Heterogeneous permeability & porosity", h, "enabled", "h.en")
            c = st.columns(2)
            num("σ ln(k)", h, "log_perm_std", "h.sd", step=0.1, minv=0.0, maxv=3.0, container=c[0])
            num("Random seed", h, "seed", "h.seed", integer=True, container=c[1])
            num("Correlation length X [cells]", h, "corr_length_x", "h.cx", step=0.5, minv=0.0, container=c[0])
            num("Correlation length Y [cells]", h, "corr_length_y", "h.cy", step=0.5, minv=0.0, container=c[1])
            num("Porosity–perm coupling", h, "poro_perm_coupling", "h.pp", step=0.05, minv=0.0, maxv=1.0)
        with st.expander("Faults (transmissibility multipliers)"):
            st.caption("An X-fault sits between column I and I+1, a Y-fault between row J and J+1. "
                       "Multiplier 0 = sealing. Ranges are 1-based and inclusive (0 = to the end).")
            def fault_df():
                return pd.DataFrame([dict(Name=f.name, Axis=f.axis, Index=f.index + 1, From=f.start + 1,
                                          To=(f.end + 1 if f.end >= 0 else 0), K_top=f.k_top + 1,
                                          K_bottom=(f.k_bottom + 1 if f.k_bottom >= 0 else 0),
                                          Multiplier=f.multiplier) for f in gs.faults],
                                    columns=["Name", "Axis", "Index", "From", "To", "K_top", "K_bottom", "Multiplier"])
            fe = editor("faults", fault_df, hide_index=True, num_rows="dynamic",
                        column_config={"Axis": st.column_config.SelectboxColumn(options=["x", "y"], required=True)})
            faults = []
            for _, r in fe.dropna(subset=["Index"]).iterrows():
                faults.append(FaultSpec(name=str(r.get("Name") or "F"), axis=str(r.get("Axis") or "x"),
                                        index=int(r["Index"]) - 1, start=max(int(r.get("From") or 1) - 1, 0),
                                        end=int(r.get("To") or 0) - 1, k_top=max(int(r.get("K_top") or 1) - 1, 0),
                                        k_bottom=int(r.get("K_bottom") or 0) - 1,
                                        multiplier=float(r.get("Multiplier") if pd.notna(r.get("Multiplier")) else 0.0)))
            gs.faults = faults
        with st.expander("Inactive cells"):
            st.caption("Boxes of cells removed from the model (1-based, inclusive). Cells with zero porosity "
                       "or NTG are also inactive.")
            def box_df():
                return pd.DataFrame([dict(I1=b.i0 + 1, I2=b.i1 + 1, J1=b.j0 + 1, J2=b.j1 + 1, K1=b.k0 + 1, K2=b.k1 + 1)
                                     for b in gs.inactive], columns=["I1", "I2", "J1", "J2", "K1", "K2"])
            be = editor("inactive", box_df, hide_index=True, num_rows="dynamic")
            gs.inactive = [BoxSpec(int(r.I1) - 1, int(r.I2) - 1, int(r.J1) - 1, int(r.J2) - 1, int(r.K1) - 1, int(r.K2) - 1)
                           for _, r in be.dropna().iterrows()]
        with st.expander("Import property distribution (CSV)"):
            st.caption("Columns `I,J,K` (1-based) plus any of `PORO, PERMX, PERMY, PERMZ, NTG`, or one row per "
                       "cell in natural order (I fastest). See `examples/heterogeneous_properties_20x20x5.csv`.")
            f = st.file_uploader("Property CSV", type=["csv"], key=f"csv_{ss.spec_ver}")
            if f is not None:
                try:
                    ov = read_property_csv(io.StringIO(f.getvalue().decode()), gs.nx, gs.ny, gs.nz)
                    gs.overrides = ov
                    st.success(f"Imported {', '.join(ov)} for {gs.nx * gs.ny * gs.nz:,} cells")
                except Exception as e:      # noqa: BLE001
                    st.error(str(e))
            if gs.overrides:
                st.markdown(pill(f"overrides active: {', '.join(gs.overrides)}", "warn"), unsafe_allow_html=True)
                if st.button("Clear imported properties"):
                    gs.overrides = {}
                    st.rerun()
    with right:
        if model is None:
            st.error(model_err)
            return
        g = model.grid
        props = ["kx", "ky", "kz", "poro", "ntg", "depth", "p", "sw", "so"] + ([] if is_comp() else ["sg", "rs"])
        c = st.columns([1.4, 1, 1])
        prop = c[0].selectbox("Property", props, format_func=lambda p: V.PROPERTY_META[p][0], key="m_prop")
        logs = c[1].toggle("Log scale", prop in ("kx", "ky", "kz"), key=f"m_log_{prop}")
        vals = np.asarray(static_property(model, prop), float)
        vc = view_controls("m", g)
        vis = vc["vis"]
        if vc["threshold"]:
            vis = threshold_filter("m", vals, vis)
        sel_cell = ss.selected_cell if ss.selected_cell is not None and ss.selected_cell < g.n else None
        fig = V.reservoir_3d(g, vals, prop, wells_of(spec), visible=vis, z_exag=vc["exag"], opacity=vc["opacity"],
                             log_scale=logs, show_edges=vc["edges"], highlight_cell=sel_cell, height=600)
        plot(fig, key="model3d")
        s = g.summary()
        kpi_cards([
            dict(label="Active cells", value=f"{g.n:,}", sub=f"of {g.n_total:,}", color=V.ACCENT),
            dict(label="Connections", value=f"{g.L.size:,}", color=V.ACCENT),
            dict(label="Pore volume", value=fmt(s['Pore volume [m³]'] / 1e6, 3), unit="MMm³", color=V.INJECTOR),
            dict(label="Mean φ", value=f"{s['Mean porosity']:.3f}", color=V.INJECTOR),
            dict(label="Mean kx", value=fmt(s['Mean kx [mD]']), unit="mD", color=V.PRESSURE),
            dict(label="Depth", value=f"{s['Depth range [m]'][0]:.0f}–{s['Depth range [m]'][1]:.0f}", unit="m",
                 color=V.MUTED),
        ])
        t1, t2, t3, t4 = st.tabs(["Cell inspector", "Layer map", "Cross-section", "Distribution"])
        with t1:
            c = st.columns(4)
            ci = c[0].number_input("I", 1, g.nx, int(g.I[sel_cell] + 1) if sel_cell is not None else 1, key="ci_i")
            cj = c[1].number_input("J", 1, g.ny, int(g.J[sel_cell] + 1) if sel_cell is not None else 1, key="ci_j")
            ck = c[2].number_input("K", 1, g.nz, int(g.K[sel_cell] + 1) if sel_cell is not None else 1, key="ci_k")
            a = g.active_index(ci - 1, cj - 1, ck - 1)
            if c[3].button("Highlight in 3D", width="stretch"):
                ss.selected_cell = a if a >= 0 else None
                st.rerun()
            if a < 0:
                st.info("This cell is inactive.")
            else:
                init = initial_arrays(model)
                rows = {"Centre depth [m]": g.depth[a], "Bulk volume [m³]": g.bulk[a],
                        "Pore volume [m³]": g.pv_ref[a], "Porosity": g.poro[a], "NTG": g.ntg[a],
                        "kx [mD]": g.kx[a], "ky [mD]": g.ky[a], "kz [mD]": g.kz[a],
                        "Initial pressure [bar]": init["p"][a], "Initial Sw": init["sw"][a],
                        "Initial So": init["so"][a], "Initial Sg": init["sg"][a]}
                if results is not None and not results_stale:
                    for k_, lab in (("p", "Final pressure [bar]"), ("sw", "Final Sw"), ("so", "Final So"),
                                    ("sg", "Final Sg")):
                        rows[lab] = float(results.snap[k_][-1][a])
                st.dataframe(pd.DataFrame({"Property": list(rows), "Value": [f"{v:.5g}" for v in rows.values()]}),
                             hide_index=True, width="stretch")
        with t2:
            k = st.slider("Layer", 1, g.nz, 1, key="m_layer") - 1 if g.nz > 1 else 0
            plot(V.layer_map(g, vals, prop, k, wells_of(spec), log_scale=logs), key="m_map")
        with t3:
            c = st.columns(2)
            ax = c[0].radio("Section along", ["x", "y"], horizontal=True, key="m_ax",
                            format_func=lambda a: "X (row J)" if a == "x" else "Y (column I)")
            idx = c[1].slider("Row J" if ax == "x" else "Column I", 1, g.ny if ax == "x" else g.nx, 1, key="m_sec") - 1
            plot(V.cross_section(g, vals, prop, ax, idx, wells_of(spec), log_scale=logs), key="m_sec_fig")
        with t4:
            plot(V.histogram(vals, prop, log=logs), key="m_hist")


# =============================================================================
#  TAB 3 · Rock & Fluid
# =============================================================================
def tab_rock_fluid():
    rp = spec.relperm
    c1, c2 = st.columns([1, 2.1], gap="large")
    with c1:
        st.markdown('<div class="section-title">Relative permeability (Corey)</div>', unsafe_allow_html=True)
        c = st.columns(2)
        num("Swc", rp, "swc", "rp.swc", step=0.01, minv=0.0, maxv=0.9, container=c[0])
        num("Sorw", rp, "sorw", "rp.sorw", step=0.01, minv=0.0, maxv=0.9, container=c[1])
        num("Sorg", rp, "sorg", "rp.sorg", step=0.01, minv=0.0, maxv=0.9, container=c[0])
        num("Sgc", rp, "sgc", "rp.sgc", step=0.01, minv=0.0, maxv=0.9, container=c[1])
        num("krw max", rp, "krw_max", "rp.krw", step=0.05, minv=0.0, maxv=1.0, container=c[0])
        num("kro max", rp, "kro_max", "rp.kro", step=0.05, minv=0.0, maxv=1.0, container=c[1])
        num("krg max", rp, "krg_max", "rp.krg", step=0.05, minv=0.0, maxv=1.0, container=c[0])
        num("Corey nw", rp, "n_w", "rp.nw", step=0.1, minv=1.0, maxv=8.0, container=c[1])
        num("Corey now", rp, "n_ow", "rp.now", step=0.1, minv=1.0, maxv=8.0, container=c[0])
        num("Corey ng", rp, "n_g", "rp.ng", step=0.1, minv=1.0, maxv=8.0, container=c[1])
        num("Corey nog", rp, "n_og", "rp.nog", step=0.1, minv=1.0, maxv=8.0, container=c[0])
        sel("Three-phase kro", rp, "three_phase", "rp.3p", ["Stone II", "Baker"], container=c[1])
        st.markdown('<div class="section-title">Capillary pressure</div>', unsafe_allow_html=True)
        c = st.columns(2)
        num("Pcow at Swc [bar]", rp, "pc_ow_max", "rp.pcow", step=0.1, minv=0.0, container=c[0])
        num("Pcow exponent", rp, "pc_ow_exp", "rp.pce", step=0.5, minv=0.5, container=c[1])
        num("Pcgo max [bar]", rp, "pc_go_max", "rp.pcgo", step=0.1, minv=0.0, container=c[0])
        st.markdown('<div class="section-title">Initial conditions</div>', unsafe_allow_html=True)
        ini = spec.init
        c = st.columns(2)
        num("Datum pressure [bar]", ini, "p_datum", "i.p", step=5.0, minv=2.0, container=c[0])
        num("Datum depth [m]", ini, "datum_depth", "i.d", step=10.0, container=c[1])
        if not is_comp():
            chk("Hydrostatic equilibrium (oil gradient)", ini, "hydrostatic", "i.h")
        st.caption("Initial saturations per layer are set in the 3D Reservoir Model tab.")
    with c2:
        try:
            kr = RelPerm(rp)
        except ValueError as e:
            st.error(str(e))
            return
        plot(V.relperm_panels(kr), key="kr_panels")
        cc = st.columns([1.1, 1])
        with cc[0]:
            plot(V.ternary_kro(kr), key="kr_tern")
        with cc[1]:
            mu_o = 1.0
            if isinstance(model, BlackOilModel):
                s0 = model.initial_state()
                pr = model.props(s0, ad=False)
                mu_o = float(np.mean(pr["muo"]))
                mu_w = spec.fluid.water_viscosity
            else:
                mu_w = spec.fluid.water_viscosity
            sw = np.linspace(rp.swc, 1 - rp.sorw, 200)
            krw, krow = kr.two_phase_ow(sw)
            fw = (krw / mu_w) / (krw / mu_w + krow / mu_o + 1e-30)
            fig = go.Figure()
            V._line(fig, sw, fw, "Fractional flow fw", V.WATER, fill="tozeroy")
            from pvt import buckley_leverett_profile
            _, _, swf, _ = buckley_leverett_profile(kr, mu_w, mu_o, 0.3)
            fwf = float(np.interp(swf, sw, fw))
            fig.add_trace(go.Scatter(x=[rp.swc, swf], y=[0, fwf], mode="lines+markers", name="Welge tangent",
                                     line=dict(color=V.PRESSURE, dash="dash", width=1.6), marker=dict(size=7)))
            V.base_layout(fig, f"Water fractional flow (μo/μw = {mu_o / mu_w:.2f})", 440)
            fig.update_xaxes(title="Sw")
            fig.update_yaxes(title="fw", range=[0, 1.02])
            fig.add_annotation(x=swf, y=fwf, text=f"shock Sw = {swf:.2f}", showarrow=True, arrowcolor=V.MUTED,
                               font=dict(color=V.TEXT), ax=40, ay=30)
            plot(fig, key="fw")


# =============================================================================
#  TAB 4 · PVT & EOS
# =============================================================================
@st.cache_data(show_spinner=False, max_entries=8)
def cached_phase_diagram(fluid_json, z_tuple, T_lo, T_hi, p_hi):
    eos = PengRobinson(CompFluidSpec.from_dict(json.loads(fluid_json)))
    T_C, P, beta, lvf, sg = phase_diagram(eos, np.array(z_tuple), (T_lo, T_hi), (1.0, p_hi), nT=101, nP=121)
    env = envelope_boundary(eos, np.array(z_tuple), T_C, P, np.isfinite(beta))
    return T_C, P, beta, lvf, env


@st.cache_data(show_spinner=False, max_entries=8)
def cached_cce(fluid_json, z_tuple):
    eos = PengRobinson(CompFluidSpec.from_dict(json.loads(fluid_json)))
    return cce_experiment(eos, np.array(z_tuple))


def eos_tool(fluid: CompFluidSpec, scope: str, p_res=None):
    st.markdown('<div class="section-title">Fluid characterisation</div>', unsafe_allow_html=True)
    c = st.columns([2.2, 1])
    with c[0]:
        def comp_df():
            rows = []
            for i, nm in enumerate(fluid.components):
                pr = fluid.overrides.get(nm, COMPONENT_DB.get(nm, (300, 40, 0.1, 50, 0.2)))
                rows.append(dict(Component=nm, z=fluid.z_init[i], **{"Tc [K]": pr[0], "Pc [bar]": pr[1], "ω": pr[2],
                                                                      "MW": pr[3], "Vc [m³/kmol]": pr[4]}))
            return pd.DataFrame(rows)
        ed = editor(f"comp_{scope}", comp_df, hide_index=True, num_rows="dynamic",
                    column_config={"z": st.column_config.NumberColumn(format="%.4f", min_value=0.0, max_value=1.0)})
        ed = ed.dropna(subset=["Component"])
        names = [str(x) for x in ed["Component"]]
        if len(set(names)) != len(names) or len(names) == 0:
            st.error("Component names must be unique and non-empty")
            return
        z = ed["z"].fillna(0).astype(float).to_numpy()
        changed_set = names != list(fluid.components)
        fluid.components = names
        fluid.z_init = (z / z.sum()).tolist() if z.sum() > 0 else z.tolist()
        fluid.overrides = {r.Component: [float(r["Tc [K]"]), float(r["Pc [bar]"]), float(r["ω"]), float(r["MW"]),
                                         float(r["Vc [m³/kmol]"])] for _, r in ed.iterrows()
                           if tuple(np.round([r["Tc [K]"], r["Pc [bar]"], r["ω"], r["MW"], r["Vc [m³/kmol]"]], 6))
                           != tuple(np.round(COMPONENT_DB.get(r.Component, (0, 0, 0, 0, 0)), 6))}
        if changed_set:
            fluid.bip = None
            fluid.inj_gas = {k: v for k, v in fluid.inj_gas.items() if k in names} or {names[0]: 1.0}
        if abs(z.sum() - 1) > 1e-6:
            st.caption(f"Mole fractions sum to {z.sum():.4f}; they are normalised to 1.")
    with c[1]:
        num("Temperature [°C]", fluid, "temperature_C", f"{scope}.T", step=5.0)
        inj_main = st.selectbox("Injection gas (100 %)", fluid.components,
                                index=fluid.components.index(max(fluid.inj_gas, key=fluid.inj_gas.get))
                                if fluid.inj_gas and max(fluid.inj_gas, key=fluid.inj_gas.get) in fluid.components else 0,
                                key=f"{scope}_inj_{ss.spec_ver}")
        fluid.inj_gas = {inj_main: 1.0}
        if st.toggle("Edit binary interaction coefficients", key=f"{scope}_bip_t"):
            kij = np.array(fluid.bip) if fluid.bip is not None and np.shape(fluid.bip) == (len(names), len(names)) \
                else default_bip(names)
            kdf = pd.DataFrame(kij, index=names, columns=names)
            ked = st.data_editor(kdf, key=f"{scope}_bip_{ss.spec_ver}_{len(names)}")
            K = ked.to_numpy(float)
            fluid.bip = (0.5 * (K + K.T)).tolist()
    try:
        eos = PengRobinson(fluid)
    except Exception as e:      # noqa: BLE001
        st.error(str(e))
        return
    zv = np.array(fluid.z_init)
    t1, t2, t3, t4 = st.tabs(["Phase diagram", "Flash calculator", "Constant-composition expansion", "BIP matrix"])
    fj = json.dumps(asdict_fluid(fluid), sort_keys=True)
    with t1:
        c = st.columns(3)
        T_lo = c[0].number_input("T min [°C]", value=-50.0, step=10.0, key=f"{scope}_tlo")
        T_hi = c[1].number_input("T max [°C]", value=450.0, step=10.0, key=f"{scope}_thi")
        p_hi = c[2].number_input("p max [bar]", value=450.0, step=25.0, key=f"{scope}_phi")
        with st.spinner("Tracing the two-phase region (stability analysis + flash on a 101×121 grid, boundary refined by bisection)…"):
            T_C, P, beta, lvf, env = cached_phase_diagram(fj, tuple(zv), T_lo, T_hi, p_hi)
        psat, kind = saturation_pressure(eos, zv)
        fig = V.phase_envelope_figure(T_C, P, beta, lvf, T_res=fluid.temperature_C, p_res=p_res, psat=psat,
                                      envelope=env)
        plot(fig, key=f"{scope}_pe")
        kpi_cards([dict(label=kind.title() if np.isfinite(psat) else "Saturation pressure",
                        value=f"{psat:.1f}" if np.isfinite(psat) else "–", unit="bar", color=V.GAS,
                        sub=f"at {fluid.temperature_C:.0f} °C"),
                   dict(label="Components", value=str(len(names)), color=V.ACCENT),
                   dict(label="Mixture MW", value=f"{zv @ eos.MW:.1f}", unit="kg/kmol", color=V.ACCENT)])
    with t2:
        c = st.columns(3)
        pf = c[0].number_input("Pressure [bar]", value=float(p_res or 150.0), step=5.0, key=f"{scope}_pf")
        Tf = c[1].number_input("Temperature [°C]", value=float(fluid.temperature_C), step=5.0, key=f"{scope}_Tf")
        fr = flash(eos, zv[None, :], np.array([pf]), np.array([Tf + 273.15]))
        xiL = eos.molar_density(fr.x, fr.ZL, pf, Tf + 273.15)[0]
        xiV = eos.molar_density(fr.y, fr.ZV, pf, Tf + 273.15)[0]
        muL = eos.lbc_viscosity(fr.x, np.array([xiL]), Tf + 273.15)[0]
        muV = eos.lbc_viscosity(fr.y, np.array([xiV]), Tf + 273.15)[0]
        b = float(fr.beta[0])
        state = "two-phase" if fr.two_phase[0] else ("single-phase gas" if b > 0.5 else "single-phase liquid")
        kpi_cards([dict(label="Phase state", value=state, color=V.ACCENT),
                   dict(label="Vapour mole fraction β", value=f"{b:.4f}", color=V.GAS),
                   dict(label="Liquid density", value=f"{xiL * (fr.x[0] @ eos.MW):.1f}" if b < 1 else "–",
                        unit="kg/m³", color=V.OIL, sub=f"Z = {fr.ZL[0]:.4f} · μ = {muL:.3f} cP"),
                   dict(label="Vapour density", value=f"{xiV * (fr.y[0] @ eos.MW):.1f}" if b > 0 else "–",
                        unit="kg/m³", color=V.GAS, sub=f"Z = {fr.ZV[0]:.4f} · μ = {muV:.4f} cP")])
        cc = st.columns([1.2, 1])
        with cc[0]:
            fig = go.Figure()
            fig.add_trace(go.Bar(x=names, y=zv, name="Feed z", marker=dict(color=V.ACCENT, cornerradius=3)))
            if fr.two_phase[0]:
                fig.add_trace(go.Bar(x=names, y=fr.x[0], name="Liquid x", marker=dict(color=V.OIL, cornerradius=3)))
                fig.add_trace(go.Bar(x=names, y=fr.y[0], name="Vapour y", marker=dict(color=V.GAS, cornerradius=3)))
            V.base_layout(fig, "Phase compositions [mole fraction]", 360, hovermode="x unified")
            fig.update_layout(barmode="group", bargap=0.25)
            plot(fig, key=f"{scope}_fc")
        with cc[1]:
            if fr.two_phase[0]:
                fig = go.Figure(go.Bar(x=names, y=fr.K[0], marker=dict(color=[V.GAS if k > 1 else V.OIL for k in fr.K[0]],
                                                                       cornerradius=3),
                                       hovertemplate="%{x}: K = %{y:.4g}<extra></extra>"))
                fig.add_hline(y=1, line=dict(color=V.MUTED, dash="dot"))
                V.base_layout(fig, "Equilibrium ratios K = y/x", 360, legend=False, hovermode="closest")
                fig.update_yaxes(type="log", exponentformat="power")
                plot(fig, key=f"{scope}_K")
            else:
                st.info("Stable single phase at these conditions — the Michelsen tangent-plane test found no "
                        "lower-Gibbs-energy incipient phase.")
        tab = pd.DataFrame({"Component": names, "z": zv, "x (liquid)": fr.x[0], "y (vapour)": fr.y[0],
                            "K": fr.K[0] if fr.two_phase[0] else np.nan})
        st.dataframe(tab.style.format({"z": "{:.4f}", "x (liquid)": "{:.4f}", "y (vapour)": "{:.4f}", "K": "{:.4g}"}),
                     hide_index=True, width="stretch")
        bsep, vo, vg = separator_flash(eos, zv)
        st.caption(f"Single-stage separator to standard conditions: GOR = {vg[0] / vo[0]:.1f} sm³/sm³, "
                   f"stock-tank oil {vo[0]:.4f} m³ per kmol feed.")
    with t3:
        with st.spinner("Running CCE…"):
            df, psat, kind = cached_cce(fj, tuple(zv))
        plot(V.cce_panels(df, psat), key=f"{scope}_cce")
        st.dataframe(df.drop(columns=["two_phase"]).round(5), hide_index=True, width="stretch", height=260)
    with t4:
        K = eos.kij
        fig = go.Figure(go.Heatmap(z=K, x=names, y=names, colorscale=V.RAMPS["comp"], zmin=min(0, K.min()),
                                   xgap=2, ygap=2, hovertemplate="%{y}–%{x}: k = %{z:.3f}<extra></extra>",
                                   colorbar=dict(thickness=12, outlinewidth=0, tickfont=dict(color=V.MUTED))))
        V.base_layout(fig, "Binary interaction coefficients kᵢⱼ", 420, legend=False, hovermode="closest")
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_xaxes(showgrid=False, showspikes=False)
        plot(fig, key=f"{scope}_bip")


def asdict_fluid(f):
    from dataclasses import asdict
    return asdict(f)


def tab_pvt():
    if is_comp():
        st.markdown(pill("Coupled compositional flow uses this fluid", "info"), unsafe_allow_html=True)
        st.caption("The Peng–Robinson model below is the thermodynamic engine of the compositional flow "
                   "simulation (Simulation Controls → Run).")
        eos_tool(spec.fluid, "model", p_res=spec.init.p_datum)
        with st.expander("Water properties"):
            f = spec.fluid
            c = st.columns(4)
            num("Water density [kg/m³]", f, "water_density", "cf.rw", step=5.0, container=c[0])
            num("Water compressibility [1/bar]", f, "water_compressibility", "cf.cw", step=1e-5, fmt_="%.2e", container=c[1])
            num("Water viscosity [cP]", f, "water_viscosity", "cf.mw", step=0.05, container=c[2])
            num("Reference pressure [bar]", f, "water_p_ref", "cf.pw", step=10.0, container=c[3])
        return
    fl = spec.fluid
    c1, c2 = st.columns([1, 2.1], gap="large")
    with c1:
        st.markdown('<div class="section-title">Black-oil fluid</div>', unsafe_allow_html=True)
        c = st.columns(2)
        num("Oil API gravity", fl, "api", "f.api", step=1.0, minv=10.0, maxv=60.0, container=c[0])
        num("Gas gravity (air=1)", fl, "gas_gravity", "f.gg", step=0.01, minv=0.55, maxv=1.5, container=c[1])
        num("Temperature [°C]", fl, "temperature_C", "f.T", step=5.0, container=c[0])
        num("Bubble point [bar]", fl, "bubble_point", "f.pb", step=5.0, minv=1.5, container=c[1])
        num("Undersat. co [1/bar]", fl, "oil_compressibility", "f.co", step=1e-5, fmt_="%.2e", minv=0.0, container=c[0])
        num("d ln μo/dp [1/bar]", fl, "oil_visc_slope", "f.cmu", step=1e-4, fmt_="%.2e", container=c[1])
        st.markdown('<div class="section-title">Water</div>', unsafe_allow_html=True)
        c = st.columns(2)
        num("ρw at SC [kg/m³]", fl, "water_density_sc", "f.rw", step=5.0, container=c[0])
        num("Bw at p_ref", fl, "water_fvf_ref", "f.bw", step=0.001, fmt_="%.4f", container=c[1])
        num("cw [1/bar]", fl, "water_compressibility", "f.cw", step=1e-5, fmt_="%.2e", container=c[0])
        num("μw [cP]", fl, "water_viscosity", "f.mw", step=0.05, container=c[1])
        use_tab = st.toggle("Use custom saturated PVT table", value=fl.user_table is not None, key=f"f.ut_{ss.spec_ver}")
    with c2:
        if use_tab:
            if fl.user_table is None:
                fl.user_table = BlackOilPVT(type(fl)(**{**fl.__dict__, "user_table": None})).table_frame().round(6).to_dict("records")
            ed = editor("pvt_table", lambda: pd.DataFrame(fl.user_table), hide_index=True, num_rows="dynamic", height=260)
            fl.user_table = ed.dropna().astype(float).to_dict("records")
        else:
            fl.user_table = None
        try:
            pvt = BlackOilPVT(fl)
        except Exception as e:      # noqa: BLE001
            st.error(f"PVT error: {e}")
            return
        if pvt.problems:
            for p_ in pvt.problems:
                st.error(p_)
        else:
            st.markdown(pill("PVT consistency checks passed", "ok") + f'<span class="caption">{pvt.source}</span>',
                        unsafe_allow_html=True)
        plot(V.pvt_panels(pvt, pb=fl.bubble_point), key="pvt_panels")
        rs_b = float(pvt.rs_sat(np.array([fl.bubble_point]))[0])
        bo_b, mu_b = pvt.oil(np.array([fl.bubble_point]), np.array([rs_b]), np.array([True]))
        kpi_cards([dict(label="Rs at Pb", value=f"{rs_b:.1f}", unit="sm³/sm³", color=V.GAS),
                   dict(label="Bo at Pb", value=f"{bo_b[0]:.3f}", unit="rm³/sm³", color=V.OIL),
                   dict(label="μo at Pb", value=f"{mu_b[0]:.3f}", unit="cP", color=V.OIL),
                   dict(label="Stock-tank oil density", value=f"{pvt.rho_o_sc:.1f}", unit="kg/m³", color=V.OIL),
                   dict(label="Gas density (SC)", value=f"{pvt.rho_g_sc:.3f}", unit="kg/m³", color=V.GAS)])
        with st.expander("Saturated PVT table"):
            st.dataframe(pvt.table_frame().round(5), hide_index=True, width="stretch", height=280)
    st.divider()
    st.markdown("### Standalone PVT / flash tool")
    st.markdown(pill("Thermodynamics only — no flow", "warn") +
                '<span class="caption">Peng–Robinson phase behaviour for any fluid. The black-oil flow engine does '
                'not use these results; switch to the compositional preset to run coupled EOS flow.</span>',
                unsafe_allow_html=True)
    eos_tool(ss.eos_fluid, "tool", p_res=spec.init.p_datum)


# =============================================================================
#  TAB 5 · Wells
# =============================================================================
def wells_df():
    return pd.DataFrame([dict(Name=w.name, Type=w.kind, I=w.i + 1, J=w.j + 1, K_top=w.k_top + 1,
                              K_bottom=(w.k_bottom + 1 if w.k_bottom >= 0 else 0), Control=w.control,
                              Target=w.target_rate, BHP_limit=w.bhp_limit, Fluid=w.inj_fluid,
                              Radius=w.radius, Skin=w.skin, Open_day=w.open_day,
                              Close_day=(w.close_day if w.close_day < 1e8 else None)) for w in spec.wells],
                        columns=["Name", "Type", "I", "J", "K_top", "K_bottom", "Control", "Target", "BHP_limit",
                                 "Fluid", "Radius", "Skin", "Open_day", "Close_day"])


def tab_wells():
    if model is None and model_err:
        st.warning("Fix the model error first; the well table is still editable below.")
    g = model.grid if model is not None else None
    c1, c2 = st.columns([1, 1.25], gap="large")
    if g is not None:
        with c1:
            st.markdown('<div class="section-title">Interactive placement</div>', unsafe_allow_html=True)
            st.caption("Click a cell on the map, then add a well at that location.")
            mp = st.selectbox("Map property", ["kx", "poro", "depth", "p"], key="w_mapprop",
                              format_func=lambda p: V.PROPERTY_META[p][0])
            vals = np.asarray(static_property(model, mp), float)
            fig = V.layer_map(g, vals, mp, 0, wells_of(spec), log_scale=mp == "kx", height=470,
                              title=f"{V.PROPERTY_META[mp][0]} · top layer", show_points=True)
            ev = st.plotly_chart(fig, theme=None, key="w_map", on_select="rerun", selection_mode=("points",),
                                 config={"displaylogo": False})
            pts = (ev or {}).get("selection", {}).get("points", []) if isinstance(ev, dict) or hasattr(ev, "get") else []
            if pts:
                p0 = pts[-1]
                i = int(np.clip(np.floor(p0["x"] / g.spec.dx), 0, g.nx - 1))
                j = int(np.clip(np.floor(p0["y"] / g.spec.dy), 0, g.ny - 1))
                ss.pick = (i, j)
            pick = ss.get("pick")
            if pick:
                st.markdown(pill(f"Selected cell I={pick[0] + 1}, J={pick[1] + 1}", "info"), unsafe_allow_html=True)
                b = st.columns(3)
                nprod = sum(w.kind == "producer" for w in spec.wells) + 1
                ninj = sum(w.kind == "injector" for w in spec.wells) + 1
                if b[0].button("＋ Producer", width="stretch"):
                    spec.wells.append(WellSpec(name=f"PROD-{nprod}", kind="producer", i=pick[0], j=pick[1],
                                               control="BHP" if is_comp() else "LRAT", target_rate=300, bhp_limit=120))
                    reset_editor("wells"); st.rerun()
                if b[1].button("＋ Water injector", width="stretch"):
                    spec.wells.append(WellSpec(name=f"INJ-{ninj}", kind="injector", i=pick[0], j=pick[1],
                                               control="RATE", target_rate=800, bhp_limit=380, inj_fluid="water"))
                    reset_editor("wells"); st.rerun()
                if b[2].button("＋ Gas injector", width="stretch"):
                    spec.wells.append(WellSpec(name=f"GINJ-{ninj}", kind="injector", i=pick[0], j=pick[1],
                                               control="RATE", target_rate=50000, bhp_limit=380, inj_fluid="gas"))
                    reset_editor("wells"); st.rerun()
        with c2:
            vc_ex = st.slider("Vertical exaggeration", 1.0, 40.0, 6.0, 0.5, key="w_ex")
            vals3 = np.asarray(static_property(model, "kx"), float)
            fig = V.reservoir_3d(g, vals3, "kx", wells_of(spec), z_exag=vc_ex, opacity=0.35, log_scale=True,
                                 show_edges=False, height=560, title="Well trajectories & completions")
            plot(fig, key="w3d")
    st.markdown('<div class="section-title">Well table</div>', unsafe_allow_html=True)
    st.caption("I, J, K are 1-based. K_bottom = 0 completes to the base. Producer controls: ORAT, LRAT, WRAT, "
               "GRAT, BHP (rate targets switch automatically to BHP when the limit is reached). Injector controls: "
               "RATE (sm³/d, max-BHP constrained) or BHP. "
               + ("Compositional producers run on BHP control." if is_comp() else ""))
    ed = editor("wells", wells_df, hide_index=True, num_rows="dynamic",
                column_config={
                    "Type": st.column_config.SelectboxColumn(options=["producer", "injector"], required=True),
                    "Control": st.column_config.SelectboxColumn(options=list(PRODUCER_CONTROLS) + ["RATE"], required=True),
                    "Fluid": st.column_config.SelectboxColumn(options=["water", "gas"]),
                    "Target": st.column_config.NumberColumn("Target [sm³/d]", format="%.1f"),
                    "BHP_limit": st.column_config.NumberColumn("BHP limit [bar]", format="%.1f"),
                    "Radius": st.column_config.NumberColumn("rw [m]", format="%.3f"),
                })
    new, errs = [], []
    for n_, r in ed.iterrows():
        if pd.isna(r.get("Name")) or pd.isna(r.get("I")) or pd.isna(r.get("J")):
            continue
        kind = r.get("Type") or "producer"
        ctrl = r.get("Control") or ("RATE" if kind == "injector" else "LRAT")
        if kind == "injector" and ctrl not in INJECTOR_CONTROLS:
            ctrl = "RATE"
        if kind == "producer" and ctrl not in PRODUCER_CONTROLS:
            ctrl = "LRAT"
        try:
            new.append(WellSpec(name=str(r["Name"]), kind=kind, i=int(r["I"]) - 1, j=int(r["J"]) - 1,
                                k_top=max(int(r.get("K_top") or 1) - 1, 0), k_bottom=int(r.get("K_bottom") or 0) - 1,
                                control=ctrl, target_rate=float(r.get("Target") or 0.0),
                                bhp_limit=float(r.get("BHP_limit") or 100.0), inj_fluid=str(r.get("Fluid") or "water"),
                                radius=float(r.get("Radius") or 0.1), skin=float(r.get("Skin") or 0.0),
                                open_day=float(r.get("Open_day") or 0.0),
                                close_day=float(r["Close_day"]) if pd.notna(r.get("Close_day")) and r.get("Close_day") else 1e9))
        except Exception as e:      # noqa: BLE001
            errs.append(f"Row {n_ + 1}: {e}")
    spec.wells = new
    for e in errs:
        st.error(e)
    if model is not None:
        rows = []
        for w in model.wells:
            for c_, wi, lay in zip(w.cells, w.WI, w.layers):
                rows.append(dict(Well=w.name, Layer=int(lay) + 1, **{"kx [mD]": model.grid.kx[c_], "ky [mD]": model.grid.ky[c_],
                                 "h·NTG [m]": model.grid.dz_layer[lay] * model.grid.ntg[c_],
                                 "r0 [m]": float(peaceman_r0(model.grid.kx[c_], model.grid.ky[c_], g.spec.dx, g.spec.dy)),
                                 "WI [m³·cP/(d·bar)]": wi}))
        if rows:
            with st.expander("Peaceman connection factors", expanded=False):
                st.dataframe(pd.DataFrame(rows).round(4), hide_index=True, width="stretch")


# =============================================================================
#  TAB 6 · Simulation controls
# =============================================================================
def tab_controls():
    sv = spec.solver
    c1, c2 = st.columns([1, 1.6], gap="large")
    with c1:
        st.markdown('<div class="section-title">Time & solver settings</div>', unsafe_allow_html=True)
        c = st.columns(2)
        d = c[0].date_input("Start date", value=dt.date.fromisoformat(sv.start_date), key=f"sv_date_{ss.spec_ver}")
        sv.start_date = d.isoformat()
        num("Duration [days]", sv, "duration_days", "sv.T", step=30.0, minv=1.0, container=c[1])
        num("Initial Δt [day]", sv, "dt_init", "sv.dt0", step=0.1, minv=1e-4, container=c[0])
        num("Maximum Δt [day]", sv, "dt_max", "sv.dtmax", step=1.0, minv=1e-3, container=c[1])
        if is_comp():
            num("CFL number", sv, "cfl", "sv.cfl", step=0.05, minv=0.05, maxv=1.0, container=c[0])
            num("Target Δp per step [bar]", sv, "dp_target", "sv.dp", step=5.0, minv=1.0, container=c[1])
        else:
            num("Minimum Δt [day]", sv, "dt_min", "sv.dtmin", step=1e-3, fmt_="%.4f", minv=1e-6, container=c[0])
            num("Max Newton iterations", sv, "max_newton", "sv.mn", integer=True, minv=3, maxv=50, container=c[1])
            num("CNV tolerance", sv, "tol_cnv", "sv.cnv", step=1e-4, fmt_="%.1e", minv=1e-8, container=c[0])
            num("Material-balance tolerance", sv, "tol_mb", "sv.mb", step=1e-8, fmt_="%.1e", minv=1e-12, container=c[1])
            num("Target ΔS per step", sv, "ds_target", "sv.ds", step=0.05, minv=0.01, container=c[0])
            num("Target Δp per step [bar]", sv, "dp_target", "sv.dp", step=5.0, minv=1.0, container=c[1])
            sel("Linear solver", sv, "linear_solver", "sv.lin", ["auto", "direct", "cpr"], container=c[0],
                help="auto = sparse LU for small systems, GMRES + CPR (AMG pressure stage) above 2,500 unknowns")
        num("Output every [days]", sv, "report_every_days", "sv.rep", step=10.0, minv=0.0, container=c[1])
        txt = st.text_input("Additional playback days", ", ".join(f"{x:g}" for x in sv.extra_report_days),
                            key=f"sv_play_{ss.spec_ver}")
        try:
            sv.extra_report_days = [float(x) for x in txt.replace(";", ",").split(",") if x.strip()]
        except ValueError:
            st.error("Playback days must be numbers separated by commas")
    with c2:
        st.markdown('<div class="section-title">Actions</div>', unsafe_allow_html=True)
        running = ss.job is not None and not ss.job.done
        b = st.columns(4)
        if b[0].button("⚙ Initialize", width="stretch", disabled=model is None):
            ss.init_info = initialize_info()
        if b[1].button("✔ Validate", width="stretch"):
            ss.model_checks = validate_comp_model(spec) if is_comp() else validate_model(spec)
        if b[2].button("▶ Run", type="primary", width="stretch", disabled=running or model is None):
            start_job("simulation", [(spec.name, run_spec(spec.copy()))], meta=dict(hash=spec_hash(spec)))
            st.rerun()
        if b[3].button("■ Stop", width="stretch", disabled=not running):
            ss.job.control.stop()
        b = st.columns(4)
        if b[0].button("↺ Reset", width="stretch"):
            ss.results = None
            ss.init_info = None
            st.rerun()
        if b[1].button("💾 Save scenario", width="stretch", disabled=results is None):
            nm = spec.name
            k = 2
            while nm in ss.scenarios:
                nm = f"{spec.name} ({k})"
                k += 1
            ss.scenarios[nm] = results
            st.toast(f"Saved “{nm}” for scenario comparison", icon="💾")
        b[2].download_button("⇩ Scenario JSON", scenario_json(spec), file_name="scenario.json", width="stretch",
                             mime="application/json")
        with b[3].popover("⇧ Load scenario", width="stretch"):
            f = st.file_uploader("Scenario JSON", type=["json"], key=f"ld_{ss.spec_ver}")
            if f is not None:
                try:
                    load_spec(spec_from_dict(json.loads(f.getvalue().decode())))
                    st.rerun()
                except Exception as e:      # noqa: BLE001
                    st.error(str(e))
        if running:
            live_progress()
        if ss.model_checks:
            st.markdown('<div class="section-title">Model validation</div>', unsafe_allow_html=True)
            for lvl, msg in ss.model_checks:
                kind = {"ok": "ok", "warn": "warn", "error": "err"}[lvl]
                st.markdown(pill({"ok": "OK", "warn": "WARN", "error": "ERROR"}[lvl], kind) + msg, unsafe_allow_html=True)
        if ss.init_info:
            info = ss.init_info
            st.markdown('<div class="section-title">Initialisation</div>', unsafe_allow_html=True)
            kpi_cards(info["kpis"])
            plot(V.histogram(info["p"], "p", height=230, color=V.PRESSURE), key="init_hist")
        if results is not None:
            st.markdown('<div class="section-title">Last run</div>', unsafe_allow_html=True)
            kind = "ok" if results.status == "completed" else ("warn" if results.status == "stopped" else "err")
            st.markdown(pill(results.status.upper(), kind) + results.message, unsafe_allow_html=True)
            sd = results.steps_df
            items = [dict(label="Time steps", value=f"{len(sd):,}", color=V.ACCENT),
                     dict(label="Wall time", value=f"{results.wall_time:.1f}", unit="s", color=V.ACCENT)]
            if results.mode == "black-oil":
                items += [dict(label="Newton its / step", value=f"{sd.newton.mean():.2f}" if len(sd) else "–", color=V.ACCENT),
                          dict(label="Step cuts", value=str(int(sd.cuts.sum())) if len(sd) else "0",
                               color=V.GOOD if len(sd) and sd.cuts.sum() == 0 else V.WARN),
                          dict(label="Linear solves", value=f"{results.n_linear:,}", color=V.ACCENT,
                               sub=f"{results.linear_time:.1f} s linear · {results.assembly_time:.1f} s assembly")]
            else:
                items += [dict(label="Mean Δt", value=f"{sd.dt.mean():.2f}" if len(sd) else "–", unit="d", color=V.ACCENT),
                          dict(label="Two-phase cells", value=str(int(sd.two_phase_cells.iloc[-1])) if len(sd) else "–",
                               color=V.GAS)]
            kpi_cards(items)
            if results.events:
                with st.expander(f"Well control events ({len(results.events)})"):
                    st.code("\n".join(results.events[-200:]), language=None)


def live_progress():
    @st.fragment(run_every=0.8)
    def _p():
        j = ss.job
        if j is None:
            return
        if j.done:
            if not j.consumed:
                consume_job()
                st.rerun(scope="app")
            return
        st.progress(j.overall_progress, text=f"{j.current} · {j.control.message}")
        live = j.control.live
        if live:
            kpi_cards([dict(label="Simulated day", value=f"{live.get('t', 0):,.1f}", color=V.ACCENT),
                       dict(label="Oil rate", value=fmt(live.get('qo', 0)), unit="sm³/d", color=V.OIL),
                       dict(label="Avg pressure", value=f"{live.get('p_avg', float('nan')):.1f}", unit="bar", color=V.PRESSURE),
                       dict(label="Water cut", value=f"{100 * live.get('wc', 0):.1f}", unit="%", color=V.WATER),
                       dict(label="Δt", value=f"{live.get('dt', 0):.3g}", unit="d", color=V.MUTED)])
        if j.control.log:
            st.code("\n".join(j.control.log[-6:]), language=None)
    _p()


def initialize_info():
    m = model
    g = m.grid
    if isinstance(m, BlackOilModel):
        s0 = m.initial_state()
        ip, pr = m.in_place(s0)
        kp = [dict(label="STOIIP", value=fmt(ip[1] / 1e6, 3), unit="MMsm³", color=V.OIL),
              dict(label="GIIP (free + dissolved)", value=fmt(ip[2] / 1e6, 3), unit="MMsm³", color=V.GAS),
              dict(label="Water in place", value=fmt(ip[0] / 1e6, 3), unit="MMsm³", color=V.WATER),
              dict(label="Pressure", value=f"{s0.p.min():.1f}–{s0.p.max():.1f}", unit="bar", color=V.PRESSURE),
              dict(label="Saturated cells", value=f"{int(s0.sat.sum())}", sub="gas present or p ≤ Pb", color=V.GAS)]
        return dict(kpis=kp, p=s0.p)
    p, N, Nw = m.initial_state()
    _, vo, vg = separator_flash(m.eos, N / N.sum(1, keepdims=True))
    kp = [dict(label="STOIIP (separator)", value=fmt(float(np.sum(N.sum(1) * vo)) / 1e6, 3), unit="MMsm³", color=V.OIL),
          dict(label="Gas in solution", value=fmt(float(np.sum(N.sum(1) * vg)) / 1e6, 3), unit="MMsm³", color=V.GAS),
          dict(label="Hydrocarbon moles", value=fmt(float(N.sum()) / 1e3, 3), unit="10³ kmol", color=V.ACCENT),
          dict(label="Pressure", value=f"{p.min():.1f}–{p.max():.1f}", unit="bar", color=V.PRESSURE)]
    return dict(kpis=kp, p=p)


# =============================================================================
#  TAB 7 · Playback
# =============================================================================
def tab_playback():
    if results is None:
        st.info("Run a simulation (Simulation Controls → Run) to enable time-dependent 3D playback.")
        return
    g = results.grid
    wells = [WellSpec.from_dict(w) for w in results.spec_dict["wells"]]
    order = ["zinj", "sg", "so", "p", "sw", "zC1", "xiL"] if results.mode == "compositional" else ["so", "sw", "sg", "p", "rs"]
    props = [k for k in order if k in results.snap and results.snap[k]]
    c = st.columns([1.2, 2.6, 1.1, 1.1])
    prop = c[0].selectbox("Property", props, format_func=lambda p: V.PROPERTY_META.get(p, (p,))[0], key="pb_prop")
    tlist = results.report_t
    t_sel = c[1].select_slider("Report time [day]", options=tlist, value=tlist[-1],
                               format_func=lambda t: f"{t:,.0f} d · {date_of(t):%b %Y}", key="pb_t")
    mode = c[2].radio("Colour range", ["fixed", "per time"], key="pb_rng", horizontal=True,
                      help="Fixed = same scale at every time so changes are directly comparable")
    delta = c[3].toggle("Change since day 0", False, key="pb_delta")
    i = tlist.index(t_sel)
    arrs = np.asarray(results.snap[prop], float)
    vals = arrs[i] - arrs[0] if delta else arrs[i]
    if delta:
        m_ = float(np.nanmax(np.abs(arrs - arrs[0]))) or 1.0
        cmin, cmax = (-m_, m_) if prop != "p" else (float(np.nanmin(arrs - arrs[0])), float(np.nanmax(arrs - arrs[0])))
    elif mode == "fixed":
        cmin, cmax = float(np.nanmin(arrs)), float(np.nanmax(arrs))
        if prop in ("sw", "so", "sg"):
            cmin, cmax = 0.0, max(cmax, 1e-3)
    else:
        cmin = cmax = None
    vc = view_controls("pb", g)
    vis = vc["vis"]
    if vc["threshold"]:
        vis = threshold_filter("pb", vals, vis)
    extra = {}
    for k_, lab in (("p", "p [bar]"), ("sw", "Sw"), ("so", "So"), ("sg", "Sg")):
        if k_ != prop and k_ in results.snap:
            extra[lab] = np.asarray(results.snap[k_][i], float)
    animate = st.toggle("▶ Animated 3D playback (all report times, plays in the browser)", False, key="pb_anim")
    if animate:
        fig = playback_animation(g, arrs, prop, tlist, wells, vis, vc, cmin, cmax, delta)
    else:
        title = f"{V.PROPERTY_META.get(prop, (prop,))[0]}{' change' if delta else ''} · day {t_sel:,.0f}"
        fig = V.reservoir_3d(g, vals, prop, wells, visible=vis, z_exag=vc["exag"], opacity=vc["opacity"],
                             cmin=cmin, cmax=cmax, show_edges=vc["edges"], height=640, hover_extra=extra, title=title)
    plot(fig, key="pb3d")
    fd = results.field_df
    row = fd.iloc[(fd.t - t_sel).abs().argmin()]
    sw_arr = np.asarray(results.snap["sw"][i], float)
    sw0 = np.asarray(results.snap["sw"][0], float)
    swept = float(np.sum(g.pv_ref * ((sw_arr - sw0) > 0.05)) / g.pv_ref.sum())
    sg_arr = np.asarray(results.snap["sg"][i], float)
    kpi_cards([dict(label="Day", value=f"{t_sel:,.0f}", sub=f"{date_of(t_sel):%d %b %Y}", color=V.ACCENT),
               dict(label="Average pressure", value=f"{row.p_avg:.1f}", unit="bar", color=V.PRESSURE),
               dict(label="Water-swept pore volume", value=f"{100 * swept:.1f}", unit="%", color=V.WATER,
                    sub="cells with ΔSw > 0.05"),
               dict(label="Free-gas pore volume", value=f"{100 * float(np.sum(g.pv_ref * sg_arr) / g.pv_ref.sum()):.2f}",
                    unit="%", color=V.GAS),
               dict(label="Recovery factor", value=f"{100 * row.rf:.1f}", unit="%", color=V.OIL)])
    c1, c2 = st.columns(2)
    with c1:
        k = st.slider("Layer", 1, g.nz, 1, key="pb_layer") - 1 if g.nz > 1 else 0
        plot(V.layer_map(g, vals, prop, k, wells, cmin=cmin, cmax=cmax,
                         title=f"{V.PROPERTY_META.get(prop, (prop,))[0]} · layer {k + 1} · day {t_sel:,.0f}"), key="pb_map")
    with c2:
        cc = st.columns(2)
        ax = cc[0].radio("Section along", ["x", "y"], horizontal=True, key="pb_ax",
                         format_func=lambda a: "X (row J)" if a == "x" else "Y (column I)")
        idx = cc[1].slider("Row J" if ax == "x" else "Column I", 1, g.ny if ax == "x" else g.nx,
                           int((g.ny if ax == "x" else g.nx) / 2), key="pb_sec") - 1
        plot(V.cross_section(g, vals, prop, ax, idx, wells, cmin=cmin, cmax=cmax, height=430), key="pb_secfig")
    st.caption("All fields are the solver's converged states at report times; nothing is interpolated or "
               "animated synthetically between them.")


def playback_animation(g, arrs, prop, tlist, wells, vis, vc, cmin, cmax, delta):
    base_vals = arrs[0] - arrs[0] if delta else arrs[0]
    if cmin is None:
        cmin, cmax = float(np.nanmin(arrs)), float(np.nanmax(arrs))
    fig = V.reservoir_3d(g, base_vals, prop, wells, visible=vis, z_exag=vc["exag"], opacity=vc["opacity"],
                         cmin=cmin, cmax=cmax, show_edges=vc["edges"], height=680)
    mesh_ref = V.reservoir_mesh(g, np.arange(g.n, dtype=float), prop, vis, 0, g.n, show_edges=False)[0]
    cell_of_vertex = np.round(np.asarray(mesh_ref.intensity)).astype(int)
    frames = []
    for t, a in zip(tlist, arrs):
        v = (a - arrs[0]) if delta else a
        frames.append(go.Frame(data=[go.Mesh3d(intensity=v[cell_of_vertex])], traces=[0], name=f"{t:g}"))
    fig.frames = frames
    steps = [dict(method="animate", args=[[f"{t:g}"], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                                           transition=dict(duration=0))],
                  label=f"{t:,.0f}") for t in tlist]
    fig.update_layout(
        updatemenus=[dict(type="buttons", showactive=False, x=0.02, y=0.06, xanchor="left", yanchor="bottom",
                          bgcolor="#151f3b", bordercolor="#2b3760", font=dict(color=V.TEXT),
                          buttons=[dict(label="▶ Play", method="animate",
                                        args=[None, dict(frame=dict(duration=700, redraw=True), fromcurrent=True,
                                                         transition=dict(duration=0))]),
                                   dict(label="❚❚ Pause", method="animate",
                                        args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])],
        sliders=[dict(active=0, x=0.16, y=0.02, len=0.8, xanchor="left", currentvalue=dict(prefix="Day ", font=dict(color=V.TEXT)),
                      bgcolor="#2b3760", activebgcolor="#7c9cff", font=dict(color=V.MUTED), steps=steps)])
    return fig


# =============================================================================
#  TAB 8 · Production forecast
# =============================================================================
def tab_forecast():
    if results is None:
        st.info("Run a simulation to see production forecasts, well performance and numerical diagnostics.")
        return
    fd, wd, sd = results.field_df, results.wells_df, results.steps_df
    last = fd.iloc[-1]
    kpi_cards([dict(label="Cumulative oil", value=fmt(last.cum_o / 1e3), unit="10³ sm³", color=V.OIL),
               dict(label="Cumulative water", value=fmt(last.cum_w / 1e3), unit="10³ sm³", color=V.WATER),
               dict(label="Cumulative gas", value=fmt(last.cum_g / 1e6), unit="10⁶ sm³", color=V.GAS),
               dict(label="Water injected", value=fmt(last.cum_wi / 1e3), unit="10³ sm³", color=V.INJECTOR),
               dict(label="Gas injected", value=fmt(last.cum_gi / 1e6), unit="10⁶ sm³", color=V.GAS),
               dict(label="Recovery factor", value=f"{100 * last.rf:.1f}", unit="%", color=V.OIL)])
    t1, t2, t3, t4, t5 = st.tabs(["Field production", "Injection", "Well performance", "Numerical quality", "Data export"])
    with t1:
        plot(V.production_panels(fd), key="fc_prod")
        plot(V.cumulative_panel(fd), key="fc_cum")
    with t2:
        plot(V.injection_panel(fd), key="fc_inj")
        inj = [w for w in results.well_names if results.well_kinds[w] == "injector"]
        if inj:
            fig = V.well_comparison(wd, "bhp", inj, title="Injector bottom-hole pressure [bar]", unit="bar")
            plot(fig, key="fc_injbhp")
        if fd.cum_o.iloc[-1] > 0 and fd.cum_wi.iloc[-1] > 0:
            fig = go.Figure()
            V._line(fig, fd.t, fd.cum_wi / np.maximum(fd.cum_o, 1e-9), "Injected water per produced oil", V.INJECTOR,
                    unit="sm³/sm³")
            V.base_layout(fig, "Injection efficiency · cumulative water injected / oil produced [sm³/sm³]", 300, legend=False)
            fig.update_xaxes(title="Time [day]")
            plot(fig, key="fc_eff")
    with t3:
        wl = results.well_names
        w = st.selectbox("Well", wl, key="fc_well")
        wspec = next(x for x in results.spec_dict["wells"] if x["name"] == w)
        plot(V.well_panels(wd, w, wspec["bhp_limit"], results.well_kinds[w]), key="fc_well_fig")
        prods = [x for x in wl if results.well_kinds[x] == "producer"]
        if len(prods) > 1:
            c1, c2 = st.columns(2)
            with c1:
                plot(V.well_comparison(wd, "qo", prods, title="Oil rate by producer [sm³/d]"), key="fc_wq")
            with c2:
                plot(V.well_comparison(wd, "wc", prods, title="Water cut by producer [%]", unit="%", scale=100), key="fc_wwc")
        summ = wd.groupby("well").agg(cum_o=("cum_o", "last"), cum_w=("cum_w", "last"), cum_g=("cum_g", "last"),
                                      cum_wi=("cum_wi", "last"), cum_gi=("cum_gi", "last"), bhp_min=("bhp", "min"),
                                      bhp_max=("bhp", "max"), final_control=("control", "last")).reset_index()
        st.dataframe(summ.round(1), hide_index=True, width="stretch")
    with t4:
        plot(V.solver_panels(sd, fd, mode=results.mode), key="fc_solver")
        if results.mode == "black-oil" and len(sd):
            plot(V.newton_history(sd, tol=spec.solver.tol_cnv if not is_comp() else None), key="fc_newton")
        st.caption("Black-oil: convergence requires CNV (max local residual × B·Δt/PV) below tolerance, global "
                   "material balance below tolerance and well-equation residuals below 1e-4; failed steps are cut "
                   "and retried, and a run stops with an explicit non-convergence message when Δt < Δt_min. "
                   "Compositional: component masses are conserved exactly by the explicit flux update; the volume "
                   "error (Vt − Vp)/Vp is the IMPEC consistency measure.")
    with t5:
        c = st.columns(4)
        fdo = fd.copy()
        fdo.insert(1, "date", [date_of(t).isoformat() for t in fdo.t])
        c[0].download_button("Field CSV", fdo.to_csv(index=False), "field_timeseries.csv", "text/csv", width="stretch")
        c[1].download_button("Wells CSV", wd.to_csv(index=False), "well_timeseries.csv", "text/csv", width="stretch")
        c[2].download_button("Solver log CSV", sd.drop(columns=[k for k in ("newton_hist",) if k in sd]).to_csv(index=False),
                             "solver_steps.csv", "text/csv", width="stretch")
        try:
            c[3].download_button("Full results (HDF5)", results_to_hdf5(results), "results.h5",
                                 "application/x-hdf5", width="stretch")
        except Exception as e:      # noqa: BLE001
            c[3].error(f"HDF5 export unavailable: {e}")
        st.dataframe(fdo.round(4), hide_index=True, width="stretch", height=360)


# =============================================================================
#  TAB 9 · Scenario comparison
# =============================================================================
def tab_scenarios():
    st.markdown("### Waterflood study · Scenario A (natural depletion) vs Scenario B (water injection)")
    if is_comp():
        st.info("The waterflood study and the scenario set use the black-oil engine. Load a black-oil preset, or "
                "compare compositional runs with **Save scenario** (Simulation Controls) — saved runs appear below.")
    else:
        inj = [w for w in spec.wells if w.kind == "injector"]
        c = st.columns([1, 3])
        if c[0].button("▶ Run A vs B", type="primary", disabled=not inj or (ss.job is not None and not ss.job.done)):
            a, b = depletion_vs_injection(spec)
            start_job("waterflood", [(a.name, run_spec(a)), (b.name, run_spec(b))])
            st.rerun()
        c[1].caption("Scenario A removes every injector; Scenario B is the current model with its injectors. "
                     + ("" if inj else "⚠ The current model has no injector."))
        if ss.waterflood and len(ss.waterflood) == 2:
            waterflood_view(ss.waterflood)
    st.divider()
    st.markdown("### Scenario set")
    variants_all = ["Base Case", "Increased Water Injection", "Additional Injector", "Reduced Producer BHP",
                    "Gas Injection", "Different Permeability Distribution"]
    if not is_comp():
        c = st.columns([3, 1])
        chosen = c[0].multiselect("Variants of the current model", variants_all, default=variants_all, key="sc_sel")
        if c[1].button("▶ Run scenario set", type="primary", width="stretch",
                       disabled=not chosen or (ss.job is not None and not ss.job.done)):
            var = comparison_variants(spec)
            start_job("comparison", [(n, run_spec(var[n])) for n in chosen])
            st.rerun()
        with st.expander("What each variant changes"):
            st.markdown("- **Increased Water Injection**: water injector targets × 1.5 and max BHP + 40 bar; producer liquid targets × 1.25 to keep voidage balanced\n"
                        "- **Additional Injector**: a new water injector near the low-J flank (60 % of the largest injector rate)\n"
                        "- **Reduced Producer BHP**: producer minimum BHP − 50 bar and targets × 1.3\n"
                        "- **Gas Injection**: injectors converted to gas at ~equal reservoir volume (× 120 sm³ gas / sm³ water)\n"
                        "- **Different Permeability Distribution**: new geostatistical realisation (σ ln k = 1.2, anisotropic correlation)")
    runs = {}
    if ss.comparison:
        runs.update({k: v for k, v in ss.comparison.items()})
    for k, v in ss.scenarios.items():
        runs[f"Saved · {k}"] = v
    if not runs:
        st.info("Run the scenario set or save runs (Simulation Controls → Save scenario) to compare them here.")
        return
    names = list(runs)
    pick = st.multiselect("Runs to compare", names, default=names[:8], key="sc_pick")
    if not pick:
        return
    fds = {n: runs[n].field_df for n in pick}
    base_name = pick[0]
    base_cum = fds[base_name].cum_o.iloc[-1]
    summary = []
    for n in pick:
        f = fds[n]
        summary.append(dict(Scenario=n, **{"Cum. oil [10³ sm³]": f.cum_o.iloc[-1] / 1e3,
                                           "RF [%]": 100 * f.rf.iloc[-1],
                                           f"Incremental vs {base_name} [10³ sm³]": (f.cum_o.iloc[-1] - base_cum) / 1e3,
                                           "Final water cut [%]": 100 * f.wc.iloc[-1],
                                           "Final avg p [bar]": f.p_avg.iloc[-1],
                                           "Water injected [10³ sm³]": f.cum_wi.iloc[-1] / 1e3,
                                           "Gas injected [10⁶ sm³]": f.cum_gi.iloc[-1] / 1e6,
                                           "Status": runs[n].status}))
    sdf = pd.DataFrame(summary)
    c1, c2 = st.columns(2)
    with c1:
        plot(V.scenario_bars(pick, sdf["RF [%]"].tolist(), "Recovery factor at end of forecast", "%", fmt=".1f"), key="sc_rf")
    with c2:
        plot(V.scenario_bars(pick, sdf[f"Incremental vs {base_name} [10³ sm³]"].tolist(),
                             f"Incremental oil vs {base_name}", "10³ sm³", base=0.0, fmt=".1f"), key="sc_inc")
    c1, c2 = st.columns(2)
    with c1:
        plot(V.scenario_lines(fds, "qo", "Oil rate [sm³/d]", "sm³/d"), key="sc_qo")
        plot(V.scenario_lines(fds, "wc", "Water cut [%]", "%", scale=100), key="sc_wc")
        plot(V.scenario_lines(fds, "cum_wi", "Cumulative water injected [10³ sm³]", "10³ sm³", scale=1e-3), key="sc_wi")
    with c2:
        plot(V.scenario_lines(fds, "cum_o", "Cumulative oil [10³ sm³]", "10³ sm³", scale=1e-3), key="sc_co")
        plot(V.scenario_lines(fds, "p_avg", "Average reservoir pressure [bar]", "bar"), key="sc_p")
        plot(V.scenario_lines(fds, "rf", "Recovery factor [%]", "%", scale=100), key="sc_rfl")
    st.dataframe(sdf.round(2), hide_index=True, width="stretch")


def waterflood_view(wf):
    (na, ra), (nb, rb) = list(wf.items())
    fa, fb = ra.field_df, rb.field_df
    inc = fb.cum_o.iloc[-1] - fa.cum_o.iloc[-1]
    kpi_cards([dict(label="Incremental oil (B − A)", value=fmt(inc / 1e3), unit="10³ sm³", color=V.OIL,
                    sub=f"{100 * inc / max(fa.cum_o.iloc[-1], 1e-9):+.0f} % vs depletion"),
               dict(label="RF · depletion", value=f"{100 * fa.rf.iloc[-1]:.1f}", unit="%", color=V.CATEGORICAL[0]),
               dict(label="RF · water injection", value=f"{100 * fb.rf.iloc[-1]:.1f}", unit="%", color=V.CATEGORICAL[1]),
               dict(label="Final pressure A → B", value=f"{fa.p_avg.iloc[-1]:.0f} → {fb.p_avg.iloc[-1]:.0f}", unit="bar",
                    color=V.PRESSURE, sub="pressure maintenance"),
               dict(label="Water breakthrough (B)",
                    value=(f"{fb.t[fb.wc > 0.01].iloc[0]:,.0f}" if (fb.wc > 0.01).any() else "none"),
                    unit="d" if (fb.wc > 0.01).any() else "", color=V.WATER, sub="first field WC > 1 %"),
               dict(label="Injected water / extra oil",
                    value=f"{fb.cum_wi.iloc[-1] / max(inc, 1e-9):.2f}" if inc > 0 else "–", unit="sm³/sm³",
                    color=V.INJECTOR, sub="injection efficiency")])
    fds = {"A · depletion": fa, "B · water injection": fb}
    c1, c2 = st.columns(2)
    with c1:
        plot(V.scenario_lines(fds, "qo", "Oil rate [sm³/d]", "sm³/d"), key="wf_qo")
        plot(V.scenario_lines(fds, "p_avg", "Average reservoir pressure [bar]", "bar"), key="wf_p")
    with c2:
        plot(V.scenario_lines(fds, "cum_o", "Cumulative oil [10³ sm³]", "10³ sm³", scale=1e-3), key="wf_co")
        plot(V.scenario_lines(fds, "wc", "Water cut [%]", "%", scale=100), key="wf_wc")
    g = ra.grid
    wa = [WellSpec.from_dict(w) for w in ra.spec_dict["wells"]]
    wb = [WellSpec.from_dict(w) for w in rb.spec_dict["wells"]]
    prop = st.radio("Final-state property", ["so", "p", "sw", "sg"], horizontal=True, key="wf_prop",
                    format_func=lambda p: V.PROPERTY_META[p][0])
    va, vb = np.asarray(ra.snap[prop][-1], float), np.asarray(rb.snap[prop][-1], float)
    lo, hi = float(min(va.min(), vb.min())), float(max(va.max(), vb.max()))
    c1, c2 = st.columns(2)
    with c1:
        plot(V.reservoir_3d(g, va, prop, wa, z_exag=6, cmin=lo, cmax=hi, height=470, title="A · natural depletion"), key="wf3a")
    with c2:
        plot(V.reservoir_3d(g, vb, prop, wb, z_exag=6, cmin=lo, cmax=hi, height=470, title="B · water injection"), key="wf3b")
    k = st.slider("Difference map layer", 1, g.nz, 1, key="wf_layer") - 1 if g.nz > 1 else 0
    plot(V.difference_map(g, va, vb, k, prop, wells=wb), key="wf_diff")


# =============================================================================
#  TAB 10 · Validation
# =============================================================================
def tab_validation():
    c = st.columns([1, 3])
    if c[0].button("▶ Run validation suite", type="primary", width="stretch",
                   disabled=ss.job is not None and not ss.job.done):
        start_job("validation", [("Validation suite", lambda ctl: run_all(
            callback=lambda i, n, r: ctl.report(i / n, f"{i}/{n} · {r.title}")))])
        st.rerun()
    c[1].caption("Ten automated checks against analytical solutions, independent material balances and NIST data, "
                 "with explicit numerical acceptance criteria. The same checks run under `pytest` "
                 "(tests/test_validation.py), together with an analytic-vs-finite-difference Jacobian test.")
    if ss.job is not None and not ss.job.done and ss.job.kind == "validation":
        live_progress()
    res = ss.validation
    if not res:
        return
    npass = sum(r.passed for r in res)
    kpi_cards([dict(label="Checks passed", value=f"{npass} / {len(res)}", color=V.GOOD if npass == len(res) else V.CRIT),
               dict(label="Total time", value=f"{sum(r.seconds for r in res):.1f}", unit="s", color=V.ACCENT)])
    for i in range(0, len(res), 2):
        cols = st.columns(2)
        for col, r in zip(cols, res[i:i + 2]):
            with col:
                badge = pill("PASS", "ok") if r.passed else pill("FAIL", "err")
                st.markdown(f'<div class="vcard"><div class="t">{badge}{r.key.upper()} · {r.title}</div>'
                            f'<div class="m">{r.metric}</div><div class="c">Criterion: {r.criterion}</div>'
                            f'<div class="c">{r.detail}</div></div>', unsafe_allow_html=True)
                if r.plots:
                    plot(V.validation_figure(r.plots, height=290), key=f"val_{r.key}")


# =============================================================================
#  Render the active tab only (keeps the app responsive)
# =============================================================================
RENDER = {
    "Dashboard": tab_dashboard, "3D Reservoir Model": tab_model, "Rock & Fluid Properties": tab_rock_fluid,
    "PVT & EOS": tab_pvt, "Well Configuration": tab_wells, "Simulation Controls": tab_controls,
    "3D Results Playback": tab_playback, "Production Forecast": tab_forecast,
    "Scenario Comparison": tab_scenarios, "Model Validation": tab_validation,
}
for name, tab in zip(TABS, tabs):
    with tab:
        if name == ACTIVE:
            RENDER[name]()
