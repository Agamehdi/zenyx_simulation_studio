"""
visualization.py - Plotly figure factory for the reservoir simulator.

Design system
-------------
* One dark "petro" theme shared by every chart (transparent backgrounds so the
  Streamlit page colour shows through, recessive grid, crisp typography).
* Fixed semantic colours: oil green, water blue, gas red, producers dark green,
  injectors cyan.  Other series use a fixed categorical order (never cycled).
* Sequential single-family colour ramps per property (pressure, Sw, So, Sg,
  permeability, porosity) - no rainbow scales.
* No dual y-axes: quantities with different units get their own panel.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# =============================================================================
#  Palette
# =============================================================================
BG = "#0a0f1e"
PANEL = "#101830"
PANEL_2 = "#151f3b"
GRID = "rgba(160,175,210,0.10)"
AXIS = "rgba(160,175,210,0.35)"
TEXT = "#e8ecf6"
MUTED = "#98a2bb"
FONT = "Inter, 'Segoe UI', system-ui, -apple-system, sans-serif"

OIL = "#1fbf4a"
WATER = "#3b93f0"
GAS = "#ef5a5b"
LIQUID = "#9887ef"
PRESSURE = "#f2a93b"
PRODUCER = "#127a35"
PRODUCER_EDGE = "#7ee2a0"
INJECTOR = "#22d3ee"
ACCENT = "#7c9cff"
GOOD = "#0aac23"
WARN = "#fbb315"
CRIT = "#dc3c3d"

# categorical order (dark-surface steps), used for scenarios and wells
CATEGORICAL = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]

PHASE_COLOR = {"oil": OIL, "water": WATER, "gas": GAS, "liquid": LIQUID}

# sequential ramps - start well above the page colour so low values stay visible
RAMPS = {
    "pressure": [[0.0, "#2c115f"], [0.2, "#5b1e83"], [0.4, "#8c2981"], [0.6, "#c43c75"],
                 [0.8, "#f1605d"], [0.9, "#fe9f6d"], [1.0, "#fde3a7"]],
    "sw": [[0.0, "#1a2a4a"], [0.25, "#174a8c"], [0.5, "#1f6fd0"], [0.75, "#58a3f2"], [1.0, "#cfe6ff"]],
    "so": [[0.0, "#13301c"], [0.25, "#0d5c25"], [0.5, "#11902f"], [0.75, "#3fcf62"], [1.0, "#d4f7dc"]],
    "sg": [[0.0, "#2a1418"], [0.25, "#6e1a22"], [0.5, "#b92f33"], [0.75, "#f0716f"], [1.0, "#ffd9d6"]],
    "perm": [[0.0, "#1d2b52"], [0.25, "#33507a"], [0.5, "#6a7a83"], [0.75, "#b8a463"], [1.0, "#fde06b"]],
    "poro": [[0.0, "#0e2b33"], [0.25, "#0f5560"], [0.5, "#11878f"], [0.75, "#4cc3c0"], [1.0, "#cff5ef"]],
    "rs": [[0.0, "#241a46"], [0.33, "#4b3a9a"], [0.66, "#8a78e8"], [1.0, "#e3ddff"]],
    "depth": [[0.0, "#e8ecf6"], [0.5, "#7d8bb0"], [1.0, "#2a3557"]],
    "comp": [[0.0, "#261b0e"], [0.33, "#7a4b0c"], [0.66, "#d28e05"], [1.0, "#ffe3a1"]],
}

PROPERTY_META = {
    "p": ("Pressure", "bar", "pressure"),
    "sw": ("Water saturation", "–", "sw"),
    "so": ("Oil saturation", "–", "so"),
    "sg": ("Gas saturation", "–", "sg"),
    "rs": ("Solution GOR Rs", "sm³/sm³", "rs"),
    "kx": ("Permeability kx", "mD", "perm"),
    "ky": ("Permeability ky", "mD", "perm"),
    "kz": ("Permeability kz", "mD", "perm"),
    "poro": ("Porosity", "–", "poro"),
    "ntg": ("Net-to-gross", "–", "poro"),
    "depth": ("Depth", "m", "depth"),
    "zC1": ("Overall mole fraction C1", "–", "comp"),
    "zinj": ("Mole fraction of injected component", "–", "comp"),
    "xiL": ("Liquid molar density", "kmol/m³", "rs"),
}


def base_layout(fig: go.Figure, title: Optional[str] = None, height: int = 380, legend=True,
                hovermode="x unified", margin=None, legend_bottom=False) -> go.Figure:
    multi = len(fig.layout.annotations or []) > 0 and any(
        getattr(a, "yref", "") == "paper" and (a.y or 0) >= 0.95 for a in fig.layout.annotations)
    top = (92 if title else 70) if multi else (78 if title else 40)
    if legend is False or legend_bottom:
        top = (64 if title else 30) if multi else (52 if title else 26)
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=12.5, color=TEXT),
        title=dict(text=f"<b>{title}</b>" if title else None, x=0.0, xanchor="left", yref="container",
                   y=1.0, yanchor="top", pad=dict(t=12, l=4), font=dict(size=15, color=TEXT)),
        height=height,
        margin=margin or dict(l=58, r=22, t=top, b=110 if legend_bottom else 48),
        hovermode=hovermode,
        hoverlabel=dict(bgcolor="#141c34", bordercolor="#2b3760", font=dict(family=FONT, color=TEXT, size=12)),
        legend=(dict(orientation="h", yanchor="top", y=-0.2, xanchor="left", x=0.0, bgcolor="rgba(0,0,0,0)",
                     font=dict(color=MUTED, size=12)) if legend_bottom else
                dict(orientation="h", yanchor="bottom", y=1.07 if multi else 1.015, xanchor="right", x=1.0,
                     bgcolor="rgba(0,0,0,0)", font=dict(color=MUTED, size=12))) if legend else None,
        showlegend=legend,
        colorway=CATEGORICAL,
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=AXIS, tickcolor=AXIS, ticks="outside",
                     ticklen=4, title_font=dict(color=MUTED, size=12), tickfont=dict(color=MUTED),
                     showspikes=True, spikecolor="rgba(200,210,235,0.35)", spikethickness=1, spikedash="dot",
                     spikemode="across")
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=AXIS, tickcolor=AXIS, ticks="outside",
                     ticklen=4, title_font=dict(color=MUTED, size=12), tickfont=dict(color=MUTED))
    return fig


def log_ticks(lo_log, hi_log):
    """1-2-5 ticks for a colour bar on log10 values."""
    vals = []
    for e in range(int(np.floor(lo_log)), int(np.ceil(hi_log)) + 1):
        for m in (1, 2, 5):
            t = np.log10(m) + e
            if lo_log - 1e-9 <= t <= hi_log + 1e-9:
                vals.append(t)
    if len(vals) < 2:
        vals = [lo_log, hi_log]
    return vals, [f"{10 ** t:.3g}" for t in vals]


def _rgba(hex_color, a):
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{a})"


# =============================================================================
#  3D reservoir rendering
# =============================================================================
_FACES = {
    # face id: (neighbour offset (di,dj,dk), corner indices in hexahedron ordering)
    "x-": ((-1, 0, 0), (0, 3, 7, 4)),
    "x+": ((1, 0, 0), (1, 2, 6, 5)),
    "y-": ((0, -1, 0), (0, 1, 5, 4)),
    "y+": ((0, 1, 0), (3, 2, 6, 7)),
    "z-": ((0, 0, -1), (0, 1, 2, 3)),     # top (k-1 is above)
    "z+": ((0, 0, 1), (4, 5, 6, 7)),     # bottom
}


def _cell_corners(grid, gidx):
    """Return (ncell, 8, 3) corner coordinates (x, y, elevation=-depth)."""
    s = grid.spec
    I, J, K = grid.I_all[gidx], grid.J_all[gidx], grid.K_all[gidx]
    x0, x1 = I * s.dx, (I + 1) * s.dx
    y0, y1 = J * s.dy, (J + 1) * s.dy
    ztop_layer = np.concatenate([[0.0], np.cumsum(grid.dz_layer)])
    tx, ty = np.tan(np.radians(s.dip_x_deg)), np.tan(np.radians(s.dip_y_deg))
    xs = np.stack([x0, x1, x1, x0, x0, x1, x1, x0], 1)
    ys = np.stack([y0, y0, y1, y1, y0, y0, y1, y1], 1)
    dtop = ztop_layer[K][:, None]
    dbot = ztop_layer[K + 1][:, None]
    dd = np.concatenate([np.repeat(dtop, 4, 1), np.repeat(dbot, 4, 1)], 1)
    depth = s.top_depth + xs * tx + ys * ty + dd
    return np.stack([xs, ys, -depth], 2)


def reservoir_mesh(grid, values, prop="p", visible=None, cmin=None, cmax=None, opacity=1.0,
                   log_scale=False, hover_extra: Optional[Dict[str, np.ndarray]] = None,
                   show_edges=True, colorbar_title=None, unit=None, name=None):
    """Plotly traces rendering active cells as shaded hexahedra (exterior faces only)."""
    label, u, ramp = PROPERTY_META.get(prop, (prop, "", "pressure"))
    unit = unit if unit is not None else u
    vals = np.asarray(values, float)
    vis = np.ones(grid.n, bool) if visible is None else np.asarray(visible, bool)
    if not np.any(vis):
        return []
    show_vals = np.log10(np.maximum(vals, 1e-6)) if log_scale else vals
    full_vis = np.zeros(grid.n_total, bool)
    full_vis[grid.act2g[vis]] = True
    gsel = grid.act2g[vis]
    asel = np.flatnonzero(vis)
    corners = _cell_corners(grid, gsel)
    I, J, K = grid.I_all[gsel], grid.J_all[gsel], grid.K_all[gsel]
    xs, ys, zs, inten, texts = [], [], [], [], []
    ii, jj, kk = [], [], []
    ex, ey, ez = [], [], []
    nv = 0
    hover_lines = []
    for n_local, a in enumerate(asel):
        pass
    # per-cell hover text
    base_txt = []
    for n_local, a in enumerate(asel):
        t = (f"<b>Cell ({grid.I[a] + 1}, {grid.J[a] + 1}, {grid.K[a] + 1})</b><br>"
             f"{label}: <b>{vals[a]:.4g}</b> {unit}<br>"
             f"Depth {grid.depth[a]:.1f} m · φ {grid.poro[a]:.3f} · kx {grid.kx[a]:.1f} mD")
        if hover_extra:
            for k, arr in hover_extra.items():
                t += f"<br>{k}: {arr[a]:.4g}"
        base_txt.append(t)
    for face, ((di, dj, dk), cidx) in _FACES.items():
        ni, nj, nk = I + di, J + dj, K + dk
        inside = (ni >= 0) & (ni < grid.nx) & (nj >= 0) & (nj < grid.ny) & (nk >= 0) & (nk < grid.nz)
        neigh_vis = np.zeros(gsel.size, bool)
        gi = ni[inside] + grid.nx * (nj[inside] + grid.ny * nk[inside])
        neigh_vis[inside] = full_vis[gi]
        draw = ~neigh_vis
        idx = np.flatnonzero(draw)
        if idx.size == 0:
            continue
        quad = corners[idx][:, list(cidx), :]          # (m, 4, 3)
        m = idx.size
        base = nv + 4 * np.arange(m)
        xs.append(quad[:, :, 0].ravel())
        ys.append(quad[:, :, 1].ravel())
        zs.append(quad[:, :, 2].ravel())
        inten.append(np.repeat(show_vals[asel[idx]], 4))
        texts.extend(np.repeat(np.array(base_txt, dtype=object)[idx], 4).tolist())
        ii.append(np.concatenate([base, base]))
        jj.append(np.concatenate([base + 1, base + 2]))
        kk.append(np.concatenate([base + 2, base + 3]))
        nv += 4 * m
        if show_edges:
            q = np.concatenate([quad, quad[:, :1, :], np.full((m, 1, 3), np.nan)], 1)
            ex.append(q[:, :, 0].ravel())
            ey.append(q[:, :, 1].ravel())
            ez.append(q[:, :, 2].ravel())
    if nv == 0:
        return []
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    z = np.concatenate(zs)
    inten = np.concatenate(inten)
    if cmin is None:
        cmin = float(np.nanmin(show_vals[vis]))
    elif log_scale:
        cmin = np.log10(max(cmin, 1e-6))
    if cmax is None:
        cmax = float(np.nanmax(show_vals[vis]))
    elif log_scale:
        cmax = np.log10(max(cmax, 1e-6))
    if cmax - cmin < 1e-12:
        cmax = cmin + 1e-6
    cb_title = colorbar_title or (f"{label}<br>[{unit}]" if unit and unit != "–" else label)
    cbar = dict(title=dict(text=cb_title, font=dict(color=MUTED, size=12)), thickness=14, len=0.72,
                outlinewidth=0, tickfont=dict(color=MUTED, size=11), x=1.0, xpad=4)
    if log_scale:
        tv, tt = log_ticks(cmin, cmax)
        cbar.update(tickvals=tv, ticktext=tt)
    mesh = go.Mesh3d(
        x=x, y=y, z=z, i=np.concatenate(ii), j=np.concatenate(jj), k=np.concatenate(kk),
        intensity=inten, intensitymode="vertex", colorscale=RAMPS[ramp], cmin=cmin, cmax=cmax,
        opacity=opacity, flatshading=True, showscale=True, colorbar=cbar,
        lighting=dict(ambient=0.62, diffuse=0.55, specular=0.18, roughness=0.55, fresnel=0.15),
        lightposition=dict(x=3000, y=-2000, z=6000),
        text=texts, hovertemplate="%{text}<extra></extra>", name=name or label, showlegend=False,
    )
    traces = [mesh]
    if show_edges and ex:
        traces.append(go.Scatter3d(x=np.concatenate(ex), y=np.concatenate(ey), z=np.concatenate(ez),
                                   mode="lines", line=dict(color="rgba(10,15,30,0.55)", width=1.2),
                                   hoverinfo="skip", showlegend=False))
    return traces


def well_traces(grid, wells: Sequence, z_exag=1.0, show_labels=True, highlight=None):
    """Vertical well paths: tubing from above the structure top to the deepest completion."""
    traces = []
    top_elev = -(grid.depth_all.min() - 0.5 * grid.dz_layer[0]) + 25.0 * max(1.0, 3.0 / max(z_exag, 1e-3))
    seen = set()
    for w in wells:
        s = w if not hasattr(w, "spec") else w.spec
        cx = (s.i + 0.5) * grid.spec.dx
        cy = (s.j + 0.5) * grid.spec.dy
        kb = grid.nz - 1 if s.k_bottom < 0 else min(s.k_bottom, grid.nz - 1)
        kt = max(0, s.k_top)
        g_bot = s.i + grid.nx * (s.j + grid.ny * kb)
        g_top = s.i + grid.nx * (s.j + grid.ny * kt)
        z_bot = -(grid.depth_all[g_bot] + 0.5 * grid.dz_layer[kb])
        z_top_perf = -(grid.depth_all[g_top] - 0.5 * grid.dz_layer[kt])
        inj = s.kind == "injector"
        col = INJECTOR if inj else PRODUCER
        edge = "#c9f7ff" if inj else PRODUCER_EDGE
        group = "Injectors" if inj else "Producers"
        show = group not in seen
        seen.add(group)
        width = 9 if highlight == s.name else 7
        # casing (outline) + core line
        traces.append(go.Scatter3d(x=[cx, cx], y=[cy, cy], z=[top_elev, z_bot], mode="lines",
                                   line=dict(color=edge, width=width + 4), hoverinfo="skip",
                                   showlegend=False, legendgroup=group))
        tip = (f"<b>{s.name}</b> · {'injector (' + s.inj_fluid + ')' if inj else 'producer'}<br>"
               f"I={s.i + 1}, J={s.j + 1}, layers {kt + 1}–{kb + 1}<br>"
               f"Control {s.control} · target {s.target_rate:g} · BHP limit {s.bhp_limit:g} bar")
        traces.append(go.Scatter3d(x=[cx, cx], y=[cy, cy], z=[top_elev, z_bot], mode="lines",
                                   line=dict(color=col, width=width), name=group, legendgroup=group,
                                   showlegend=show, hovertext=[tip, tip], hoverinfo="text"))
        # perforations
        zs = []
        for k in range(kt, kb + 1):
            gk = s.i + grid.nx * (s.j + grid.ny * k)
            if grid.active_all[gk]:
                zs.append(-grid.depth_all[gk])
        if zs:
            traces.append(go.Scatter3d(x=[cx] * len(zs), y=[cy] * len(zs), z=zs, mode="markers",
                                       marker=dict(size=4.5, color=edge, symbol="diamond",
                                                   line=dict(color=col, width=1)),
                                       hoverinfo="skip", showlegend=False, legendgroup=group))
        if show_labels:
            traces.append(go.Scatter3d(x=[cx], y=[cy], z=[top_elev], mode="markers+text", text=[s.name],
                                       textposition="top center",
                                       textfont=dict(color=TEXT, size=12, family=FONT),
                                       marker=dict(size=7, color=col, symbol="circle",
                                                   line=dict(color=edge, width=2)),
                                       hovertext=[tip], hoverinfo="text", showlegend=False, legendgroup=group))
    return traces


def cell_highlight(grid, a):
    """Bright wireframe around one active cell (cell inspector)."""
    c = _cell_corners(grid, np.array([grid.act2g[a]]))[0]
    order = [0, 1, 2, 3, 0, 4, 5, 6, 7, 4, None, 1, 5, None, 2, 6, None, 3, 7]
    xs, ys, zs = [], [], []
    for o in order:
        if o is None:
            xs.append(None); ys.append(None); zs.append(None)
        else:
            xs.append(c[o, 0]); ys.append(c[o, 1]); zs.append(c[o, 2])
    return go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color="#ffffff", width=6),
                        hoverinfo="skip", showlegend=False, name="Selected cell")


def scene_layout(grid, z_exag=5.0, height=640, camera=None):
    s = grid.spec
    Lx, Ly = s.nx * s.dx, s.ny * s.dy
    zmin = -(grid.depth_all.max() + grid.dz_layer.max())
    zmax = -(grid.depth_all.min() - grid.dz_layer.max())
    Lz = (zmax - zmin) * z_exag
    m = max(Lx, Ly)
    axis = dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(160,175,210,0.12)",
                showbackground=True, zerolinecolor="rgba(0,0,0,0)", color=MUTED,
                title_font=dict(color=MUTED, size=12), tickfont=dict(color=MUTED, size=10))
    return dict(
        scene=dict(
            xaxis=dict(title="X [m]", **axis),
            yaxis=dict(title="Y [m]", **axis),
            zaxis=dict(title="Elevation [m]", **axis),
            aspectmode="manual",
            aspectratio=dict(x=Lx / m, y=Ly / m, z=max(min(Lz / m, 2.5), 0.05)),
            camera=camera or dict(eye=dict(x=1.32, y=-1.32, z=0.88), up=dict(x=0, y=0, z=1),
                                  center=dict(x=0, y=0, z=-0.1)),
            dragmode="orbit",
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=TEXT),
        height=height,
        margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(orientation="h", x=0.01, y=0.99, bgcolor="rgba(10,15,30,0.55)",
                    bordercolor="rgba(160,175,210,0.2)", borderwidth=1, font=dict(color=TEXT, size=12)),
        hoverlabel=dict(bgcolor="#141c34", bordercolor="#2b3760", font=dict(family=FONT, color=TEXT, size=12)),
        uirevision="keep-camera",
    )


def reservoir_3d(grid, values, prop, wells=(), visible=None, z_exag=5.0, opacity=1.0, cmin=None,
                 cmax=None, log_scale=False, show_edges=True, highlight_cell=None, height=640,
                 hover_extra=None, title=None):
    fig = go.Figure()
    for tr in reservoir_mesh(grid, values, prop, visible, cmin, cmax, opacity, log_scale,
                             hover_extra=hover_extra, show_edges=show_edges):
        fig.add_trace(tr)
    for tr in fault_traces_3d(grid):
        fig.add_trace(tr)
    for tr in well_traces(grid, wells, z_exag):
        fig.add_trace(tr)
    if highlight_cell is not None and highlight_cell >= 0:
        fig.add_trace(cell_highlight(grid, highlight_cell))
    fig.update_layout(**scene_layout(grid, z_exag, height))
    if title:
        fig.update_layout(title=dict(text=f"<b>{title}</b>", x=0.01, y=0.985, font=dict(size=15, color=TEXT)),
                          margin=dict(l=0, r=0, t=36, b=0))
    return fig


# =============================================================================
#  2D maps
# =============================================================================
def layer_map(grid, values, prop, k, wells=(), cmin=None, cmax=None, log_scale=False, height=430,
              title=None, show_points=False):
    label, unit, ramp = PROPERTY_META.get(prop, (prop, "", "pressure"))
    full = grid.to_full(np.asarray(values, float))[k]
    z = np.log10(np.maximum(full, 1e-6)) if log_scale else full
    xs = (np.arange(grid.nx) + 0.5) * grid.spec.dx
    ys = (np.arange(grid.ny) + 0.5) * grid.spec.dy
    cd = np.dstack(list(np.meshgrid(np.arange(grid.nx) + 1, np.arange(grid.ny) + 1)) + [full])
    fig = go.Figure(go.Heatmap(
        x=xs, y=ys, z=z, colorscale=RAMPS[ramp], zmin=(np.log10(cmin) if (log_scale and cmin) else cmin),
        zmax=(np.log10(cmax) if (log_scale and cmax) else cmax), customdata=cd,
        hovertemplate=f"I=%{{customdata[0]}}, J=%{{customdata[1]}}<br>{label}: <b>%{{customdata[2]:.4g}}</b> {unit}<extra></extra>",
        colorbar=dict(title=dict(text=f"{label}" + (f" [{unit}]" if unit not in ("", "–") else ""),
                                 side="right", font=dict(color=MUTED, size=12)), thickness=12,
                      outlinewidth=0, tickfont=dict(color=MUTED)),
        xgap=1, ygap=1))
    if log_scale:
        zz = z[np.isfinite(z)]
        if zz.size:
            tv, tt = log_ticks(float(zz.min()), float(zz.max()))
            fig.data[0].colorbar.update(tickvals=tv, ticktext=tt)
    add_fault_lines_2d(fig, grid, k)
    add_well_markers_2d(fig, grid, wells)
    if show_points:
        XX, YY = np.meshgrid(xs, ys)
        II, JJ = np.meshgrid(np.arange(grid.nx), np.arange(grid.ny))
        fig.add_trace(go.Scatter(x=XX.ravel(), y=YY.ravel(), mode="markers",
                                 marker=dict(size=max(6, 340 // max(grid.nx, grid.ny)), color="rgba(255,255,255,0.0)"),
                                 customdata=np.c_[II.ravel(), JJ.ravel()],
                                 hovertemplate="Click to select I=%{customdata[0]}, J=%{customdata[1]}<extra></extra>",
                                 showlegend=False, name="cells"))
    base_layout(fig, title or f"{label} · layer {k + 1}", height=height, legend=True, hovermode="closest")
    fig.update_xaxes(title="X [m]", showspikes=False, constrain="domain")
    fig.update_yaxes(title="Y [m]", scaleanchor="x", scaleratio=1, constrain="domain")
    return fig


def _fault_ranges(grid, f):
    kb = grid.nz - 1 if f.k_bottom < 0 else min(f.k_bottom, grid.nz - 1)
    n_along = grid.ny if f.axis == "x" else grid.nx
    e = n_along - 1 if f.end < 0 else min(f.end, n_along - 1)
    return max(f.start, 0), e, max(f.k_top, 0), kb


def add_fault_lines_2d(fig, grid, k=None):
    s = grid.spec
    first = True
    for f in s.faults:
        a0, a1, kt, kb = _fault_ranges(grid, f)
        if k is not None and not (kt <= k <= kb):
            continue
        if f.axis == "x":
            x = [(f.index + 1) * s.dx] * 2
            y = [a0 * s.dy, (a1 + 1) * s.dy]
        else:
            y = [(f.index + 1) * s.dy] * 2
            x = [a0 * s.dx, (a1 + 1) * s.dx]
        sealing = f.multiplier == 0
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color="#ff6b6b" if sealing else "#ffb36b", width=4),
                                 name="Faults", legendgroup="faults", showlegend=first,
                                 hovertemplate=f"<b>{f.name}</b><br>T multiplier {f.multiplier:g}"
                                               f"{' (sealing)' if sealing else ''}<extra></extra>"))
        first = False


def fault_traces_3d(grid):
    """Semi-transparent vertical planes for each fault."""
    s = grid.spec
    out = []
    ztop_layer = np.concatenate([[0.0], np.cumsum(grid.dz_layer)])
    tx, ty = np.tan(np.radians(s.dip_x_deg)), np.tan(np.radians(s.dip_y_deg))
    for n, f in enumerate(s.faults):
        a0, a1, kt, kb = _fault_ranges(grid, f)
        if f.axis == "x":
            xs = np.array([(f.index + 1) * s.dx] * 4)
            ys = np.array([a0 * s.dy, (a1 + 1) * s.dy, (a1 + 1) * s.dy, a0 * s.dy])
        else:
            ys = np.array([(f.index + 1) * s.dy] * 4)
            xs = np.array([a0 * s.dx, (a1 + 1) * s.dx, (a1 + 1) * s.dx, a0 * s.dx])
        dz = np.array([ztop_layer[kt], ztop_layer[kt], ztop_layer[kb + 1], ztop_layer[kb + 1]])
        depth = s.top_depth + xs * tx + ys * ty + dz
        sealing = f.multiplier == 0
        col = "#ff6b6b" if sealing else "#ffb36b"
        out.append(go.Mesh3d(x=xs, y=ys, z=-depth, i=[0, 0], j=[1, 2], k=[2, 3], color=col, opacity=0.45,
                             flatshading=True, name="Faults", legendgroup="faults", showlegend=n == 0,
                             hovertemplate=f"<b>{f.name}</b> · T multiplier {f.multiplier:g}<extra></extra>",
                             showscale=False))
        out.append(go.Scatter3d(x=np.r_[xs, xs[0]], y=np.r_[ys, ys[0]], z=-np.r_[depth, depth[0]], mode="lines",
                                line=dict(color=col, width=4), hoverinfo="skip", showlegend=False))
    return out


def add_well_markers_2d(fig, grid, wells, row=None, col=None):
    seen = set()
    for w in wells:
        s = w if not hasattr(w, "spec") else w.spec
        inj = s.kind == "injector"
        group = "Injectors" if inj else "Producers"
        kw = dict(row=row, col=col) if row else {}
        fig.add_trace(go.Scatter(
            x=[(s.i + 0.5) * grid.spec.dx], y=[(s.j + 0.5) * grid.spec.dy], mode="markers+text",
            text=[s.name], textposition="top center", textfont=dict(color=TEXT, size=11),
            marker=dict(size=13, color=INJECTOR if inj else PRODUCER,
                        symbol="triangle-down" if inj else "circle",
                        line=dict(color="#c9f7ff" if inj else PRODUCER_EDGE, width=2)),
            name=group, legendgroup=group, showlegend=group not in seen,
            hovertemplate=f"<b>{s.name}</b><br>{'Injector · ' + s.inj_fluid if inj else 'Producer'}"
                          f"<br>I={s.i + 1}, J={s.j + 1}<extra></extra>"), **kw)
        seen.add(group)


def cross_section(grid, values, prop, axis="x", index=0, wells=(), cmin=None, cmax=None, log_scale=False,
                  height=330, title=None):
    """Vertical section along a row (axis='x', index=j) or column (axis='y', index=i) in true depth."""
    label, unit, ramp = PROPERTY_META.get(prop, (prop, "", "pressure"))
    full = grid.to_full(np.asarray(values, float))      # (nz, ny, nx)
    s = grid.spec
    if axis == "x":
        sec = full[:, index, :]
        n = grid.nx
        d = s.dx
        gidx = lambda c, k: c + grid.nx * (index + grid.ny * k)
    else:
        sec = full[:, :, index]
        n = grid.ny
        d = s.dy
        gidx = lambda c, k: index + grid.nx * (c + grid.ny * k)
    zsec = np.log10(np.maximum(sec, 1e-6)) if log_scale else sec
    fin = zsec[np.isfinite(zsec)]
    lo = cmin if cmin is not None else (fin.min() if fin.size else 0)
    hi = cmax if cmax is not None else (fin.max() if fin.size else 1)
    if log_scale:
        lo = np.log10(max(cmin, 1e-6)) if cmin else lo
        hi = np.log10(max(cmax, 1e-6)) if cmax else hi
    fig = go.Figure()
    # true-depth polygons rendered as a Mesh-like filled heat via Scatter fill per cell would be heavy;
    # use a single Heatmap in a sheared coordinate: draw columns as filled bars (go.Bar is not suited),
    # hence we use go.Contour-free approach: one Scatter per layer strip with per-cell colouring via shapes.
    ztop = np.concatenate([[0.0], np.cumsum(grid.dz_layer)])
    xs_all, ys_all, cs, txt = [], [], [], []
    for k in range(grid.nz):
        for c in range(n):
            v = zsec[k, c]
            if not np.isfinite(v):
                continue
            g = gidx(c, k)
            x0, x1 = c * d, (c + 1) * d
            dep_c = grid.depth_all[g]
            slope = np.tan(np.radians(s.dip_x_deg if axis == "x" else s.dip_y_deg))
            t0 = dep_c - 0.5 * grid.dz_layer[k] - 0.5 * d * slope
            t1 = dep_c - 0.5 * grid.dz_layer[k] + 0.5 * d * slope
            b0, b1 = t0 + grid.dz_layer[k], t1 + grid.dz_layer[k]
            xs_all.append([x0, x1, x1, x0, x0, None])
            ys_all.append([t0, t1, b1, b0, t0, None])
            cs.append(v)
            txt.append(f"({c + 1 if axis == 'x' else index + 1}, {index + 1 if axis == 'x' else c + 1}, {k + 1})"
                       f" · {label}: {sec[k, c]:.4g} {unit}")
    if not cs:
        return base_layout(fig, title, height)
    cs = np.array(cs)
    norm = np.clip((cs - lo) / max(hi - lo, 1e-12), 0, 1)
    from plotly.colors import sample_colorscale
    cols = sample_colorscale(RAMPS[ramp], norm.tolist())
    # group polygons by colour bins for efficiency
    bins = np.minimum((norm * 63).astype(int), 63)
    for b in np.unique(bins):
        sel = np.flatnonzero(bins == b)
        fig.add_trace(go.Scatter(x=sum((xs_all[i] for i in sel), []), y=sum((ys_all[i] for i in sel), []),
                                 fill="toself", mode="lines", line=dict(width=0.6, color="rgba(10,15,30,0.6)"),
                                 fillcolor=cols[sel[0]], hoverinfo="skip", showlegend=False))
    # invisible hover points at cell centres + colourbar carrier
    centres_x = [np.nanmean([q for q in xs_all[i] if q is not None][:4]) for i in range(len(cs))]
    centres_y = [np.nanmean([q for q in ys_all[i] if q is not None][:4]) for i in range(len(cs))]
    fig.add_trace(go.Scatter(x=centres_x, y=centres_y, mode="markers",
                             marker=dict(size=10, color=cs, colorscale=RAMPS[ramp], cmin=lo, cmax=hi, opacity=0,
                                         colorbar=dict(title=dict(text=label + (f" [{unit}]" if unit not in ("", "–") else ""),
                                                                  side="right", font=dict(color=MUTED, size=12)),
                                                       thickness=12, outlinewidth=0, tickfont=dict(color=MUTED))),
                             text=txt, hovertemplate="%{text}<extra></extra>", showlegend=False))
    for w in wells:
        sw_ = w if not hasattr(w, "spec") else w.spec
        on = (axis == "x" and sw_.j == index) or (axis == "y" and sw_.i == index)
        if not on:
            continue
        cpos = (sw_.i if axis == "x" else sw_.j) + 0.5
        inj = sw_.kind == "injector"
        kb = grid.nz - 1 if sw_.k_bottom < 0 else sw_.k_bottom
        gb = (sw_.i + grid.nx * (sw_.j + grid.ny * kb))
        fig.add_trace(go.Scatter(x=[cpos * d, cpos * d], y=[grid.depth_all.min() - 15, grid.depth_all[gb] + 0.5 * grid.dz_layer[kb]],
                                 mode="lines", line=dict(color=INJECTOR if inj else PRODUCER, width=5),
                                 hoverinfo="skip", showlegend=False))
        fig.add_annotation(x=cpos * d, y=grid.depth_all.min() - 15, text=sw_.name, showarrow=False,
                           yshift=10, font=dict(color=TEXT, size=11))
    base_layout(fig, title or f"{label} · section {'J' if axis == 'x' else 'I'} = {index + 1}", height,
                legend=False, hovermode="closest")
    fig.update_yaxes(autorange="reversed", title="Depth [m]")
    fig.update_xaxes(title=("X" if axis == "x" else "Y") + " [m]", showspikes=False)
    return fig


def histogram(values, prop, height=260, color=ACCENT, log=False):
    label, unit, _ = PROPERTY_META.get(prop, (prop, "", ""))
    v = np.asarray(values, float)
    v = np.log10(np.maximum(v, 1e-6)) if log else v
    fig = go.Figure(go.Histogram(x=v, nbinsx=40, marker=dict(color=_rgba(color, 0.8), line=dict(color=BG, width=1)),
                                 hovertemplate="%{x}<br>%{y} cells<extra></extra>"))
    base_layout(fig, f"Distribution · {label}", height, legend=False, hovermode="closest")
    fig.update_xaxes(title=("log₁₀ " if log else "") + label + (f" [{unit}]" if unit not in ("", "–") else ""))
    fig.update_yaxes(title="Cells")
    fig.update_traces(marker_cornerradius=3) if hasattr(go.histogram.Marker, "cornerradius") else None
    return fig


# =============================================================================
#  Time-series charts
# =============================================================================
def _line(fig, x, y, name, color, width=2.2, dash=None, fill=None, row=None, col=None, hover_fmt=".4g",
          unit="", legendgroup=None, showlegend=True):
    kw = dict(row=row, col=col) if row else {}
    fig.add_trace(go.Scatter(x=x, y=y, name=name, mode="lines", line=dict(color=color, width=width, dash=dash,
                                                                         shape="linear"),
                             fill=fill, fillcolor=_rgba(color, 0.12) if fill else None,
                             legendgroup=legendgroup, showlegend=showlegend,
                             hovertemplate=f"{name}: <b>%{{y:{hover_fmt}}}</b> {unit}<extra></extra>"), **kw)


def _robust_range(y, rel=0.02):
    """Axis range that does not magnify numerical noise on (nearly) constant series."""
    y = np.asarray(y, float)
    y = y[np.isfinite(y)]
    if y.size == 0:
        return None
    lo, hi = float(y.min()), float(y.max())
    mid = 0.5 * (lo + hi)
    span = max(hi - lo, rel * max(abs(mid), 1e-9))
    return [mid - 0.6 * span, mid + 0.6 * span] if hi - lo < rel * max(abs(mid), 1e-9) else None


def production_panels(fd: pd.DataFrame, height=820, title=None):
    """Field production overview: small multiples with shared time axis."""
    t = fd.t
    fig = make_subplots(rows=3, cols=2, shared_xaxes=True, vertical_spacing=0.09, horizontal_spacing=0.09,
                        subplot_titles=("Oil & water rate [sm³/d]", "Gas rate [sm³/d]",
                                        "Water cut [%]", "Producing GOR [sm³/sm³]",
                                        "Average reservoir pressure [bar]", "Recovery factor [%]"))
    _line(fig, t, fd.qo, "Oil", OIL, fill="tozeroy", row=1, col=1, unit="sm³/d")
    _line(fig, t, fd.qw, "Water", WATER, fill="tozeroy", row=1, col=1, unit="sm³/d")
    _line(fig, t, fd.ql, "Liquid", LIQUID, dash="dot", width=1.6, row=1, col=1, unit="sm³/d")
    _line(fig, t, fd.qg, "Gas", GAS, fill="tozeroy", row=1, col=2, unit="sm³/d")
    _line(fig, t, 100 * fd.wc, "Water cut", WATER, row=2, col=1, unit="%", showlegend=False)
    _line(fig, t, fd.gor, "GOR", GAS, row=2, col=2, unit="sm³/sm³", showlegend=False)
    _line(fig, t, fd.p_avg, "Avg pressure", PRESSURE, row=3, col=1, unit="bar", showlegend=False)
    _line(fig, t, 100 * fd.rf, "Recovery", OIL, fill="tozeroy", row=3, col=2, unit="%", showlegend=False)
    base_layout(fig, title, height)
    for a in fig.layout.annotations:
        a.font = dict(color=MUTED, size=12.5)
    for (r, c, col) in ((2, 2, "gor"), (3, 1, "p_avg")):
        rng = _robust_range(fd[col].iloc[1:] if len(fd) > 1 else fd[col], rel=0.05 if col == "gor" else 0.01)
        if rng:
            fig.update_yaxes(range=rng, row=r, col=c)
    fig.update_yaxes(tickformat="~s")
    fig.update_xaxes(title_text="Time [day]", row=3)
    return fig


def cumulative_panel(fd, height=360):
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.09,
                        subplot_titles=("Cumulative liquids [10³ sm³]", "Cumulative gas [10⁶ sm³]"))
    _line(fig, fd.t, fd.cum_o / 1e3, "Oil produced", OIL, fill="tozeroy", row=1, col=1, unit="10³ sm³")
    _line(fig, fd.t, fd.cum_w / 1e3, "Water produced", WATER, row=1, col=1, unit="10³ sm³")
    if fd.cum_wi.max() > 0:
        _line(fig, fd.t, fd.cum_wi / 1e3, "Water injected", INJECTOR, dash="dash", row=1, col=1, unit="10³ sm³")
    _line(fig, fd.t, fd.cum_g / 1e6, "Gas produced", GAS, fill="tozeroy", row=1, col=2, unit="10⁶ sm³")
    if fd.cum_gi.max() > 0:
        _line(fig, fd.t, fd.cum_gi / 1e6, "Gas injected", "#f7a6a6", dash="dash", row=1, col=2, unit="10⁶ sm³")
    base_layout(fig, None, height)
    for a in fig.layout.annotations:
        a.font = dict(color=MUTED, size=12.5)
    fig.update_xaxes(title_text="Time [day]")
    return fig


def injection_panel(fd, height=330):
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.09,
                        subplot_titles=("Water injection rate [sm³/d]", "Gas injection rate [10³ sm³/d]"))
    _line(fig, fd.t, fd.wi, "Water injection", INJECTOR, fill="tozeroy", row=1, col=1, unit="sm³/d")
    _line(fig, fd.t, fd.gi / 1e3, "Gas injection", GAS, fill="tozeroy", row=1, col=2, unit="10³ sm³/d")
    base_layout(fig, None, height)
    for a in fig.layout.annotations:
        a.font = dict(color=MUTED, size=12.5)
    fig.update_xaxes(title_text="Time [day]")
    return fig


def well_panels(wd: pd.DataFrame, well, limit=None, kind="producer", height=620):
    d = wd[wd.well == well]
    if kind == "producer":
        fig = make_subplots(rows=2, cols=2, shared_xaxes=True, vertical_spacing=0.12, horizontal_spacing=0.09,
                            subplot_titles=("Rates [sm³/d]", "Bottom-hole pressure [bar]",
                                            "Water cut [%] ", "Cumulative oil [10³ sm³]"))
        _line(fig, d.t, d.qo, "Oil", OIL, fill="tozeroy", row=1, col=1, unit="sm³/d")
        _line(fig, d.t, d.qw, "Water", WATER, fill="tozeroy", row=1, col=1, unit="sm³/d")
        _line(fig, d.t, 100 * d.wc, "Water cut", WATER, row=2, col=1, unit="%", showlegend=False)
        _line(fig, d.t, d.cum_o / 1e3, "Cum. oil", OIL, fill="tozeroy", row=2, col=2, unit="10³ sm³", showlegend=False)
    else:
        fig = make_subplots(rows=2, cols=2, shared_xaxes=True, vertical_spacing=0.12, horizontal_spacing=0.09,
                            subplot_titles=("Injection rate [sm³/d]", "Bottom-hole pressure [bar]",
                                            "Cumulative water injected [10³ sm³]", "Cumulative gas injected [10⁶ sm³]"))
        _line(fig, d.t, d.wi + d.gi, "Injection", INJECTOR, fill="tozeroy", row=1, col=1, unit="sm³/d")
        _line(fig, d.t, d.cum_wi / 1e3, "Cum. water inj.", INJECTOR, fill="tozeroy", row=2, col=1, unit="10³ sm³", showlegend=False)
        _line(fig, d.t, d.cum_gi / 1e6, "Cum. gas inj.", GAS, fill="tozeroy", row=2, col=2, unit="10⁶ sm³", showlegend=False)
    _line(fig, d.t, d.bhp, "BHP", PRESSURE, row=1, col=2, unit="bar")
    if limit is not None:
        fig.add_hline(y=limit, line=dict(color=CRIT, width=1.2, dash="dash"), row=1, col=2,
                      annotation_text=f"BHP limit {limit:g} bar", annotation_font=dict(color=MUTED, size=11),
                      annotation_position="top left" if kind == "producer" else "bottom left")
    # control mode ribbon
    if len(d):
        modes = d.control.tolist()
        ts = d.t.tolist()
        start = 0
        for i in range(1, len(modes) + 1):
            if i == len(modes) or modes[i] != modes[start]:
                if modes[start] == "BHP" and limit is not None:
                    fig.add_vrect(x0=ts[max(start - 1, 0)] if start else 0, x1=ts[i - 1],
                                  fillcolor=_rgba(CRIT, 0.08), line_width=0, row=1, col=2)
                start = i
    base_layout(fig, None, height)
    for a in fig.layout.annotations:
        if a.text and "[" in a.text:
            a.font = dict(color=MUTED, size=12.5)
    fig.update_xaxes(title_text="Time [day]", row=2)
    return fig


def well_comparison(wd, quantity="qo", wells=None, height=380, title=None, unit="sm³/d", scale=1.0):
    fig = go.Figure()
    names = wells or sorted(wd.well.unique())
    for i, w in enumerate(names):
        d = wd[wd.well == w]
        _line(fig, d.t, d[quantity] * scale, w, CATEGORICAL[i % len(CATEGORICAL)], unit=unit)
    base_layout(fig, title, height + (30 if len(names) > 3 else 0), legend_bottom=len(names) > 3)
    fig.update_xaxes(title="Time [day]")
    return fig


# =============================================================================
#  Numerical diagnostics
# =============================================================================
def solver_panels(sd: pd.DataFrame, fd: pd.DataFrame, height=640, mode="black-oil"):
    fig = make_subplots(rows=2, cols=2, vertical_spacing=0.14, horizontal_spacing=0.09,
                        subplot_titles=("Time-step size [day]",
                                        "Newton iterations per step" if mode == "black-oil" else "Flash SS iterations per step",
                                        "Cumulative material-balance error (|relative|)",
                                        "Convergence measure at acceptance"))
    fig.add_trace(go.Bar(x=sd.t, y=sd.dt, marker=dict(color=_rgba(ACCENT, 0.85), line=dict(width=0)),
                         name="Δt", hovertemplate="t = %{x:.1f} d<br>Δt = <b>%{y:.3g}</b> d<extra></extra>",
                         showlegend=False), row=1, col=1)
    if mode == "black-oil":
        cuts = sd[sd.cuts > 0]
        fig.add_trace(go.Bar(x=sd.t, y=sd.newton, marker=dict(color=_rgba("#00a888", 0.85), line=dict(width=0)),
                             name="Newton", showlegend=False,
                             hovertemplate="t = %{x:.1f} d<br><b>%{y}</b> iterations<extra></extra>"), row=1, col=2)
        if len(cuts):
            fig.add_trace(go.Scatter(x=cuts.t, y=cuts.newton + 0.4, mode="markers", name="Step cut",
                                     marker=dict(symbol="x", size=8, color=CRIT),
                                     hovertemplate="Time-step cut(s): %{text}<extra></extra>", text=cuts.cuts),
                          row=1, col=2)
    else:
        fig.add_trace(go.Bar(x=sd.t, y=sd.flash_iters, marker=dict(color=_rgba("#00a888", 0.85), line=dict(width=0)),
                             name="Flash its", showlegend=False), row=1, col=2)
    for nm, colr in (("mbe_w", WATER), ("mbe_o", OIL), ("mbe_g", GAS)):
        if nm in fd:
            y = fd[nm].abs().clip(lower=1e-17)
            fig.add_trace(go.Scatter(x=fd.t, y=y, mode="lines", line=dict(color=colr, width=2),
                                     name={"mbe_w": "Water", "mbe_o": "Oil", "mbe_g": "Gas"}[nm],
                                     hovertemplate="%{y:.2e}<extra></extra>"), row=2, col=1)
    fig.update_yaxes(type="log", row=2, col=1, exponentformat="power")
    yname = "cnv" if "cnv" in sd else None
    if yname:
        fig.add_trace(go.Scatter(x=sd.t, y=sd[yname].clip(lower=1e-17), mode="markers",
                                 marker=dict(size=6, color=PRESSURE, line=dict(width=0)),
                                 name="max CNV" if mode == "black-oil" else "volume error",
                                 hovertemplate="%{y:.2e}<extra></extra>"), row=2, col=2)
        fig.update_yaxes(type="log", row=2, col=2, exponentformat="power")
    base_layout(fig, None, height, hovermode="closest")
    for a in fig.layout.annotations:
        a.font = dict(color=MUTED, size=12.5)
    fig.update_xaxes(title_text="Time [day]", row=2)
    return fig


def newton_history(sd: pd.DataFrame, n_show=12, tol=None, height=360):
    fig = go.Figure()
    sel = sd.iloc[np.linspace(0, len(sd) - 1, min(n_show, len(sd))).astype(int)] if len(sd) else sd
    for i, (_, r) in enumerate(sel.iterrows()):
        h = np.maximum(np.asarray(r.newton_hist, float), 1e-16)
        col = _rgba(ACCENT, 0.25 + 0.75 * (i + 1) / max(len(sel), 1))
        fig.add_trace(go.Scatter(x=np.arange(h.size), y=h, mode="lines+markers", line=dict(color=col, width=1.8),
                                 marker=dict(size=6), name=f"step {int(r.step)} (t={r.t:.0f} d)",
                                 hovertemplate="iteration %{x}: %{y:.2e}<extra></extra>"))
    if tol:
        fig.add_hline(y=tol, line=dict(color=GOOD, dash="dash", width=1.2), annotation_text="CNV tolerance",
                      annotation_font=dict(color=MUTED))
    base_layout(fig, "Newton convergence (normalised residual)", height, hovermode="closest")
    fig.update_yaxes(type="log", exponentformat="power", title="max normalised residual")
    fig.update_xaxes(title="Newton iteration", dtick=1, showspikes=False)
    fig.update_layout(legend=dict(orientation="v", y=1, x=1.02, xanchor="left", yanchor="top"))
    return fig


# =============================================================================
#  Scenario comparison
# =============================================================================
def scenario_lines(results: Dict[str, pd.DataFrame], col, title, unit, scale=1.0, height=400, fill_first=False):
    fig = go.Figure()
    for i, (name, fd) in enumerate(results.items()):
        _line(fig, fd.t, fd[col] * scale, name, CATEGORICAL[i % len(CATEGORICAL)], unit=unit,
              width=2.6 if i == 0 else 2.0)
    many = len(results) > 2
    base_layout(fig, title, height + (40 if many else 0), legend_bottom=many)
    fig.update_xaxes(title="Time [day]")
    return fig


def scenario_bars(names, values, title, unit, height=320, base=None, fmt=".3g"):
    cols = [CATEGORICAL[i % len(CATEGORICAL)] for i in range(len(names))]
    fig = go.Figure(go.Bar(x=values, y=names, orientation="h", marker=dict(color=cols, line=dict(width=0),
                                                                           cornerradius=4),
                           text=[f"{v:{fmt}} {unit}" for v in values], textposition="auto",
                           insidetextanchor="end", cliponaxis=False,
                           textfont=dict(color=TEXT, size=12),
                           hovertemplate="%{y}: <b>%{x:" + fmt + "}</b> " + unit + "<extra></extra>"))
    if base is not None:
        fig.add_vline(x=base, line=dict(color=MUTED, dash="dot", width=1))
    base_layout(fig, title, height, legend=False, hovermode="closest")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showspikes=False)
    vmax = max(values) if len(values) else 1
    vmin = min(0, min(values)) if len(values) else 0
    fig.update_xaxes(range=[vmin * 1.15, vmax * 1.28 if vmax > 0 else 1])
    return fig


def difference_map(grid, a, b, k, prop="so", height=420, wells=(), title=None):
    """Diverging map B − A for one layer (blue ↔ grey ↔ red)."""
    label, unit, _ = PROPERTY_META.get(prop, (prop, "", ""))
    d = grid.to_full(np.asarray(b, float) - np.asarray(a, float))[k]
    m = np.nanmax(np.abs(d)) if np.isfinite(d).any() else 1.0
    m = m if m > 0 else 1.0
    scale = [[0.0, "#1757ac"], [0.25, "#519ced"], [0.5, "#383838"], [0.75, "#eb6263"], [1.0, "#9e1b1c"]]
    xs = (np.arange(grid.nx) + 0.5) * grid.spec.dx
    ys = (np.arange(grid.ny) + 0.5) * grid.spec.dy
    fig = go.Figure(go.Heatmap(x=xs, y=ys, z=d, zmin=-m, zmax=m, colorscale=scale, xgap=1, ygap=1,
                               colorbar=dict(title=dict(text=f"Δ{label}", side="right", font=dict(color=MUTED)),
                                             thickness=12, outlinewidth=0, tickfont=dict(color=MUTED)),
                               hovertemplate=f"Δ{label}: <b>%{{z:.3g}}</b> {unit}<extra></extra>"))
    add_well_markers_2d(fig, grid, wells)
    base_layout(fig, title or f"Difference B − A · {label} · layer {k + 1}", height, hovermode="closest")
    fig.update_xaxes(title="X [m]", showspikes=False, constrain="domain")
    fig.update_yaxes(title="Y [m]", scaleanchor="x", constrain="domain")
    return fig


# =============================================================================
#  PVT / rock-fluid
# =============================================================================
def pvt_panels(pvt, pb=None, height=560):
    df = pvt.table_frame()
    fig = make_subplots(rows=2, cols=3, vertical_spacing=0.16, horizontal_spacing=0.08,
                        subplot_titles=("Solution GOR Rs [sm³/sm³]", "Oil FVF Bo [rm³/sm³]", "Oil viscosity μo [cP]",
                                        "Gas FVF Bg [rm³/sm³]", "Gas viscosity μg [cP]",
                                        "Total-compressibility margin [1/bar]"))
    _line(fig, df.p, df.Rs, "Rs", GAS, row=1, col=1, showlegend=False)
    _line(fig, df.p, df.Bo, "Bo", OIL, row=1, col=2, showlegend=False)
    _line(fig, df.p, df.mu_o, "μo", OIL, row=1, col=3, showlegend=False)
    _line(fig, df.p, df.Bg, "Bg", GAS, row=2, col=1, showlegend=False, hover_fmt=".4e")
    _line(fig, df.p, df.mu_g, "μg", GAS, row=2, col=2, showlegend=False)
    pm, m = pvt.consistency_margin()
    _line(fig, pm, m, "Bg·dRs/dp − dBo/dp", ACCENT, row=2, col=3, showlegend=False, hover_fmt=".2e")
    fig.update_yaxes(type="log", row=2, col=1, dtick=1, exponentformat="power")
    fig.update_yaxes(type="log", row=2, col=3, dtick=1, exponentformat="power")
    if pb is not None:
        # undersaturated branches for the reservoir oil
        p_u = np.linspace(pb, max(pb * 1.8, pb + 100), 30)
        rs_b = float(pvt.rs_sat(np.array([pb]))[0])
        bo_u, mu_u = pvt.oil(p_u, np.full(p_u.size, rs_b), np.zeros(p_u.size, bool))
        _line(fig, p_u, bo_u, "Bo (undersaturated)", OIL, dash="dot", row=1, col=2, showlegend=False)
        _line(fig, p_u, mu_u, "μo (undersaturated)", OIL, dash="dot", row=1, col=3, showlegend=False)
        for c in (1, 2, 3):
            fig.add_vline(x=pb, line=dict(color=MUTED, dash="dot", width=1), row=1, col=c)
        fig.add_annotation(x=pb, y=1, yref="y domain", xref="x", text=f"Pb {pb:g} bar", showarrow=False,
                           xanchor="left", font=dict(color=MUTED, size=11), xshift=4)
    base_layout(fig, None, height, hovermode="x unified", legend=False)
    for a in fig.layout.annotations[:6]:
        a.font = dict(color=MUTED, size=12.5)
    fig.update_xaxes(title_text="Pressure [bar]", row=2)
    return fig


def relperm_panels(kr, height=380):
    s = kr.s
    sw = np.linspace(0, 1, 301)
    sg = np.linspace(0, 1, 301)
    krw, krow = kr.two_phase_ow(sw)
    krg, krog = kr.two_phase_go(sg)
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.08,
                        subplot_titles=("Water–oil", "Gas–oil (with connate water)", "Capillary pressure [bar]"))
    _line(fig, sw, krw, "krw", WATER, row=1, col=1)
    _line(fig, sw, krow, "krow", OIL, row=1, col=1)
    _line(fig, sg, krg, "krg", GAS, row=1, col=2)
    _line(fig, sg, krog, "krog", OIL, dash="dash", row=1, col=2)
    _line(fig, sw, kr.pcow(sw), "Pcow (vs Sw)", WATER, row=1, col=3, dash="solid")
    _line(fig, sg, kr.pcgo(sg), "Pcgo (vs Sg)", GAS, row=1, col=3, dash="dash")
    for x, lab in ((s.swc, "Swc"), (1 - s.sorw, "1−Sorw")):
        fig.add_vline(x=x, line=dict(color=MUTED, dash="dot", width=1), row=1, col=1)
    base_layout(fig, None, height, hovermode="x unified")
    for a in fig.layout.annotations:
        a.font = dict(color=MUTED, size=12.5)
    fig.update_xaxes(title_text="Sw", row=1, col=1, range=[0, 1])
    fig.update_xaxes(title_text="Sg", row=1, col=2, range=[0, 1])
    fig.update_xaxes(title_text="Saturation", row=1, col=3, range=[0, 1])
    fig.update_yaxes(title_text="kr", row=1, col=1, range=[0, 1])
    fig.update_yaxes(range=[0, 1], row=1, col=2)
    return fig


def ternary_kro(kr, n=36, height=440):
    """Three-phase oil relative permeability (Stone II / Baker) on a ternary diagram."""
    pts = []
    for a in range(n + 1):
        for b in range(n + 1 - a):
            sw = a / n
            sg = b / n
            pts.append((sw, sg, 1 - sw - sg))
    P = np.array(pts)
    krw, kro, krg = kr.evaluate(P[:, 0], P[:, 1])
    fig = go.Figure(go.Scatterternary(
        a=P[:, 2], b=P[:, 0], c=P[:, 1], mode="markers",
        marker=dict(size=9, color=kro, colorscale=RAMPS["so"], cmin=0, cmax=max(kro.max(), 1e-6), symbol="hexagon",
                    line=dict(width=0),
                    colorbar=dict(title=dict(text="kro", font=dict(color=MUTED)), thickness=12, outlinewidth=0,
                                  tickfont=dict(color=MUTED))),
        hovertemplate="So %{a:.2f} · Sw %{b:.2f} · Sg %{c:.2f}<br>kro = <b>%{marker.color:.3f}</b><extra></extra>"))
    fig.update_layout(ternary=dict(bgcolor="rgba(0,0,0,0)",
                                   aaxis=dict(title="So", color=OIL, gridcolor=GRID, linecolor=AXIS),
                                   baxis=dict(title="Sw", color=WATER, gridcolor=GRID, linecolor=AXIS),
                                   caxis=dict(title="Sg", color=GAS, gridcolor=GRID, linecolor=AXIS)))
    base_layout(fig, f"Three-phase kro · {kr.s.three_phase}", height, legend=False, hovermode="closest")
    return fig


def _dilate_nan(a):
    """Fill NaNs that touch finite cells with the mean of their finite 4-neighbours (one ring)."""
    a = np.array(a, float)
    pad = np.pad(a, 1, constant_values=np.nan)
    nb = np.stack([pad[:-2, 1:-1], pad[2:, 1:-1], pad[1:-1, :-2], pad[1:-1, 2:]])
    cnt = np.isfinite(nb).sum(0)
    with np.errstate(invalid="ignore"):
        mean = np.nansum(nb, 0) / np.maximum(cnt, 1)
    fill = ~np.isfinite(a) & (cnt > 0)
    a[fill] = mean[fill]
    return a


def _border_pos(t, p, T0, T1, P0, P1, tol=0.02):
    """Position along the rectangle perimeter (counter-clockwise from bottom-left), or None."""
    w, h = T1 - T0, P1 - P0
    ft, fp = (t - T0) / w, (p - P0) / h
    if fp <= tol:
        return ft
    if ft >= 1 - tol:
        return 1 + fp
    if fp >= 1 - tol:
        return 2 + (1 - ft)
    if ft <= tol:
        return 3 + (1 - fp)
    return None


def _envelope_mask(fig, T_C, P, Tb, Pb, beta):
    """Cover the gridded fill outside the refined envelope so the coloured region ends exactly on it.

    Only applied when the envelope is an open curve with both ends on the plotting window
    (the usual case for oils: it leaves through the low-pressure and/or low-temperature edge).
    """
    T0, T1, P0, P1 = float(T_C[0]), float(T_C[-1]), float(P[0]), float(P[-1])
    s_end = _border_pos(Tb[-1], Pb[-1], T0, T1, P0, P1)
    s_start = _border_pos(Tb[0], Pb[0], T0, T1, P0, P1)
    corners = [(T0, P0), (T1, P0), (T1, P1), (T0, P1)]
    if s_end is None or s_start is None:
        return False  # closed envelope inside the window: keep the gridded fill (no hole support for masks)
    else:
        two = np.isfinite(beta)
        TT, PP = np.meshgrid(T_C, P)
        tc, pc = TT[two].mean(), PP[two].mean()
        best = None
        for direction in (1, -1):
            pts = list(zip(Tb, Pb))
            s = s_end
            target = s_start if direction == 1 else s_start
            # walk the perimeter from the end point to the start point, collecting corners
            span = (target - s) % 4 if direction == 1 else (s - target) % 4
            for c in range(4):
                cpos = float(c)
                d = (cpos - s) % 4 if direction == 1 else (s - cpos) % 4
                if 0 < d < span:
                    pts.append((d, corners[c]))
            head = pts[:len(Tb)]
            extra = sorted(pts[len(Tb):], key=lambda q: q[0])
            poly = head + [q[1] for q in extra]
            px = np.array([q[0] for q in poly]); py = np.array([q[1] for q in poly])
            # point-in-polygon (ray casting) for the two-phase centroid
            inside = False
            for a in range(len(px)):
                b = a - 1
                if (py[a] > pc) != (py[b] > pc):
                    xc = px[b] + (pc - py[b]) * (px[a] - px[b]) / (py[a] - py[b])
                    if tc < xc:
                        inside = not inside
            if not inside:
                best = (list(px) + [px[0]], list(py) + [py[0]])
                break
        if best is None:
            return False
        xs, ys = best
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", fill="toself", fillcolor=BG, line=dict(width=0, color=BG),
                             hoverinfo="skip", showlegend=False))
    return True


def phase_envelope_figure(T_C, P, beta, lvf, T_res=None, p_res=None, height=520, psat=None, envelope=None):
    fig = go.Figure()
    lvf_raw = lvf
    if envelope is not None:
        lvf = _dilate_nan(lvf)
    fig.add_trace(go.Contour(x=T_C, y=P, z=lvf * 100, contours=dict(start=0, end=100, size=10, showlabels=True,
                                                                    labelfont=dict(color=TEXT, size=10)),
                             colorscale=RAMPS["so"], line=dict(width=0.8, color="rgba(10,15,30,0.5)"),
                             connectgaps=False,
                             colorbar=dict(title=dict(text="Liquid volume [%]", side="right", font=dict(color=MUTED)),
                                           thickness=12, outlinewidth=0, tickfont=dict(color=MUTED)),
                             hovertemplate="T %{x:.0f} °C · p %{y:.0f} bar<br>liquid volume %{z:.1f} %<extra></extra>"))
    if envelope is not None and len(envelope[0]) > 2:
        Tb, Pb = np.asarray(envelope[0], float), np.asarray(envelope[1], float)
        sT0, sP0 = max(np.ptp(T_C), 1e-9), max(np.ptp(P), 1e-9)
        # rotate so the largest gap (if any) sits at the wrap-around
        gaps = np.hypot(np.diff(np.r_[Tb, Tb[0]]) / sT0, np.diff(np.r_[Pb, Pb[0]]) / sP0)
        k0 = int(np.argmax(gaps)) + 1
        Tb, Pb = np.roll(Tb, -k0), np.roll(Pb, -k0)
        if not _envelope_mask(fig, T_C, P, Tb, Pb, beta):
            fig.data[0].z = lvf_raw * 100
        # break the outline where it leaves the plotted window (open envelopes)
        sT, sP = max(np.ptp(T_C), 1e-9), max(np.ptp(P), 1e-9)
        gap = np.hypot(np.diff(Tb) / sT, np.diff(Pb) / sP) > 0.12
        xs, ys = [Tb[0]], [Pb[0]]
        for k in range(1, Tb.size):
            if gap[k - 1]:
                xs.append(None); ys.append(None)
            xs.append(Tb[k]); ys.append(Pb[k])
        if np.hypot((Tb[0] - Tb[-1]) / sT, (Pb[0] - Pb[-1]) / sP) <= 0.12:
            xs.append(Tb[0]); ys.append(Pb[0])
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#ffffff", width=2.6, shape="spline",
                                                                     smoothing=0.6),
                                 name="Phase envelope", hovertemplate="T %{x:.1f} °C · p %{y:.1f} bar<extra>envelope</extra>"))
    else:
        two = np.isfinite(beta).astype(float)
        fig.add_trace(go.Contour(x=T_C, y=P, z=two, contours=dict(start=0.5, end=0.5, size=1, coloring="none"),
                                 line=dict(color="#ffffff", width=2.6), showscale=False, hoverinfo="skip",
                                 name="Phase envelope"))
    if T_res is not None and p_res is not None:
        fig.add_trace(go.Scatter(x=[T_res], y=[p_res], mode="markers+text", text=["Reservoir"],
                                 textposition="middle right", textfont=dict(color=TEXT),
                                 marker=dict(size=13, color=PRESSURE, symbol="star", line=dict(color="#fff", width=1)),
                                 name="Initial conditions", hovertemplate="T %{x} °C, p %{y:.0f} bar<extra></extra>"))
        if psat is not None and np.isfinite(psat):
            fig.add_trace(go.Scatter(x=[T_res, T_res], y=[p_res, psat], mode="lines",
                                     line=dict(color=PRESSURE, dash="dot", width=1.6), name="Isothermal depletion",
                                     hoverinfo="skip"))
    base_layout(fig, "Phase diagram (Peng–Robinson)", height, hovermode="closest")
    fig.update_xaxes(title="Temperature [°C]", showspikes=False, range=[float(T_C[0]), float(T_C[-1])],
                     layer="above traces")
    fig.update_yaxes(title="Pressure [bar]", range=[float(P[0]), float(P[-1])], layer="above traces")
    if envelope is not None:
        # the outside-envelope mask hides the native grid, so redraw it on top as faint shapes
        def nice(span):
            raw = span / 8.0
            mag = 10 ** np.floor(np.log10(raw))
            return min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=10 * mag)
        dx, dy = nice(T_C[-1] - T_C[0]), nice(P[-1] - P[0])
        fig.update_xaxes(dtick=dx, showgrid=False)
        fig.update_yaxes(dtick=dy, showgrid=False)
        for xv in np.arange(np.ceil(T_C[0] / dx) * dx, T_C[-1] + 1e-9, dx):
            fig.add_shape(type="line", x0=xv, x1=xv, y0=P[0], y1=P[-1], layer="above",
                          line=dict(color=GRID, width=1))
        for yv in np.arange(np.ceil(P[0] / dy) * dy, P[-1] + 1e-9, dy):
            fig.add_shape(type="line", x0=T_C[0], x1=T_C[-1], y0=yv, y1=yv, layer="above",
                          line=dict(color=GRID, width=1))
    return fig


def cce_panels(df, psat=None, height=400):
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.08,
                        subplot_titles=("Relative volume V/Vsat", "Liquid volume fraction [%]", "Phase densities [kg/m³]"))
    _line(fig, df.p, df.rel_volume, "V/Vsat", ACCENT, row=1, col=1, showlegend=False)
    _line(fig, df.p, 100 * df.liquid_volume_frac, "Liquid", OIL, fill="tozeroy", row=1, col=2, showlegend=False)
    _line(fig, df.p, df.rho_L, "Liquid density", OIL, row=1, col=3)
    _line(fig, df.p, df.rho_V, "Vapour density", GAS, row=1, col=3)
    if psat is not None and np.isfinite(psat):
        for c in (1, 2, 3):
            fig.add_vline(x=psat, line=dict(color=MUTED, dash="dot", width=1), row=1, col=c)
    base_layout(fig, None, height)
    for a in fig.layout.annotations:
        a.font = dict(color=MUTED, size=12.5)
    fig.update_xaxes(title_text="Pressure [bar]")
    return fig


def validation_figure(plot: dict, height=300, title=None):
    fig = go.Figure()
    kind = plot.get("kind", "lines")
    cols = [ACCENT, PRESSURE, "#00a888", GAS]
    if kind == "bars":
        for i, (name, ys) in enumerate(plot["series"].items()):
            fig.add_trace(go.Bar(x=plot["x"], y=ys, name=name, marker=dict(color=cols[i], cornerradius=3)))
        fig.update_layout(barmode="group")
    else:
        for i, (name, ys) in enumerate(plot["series"].items()):
            ref = any(w in name.lower() for w in ("analytical", "material balance", "buckley", "slope", "reference"))
            fig.add_trace(go.Scatter(x=plot["x"], y=ys, name=name,
                                     mode="lines" if ref or kind != "loglog" else "lines+markers",
                                     line=dict(color=cols[i], width=2.4 if not ref else 2.0,
                                               dash="dash" if ref else None),
                                     marker=dict(size=7)))
    base_layout(fig, title, height, hovermode="x unified" if kind != "bars" else "closest")
    fig.update_xaxes(title=plot.get("xtitle", ""))
    fig.update_yaxes(title=plot.get("ytitle", ""))
    if plot.get("logy") or kind == "loglog":
        fig.update_yaxes(type="log", exponentformat="power")
    if kind == "loglog":
        fig.update_xaxes(type="log")
    return fig


def sparkline(x, y, color, height=70):
    fig = go.Figure(go.Scatter(x=x, y=y, mode="lines", line=dict(color=color, width=2), fill="tozeroy",
                               fillcolor=_rgba(color, 0.15), hoverinfo="skip"))
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", showlegend=False)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig
