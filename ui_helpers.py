"""
ui_helpers.py - Streamlit styling, KPI cards, spec-bound widgets and the
background job runner that keeps the UI responsive during long simulations.
"""
from __future__ import annotations

import threading
import time
import traceback
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import streamlit as st

from solver import RunControl

PLOTLY_CONFIG = {
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
    "toImageButtonOptions": {"format": "png", "scale": 2, "filename": "reservoir_simulator"},
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea, select {
  font-family: 'Inter', 'Segoe UI', system-ui, sans-serif !important;
}
.stApp {
  background:
    radial-gradient(1200px 600px at 10% -10%, rgba(124,156,255,0.10), transparent 60%),
    radial-gradient(900px 500px at 100% 0%, rgba(34,211,238,0.07), transparent 60%),
    #0a0f1e;
}
.block-container { padding-top: 3.4rem; padding-bottom: 3rem; max-width: 1500px; }
h1, h2, h3, h4 { letter-spacing: -0.01em; }
h3 { font-weight: 650 !important; }
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0d1428 0%, #0a0f1e 100%);
  border-right: 1px solid #1c2647;
}
.stTabs [data-baseweb="tab-list"] { gap: 2px; border-bottom: 1px solid #1f2a4d; flex-wrap: wrap; }
.stTabs [data-baseweb="tab"] {
  height: 42px; padding: 0 14px; border-radius: 10px 10px 0 0; color: #98a2bb; font-weight: 500;
}
.stTabs [aria-selected="true"] { color: #e8ecf6 !important; background: rgba(124,156,255,0.10); }
.stTabs [data-baseweb="tab-highlight"] { background: linear-gradient(90deg,#7c9cff,#22d3ee); height: 3px; }
div[data-testid="stExpander"] details { border: 1px solid #1f2a4d; border-radius: 12px; background: rgba(18,26,51,0.55); }
div[data-testid="stMetric"] { background: rgba(18,26,51,0.6); border: 1px solid #1f2a4d; border-radius: 14px; padding: 12px 14px; }
.hero {
  border: 1px solid #22305a; border-radius: 18px; padding: 20px 24px; margin-bottom: 14px;
  background: linear-gradient(135deg, rgba(124,156,255,0.13), rgba(34,211,238,0.06) 55%, rgba(10,15,30,0.2));
}
.hero h1 { font-size: 1.65rem; margin: 0 0 4px 0; font-weight: 700; color: #f2f5ff; }
.hero p { margin: 0; color: #a8b2cc; font-size: 0.95rem; }
.pill { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 0.75rem; font-weight: 600;
        margin-right: 6px; border: 1px solid; vertical-align: middle; }
.pill.ok { color: #6ee7a0; border-color: rgba(10,172,35,0.55); background: rgba(10,172,35,0.10); }
.pill.warn { color: #fbd36b; border-color: rgba(251,179,21,0.55); background: rgba(251,179,21,0.10); }
.pill.err { color: #ff9a9a; border-color: rgba(220,60,61,0.6); background: rgba(220,60,61,0.12); }
.pill.info { color: #9fb6ff; border-color: rgba(124,156,255,0.55); background: rgba(124,156,255,0.10); }
.pill.mute { color: #98a2bb; border-color: #2a3557; background: rgba(42,53,87,0.25); }
.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 10px; margin: 6px 0 14px 0; }
.kpi { position: relative; overflow: hidden; border: 1px solid #1f2a4d; border-radius: 14px; padding: 12px 14px 12px 16px;
       background: linear-gradient(180deg, rgba(21,31,59,0.85), rgba(14,21,42,0.85)); }
.kpi::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 3px; background: var(--accent, #7c9cff); }
.kpi .lab { color: #98a2bb; font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.06em; font-weight: 600; }
.kpi .val { color: #f2f5ff; font-size: 1.45rem; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }
.kpi .unit { color: #98a2bb; font-size: 0.85rem; font-weight: 500; margin-left: 4px; }
.kpi .sub { color: #7f89a3; font-size: 0.78rem; margin-top: 2px; }
.card { border: 1px solid #1f2a4d; border-radius: 14px; padding: 14px 16px; background: rgba(18,26,51,0.55); margin-bottom: 10px; }
.card h4 { margin: 0 0 6px 0; font-size: 1.0rem; }
.vcard { border: 1px solid #1f2a4d; border-radius: 14px; padding: 12px 14px; background: rgba(18,26,51,0.55); height: 100%; }
.vcard .t { font-weight: 650; font-size: 0.98rem; color: #eef1fa; }
.vcard .m { color: #c9d1e6; font-size: 0.86rem; margin-top: 4px; }
.vcard .c { color: #8892ab; font-size: 0.78rem; margin-top: 2px; }
.section-title { font-size: 1.05rem; font-weight: 650; color: #e8ecf6; margin: 8px 0 2px 0; }
.caption { color: #8f99b3; font-size: 0.85rem; }
.cap-table td, .cap-table th { padding: 6px 10px; border-bottom: 1px solid #1f2a4d; font-size: 0.88rem; }
.cap-table { border-collapse: collapse; width: 100%; }
.cap-table th { text-align: left; color: #98a2bb; font-weight: 600; }
code { color: #b9c7ff !important; }
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def pill(text, kind="info"):
    return f'<span class="pill {kind}">{text}</span>'


def kpi_cards(items: List[Dict[str, Any]]):
    html = ['<div class="kpi-grid">']
    for it in items:
        acc = it.get("color", "#7c9cff")
        sub = f'<div class="sub">{it["sub"]}</div>' if it.get("sub") else ""
        unit = f'<span class="unit">{it["unit"]}</span>' if it.get("unit") else ""
        html.append(f'<div class="kpi" style="--accent:{acc}"><div class="lab">{it["label"]}</div>'
                    f'<div class="val">{it["value"]}{unit}</div>{sub}</div>')
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)


def fmt(v, digits=3):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    a = abs(v)
    if a >= 1e9:
        return f"{v / 1e9:.{digits - 1}f} G"
    if a >= 1e6:
        return f"{v / 1e6:.{digits - 1}f} M"
    if a >= 1e4:
        return f"{v / 1e3:.{max(digits - 2, 0)}f} k"
    if a >= 100:
        return f"{v:,.0f}"
    if a >= 1:
        return f"{v:.{digits - 1}f}"
    return f"{v:.{digits}g}"


def plot(fig, key=None, **kw):
    return st.plotly_chart(fig, theme=None, config=PLOTLY_CONFIG, key=key, **kw)


# -----------------------------------------------------------------------------
#  Widgets bound to dataclass attributes
# -----------------------------------------------------------------------------
def _k(path):
    return f"{path}__v{st.session_state.get('spec_ver', 0)}"


def num(label, obj, attr, path, step=None, fmt_=None, minv=None, maxv=None, help=None, integer=False, container=st):
    cur = getattr(obj, attr)
    if integer:
        v = container.number_input(label, value=int(cur), step=int(step or 1), min_value=minv, max_value=maxv,
                                   key=_k(path), help=help)
        setattr(obj, attr, int(v))
    else:
        kw = dict(value=float(cur), key=_k(path), help=help)
        if step is not None:
            kw["step"] = float(step)
        if fmt_:
            kw["format"] = fmt_
        if minv is not None:
            kw["min_value"] = float(minv)
        if maxv is not None:
            kw["max_value"] = float(maxv)
        v = container.number_input(label, **kw)
        setattr(obj, attr, float(v))
    return getattr(obj, attr)


def sel(label, obj, attr, path, options, help=None, container=st, format_func=str):
    cur = getattr(obj, attr)
    idx = options.index(cur) if cur in options else 0
    v = container.selectbox(label, options, index=idx, key=_k(path), help=help, format_func=format_func)
    setattr(obj, attr, v)
    return v


def chk(label, obj, attr, path, help=None, container=st):
    v = container.toggle(label, value=bool(getattr(obj, attr)), key=_k(path), help=help)
    setattr(obj, attr, bool(v))
    return v


# -----------------------------------------------------------------------------
#  Background jobs
# -----------------------------------------------------------------------------
class Job:
    """Runs a list of (label, callable(control)) tasks in a daemon thread."""

    def __init__(self, kind: str, tasks: List[tuple], meta: Optional[dict] = None):
        self.kind = kind
        self.tasks = tasks
        self.meta = meta or {}
        self.control = RunControl()
        self.results: Dict[str, Any] = {}
        self.errors: Dict[str, str] = {}
        self.current = ""
        self.index = 0
        self.done = False
        self.consumed = False
        self.t0 = time.time()
        self.t1 = None
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def _run(self):
        for i, (label, fn) in enumerate(self.tasks):
            if self.control.stop_requested and i > 0:
                break
            self.index = i
            self.current = label
            self.control.progress = 0.0
            try:
                self.results[label] = fn(self.control)
            except Exception as e:      # noqa: BLE001 - surfaced in the UI
                self.errors[label] = f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=4)}"
        self.done = True
        self.t1 = time.time()

    @property
    def overall_progress(self):
        n = max(len(self.tasks), 1)
        return min(1.0, (self.index + (1.0 if self.done else self.control.progress)) / n)

    @property
    def elapsed(self):
        return (self.t1 or time.time()) - self.t0
