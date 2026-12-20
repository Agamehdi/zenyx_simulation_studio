"""
scenarios.py - Preset models, scenario variants, JSON save/load and HDF5 export.
"""
from __future__ import annotations

import copy
import io
import json
from pathlib import Path
from typing import Dict, Union

import numpy as np

from black_oil import BlackOilModelSpec, InitSpec
from compositional import CompModelSpec, CompFluidSpec, CompInitSpec, CompSolverSpec
from grid import GridSpec, HeterogeneitySpec, FaultSpec, BoxSpec
from pvt import BlackOilSpec, RelPermSpec
from solver import SolverSpec
from wells import WellSpec

AnySpec = Union[BlackOilModelSpec, CompModelSpec]


# =============================================================================
#  Presets
# =============================================================================
def base_case() -> BlackOilModelSpec:
    """20×20×5 dipping, layered, heterogeneous reservoir: inverted five-spot waterflood."""
    g = GridSpec(nx=20, ny=20, nz=5, dx=40.0, dy=40.0, dz=[4.0, 6.0, 5.0, 8.0, 5.0],
                 top_depth=2000.0, dip_x_deg=1.5, dip_y_deg=0.5,
                 porosity=[0.18, 0.24, 0.15, 0.26, 0.20],
                 kx=[120.0, 450.0, 40.0, 800.0, 220.0], ky=[120.0, 450.0, 40.0, 800.0, 220.0],
                 kz=[12.0, 45.0, 2.0, 80.0, 22.0], ntg=[0.85, 1.0, 0.6, 1.0, 0.9],
                 heterogeneity=HeterogeneitySpec(enabled=True, log_perm_std=0.7, corr_length_x=5.0,
                                                 corr_length_y=3.0, seed=11),
                 faults=[FaultSpec(name="F1", axis="y", index=13, start=0, end=8, multiplier=0.0)])
    wells = [
        WellSpec(name="PROD-1", kind="producer", i=2, j=2, control="LRAT", target_rate=350, bhp_limit=110),
        WellSpec(name="PROD-2", kind="producer", i=17, j=2, control="LRAT", target_rate=350, bhp_limit=110),
        WellSpec(name="PROD-3", kind="producer", i=2, j=17, control="LRAT", target_rate=350, bhp_limit=110),
        WellSpec(name="PROD-4", kind="producer", i=17, j=17, control="LRAT", target_rate=350, bhp_limit=110),
        WellSpec(name="INJ-1", kind="injector", i=10, j=10, control="RATE", target_rate=2000,
                 bhp_limit=300, inj_fluid="water"),
    ]
    return BlackOilModelSpec(
        name="Base Case", description="Inverted five-spot waterflood in a dipping, layered, heterogeneous "
                                      "reservoir with a partially sealing fault.",
        grid=g, fluid=BlackOilSpec(bubble_point=175.0), relperm=RelPermSpec(),
        init=InitSpec(p_datum=255.0, datum_depth=2000.0, sw=[0.22, 0.20, 0.30, 0.18, 0.21], sg=[0.0]),
        wells=wells,
        solver=SolverSpec(duration_days=1095.0, dt_max=30.0, report_every_days=30.0,
                          extra_report_days=[0, 30, 90, 180, 365, 730, 1095]))


def quick_waterflood() -> BlackOilModelSpec:
    g = GridSpec(nx=10, ny=10, nz=3, dx=50.0, dy=50.0, dz=[8.0, 6.0, 10.0], top_depth=2000.0,
                 porosity=[0.22, 0.18, 0.25], kx=[200.0, 80.0, 350.0], ky=[200.0, 80.0, 350.0],
                 kz=[20.0, 8.0, 35.0], ntg=[1.0, 0.9, 1.0])
    wells = [WellSpec(name="PROD-1", kind="producer", i=8, j=8, control="LRAT", target_rate=600, bhp_limit=110),
             WellSpec(name="INJ-1", kind="injector", i=1, j=1, control="RATE", target_rate=700,
                      bhp_limit=380, inj_fluid="water")]
    return BlackOilModelSpec(name="Quick waterflood 10×10×3",
                             description="Small quarter five-spot for fast experimentation.",
                             grid=g, init=InitSpec(p_datum=250.0, sw=[0.2], sg=[0.0]), wells=wells,
                             solver=SolverSpec(duration_days=730.0, extra_report_days=[0, 30, 90, 180, 365, 730]))


def depletion_case() -> BlackOilModelSpec:
    s = quick_waterflood()
    s.name = "Depletion below bubble point"
    s.description = "Primary depletion: free gas liberation, rising GOR and gravity segregation."
    s.wells = [WellSpec(name="PROD-1", kind="producer", i=5, j=5, control="ORAT", target_rate=700, bhp_limit=50)]
    s.fluid.bubble_point = 220.0
    return s


def large_case() -> BlackOilModelSpec:
    s = base_case()
    s.name = "Large model 30×30×10"
    s.grid.nx, s.grid.ny, s.grid.nz = 30, 30, 10
    s.grid.dx = s.grid.dy = 27.0
    s.grid.dz = [3.0] * 10
    s.grid.porosity = [0.18, 0.24, 0.15, 0.26, 0.20, 0.22, 0.19, 0.25, 0.17, 0.23]
    s.grid.kx = [120, 450, 40, 800, 220, 300, 90, 600, 60, 350]
    s.grid.ky = list(s.grid.kx)
    s.grid.kz = [k / 10 for k in s.grid.kx]
    s.grid.ntg = [0.9] * 10
    s.grid.faults = [FaultSpec(name="F1", axis="y", index=20, start=0, end=12, multiplier=0.0)]
    s.init.sw = [0.2]
    s.wells = [
        WellSpec(name="PROD-1", kind="producer", i=3, j=3, control="LRAT", target_rate=500, bhp_limit=110),
        WellSpec(name="PROD-2", kind="producer", i=26, j=3, control="LRAT", target_rate=500, bhp_limit=110),
        WellSpec(name="PROD-3", kind="producer", i=3, j=26, control="LRAT", target_rate=500, bhp_limit=110),
        WellSpec(name="PROD-4", kind="producer", i=26, j=26, control="LRAT", target_rate=500, bhp_limit=110),
        WellSpec(name="INJ-1", kind="injector", i=15, j=15, control="RATE", target_rate=2300, bhp_limit=380),
    ]
    return s


def comp_gas_injection() -> CompModelSpec:
    g = GridSpec(nx=10, ny=10, nz=3, dx=40.0, dy=40.0, dz=[6.0, 4.0, 8.0], top_depth=2000.0,
                 porosity=[0.2, 0.16, 0.24], kx=[150.0, 60.0, 300.0], ky=[150.0, 60.0, 300.0],
                 kz=[15.0, 6.0, 30.0], ntg=[1.0, 1.0, 1.0])
    wells = [WellSpec(name="PROD-1", kind="producer", i=8, j=8, control="BHP", bhp_limit=170),
             WellSpec(name="GINJ-1", kind="injector", i=1, j=1, control="RATE", target_rate=60000,
                      bhp_limit=360, inj_fluid="gas")]
    return CompModelSpec(name="CO₂ injection — compositional",
                         description="Peng–Robinson volatile oil (10 components) with continuous CO₂ injection.",
                         grid=g, fluid=CompFluidSpec(), init=CompInitSpec(p_datum=260.0, sw=[0.2]),
                         wells=wells, solver=CompSolverSpec(duration_days=365.0, dt_max=10.0))


def preset_scenarios() -> Dict[str, AnySpec]:
    return {
        "Base Case — 3D waterflood 20×20×5": base_case(),
        "Quick waterflood 10×10×3": quick_waterflood(),
        "Depletion below bubble point 10×10×3": depletion_case(),
        "Large model 30×30×10": large_case(),
        "CO₂ injection — compositional 10×10×3": comp_gas_injection(),
    }


# =============================================================================
#  Scenario variants for comparison
# =============================================================================
def comparison_variants(base: BlackOilModelSpec) -> Dict[str, BlackOilModelSpec]:
    out = {"Base Case": base.copy()}
    out["Base Case"].name = "Base Case"

    s = base.copy()
    s.name = "Increased Water Injection"
    for w in s.wells:
        if w.kind == "injector" and w.inj_fluid == "water":
            w.target_rate *= 1.5
            w.bhp_limit += 40.0
        elif w.kind == "producer" and w.control in ("LRAT", "ORAT", "WRAT"):
            w.target_rate *= 1.25
    out[s.name] = s

    s = base.copy()
    s.name = "Additional Injector"
    gi, gj = s.grid.nx // 2, max(1, s.grid.ny // 5)
    s.wells.append(WellSpec(name="INJ-2", kind="injector", i=gi, j=gj, control="RATE",
                            target_rate=max([w.target_rate for w in s.wells if w.kind == "injector"] or [800]) * 0.6,
                            bhp_limit=380, inj_fluid="water"))
    out[s.name] = s

    s = base.copy()
    s.name = "Reduced Producer BHP"
    for w in s.wells:
        if w.kind == "producer":
            w.bhp_limit = max(30.0, w.bhp_limit - 50.0)
            w.target_rate *= 1.3
    out[s.name] = s

    s = base.copy()
    s.name = "Gas Injection"
    for w in s.wells:
        if w.kind == "injector":
            w.inj_fluid = "gas"
            w.target_rate = w.target_rate * 120.0     # ~ equal reservoir volume at ~250 bar
    out[s.name] = s

    s = base.copy()
    s.name = "Different Permeability Distribution"
    s.grid.heterogeneity.enabled = True
    s.grid.heterogeneity.seed = base.grid.heterogeneity.seed + 101
    s.grid.heterogeneity.log_perm_std = 1.2
    s.grid.heterogeneity.corr_length_x = 8.0
    s.grid.heterogeneity.corr_length_y = 2.0
    out[s.name] = s
    return out


def depletion_vs_injection(base: BlackOilModelSpec):
    a = base.copy()
    a.name = "Scenario A — natural depletion"
    a.wells = [w for w in a.wells if w.kind != "injector"]
    b = base.copy()
    b.name = "Scenario B — water injection"
    return a, b


# =============================================================================
#  JSON I/O
# =============================================================================
def spec_from_dict(d: dict) -> AnySpec:
    if d.get("mode") == "compositional":
        return CompModelSpec.from_dict(d)
    return BlackOilModelSpec.from_dict(d)


def save_scenario(spec: AnySpec, path) -> None:
    Path(path).write_text(json.dumps(spec.to_dict(), indent=2))


def load_scenario(path_or_text) -> AnySpec:
    """Load a scenario from a JSON file path or from JSON text."""
    if isinstance(path_or_text, Path):
        d = json.loads(path_or_text.read_text())
    elif isinstance(path_or_text, str) and path_or_text.lstrip().startswith("{"):
        d = json.loads(path_or_text)
    elif isinstance(path_or_text, str):
        d = json.loads(Path(path_or_text).read_text())
    else:  # bytes or file-like
        raw = path_or_text.read() if hasattr(path_or_text, "read") else path_or_text
        d = json.loads(raw.decode() if isinstance(raw, bytes) else raw)
    return spec_from_dict(d)


def scenario_json(spec: AnySpec) -> str:
    return json.dumps(spec.to_dict(), indent=2)


# =============================================================================
#  HDF5 export of results
# =============================================================================
def results_to_hdf5(res) -> bytes:
    import h5py
    bio = io.BytesIO()
    with h5py.File(bio, "w") as f:
        f.attrs["model"] = res.model_name
        f.attrs["mode"] = res.mode
        f.attrs["status"] = res.status
        f.attrs["message"] = res.message
        f.attrs["spec_json"] = json.dumps(res.spec_dict)
        g = res.grid
        geo = f.create_group("grid")
        for k in ("I", "J", "K", "depth", "bulk", "poro", "kx", "ky", "kz", "ntg", "pv_ref"):
            geo.create_dataset(k, data=np.asarray(getattr(g, k)))
        geo.attrs["dims"] = (g.nx, g.ny, g.nz)
        sn = f.create_group("snapshots")
        sn.create_dataset("time_days", data=np.asarray(res.report_t))
        for k, arrs in res.snap.items():
            if arrs:
                sn.create_dataset(k, data=np.stack(arrs), compression="gzip")
        for name, df in (("field", res.field_df), ("wells", res.wells_df), ("steps", res.steps_df)):
            grp = f.create_group(name)
            for c in df.columns:
                col = df[c]
                if col.dtype == object:
                    if c == "newton_hist":
                        continue
                    grp.create_dataset(c, data=np.array(col.astype(str).tolist(), dtype="S"))
                else:
                    grp.create_dataset(c, data=col.to_numpy())
    return bio.getvalue()
