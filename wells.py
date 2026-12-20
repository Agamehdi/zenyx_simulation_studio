"""
wells.py - Well specifications, Peaceman connection factors and control logic.

Vertical wells completed in a contiguous range of layers are supported on the
structured Cartesian grid.  Each open perforation in an active cell gets a
Peaceman (1983) connection transmissibility (well index) for anisotropic
permeability:

    r0  = 0.28 * sqrt( sqrt(ky/kx) dx^2 + sqrt(kx/ky) dy^2 ) / ( (ky/kx)^1/4 + (kx/ky)^1/4 )
    WI  = C_DARCY * 2*pi * sqrt(kx*ky) * h * NTG / ( ln(r0/rw) + skin )
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import List, Optional

import numpy as np

from grid import C_DARCY, Grid

PRODUCER_CONTROLS = ("ORAT", "LRAT", "WRAT", "GRAT", "BHP")
INJECTOR_CONTROLS = ("RATE", "BHP")


@dataclass
class WellSpec:
    name: str = "P1"
    kind: str = "producer"          # producer | injector
    i: int = 0                      # 0-based column
    j: int = 0                      # 0-based row
    k_top: int = 0                  # first completed layer (0-based)
    k_bottom: int = -1              # last completed layer (-1 = bottom)
    control: str = "ORAT"           # producer: ORAT/LRAT/WRAT/GRAT/BHP ; injector: RATE/BHP
    target_rate: float = 100.0      # sm3/day (gas injector: sm3/day of gas)
    bhp_limit: float = 100.0        # bar; min for producers, max for injectors
    inj_fluid: str = "water"        # water | gas (injectors)
    radius: float = 0.1             # m
    skin: float = 0.0
    open_day: float = 0.0
    close_day: float = 1e9
    # compositional mode: mole fractions of the injected gas (dict comp->frac)
    inj_composition: Optional[dict] = None

    @staticmethod
    def from_dict(d):
        return WellSpec(**d)

    @property
    def is_injector(self):
        return self.kind == "injector"


def peaceman_r0(kx, ky, dx, dy):
    ryx = np.sqrt(ky / kx)
    rxy = np.sqrt(kx / ky)
    return 0.28 * np.sqrt(ryx * dx ** 2 + rxy * dy ** 2) / (ryx ** 0.5 + rxy ** 0.5)


def peaceman_wi(kx, ky, dx, dy, h, rw, skin):
    r0 = peaceman_r0(kx, ky, dx, dy)
    denom = np.log(r0 / rw) + skin
    if np.any(denom <= 0):
        raise ValueError("ln(r0/rw)+skin must be positive (well radius too large or skin too negative)")
    return C_DARCY * 2 * np.pi * np.sqrt(kx * ky) * h / denom


class Well:
    """Runtime well: perforations, connection factors and current control."""

    def __init__(self, spec: WellSpec, grid: Grid):
        self.spec = spec
        self.name = spec.name
        if not (0 <= spec.i < grid.nx and 0 <= spec.j < grid.ny):
            raise ValueError(f"Well {spec.name}: location ({spec.i+1},{spec.j+1}) outside grid")
        kb = grid.nz - 1 if spec.k_bottom < 0 else min(spec.k_bottom, grid.nz - 1)
        kt = max(0, spec.k_top)
        cells, wis, depths, layers = [], [], [], []
        for k in range(kt, kb + 1):
            a = grid.active_index(spec.i, spec.j, k)
            if a < 0:
                continue
            wi = peaceman_wi(grid.kx[a], grid.ky[a], grid.spec.dx, grid.spec.dy,
                             grid.dz_layer[k] * grid.ntg[a], spec.radius, spec.skin)
            cells.append(a)
            wis.append(wi)
            depths.append(grid.depth[a])
            layers.append(k)
        if not cells:
            raise ValueError(f"Well {spec.name} has no open perforation in an active cell")
        self.cells = np.array(cells, dtype=int)
        self.WI = np.array(wis, dtype=float)
        self.depth = np.array(depths, dtype=float)
        self.layers = np.array(layers, dtype=int)
        self.ref_depth = float(self.depth.min())
        self.is_injector = spec.is_injector
        self.reset_control()
        self.rho_wb = 800.0 if not self.is_injector else (1000.0 if spec.inj_fluid == "water" else 150.0)
        self.bhp = None

    def reset_control(self):
        s = self.spec
        self.control = s.control if s.control in (PRODUCER_CONTROLS + INJECTOR_CONTROLS) else "BHP"
        self.switched = False

    def is_open(self, t):
        return self.spec.open_day <= t < self.spec.close_day

    def head(self):
        """Hydrostatic head [bar] from the reference depth to each perforation."""
        return self.rho_wb * 9.80665 * (self.depth - self.ref_depth) * 1e-5


def build_wells(specs: List[WellSpec], grid: Grid) -> List[Well]:
    names = [s.name for s in specs]
    if len(set(names)) != len(names):
        raise ValueError("Well names must be unique")
    return [Well(s, grid) for s in specs]
