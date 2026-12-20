"""Unit tests: analytic Jacobian, AD primitives, I/O and model plumbing."""
import json

import numpy as np
import pytest

from ad import CV, FV, interp
from black_oil import BlackOilModel, BlackOilModelSpec, NV
from grid import Grid, GridSpec, read_property_csv
from scenarios import load_scenario, save_scenario, preset_scenarios
from wells import WellSpec


def test_cv_arithmetic_derivatives():
    x = CV.var(np.array([0.3, 1.7]), 2, 0)
    y = CV.var(np.array([2.0, 0.5]), 2, 1)
    f = x * y + x / y - (x ** 2.5) * y.exp()
    h = 1e-7
    for k, (xv, yv) in enumerate([(0.3, 2.0), (1.7, 0.5)]):
        def F(a, b):
            return a * b + a / b - a ** 2.5 * np.exp(b)
        dfx = (F(xv + h, yv) - F(xv - h, yv)) / (2 * h)
        dfy = (F(xv, yv + h) - F(xv, yv - h)) / (2 * h)
        assert f.d[k, 0] == pytest.approx(dfx, rel=1e-6)
        assert f.d[k, 1] == pytest.approx(dfy, rel=1e-6)


def test_interp_derivative():
    xp = np.array([0.0, 1.0, 3.0])
    fp = np.array([1.0, 3.0, 2.0])
    x = CV.var(np.array([0.5, 2.0, 4.0]), 1, 0)
    y = interp(x, xp, fp)
    assert np.allclose(y.v, [2.0, 2.5, 1.5])
    assert np.allclose(y.d[:, 0], [2.0, -0.5, -0.5])


def _small_spec():
    spec = BlackOilModelSpec()
    spec.grid = GridSpec(nx=3, ny=2, nz=2, dz=[5, 7], porosity=[0.2, 0.25], kx=[100, 300], ky=[100, 300],
                         kz=[10, 30], ntg=[1, 0.9], dip_x_deg=3.0)
    spec.relperm.pc_ow_max = 0.5
    spec.relperm.pc_go_max = 0.2
    spec.wells = [WellSpec(name="P", kind="producer", i=2, j=1, control="ORAT", target_rate=50, bhp_limit=50),
                  WellSpec(name="I", kind="injector", i=0, j=0, control="RATE", target_rate=80, bhp_limit=500)]
    return spec


@pytest.mark.parametrize("saturated", [False, True])
def test_jacobian_matches_finite_differences(saturated):
    spec = _small_spec()
    m = BlackOilModel(spec)
    st = m.initial_state()
    rng = np.random.default_rng(3)
    st.sw = st.sw + rng.uniform(0.05, 0.3, st.sw.size)
    # move away from hydrostatic equilibrium so no phase potential sits exactly at an upwind switch
    st.p = st.p + rng.uniform(-8.0, 8.0, st.p.size)
    if saturated:
        st.p = st.p - 90.0
        st.sat[:] = True
        st.x = rng.uniform(0.05, 0.2, st.x.size)
        for w_i, w in enumerate(m.wells):
            st.bhp[w_i] = st.p[w.cells].min() - 15 if not w.is_injector else st.p[w.cells].max() + 15
    else:
        st.bhp[0] = st.p.min() - 20
        st.bhp[1] = st.p.max() + 20
    acc = m.accumulation(m.props(st, ad=False))
    st_old = st.copy()
    st_old.p = st_old.p + 3.0
    acc = m.accumulation(m.props(st_old, ad=False))
    R0, J, _, _ = m.assemble(st, acc, 2.0, 1.0)
    J = J.toarray()
    n = m.n
    for col in range(J.shape[1]):
        h = 1e-6
        s1, s2 = st.copy(), st.copy()
        if col < NV * n:
            c, k = divmod(col, NV)
            arr1 = (s1.p, s1.sw, s1.x)[k]
            arr2 = (s2.p, s2.sw, s2.x)[k]
            h = 1e-5 * max(1.0, abs(arr1[c]))
            arr1[c] += h
            arr2[c] -= h
        else:
            s1.bhp[col - NV * n] += h
            s2.bhp[col - NV * n] -= h
        R1, _, _, _ = m.assemble(s1, acc, 2.0, 1.0, want_jac=False)
        R2, _, _, _ = m.assemble(s2, acc, 2.0, 1.0, want_jac=False)
        fd = (R1 - R2) / (2 * h)
        scale = np.maximum(np.abs(fd), 1e-6 * np.abs(R0).max() + 1e-9)
        assert np.all(np.abs(J[:, col] - fd) / scale < 2e-4), f"column {col}"


def test_property_csv_roundtrip():
    nx, ny, nz = 3, 2, 2
    rows = ["I,J,K,PORO,PERMX"]
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                rows.append(f"{i+1},{j+1},{k+1},{0.1 + 0.01 * i},{100 + 10 * k}")
    ov = read_property_csv("\n".join(rows), nx, ny, nz)
    g = Grid(GridSpec(nx=nx, ny=ny, nz=nz, dz=[5], porosity=[0.2], kx=[1], ky=[1], kz=[1], ntg=[1], overrides=ov))
    assert g.poro_all[1] == pytest.approx(0.11)
    assert g.kx_all[-1] == pytest.approx(110.0)


def test_inactive_cells_and_faults():
    from grid import BoxSpec, FaultSpec
    g = Grid(GridSpec(nx=4, ny=4, nz=1, dz=[5], porosity=[0.2], kx=[100], ky=[100], kz=[10], ntg=[1],
                      inactive=[BoxSpec(0, 1, 0, 1, 0, 0)]))
    assert g.n == 12
    assert np.all(g.active_all.reshape(4, 4)[:2, :2] == 0)


def test_scenario_roundtrip(tmp_path):
    for name, spec in preset_scenarios().items():
        p = tmp_path / "s.json"
        save_scenario(spec, p)
        spec2 = load_scenario(p)
        assert json.dumps(spec.to_dict(), sort_keys=True) == json.dumps(spec2.to_dict(), sort_keys=True)
