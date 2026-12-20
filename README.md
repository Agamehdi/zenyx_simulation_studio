# ResSim 3D — interactive 3D reservoir simulator

> **Qısa xülasə (AZ).** ResSim 3D Python və Streamlit üzərində qurulmuş 3D rezervuar simulyatorudur.
> İki mühərriki var. Birincisi tam implisit black-oil mühərrikidir (Newton–Raphson, analitik Yakobian, CPR-AMG xətti həlledici).
> İkincisi Peng–Robinson EOS-lu kompozisiya mühərrikidir (flash, faza diaqramı, CCE, CO₂ vurulması).
> Tətbiqdə 10 tab var: 3D model qurucusu, quyular, PVT/EOS alətləri, simulyasiya idarəsi, 3D zaman oynatması,
> proqnoz qrafikləri, 6 ssenarinin müqayisəsi və 10 avtomatik validasiya testi.
> Başlatmaq üçün: `pip install -r requirements.txt`, sonra `streamlit run app.py`.

---

## 1. Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # optional
pip install -r requirements.txt
streamlit run app.py                                   # opens http://localhost:8501
python -m pytest -q tests/                             # 17 tests, ~8 s
```

Typical first session:

1. In the sidebar, pick a preset such as **Base Case — 3D waterflood 20×20×5**.
2. Go to **Simulation Controls** and press **Initialize**, then **Validate**, then **Run**.
3. While it runs, the live progress panel shows simulated time, Δt, Newton iterations, average pressure and rates. **Stop** ends the run cleanly at the current step.
4. Open **3D Playback** and press ▶ to animate saturations and pressure through time.
5. Open **Forecast** for rates, cumulatives, water cut, GOR, pressure, recovery factor and per-well results, with CSV and HDF5 export.
6. Open **Scenario Comparison** and run the waterflood study (Scenario A depletion vs Scenario B injection) and the 6-scenario set.
7. Open **Validation** and press **Run validation suite**.

Every input is editable in the UI. Scenarios save and load as JSON, from the sidebar or the Controls tab. Ready-made inputs are in `examples/`.

## 2. What is in the app

| Tab | Contents |
|---|---|
| **Dashboard** | KPIs (OOIP, recovery, water cut, average pressure, cumulative oil), 3D view of the latest state, field rate summary |
| **3D Reservoir Model** | Grid (NX/NY/NZ, cell sizes, dip), per-layer table (thickness, φ, kx/ky/kz, NTG, initial Sw), Gaussian-random-field heterogeneity, faults with transmissibility multipliers, inactive boxes, CSV import of cell properties. 3D view with layer, I/J slice and threshold filters, plus a cell inspector, layer maps, a true-depth cross-section and property histograms |
| **Rock & Fluid Properties** | Corey relative permeability (oil–water, gas–oil), capillary pressure, three-phase oil (Stone II or Baker) ternary map, fractional flow with Welge tangent, initialisation summary |
| **PVT & EOS** | Black-oil correlations (Standing, Beggs–Robinson, Dranchuk–Abou-Kassem, Lee) or a user PVT table, with consistency check. Compositional EOS toolbox (Peng–Robinson): phase envelope with liquid-volume contours, flash calculator, constant-composition expansion, BIP matrix. Works on the model fluid or on a standalone fluid |
| **Well Configuration** | Click a cell on the layer map to place a well. Well table (type, location, perforated layers, control, targets, limits, skin, radius, open/close days). Peaceman well index table and 3D well view |
| **Simulation Controls** | Initialize · Validate · Run · Stop · Reset · Save · Load. Solver settings (Δt limits, tolerances, Newton limit, report steps, linear solver). Live progress and post-run diagnostics |
| **3D Playback** | Time slider and Plotly frame animation of So, Sw, Sg, p, Rs (or CO₂ fraction and overall composition in compositional runs). Fixed or per-time colour range, change since day 0, map and cross-section at the same time |
| **Forecast** | Field production, injection and voidage replacement, per-well performance, numerical quality (material balance, Newton iterations, Δt, linear iterations), CSV and HDF5 export |
| **Scenario Comparison** | Waterflood study (A depletion vs B injection) with incremental oil, side-by-side 3D and a difference map. Six-scenario set (Base, Increased Water Injection, Additional Injector, Reduced Producer BHP, Gas Injection, Different Permeability Distribution) plus any saved runs |
| **Validation** | The ten automated checks below, each with a pass/fail card, metric, criterion and plot |

Colour conventions used everywhere: oil green, water blue, gas red, producers dark green, injectors cyan.

## 3. Physics and numerics

### Black-oil engine (`black_oil.py`)

- **Discretisation.** Cell-centred finite volumes on a Cartesian grid with dip, two-point flux approximation (harmonic transmissibilities, NTG-scaled areas, fault multipliers) and phase-wise upstream weighting with gravity and capillary pressure. Units are metric: bar, m, m³, day, cP, mD.
- **Unknowns.** p, Sw and a switching variable X per cell: X = Sg in saturated cells and X = Rs in undersaturated cells. Variable switching happens when gas appears or disappears. One bottom-hole-pressure unknown per open well.
- **Time integration.** Fully implicit backward Euler. Newton–Raphson uses an **analytic Jacobian** built with a small forward-mode automatic differentiation layer (`ad.py`). It is checked against finite differences in `tests/test_components.py`.
- **Convergence.** Newton stops on three criteria together: the CNV (max normalised residual), global material balance per phase, and the well-equation residual. Appleyard saturation chopping and pressure damping keep updates stable. Δt adapts from target changes (ΔS, Δp) and from the iteration count. A failed step is cut and retried, and the run stops with an explicit message below Δt_min. Results are never fabricated.
- **Linear solver (`solver.py`).** SuperLU (COLAMD) for small systems. Above 2,500 unknowns, GMRES with a two-stage **CPR** preconditioner:
  - the system is left-scaled by its inverse cell block diagonal (true-IMPES decoupling);
  - the pressure stage uses Ruge–Stüben AMG (pyamg);
  - the second stage is block Jacobi.
  Typical cost is 12–30 GMRES iterations per Newton step. If the iterative solve fails, it falls back to the direct solver.
- **PVT (`pvt.py`).** Standing Rs and Bo, Beggs–Robinson viscosity, DAK gas Z-factor, Lee gas viscosity, and constant-compressibility water. Undersaturated oil is extended from pb(Rs). The Bo slope is limited so that total compressibility stays positive (consistency is checked in v05).
- **Relative permeability.** Corey two-phase curves, Stone II or Baker three-phase oil, and power-law capillary pressure.
- **Wells (`wells.py`).** Peaceman well index (anisotropic r₀, skin), multi-layer completions and a hydrostatic wellbore head from mixture density.
  - Producer controls: ORAT, LRAT, WRAT, GRAT and BHP.
  - Injector controls: water or gas RATE, and BHP.
  - A well switches automatically to its BHP limit when the target is unreachable, and back to rate when the target is achievable again. Control events are logged.
- **Initialisation.** Hydrostatic equilibrium from a datum pressure. Initial water and gas saturations are set per layer.

### Compositional engine (`compositional.py`)

The compositional engine is a **separate engine**. It is not coupled into the black-oil Newton loop.

- **EOS.** Peng–Robinson with Peneloux volume shift and binary interaction parameters. It ships a database of 10 components (CO₂, N₂, C1, C2, C3, iC4, nC4, C5, C6, C7+).
- **Phase behaviour.**
  - Michelsen stability test, then successive-substitution flash with a safeguarded Rachford–Rice solve.
  - Single-phase labelling by the Li pseudo-critical temperature.
  - Lohrenz–Bray–Clark viscosity.
  - Saturation-pressure search, phase envelope (grid scan with the boundary refined by bisection), CCE, and separator flash to standard conditions.
- **Flow.** Volume-balance IMPEC formulation:
  - implicit pressure using partial molar volumes from batched flash perturbations;
  - explicit component transport with a CFL-limited Δt;
  - an immiscible water phase.
  Component mass is conserved to machine precision (v10).
- **Wells.** Producers run on BHP control. Injectors take a rate with a BHP limit, and the injected composition is user-defined (CO₂ by default).

### Validation suite (`validation.py`): current results

| # | Check | Result | Criterion |
|---|---|---|---|
| v01 | Single-cell material balance | max \|Δp\| = 4.6e-7 bar | < 1e-3 bar, MB < 1e-6 |
| v02 | Single-phase pressure diffusion vs line-source solution | L2 error 0.23 % | < 3 % |
| v03 | Buckley–Leverett vs analytical (Welge) | mean \|ΔSw\| 0.010, front error 2.5 % | < 0.03 and < 5 % |
| v04 | Three-phase saturation closure | 3.7e-8 | < 1e-6 |
| v05 | Black-oil PVT consistency | min margin 2.65e-4 1/bar > 0 | positive everywhere |
| v06 | PR EOS flash: vapour pressure vs NIST, fugacity equality, Euler | 0.28 %, 8e-8, 9.5e-7 | < 2 %, < 1e-5, < 1e-4 |
| v07 | Peaceman well index | r₀/Δx = 0.1980 | within 1 % of 0.198 |
| v08 | TPFA transmissibility and faults | exact | exact |
| v09 | Time-step convergence | observed order 1.11 | 0.6–1.4 (backward Euler = 1) |
| v10 | Mass conservation | black-oil 6.3e-7, compositional 5e-16 | < 1e-6, < 1e-10 |

All ten pass. The whole suite runs in about 7 s.

### Measured performance

Measured on a 4-vCPU Intel Xeon at 2.3 GHz with Python 3.13, single thread, full runs of the shipped presets:

| Model | Active cells | Simulated | Steps | Newton its | Wall time |
|---|---|---|---|---|---|
| Quick waterflood 10×10×3 | 300 | 730 d | 47 | 129 | 1.0 s |
| Depletion below bubble point 10×10×3 | 300 | 730 d | 41 | 99 | 0.8 s |
| Base Case 20×20×5 (fault, dip, heterogeneity) | 2,000 | 1,095 d | 69 | 185 | 19 s |
| Base Case with channelised CSV properties | 2,000 | 730 d | 51 | 123 | 7 s |
| Large model 30×30×10 | 9,000 | 1,095 d | 96 | 284 | 117 s |
| CO₂ injection, compositional 10×10×3 | 300 | 365 d | 63 | IMPEC | 28 s |

No run needed a time-step cut. The black-oil cumulative material-balance error stays below 1e-6 in every case.

## 4. Files

```
app.py              Streamlit application (10 tabs, background run thread, live progress)
grid.py             Grid, geometry, heterogeneity, faults, inactive cells, TPFA connections, CSV import
ad.py               Forward-mode automatic differentiation for the analytic Jacobian
pvt.py              Black-oil PVT correlations/tables, relative permeability, Buckley–Leverett helper
black_oil.py        Fully implicit black-oil model, Newton loop, results container, input validation
compositional.py    Peng–Robinson EOS, stability, flash, envelopes, CCE, IMPEC compositional simulator
wells.py            Well specs, Peaceman index, controls
solver.py           Solver settings, run control, linear solvers (direct and CPR-AMG), time-step logic
visualization.py    All Plotly figures (3D mesh, maps, sections, panels, envelopes, validation plots)
validation.py       The ten validation checks
scenarios.py        Presets, comparison variants, JSON save/load, HDF5 export
ui_helpers.py       Styling, KPI cards, bound widgets, background job helper
examples/           Scenario JSON files for every preset + heterogeneous_properties_20x20x5.csv
tests/              pytest: component tests (AD, Jacobian vs FD, CSV, JSON) + all validation checks
gallery/            Images rendered from real runs of the shipped presets
```

### Property CSV format

Either give the columns `I,J,K` (1-based) plus any of `PORO, PERMX, PERMY, PERMZ, NTG`, or give one row per cell in natural order (I fastest, then J, then K) without index columns. `examples/heterogeneous_properties_20x20x5.csv` describes a sinuous high-permeability channel in each layer. Import it in **3D Reservoir Model → Import property distribution (CSV)**.

## 5. Limitations (honest list)

- Grids are Cartesian with dip. There is no corner-point geometry, local refinement or non-neighbour connections apart from fault multipliers.
- Wells are vertical, with a selectable perforated layer range.
- Black-oil has no vaporised oil (Rv = 0), so it is not suitable for gas condensates. Use the compositional engine for those.
- The model is isothermal and has no hysteresis, geomechanics or dual porosity.
- The compositional simulator is IMPEC with explicit transport. It is designed for 10×10×3 to 20×20×5 studies. Larger grids work but are slow, because Δt follows the CFL limit. Its producers run on BHP control.
- It is pure Python with vectorised NumPy and SciPy. Expect the timings above, which are much slower than compiled commercial simulators on large models.
