<div align="center">

# Pellet Model

**Transient 1D model of a porous catalyst pellet with coupled heat and mass transport, solved as a DAE with CasADi**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![CasADi](https://img.shields.io/badge/CasADi-3.6%2B-1f6feb)](https://web.casadi.org/)
[![Solver](https://img.shields.io/badge/solver-IDAS%20(SUNDIALS)-6e7781)](https://computing.llnl.gov/projects/sundials/idas)

[Overview](#overview) • [Getting started](#getting-started) • [Usage](#usage) • [Configuration](#configuration) • [Extending the model](#extending-the-model) • [Testing](#testing) • [About](#about-this-project) • [License](#license)

</div>

This project simulates a single catalyst particle (slab, cylinder or sphere) exposed to a gas stream whose temperature and composition may change over time. It resolves the radial temperature, total concentration and composition profiles inside the pellet, including multicomponent pore diffusion, film transfer to the surrounding fluid and reaction heat. The default setup is a **fictitious reversible reaction**, A + 2 B ⇌ C + D with the inert component E, with a generic Langmuir–Hinshelwood–Hougen–Watson (LHHW) rate law.

> [!IMPORTANT]
> This is a work sample based on my Master's thesis. **All substance, reaction and particle data are fictitious**, and the code may not be used academically or commercially without my consent. See [About this project](#about-this-project), [Disclaimer](#disclaimer) and [License](#license).

## Overview

The pellet is discretized with a finite volume scheme along the dimensionless radius. Cell balances become ODEs, while the pellet surface and the bulk fluid are added as algebraic nodes. The resulting semi-explicit DAE is built symbolically with CasADi and integrated with IDAS.

**Features**

- **Three diffusion models**: Dusty Gas Model (`DGM`), Binary Friction Model (`BFM`) and Wilke–Bosanquet (`WB`, Fickian, equimolar)
- **Three particle shapes**: slab (`n = 0`), cylinder (`n = 1`), sphere (`n = 2`), each with its own film transfer correlation
- **Dynamic boundary conditions**: steady, sine wave, smooth step, square wave or a series of steps for temperature and composition
- **Isothermal or non-isothermal** operation
- **Ideal gas mixture properties** from literature correlations: Shomate, Wilke, Mason–Saxena, Fuller
- **Pluggable components and reactions**: add a species or a rate law without touching the solver code
- **Regression test** that guards the model equations against unintended changes

### How it fits together

```mermaid
flowchart LR
    M[Masterscript.py] --> P[Parameters<br/><i>settings</i>]
    P --> I[Integrator<br/><i>casadi.integrator / IDAS</i>]
    I -->|creates| PM[PelletModel<br/><i>DAE system</i>]
    PM --> MX[Mixture<br/><i>gas properties</i>]
    PM --> K[Kinetics<br/><i>reaction sources</i>]
    PM --> T[Diffusion model<br/><i>DGM · BFM · WB</i>]
    PM --> F[FilmTransfer<br/><i>Nu / Sh correlations</i>]
    PM --> B[FluidBoundary<br/><i>fluid state over time</i>]
    PM --> S[SpatialDiscretization<br/><i>finite volumes</i>]
```

Each cell carries balances for:

| Quantity | Solved for | Notes |
| --- | --- | --- |
| Temperature `T` | unless `isothermal = True` | Effective conductivity `lambda_eff`, reaction heat, solid and gas heat capacity |
| Total concentration `c_t` | `DGM`, `BFM` | For `WB`, `c_t` follows from the composition at constant pressure |
| Molar fractions `x_0 … x_{n-2}` | always | The last component closes `Σ xᵢ = 1` at every node |

## Getting started

### Prerequisites

- Python 3.10 or newer (the code uses `match` statements)
- [CasADi](https://web.casadi.org/) 3.6 or newer, [NumPy](https://numpy.org/), [SciPy](https://scipy.org/) and [xarray](https://xarray.dev/)

### Installation

Create the conda environment shipped with the project:

```bash
conda env create -f environment.yml
conda activate 1Dpellet
```

The environment file lists only the packages the model needs and is not tied to an operating system. Without conda, install them with pip:

```bash
pip install "casadi>=3.6" numpy scipy xarray
```

## Usage

Run the example case from the project folder:

```bash
python Masterscript.py
```

A simulation is set up by changing the attributes of a `Parameters` object and handing it to the `Integrator`:

```python
from parameters import Parameters
from integrator import Integrator

params = Parameters()
params.components = ["A", "B", "C", "D", "E"]
params.BC['x_0_i'] = [0.25, 0.55, 0.05, 0.05]   # all fractions but the last (E = 0.1)
params.diff_model = 'BFM'
params.fluid['boundary'] = 'square wave'
params.time['t_max'] = 20

res = Integrator(params).integrate()   # xarray Dataset
T_final = res.T.isel(t=-1)
```

> [!IMPORTANT]
> `BC['x_0_i']` lists the molar fractions of **all components except the last one**, which is computed as `1 - Σ xᵢ`. A wrong length raises a `ValueError`.

### Reading the results

`Integrator.integrate()` returns an [xarray](https://docs.xarray.dev/) `Dataset` with named dimensions:

| Dimension / coordinate | Content |
| --- | --- |
| `t` | Output times [s]: every `dt_save` from `t_0` on, and `t_max` |
| `xi` | Dimensionless radius of the cell centroids, and `1.0` for the pellet surface |
| `r` | Radius [m] along `xi` |
| `location` | `'cell'` or `'surface'` along `xi` |
| `component` | Component names |

| Variable | Dimensions | Unit |
| --- | --- | --- |
| `T`, `c_t` | `t, xi` | K, mol/m³ |
| `x` | `t, component, xi` | – |
| `T_fluid`, `c_t_fluid` | `t` | K, mol/m³ |
| `x_fluid` | `t, component` | – |

`T` and `c_t` are always present, also if they are not solved for (`isothermal`: `T = T_0`; `WB`: `c_t` from the composition); their `note` attribute says so. The settings of the case are stored as JSON text in `res.attrs['settings']` (`results.settings(res)` returns them as a dict).

```python
res.T.isel(t=-1)                          # temperature profile at the last output time
res.x.sel(component='C', xi=1)            # fraction of C at the surface over time
res.x.sel(component='A').plot()           # t-xi map (needs matplotlib)
res.T.sel(t=0.15, method='nearest')       # profile at the saved time closest to 0.15 s
```

The results are mapped back onto the nodes by `PelletModel.node_states()`, a CasADi Function built from the same symbols as the DAE system, so the sorting needs no index bookkeeping. The raw CasADi results (`xf`, `zf`, flat vectors with one column per output time) remain available as `integrator.raw`.

> [!TIP]
> `PelletModel(params)` exposes the submodels for post-processing, e.g. `PelletModel(params).mixture.eta_fl(T, x_i)` evaluates the gas viscosity, and `params.settings()` returns all settings as a JSON-compatible dict for documenting a case.

## Configuration

All defaults live in [`parameters.py`](parameters.py). Every `Parameters` object gets its own copy, so changing one instance never affects another (useful for parameter studies).

| Attribute    | Content                                                                                                                                              |
| ------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| `BC`         | Base fluid temperature `T_0` [K], molar fractions `x_0_i` [-], pressure `p_0` [bar]                                                                  |
| `components` | Simulated species, see [`componentdata.py`](componentdata.py). Available: `A`, `B`, `C`, `D`, `E` (fictitious)                                       |
| `reactions`  | Active reactions, see [`reactions.py`](reactions.py). Species in no reaction are inert                                                               |
| `isothermal` | `True` fixes `T = T_0` everywhere                                                                                                                    |
| `particle`   | Radius `r_max`, shape factor `n`, pore diameter `d_pore`, porosity `epsilon`, tortuosity `tau_sq`, solid `cp_s` / `rho_s`, conductivity `lambda_eff` |
| `diff_model` | `'DGM'`, `'BFM'` or `'WB'`                                                                                                                           |
| `fluid`      | Gas velocity and the boundary condition (see below)                                                                                                  |
| `time`       | Start `t_0` and end `t_max` of the simulation, interval `dt_save` at which results are saved (see below)                                             |
| `numerics`   | Number of radial cells `r_steps`, solver and its options, steepness `Heavyside-K` of smoothed steps                                                  |

### Output times

Results are always saved over time: at `t_0`, then every `time['dt_save']` seconds, and at `t_max`. If `dt_save` does not divide the simulated time, only the last interval is shorter, e.g. 0, 0.3, 0.6, 0.9, 1 s for `dt_save = 0.3`. The solver chooses its own internal steps, so `dt_save` affects neither the accuracy nor, noticeably, the run time.

```python
params.time.update(t_max=10, dt_save=0.02)
```

> [!NOTE]
> For `wave` and `square wave`, a warning is issued if fewer than 20 results are saved per period, since the oscillation may then look distorted or even constant. The highest frequency of temperature and composition counts. The steep edges of a `square wave` are much shorter than a typical `dt_save` and are not resolved in the saved results.

> [!IMPORTANT]
> `dt_save` replaces the former settings `animation` and `fps`, which now raise a `TypeError`.

### Fluid boundary conditions

Set `fluid['boundary']` to one of the following. Composition changes act on the first two components, which move in opposite directions.

| Boundary | Behaviour | Parameters used |
| --- | --- | --- |
| `steady` | Constant fluid state | – |
| `wave` | Sine oscillation | `T_amp`, `x_amp`, `T_freq`, `x_freq` |
| `square wave` | Smoothed square oscillation | `T_amp`, `x_amp`, `T_freq`, `x_freq` |
| `smooth step` | Single step at time `T_freq` / `x_freq` | `T_amp`, `x_amp`, `T_freq`, `x_freq` |
| `steps` | Sequence of `(amplitude, start time)` steps | `T_steps`, `x_steps` |

## Extending the model

### Adding a component

Add an entry to `COMPONENTS` in [`componentdata.py`](componentdata.py) with its molar mass, Fuller diffusion volume and the coefficients for viscosity, thermal conductivity and the Shomate equation (`linear_cp` generates the latter from a linear heat capacity and the enthalpy of formation). It can then be listed in `params.components`.

### Adding a reaction

Write a rate law `rate(T, p, parameters)` returning the rate in mol/(kg_cat·s), with `p` the partial pressures in bar by component name, and wrap it in a `Reaction`:

```python
from kinetics import Reaction

def isomerization_rate(T, p, k):
    return k['k'] * p['A']

ISOMERIZATION = Reaction(
    name='Isomerization A -> F',
    stoichiometry={'A': -1, 'F': 1},
    rate=isomerization_rate,
    parameters={'k': 1e-4},
)
```

Every species in the stoichiometry must be part of `params.components` (here `F` would first need an entry in `componentdata.py`). Reaction enthalpies are derived from the Shomate data automatically. The molar masses have to conserve mass, and for reversible reactions the equilibrium constant has to match the reaction enthalpy; neither is checked by the code.

### Adding a boundary condition

Add a case to `make_signal` in [`boundary.py`](boundary.py) that returns a `Signal`: the deviation from the base value as a function of time and, if it oscillates, its frequency, which is used to check `dt_save`.

## Testing

A golden-master regression test evaluates the DAE residuals for 45 configurations (all diffusion models, boundaries, shapes, isothermal and non-isothermal, 4 and 5 components) and runs short integrations:

```bash
python -m unittest discover tests
```

The same command also tests the sorting of the results, the output times and the `dt_save` warning.

> [!WARNING]
> After a **deliberate** change of the model equations, record new reference values. Do this only when the change in results is intended:
>
> ```bash
> python tests/test_regression.py --record
> ```

## Project structure

```
├── Masterscript.py           # Example simulation case
├── parameters.py             # Default settings of a simulation
├── pellet.py                 # Pellet model: DAE assembly (PelletModel)
├── integrator.py             # CasADi integrator wrapper
├── results.py                # Sorting of the results into an xarray Dataset
├── spatialdiscretization.py  # Finite volume grid, gradients, divergence
├── transport.py              # Pore structure and diffusion models (WB, DGM, BFM)
├── boundary.py               # Fluid temperature and composition over time
├── film.py                   # Film heat and mass transfer correlations
├── mixture.py                # Ideal gas mixture properties
├── kinetics.py               # Reaction type and source terms
├── reactions.py              # Available reactions (fictitious LHHW reaction)
├── componentdata.py          # Physical data of the components (fictitious)
├── environment.yml           # Conda environment
├── LICENSE                   # Terms of use and disclaimer
└── tests/                    # Regression test with reference values, tests of result sorting and output times
```

## About this project

I, Reinhold Burchardt, originally developed this model for my Master's thesis and have modified it since. The thesis model was my own independent work. Later refactoring, bug fixes and tests were done with AI assistance; I reviewed them and take responsibility for the result.

The repository is published solely as a work sample, for example for potential employers. It is a private project, not an official publication of a university, and it is not endorsed by any of the cited authors.

### Fictitious data

This version contains **no real substance, catalyst or kinetic data**. All values below were invented for this repository. They only have a plausible order of magnitude and are consistent with each other, so results of this version are not comparable with the thesis or with literature.

| Data | In this version | Used in the original thesis model (not contained here) |
| --- | --- | --- |
| Viscosity, thermal conductivity | Fictitious | Kleiber & Joh, VDI-Wärmeatlas (2013), chapter D3 |
| Heat capacity, enthalpy of formation | Fictitious | Chase (1998), NIST-JANAF tables, via the NIST Chemistry WebBook |
| Diffusion volumes | Fictitious | Fuller et al. (1966) |
| Rate law and its constants | Fictitious, generic LHHW type | CO₂ methanation, Koschany et al. (2016) |
| Particle properties, operating conditions | Fictitious | Other values |

The equations and correlations of the model are real and cited under [References](#references).

## Disclaimer

> [!CAUTION]
> The model may contain errors, contains fictitious data and must not be used for the design, operation or safety assessment of equipment or processes.

The software is provided free of charge and "as is", without warranty of any kind. Any use is at your own risk. To the extent permitted by law, I accept no liability for damages arising from the software, its use or its results. Liability for intent, gross negligence, injury to life, body or health, and any other liability that cannot be excluded by law remains unaffected. The full text is in [`LICENSE`](LICENSE).

## License

**All rights reserved, this is not open source software.** You may view the code and run an unmodified copy to evaluate my work. Any other use, in particular academic or commercial use, modification or redistribution, requires my prior written consent. See [`LICENSE`](LICENSE).

## References

**Equations and correlations used in the model**

- Dusty gas model: Mason, E. A., Malinauskas, A. P., Evans, R. B. (1967). Flow and Diffusion of Gases in Porous Media. *The Journal of Chemical Physics* 46, 3199–3216. [doi:10.1063/1.1841191](https://doi.org/10.1063/1.1841191)
- Binary friction model: Kerkhof, P. J. A. M. (1996). A modified Maxwell-Stefan model for transport through inert membranes: the binary friction model. *The Chemical Engineering Journal and the Biochemical Engineering Journal* 64, 319–343. [doi:10.1016/S0923-0467(96)03134-X](https://doi.org/10.1016/S0923-0467(96)03134-X)
- Fractional viscous contributions in the binary friction model: Donaubauer, P. J., Hinrichsen, O. (2018). A Monte-Carlo-based sensitivity analysis of multicomponent diffusion in porous catalysts. *Chemical Engineering Science* 185, 282–291. [doi:10.1016/j.ces.2018.03.048](https://doi.org/10.1016/j.ces.2018.03.048)
- Mixture-averaged diffusion coefficients: Fairbanks, D. F., Wilke, C. R. (1950). Diffusion Coefficients in Multicomponent Gas Mixtures. *Industrial & Engineering Chemistry* 42, 471–475. [doi:10.1021/ie50483a022](https://doi.org/10.1021/ie50483a022)
- Binary diffusion coefficients: Fuller, E. N., Schettler, P. D., Giddings, J. C. (1966). New method for prediction of binary gas-phase diffusion coefficients. *Industrial & Engineering Chemistry* 58, 18–27. [doi:10.1021/ie50677a007](https://doi.org/10.1021/ie50677a007)
- Viscosity of gas mixtures: Wilke, C. R. (1950). A Viscosity Equation for Gas Mixtures. *The Journal of Chemical Physics* 18, 517–519. [doi:10.1063/1.1747673](https://doi.org/10.1063/1.1747673)
- Thermal conductivity of gas mixtures: Mason, E. A., Saxena, S. C. (1958). Approximate Formula for the Thermal Conductivity of Gas Mixtures. *The Physics of Fluids* 1, 361–369. [doi:10.1063/1.1724352](https://doi.org/10.1063/1.1724352)
- Shomate equation: Linstrom, P. J., Mallard, W. G. (eds.). NIST Chemistry WebBook, NIST Standard Reference Database Number 69. [doi:10.18434/T4D303](https://doi.org/10.18434/T4D303)
- Film transfer, slab and cylinder: Gnielinski, V. (2013). Chapters G4 and G6 in: VDI-Wärmeatlas, 11th edition, Springer Vieweg. [doi:10.1007/978-3-642-19981-3_45](https://doi.org/10.1007/978-3-642-19981-3_45), [doi:10.1007/978-3-642-19981-3_47](https://doi.org/10.1007/978-3-642-19981-3_47)
- Film transfer, sphere: Ranz, W., Marshall, W. (1952). Evaporation from Drops. *Chemical Engineering Progress* 48, 141–146.

**Data sources of the original thesis model, not contained here**

- Koschany, F., Schlereth, D., Hinrichsen, O. (2016). On the kinetics of the methanation of carbon dioxide on coprecipitated NiAl(O)x. *Applied Catalysis B: Environmental* 181, 504–516. [doi:10.1016/j.apcatb.2015.07.026](https://doi.org/10.1016/j.apcatb.2015.07.026)
- Kleiber, M., Joh, R. (2013). Chapter D3 in: VDI-Wärmeatlas, 11th edition, Springer Vieweg. [doi:10.1007/978-3-642-19981-3_20](https://doi.org/10.1007/978-3-642-19981-3_20)
- Chase, M. W. (1998). NIST-JANAF Thermochemical Tables, Fourth Edition. *Journal of Physical and Chemical Reference Data*, Monograph 9.

**Software**

- Andersson, J. A. E., Gillis, J., Horn, G., Rawlings, J. B., Diehl, M. (2019). CasADi: a software framework for nonlinear optimization and optimal control. *Mathematical Programming Computation* 11, 1–36. [doi:10.1007/s12532-018-0139-4](https://doi.org/10.1007/s12532-018-0139-4)
