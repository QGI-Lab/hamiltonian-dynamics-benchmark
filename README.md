# Hamiltonian Dynamics Benchmark

A benchmark of symplectic integrators for learned Hamiltonian systems. It focuses on integrators that handle *non-separable* Hamiltonians (extended-phase-space methods and implicit symplectic Runge–Kutta methods), and tests them on trajectories rolled out from trained neural models (HNN / GeoHNN), against the true dynamics and standard baselines such as RK4.


## Repository Layout

```
.
├── src/                    # Reusable library code
│   ├── integrators/        # Symplectic integrators under study (the core of the benchmark)
│   ├── datasets/           # Physical systems, reference integrators, data generation
│   ├── models/             # Neural models (MLP, HNN variants, GeoHNN, ROGeoHNN)
│   └── evaluation/         # Error and energy metrics
├── scripts/                # Scripts for data generation
├── notebooks/              # Experiments and analysis
└── outputs/run/            # Cached checkpoints, tables, figures and data from the benchmark run
```

## Source Code

The library code lives in `src/` and is split into four packages.

### Integrators

Located in `src/integrators/`. Integrators for general (non-separable) Hamiltonians, all exposed through the `INTEGRATORS` registry in `__init__.py`.

| File | Contents |
|---|---|
| explicit_extended_space.py | Explicit extended-phase-space methods: Pihajoki and Tao |
| semiexplicit_extended_space.py | Semi-explicit Jayawardana–Ohsawa method (order 2, and order 4 via Suzuki composition) |
| symplectic_rk.py | Implicit symplectic Runge–Kutta: implicit midpoint, Gauss–Legendre (GL2, GL3) and Yoshida/Suzuki compositions of the midpoint rule |
| model_field.py | Bridge from a trained torch model to a NumPy vector field `f(t, y)`, plus `rollout()` to integrate a model with any integrator |

### Datasets

Located in `src/datasets/`.

- `base.py`: `DynamicalSystem` abstract class.
- `systems/low_dim/`: pendulum (simple, double, spherical), mass–spring, coupled oscillators, Hénon–Heiles, FPUT, Kepler, charged particle in a magnetic trap, a non-separable 1D system, and N-body systems (with `presets.py` for Sun–Earth, Sun–Earth–Jupiter, binary star and Lagrange triangle).
- `systems/high_dim/`: Lennard-Jones fluid.
- `integrators/`: reference integrators used to generate ground-truth data (implicit midpoint, Störmer–Verlet).
- `generate.py`: simulates trajectories and saves arrays plus JSON metadata.
- `plotting.py`: phase-space, energy and N-body visualization helpers.

### Models

Located in `src/models/`.

- `baselines.py`: MLP, HNN, DoubleHeadHNN, CholeskyHNN.
- `geohnn.py`: Geometric Hamiltonian Neural Network (GeoHNN) with SPD-manifold layers.
- `reduced_order.py`: reduced-order GeoHNN (ROGeoHNN).
- `api.py`: `predict_derivative`, a unified way to get `dx/dt` from any model.

### Evaluation

Located in `src/evaluation/`. `metrics.py` provides trajectory errors (absolute/relative in `q` and `p`), energy-conservation errors, autoencoder reconstruction and symplecticity errors.

## Data Generation

The script `scripts/generate_dataset.py` generates a dataset for any registered system.

```bash
python -m scripts.generate_dataset --list
python -m scripts.generate_dataset --system double_pendulum --n-traj 200 --steps 1000
python -m scripts.generate_dataset --system nbody_sun_earth_jupiter --tspan 0 4330 --steps 4330
```

## Notebooks

The experiments live in `notebooks/`.

| Path | Purpose |
|---|---|
| integrators/benchmark.ipynb | **Main benchmark.** Setup, models and training, evaluation protocol, and the main run of extended-phase-space and symplectic integrators on learned Hamiltonians |
| integrators/ext_common.py | Shared helpers and protocol constants used by the integrator notebooks |
| integrators/preliminary_experiments/ | Preliminary results: integrators on the *true* dynamics (extended phase space, symplectic RK) and a Gauss–Legendre vs Jayawardana–Ohsawa vs RK4 comparison |
| datasets/ | Visualization of the systems |
| base/ | Notebooks for the GeoHNN framework |

## Cached Outputs

Stored in `outputs/run/`. Cached artifacts from the benchmark run so results can be inspected without retraining: model checkpoints (`ckpt*/`), result tables (`tables/`), figures, and generated data.

## Getting Started

```bash
git clone https://github.com/QGI-Lab/hamiltonian-dynamics-benchmark.git
cd hamiltonian-dynamics-benchmark
pip install -r requirements.txt
```
