# wrf-cpp

A standalone **C++20 + OpenMP** rewrite of the **WRF-ARW** non-hydrostatic convective weather model focused on **300 × 300 km local convective rainstorm forecasting** (nested `9 km → 3 km`). It reads real WRF preprocessing files (`wrfinput_d01`, `wrfinput_d02`, `wrfbdy_d01`) directly and writes classic NetCDF-3 (`NC_64BIT_OFFSET`) `wrfout` files.

On the same CPU class (**AMD EPYC 7B12**, 4c/8t, 50 GiB RAM), `wrf_cpp` (`v5b_lto`) runs a full **24-hour real-data nested forecast in `18.57 min` (`77.53×` real-time)** — **`3.81×` faster** than Fortran WRF v4.8.1 (`70.84 min`) using **`19.7×` less RAM (`312.9 MiB` vs `6,150.3 MiB`)** and compiling **`66.7×` faster (`17.48 s` vs `19m 27s`)**.

---

## Headline Benchmark (24-Hour Real-Data Forecast)

Tested on the exact same Oklahoma convective case (`2026-07-15_00:00:00` → `2026-07-16_00:00:00`; `d01` 9 km: `99×99×44`, `dt=36 s`; `d02` 3 km: `102×102×44`, `dt=12 s`; `history_interval=60, 15 min`; zero NaN/Inf/CFL errors):

| Metric | Fortran WRF v4.8.1 (`-np 8`) | `wrf_cpp` `v5b_lto` (Xeon, 8t) | **`wrf_cpp` `v5b_lto` (EPYC, 8t)** | EPYC vs WRF *(same CPU)* |
| :--- | ---: | ---: | ---: | :--- |
| **CPU (4c/8t, 50 GiB)** | AMD EPYC 7B12 | Intel Xeon 2.20 GHz | **AMD EPYC 7B12** | **same CPU class** |
| **Compile time** | `19m 26.76s` | `~13–15 s` | **`17.48 s`** *(with LTO)* | **`66.7×` faster** |
| **Executable size** | `57.09 MB` | `0.64 MB` | **`0.64 MB`** | **`89.5×` smaller** |
| **24h Wall time** | `4,250.66 s` (`70.84 min`) | `2,189.00 s` (`36.48 min`) | **`1,114.46 s` (`18.57 min`)** | **`3.81×` faster** *(1h: `4.18×`)* |
| **Real-time speedup** | `20.33×` | `39.47×` | **`77.53×`** *(1h: `85.49×`)* | **`3.81×`** |
| **Throughput (`Mcell-steps/s`)** | `1.0189 M` | `1.9785 M` | **`3.8862 M`** *(1h: `4.286 M`)* | **`3.81×`** |
| **Peak RSS memory** | `6,150.3 MiB` | `313.0 MiB` | **`312.9 MiB`** | **`19.7×` less RAM** |
| **24h NetCDF output** | `6.74 GiB` | `1.68 GiB` | **`1.68 GiB`** (`14` fields) | **`4.0×` smaller** |

> **Scope note:** `wrf_cpp` uses a streamlined 6-component convective physics suite rather than WRF's full multi-thousand-line Thompson/RRTMG/MYNN/Noah stack, and writes the 14 requested history variables (`T2, U10, V10, W, T, QVAPOR, QCLOUD, QRAIN, QICE, QSNOW, QGRAUP, RAINC, RAINNC, PSFC` + `Times`). Builds preserve strict IEEE NaN/Inf semantics (no `-ffast-math`). See the full disclosure and `v0 → v5b_lto` progression in [benchmark/cpp-benchmark-report.md](benchmark/cpp-benchmark-report.md).

---

## Features & Architecture

- **Dynamics (`src/dynamics.cpp`):** WRF-ARW staggered Arakawa-C `RK3` solver, Klemp-Wilhelmson split-explicit acoustic sub-stepping with vertically implicit Thomas solver, `hybrid_opt=2` vertical coordinate, exact dry-`alt_d` EOS (`Rv/Rd`), Eq. (2.27) moist vertical momentum, 5th-order horizontal / 3rd-order vertical upwind advection with positive-definite scalar limiter and sliding-row fused flux evaluation, Coriolis, Smagorinsky 2D mixing, Rayleigh upper damping, and `w_damping`.
- **Physics (`src/physics.cpp`):** Fused OpenMP column-striped (`ColStrip` AVX2 SIMD) 6-component convective suite — 6-species bulk mixed-phase microphysics with sub-stepped sedimentation, two-stream diurnal SW/LW radiation, 4-layer implicit soil/surface model, K-profile PBL with implicit tridiagonal solver, scale-aware CAPE cumulus (`d01` only, off at 3 km), and surface diagnostics (`psfc, t2, u10, v10`).
- **Boundaries & Nesting (`src/boundary.cpp`):** WRF v4 `wrfbdy_d01` linear tendency interpolation with hybrid/THM uncoupling and 5-cell Davies relaxation, plus cached one-way `3:1` nesting (`d01 → d02`).
- **NetCDF I/O (`src/io_netcdf.cpp`):** Direct `libnetcdf` reader for `wrfinput_d01`, `wrfinput_d02`, and `wrfbdy_d01`; rotating `NC_64BIT_OFFSET` writer for `wrfout_d01`/`wrfout_d02`; OpenMP NaN/Inf safety checker.
- **Verification (`tests/test_correctness.cpp`):** 5 standalone checks covering dry hydrostatic balance, 5th-order advection convergence/positivity/mass conservation, 3D warm-bubble symmetry, moist microphysics water/energy conservation, and boundary/nesting consistency (`10/10` pass across `float64` and `float32`).

---

## Quick Start

### Prerequisites (Ubuntu / Debian)

```bash
sudo apt-get update && sudo apt-get install -y build-essential cmake libnetcdf-dev
```

### Build

Recommended fast build (matching the `v5b_lto` benchmark):

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DWRF_USE_FLOAT32=ON \
  -DWRF_OPT_NATIVE=ON \
  -DWRF_OPT_LTO=ON
cmake --build build -j
```

CMake options:
- `WRF_USE_FLOAT32` (default `OFF`): use `float32` matching Fortran WRF `REAL(4)`.
- `WRF_OPT_NATIVE` (default `OFF`): enable `-O3 -march=native -funroll-loops -ffp-contract=fast -fno-math-errno -fno-trapping-math` (IEEE-safe, no `-ffast-math`).
- `WRF_OPT_LTO` (default `OFF`): enable link-time optimization (`-flto`).

### Run Correctness Tests

```bash
ctest --test-dir build --output-on-failure
```

### Run Simulations

```bash
# 1-hour synthetic warm-bubble test (no WRF input files required)
./build/wrf_cpp --synthetic --hours 1 --threads 8 --no-io

# 24-hour real-data nested forecast from wrfinput_d01, wrfinput_d02, wrfbdy_d01
OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=ACTIVE \
  ./build/wrf_cpp \
  --input-dir /path/to/wrf_inputs \
  --output-dir ./out \
  --hours 24 \
  --threads 8
```

CLI options (`./build/wrf_cpp --help`): `--input-dir`, `--output-dir`, `--hours`, `--threads`, `--synthetic`, `--history-d01`, `--history-d02`, `--no-io`.

---

## Repository Layout

```text
.
├── CMakeLists.txt                   # C++20 / OpenMP / NetCDF build configuration
├── src/
│   ├── field.hpp                    # Aligned Field1D/2D/3D views (i unit-stride)
│   ├── config.hpp                   # Domain and run configuration defaults
│   ├── state.hpp                    # Staggered WRF-ARW DomainState & synthetic init
│   ├── dynamics.{hpp,cpp}           # RK3, advection, acoustic solver, damping
│   ├── physics.{hpp,cpp}            # 6-component convective physics suite
│   ├── boundary.{hpp,cpp}           # Davies lateral boundaries & 3:1 nesting
│   ├── io_netcdf.{hpp,cpp}          # NetCDF wrfinput/wrfbdy/wrfout I/O
│   └── main.cpp                     # CLI driver and step-timing reporter
├── tests/
│   └── test_correctness.cpp         # 5 analytical & conservation unit tests
├── benchmark/
│   ├── cpp-benchmark-report.md      # Full v0–v5b_lto vs Fortran WRF report
│   ├── metrics_cpp.json             # Aggregated C++20 benchmark metrics
│   ├── observations_ok_20260715.json # Real NOAA MRMS + IEM OK_ASOS ground truth
│   ├── telemetry_*.csv              # 2s /proc CPU/RSS/disk telemetry CSVs
│   ├── stage_*.json                 # Stage summaries (EPYC 7B12 runs)
│   └── wrf-benchmark/               # Fortran WRF v4.8.1 baseline report & logs
├── open-weather-models.md           # Research notes on open-source weather models
├── .gitignore
└── LICENSE
```

---

## Roadmap / Checklist for Improving Local Convective Forecasting

Prioritized improvements based on our 24-hour Oklahoma convective storm benchmark against Fortran WRF v4.8.1 and real observations ([NOAA MRMS + IEM `OK_ASOS`](benchmark/observations_ok_20260715.json): `64.8–80.0 mm` peak rain, `35.0 °C` max `T2`, `12.9 m/s` sustained / `16.0 m/s` gust):

### 1. Physics Realism (Fix Stationary `430 mm` Core, `+5 °C` Warm Bias & `d01` Over-Rain)
- [ ] **2-moment microphysics & cold-pool dynamics:** Port full Thompson or Morrison (tracking number concentrations alongside mass) for realistic drop-size spectra, sub-cloud rain evaporation, downdrafts, and propagating cold pools/gust fronts (fixes the stationary `430 mm` core vs WRF's propagating `83.8 mm`, and weaker peak updrafts/gusts).
- [ ] **Land-surface evapotranspiration (Noah / Noah-MP):** Add vegetation canopy evapotranspiration, stomatal resistance, and soil-moisture partitioning to eliminate the daytime `+5 °C` warm bias (`41.1 °C` vs WRF `35.9 °C` on `d02`).
- [ ] **Multi-band radiation (RRTMGP):** Replace the simplified broadband 2-stream scheme with open-source **RRTMGP** for accurate cloud-shading and water-vapor longwave cooling feedbacks.
- [ ] **Scale-aware `d01` cumulus (Grell-Freitas):** Replace the simple CAPE trigger on the 9 km outer domain (`425 mm` vs WRF `8.15 mm`), or ingest higher-resolution (~9–13 km) regional/global boundary inputs directly.

### 2. GPU Port (Unlock `1 km` Grids & Fast Ensembles)
- [ ] **CUDA / Kokkos backend:** Port the clean `Field3D<float>` kernels to GPUs (L4/A100) to support `1 km` convection-allowing resolution (~27× CPU cost) and multi-member ensembles in minutes.
- [ ] **Higher-frequency boundaries & local refinement:** Use `1-hour` GFS/ECMWF lateral boundary updates (instead of `3-hour`) and add optional urban canopy / steep-terrain support for urban flash floods.

### 3. Rapid-Refresh Data Assimilation (Biggest Skill Jump for Hours `0–6`)
- [ ] **Doppler radar assimilation:** Add reflectivity (latent-heat nudging / hydrometeor initialization) and radial velocity assimilation to capture active storms, convergence, and rotation.
- [ ] **Surface station & satellite assimilation:** Ingest Mesonet/METAR temperature, dewpoint, and wind gusts (fronts/drylines) plus geostationary IR cloud-top cooling.
- [ ] **0–2h nowcasting blend:** Optionally blend in a radar nowcaster (`pySTEPS` or `NowcastNet`) to bridge cold-start spin-up.

### 4. Probabilistic Ensembles
- [ ] **10–20 member ensemble runner:** Leverage `wrf_cpp`'s `19.7×` lower RAM (`313 MiB`) and `3.8×` speedup to run perturbed IC/LBC/physics members and output exceedance probabilities (e.g., probability of `>30 mm/hr` within `15 km`).

### 5. Observation-Based Spatial Verification
- [ ] **Radar QPE & rain-gauge scoring:** Add automated neighborhood convective verification — **FSS (Fractions Skill Score)** and **CSI (Critical Success Index)** — to measure real-world skill without the double penalty of point-by-point RMSE.

### 6. Toolchain Watchlist
- [ ] **Revisit FTLC** (`rysana-os/ftlc`) once OpenMP support lands (see [open-weather-models.md](open-weather-models.md)).

---

## Documentation & License

- **C++20 Benchmark Report:** [benchmark/cpp-benchmark-report.md](benchmark/cpp-benchmark-report.md)
- **Fortran WRF v4.8.1 Baseline:** [benchmark/wrf-benchmark/benchmark-report.md](benchmark/wrf-benchmark/benchmark-report.md)
- **Open-Source Weather Models Notes:** [open-weather-models.md](open-weather-models.md)
- **License:** [LICENSE](LICENSE) (GNU AGPL v3)
