# wrf-cpp

A standalone **C++20 + OpenMP** rewrite of the **WRF-ARW** non-hydrostatic convective weather model focused on **300 × 300 km local convective rainstorm forecasting** (nested `9 km → 3 km`). It reads real WRF preprocessing files (`wrfinput_d01`, `wrfinput_d02`, `wrfbdy_d01`) directly and writes classic NetCDF-3 (`NC_64BIT_OFFSET`) `wrfout` files.

On the same CPU class (**AMD EPYC 7B12**, 4c/8t, 50 GiB RAM), `wrf_cpp` **`v7`** runs a full **24-hour real-data nested forecast** in **`13.60 min` (`816.27 s`, `105.85×` real-time, `5.21×` faster than Fortran WRF `v4.8.1`!)** with `Clang 18 + lld + LTO` at `dt=60/20 s` (**`1.81×` faster than `v6.3 exp04`**, **`16.2×` less RAM**), or **`14.94 min` (`4.74×` vs WRF)** at standard WRF `6×dx` `dt=54/18 s`, or **`20.23 min` (`3.50×` vs WRF)** at strict same-step `dt=36/12 s` with `GCC-LTO`! Compared against `v6.3 exp04` (`24.68 min`, `2.87×` vs WRF), `v7` `dt=60/20` triggers earlier/broader `d02` convection (`21:45Z`, `2.01% >1 mm`, **`53.3 mm` `3×3` avg** vs MRMS 3 km `64.8 mm`, **`7` cells / `159.7 km` propagation**, **`-3.90 °C` cold pool**, **`+21.26 m/s` updraft**, `21Z p95 T2 36.0 °C`). With streamlined `v5b_lto` physics it runs in `18.57 min` (`77.53×` real-time, `3.81×` faster, `19.7×` less RAM). Compiles **`57×–75×` faster (`15.5–20.5 s` vs `19m 27s`)**.

---

## Headline Benchmark (24-Hour Real-Data Forecast)

Tested on the exact same Oklahoma convective case (`2026-07-15_00:00:00` → `2026-07-16_00:00:00`; `d01` 9 km: `99×99×44`, `d02` 3 km: `102×102×44`; `history_interval=60, 15 min`; zero NaN/Inf/CFL errors):

| Metric | Fortran WRF `v4.8.1` (`-np 8`) | `v5b_lto` (EPYC, 8t) | `v6.3 exp04` (`36/12`, GCC) | `v7 samedt` (`36/12`, GCC) | `v7 wrfdt` (`54/18`, Clang) | **`v7 fast` (`60/20`, Clang)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **24h Wall time** | `4,250.66 s` (`70.84 m`) | `1,114.46 s` (`18.57 m`) | `1,480.68 s` (`24.68 m`) | **`1,213.69 s` (`20.23 m`)** | **`896.23 s` (`14.94 m`)** | **`816.27 s` (`13.60 m`)** |
| **Real-time speedup** | `20.33×` | `77.53×` | `58.35×` | **`71.19×`** | **`96.40×`** | **`105.85×`** |
| **vs WRF *(same CPU)*** | `1.00×` | `3.81×` | `2.87×` | **`3.50×`** | **`4.74×`** | **`5.21×`** |
| **`Mcell-s` eq. *(exec.)*** | `1.0189` | `3.8862` | `2.9250` | **`3.5684`** (`3.5684`) | **`4.8325`** (`3.2216`) | **`5.3058`** (`3.1835`) |
| **Peak RSS memory** | `6,150.3 MiB` | `312.9 MiB` | `376.2 MiB` | **`379.6 MiB`** | **`380.7 MiB`** | **`380.5 MiB`** (`16.2×` less) |
| **`d02` pk / `3×3` rain** | `83.8` / — *(MRMS `80/65`)* | `430.0` / — *(stat.)* | `86.1` / `35.5 mm` | `146.4` / `74.0 mm` | `179.9` / `97.1 mm` | **`142.7` / `53.3 mm`** |
| **`d02` `>1 mm` / `W` max** | `18.0%` / `+19.3 m/s` | `18.6%` / `+11.4 m/s` | `0.21%` / `+18.55 m/s` | `2.31%` / `+28.90 m/s` | `3.65%` / `+24.97 m/s` | **`2.01%` / `+21.26 m/s`** |
| **`d02` `T2` min / `21Z p95`** | `17.2 / 35.9 °C` *(ASOS `19.4/35.0`)* | `19.3 / 41.1 °C max` | `19.1 / 35.8 °C` | `19.2 / 35.9 °C` | `19.3 / 36.0 °C` | **`19.2 / 36.0 °C`** |
| **`d01` `>1 mm` / peak 1h** | `22.3%` / `3.45 mm` | `97.4%` / `36.23 mm` | `22.8%` / `3.32 mm` | `23.4%` / `3.56 mm` | `23.5%` / `3.96 mm` | **`23.3%` / `3.85 mm`** |

*(Clean compile time: WRF `19m 26.76s` / `57.09 MB` exe vs `wrf_cpp` `15.5 s` Clang-LTO / `~18.6–20.5 s` GCC-LTO / `~0.68 MB` exe. Output footprint: WRF `6.74 GiB` vs `wrf_cpp` `~1.71 GiB` for 20 fields.)*

> **Scope note:** `v6.3`–`v7` (`exp04` defaults) implement a self-contained C++20 2-moment bulk microphysics (prognostic `nr/ni/ns/ng`, cold-pool evaporation), Noah-MP-inspired 3-pathway evapotranspiration, 10-band RRTMGP-style radiation, and scale-aware Grell-Freitas cumulus (`d01` only), writing 20 numeric history fields (`14` core + `SWDOWN, GLW, HFX, QFX, TSK, PBLH` + `Times`). Builds preserve strict IEEE NaN/Inf semantics (no `-ffast-math`). See the full `v0 → v7` profiling, compiler A/B, and 24-hour verification report in [benchmark/cpp-benchmark-report.md](benchmark/cpp-benchmark-report.md) and configuration reference in [benchmark/model-config.md](benchmark/model-config.md).

---

## Features & Architecture

- **Dynamics (`src/dynamics.cpp`):** WRF-ARW staggered Arakawa-C `RK3` solver, Klemp-Wilhelmson split-explicit acoustic sub-stepping with vertically implicit Thomas solver, `hybrid_opt=2` vertical coordinate, exact dry-`alt_d` EOS (`Rv/Rd`), Eq. (2.27) moist vertical momentum, 5th-order horizontal / 3rd-order vertical upwind advection with positive-definite scalar limiter and sliding-row fused flux evaluation, Coriolis, Smagorinsky 2D mixing, Rayleigh upper damping, and `w_damping`.
- **Physics (`src/physics.cpp`):** Fused OpenMP column-striped (`ColStrip` AVX2 SIMD) `v6` convective suite — 2-moment bulk mixed-phase microphysics (`qv/qc/qr/qi/qs/qg` + prognostic `nr/ni/ns/ng`, Morrison/Thompson ventilation evaporation, size-sorting sedimentation), 10-band RRTMGP-style SW/LW radiation (6 LW incl. 8–12 µm window, 4 SW w/ Rayleigh/O3/Delta-Eddington, UTC clock parsed from `start_time_str`), 4-layer Noah-MP-inspired soil/surface model with 3-pathway evapotranspiration (`VEGFRA, LAI, CANWAT, TMN`), MYNN-inspired K-profile PBL, scale-aware Grell-Freitas cumulus (`d01` only, off at `dx <= 3.5 km`), and surface diagnostics (`psfc, t2, u10, v10`).
- **Boundaries & Nesting (`src/boundary.cpp`):** WRF v4 `wrfbdy_d01` linear tendency interpolation with hybrid/THM uncoupling and 5-cell Davies relaxation, plus cached one-way `3:1` nesting (`d01 → d02`, incl. `nr/ni/ns/ng`).
- **NetCDF I/O (`src/io_netcdf.cpp`):** Direct `libnetcdf` reader for `wrfinput_d01`, `wrfinput_d02`, and `wrfbdy_d01` (incl. `VEGFRA, TMN, CANWAT, LAI, ALBEDO/ALBBCK`); rotating `NC_64BIT_OFFSET` writer for `wrfout_d01`/`wrfout_d02` (20 fields); OpenMP NaN/Inf safety checker.
- **Verification (`tests/test_correctness.cpp`):** 9 standalone checks covering dry hydrostatic balance, 5th-order advection convergence/positivity/mass conservation, 3D warm-bubble symmetry, moist microphysics water/energy conservation, boundary/nesting consistency, 2-moment cold-pool evaporation & size sorting, multi-band radiation diurnal phase, Noah-MP ET vs bare-soil temperature cap, and Grell-Freitas scale-aware cumulus trigger/CIN/conservation (**`18/18` pass** across `float64` and `float32`).

---

## Quick Start

### Prerequisites (Ubuntu / Debian)

```bash
sudo apt-get update && sudo apt-get install -y build-essential cmake libnetcdf-dev
```

### Build

Recommended fast build (`Clang 18 + lld + LTO` beat GCC-LTO in `v7`; `g++` works identically without `CC/CXX`):

```bash
CC=clang CXX=clang++ cmake -S . -B build \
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

CLI options (`./build/wrf_cpp --help`): `--input-dir`, `--output-dir`, `--hours`, `--threads`, `--synthetic`, `--history-d01`, `--history-d02`, `--no-io`, `--profile`, `--dt-d01`, `--ns-d01`, `--ns-d02`, `--radt`, `--check-every` (default `10`).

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

### 1. Physics Realism (`v6` Implemented & Verified — See [benchmark/cpp-benchmark-report.md](benchmark/cpp-benchmark-report.md))
- [x] **2-moment microphysics & cold-pool dynamics:** Prognostic `nr/ni/ns/ng` + Morrison/Thompson ventilated rain evaporation & size-sorting sedimentation (`d02` peak rain dropped `430.0 → 119.4 mm`, 3×3 avg **`69.8 mm`** vs MRMS 3 km `64.8 mm`, real **`-2.3` to `-4.8 °C`** cold pool, **`10.8 km`** propagation across 4 cells, peak `W` **`+14.8 m/s`**).
- [x] **Land-surface evapotranspiration (Noah-MP-inspired):** Added `VEGFRA/LAI/CANWAT/TMN` 3-pathway ET (`E_dir, E_t, E_c`) and Zilitinkevich `z0h`. `d02` `21Z` median `T2` is **`33.8 °C`** (`p95 38.0 °C`), though bone-dry outlier cell `(15, 32)` (`SMOIS0=0.10`) still peaks at `45.0 °C` (`TSK 58.1 °C`) under clear-sky afternoon heating.
- [x] **Multi-band radiation (RRTMGP-style) + 12h clock fix:** Replaced broadband 2-stream with 6-band LW (8–12 µm window) + 4-band SW (Rayleigh/O3/Delta-Eddington) and UTC clock parsed from `start_time_str` (`06Z SW=0.0 W/m²`, solar noon clear-sky max `939–953 W/m²`, `GLW mean 412.9 W/m²`).
- [x] **Scale-aware `d01` cumulus (Grell-Freitas):** Mixed-layer entraining plume + downdraft + 4-condition trigger with `CIN` cap (`d01` 24h peak rain dropped **`425.3 → 17.13 mm`**, mean `19.48 → 0.79 mm`, `>1 mm 97.4% → 16.6%` vs WRF `8.15 mm / 0.58 mm / 22.3%`; hour-1 `d01` `RAINC` `15.07 → 0.00 mm`).
- [x] **11-way `v6.3` physics sweep & `exp04` defaults promoted:** Ranked `#1 exp04` (`storm_score = 0.066`, `bal. = 0.295`; `#2 exp11` `0.081 / 0.307`) promoted to `src/config.hpp` & `src/main.cpp` (`18/18` `ctest` PASS): `d02` peak **`86.1 mm`**, **`W +18.55 m/s`**, **`-3.56 °C` cold pool**, `21Z p95 T2` **`35.8 °C`**, `d01 >1 mm` **`22.8%`**, `24.68 min` (**`2.87×` vs WRF**). Remaining cold-start onset lag (`23:00Z`, `0.21% >1 mm` vs MRMS `24.9%`) points directly to data assimilation, higher-frequency LBCs, and earlier spin-up below.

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
