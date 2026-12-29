# Open-Source Weather Models

Notes from our discussion covering popular open-source weather prediction models and which ones are most suitable for local convective rainstorms.

---

## 1. Popular Open-Source Weather Models

Open-source weather models fall into two main categories:

- **AI/ML models:** Fast, run on a single GPU in seconds to minutes.
- **Traditional physics-based NWP models:** Solve atmospheric fluid and thermodynamic equations; heavier compute requirements.

### AI / Machine Learning Weather Models (Open-Source / Open-Weights)

| Model | Creator | Architecture | Best For |
| :--- | :--- | :--- | :--- |
| **GraphCast** | Google DeepMind | Graph Neural Network (multi-mesh) | 10-day global deterministic forecasts (0.25°); widely used baseline |
| **GenCast** | Google DeepMind | Diffusion + Graph Transformer | 15-day global **probabilistic / ensemble** forecasts and extreme weather |
| **AIFS** | ECMWF | Graph Neural Network / Transformer | Operational-grade global AI forecasting backed by ECMWF (weights on Hugging Face) |
| **Aurora** | Microsoft Research | 3D Swin Transformer foundation model | Multi-task atmospheric forecasting (weather, air quality, ocean waves) |
| **Pangu-Weather** | Huawei | 3D Earth-Specific Transformer | Fast global deterministic forecasts; popular and easy to run via ONNX |
| **FourCastNet** (v2 / v3) | NVIDIA | Spherical Fourier Neural Operator / geometric ML | High-speed global deterministic & ensemble forecasting within NVIDIA Earth-2 |
| **NeuralGCM** | Google Research | Hybrid physics dynamical core + ML | Longer-range weather and climate simulations with better physical consistency |
| **WeatherNext** (e.g., WeatherNext 2) | Google DeepMind | Functional Generative Network | Next-generation probabilistic forecasting (code/tooling on GitHub) |

### Traditional Physics-Based (NWP) Models

| Model | Maintainer | Scope | Best For |
| :--- | :--- | :--- | :--- |
| **WRF** (Weather Research and Forecasting) | NCAR / Community | Regional (mesoscale) | Most widely used open-source physics model for high-resolution local/regional forecasting and research |
| **MPAS** (Model for Prediction Across Scales) | NCAR | Global + variable-resolution mesh | Seamless global-to-regional simulations without nesting artifacts |
| **ICON** | DWD / Max Planck Institute | Global & regional | Operational-grade non-hydrostatic atmospheric modeling on an icosahedral grid |
| **UFS** (Unified Forecast System / FV3) | NOAA | Global & regional | Community version of the dynamical core behind NOAA's GFS |

### Easiest Ways to Run AI Models Locally

To run forecasts without writing data-ingestion boilerplate from scratch:

- **ECMWF `ai-models`** (`ecmwf-labs/ai-models`): CLI/Python wrapper that pulls initial conditions (ERA5/ECMWF/GFS) and runs **AIFS**, **GraphCast**, **Pangu-Weather**, and **FourCastNet**.
- **NVIDIA `earth2studio`** (part of Earth-2): Open-source Python framework for running and chaining AI weather models, ensembles, and downscaling pipelines.

---

## 2. Suitability for Local Convective Rainstorms

For **local convective rainstorms** (thunderstorms, squall lines, localized heavy downpours), the popular global AI models (**GraphCast, AIFS, Pangu-Weather, FourCastNet, GenCast**) are generally **not suitable on their own**. They run at ~25 km grid spacing and 6-hour time steps, which is too coarse to resolve individual convective cells (typically 1–10 km wide, forming and peaking within 30–180 minutes).

The best open-source choice depends on **lead time** and **available input data**:

### Short-Range Nowcasting (0–3 hours) — *With live weather radar data*

Usually the most accurate approach once convective cells begin forming:

- **`pySTEPS`** *(Best practical starting point)*: Lightweight, fully open-source Python library using radar optical flow + stochastic ensembles. Runs on CPU, easy to deploy anywhere radar composites are available, and provides rain-rate probabilities.
- **`NowcastNet`**: Open-source physics-informed deep generative model built specifically for **extreme convective precipitation** and flash-flood rain rates up to 3 hours ahead (captures cell growth/decay better than pure optical flow).

### Regional Storm-Scale Forecasting (3–48 hours) — *Works anywhere in the world*

To forecast convective initiation *before* it appears on radar, use a **convection-allowing model (1–4 km grid spacing)**:

- **`WRF` (WRF-ARW)** *(Gold standard for local convection)*: Open-source physics model. Run nested domains down to **1–3 km** with cumulus parameterization turned off so updrafts and microphysics are resolved explicitly. Driven by free global boundary conditions (e.g., NOAA GFS, ECMWF Open Data, or an AI global model).
- *Alternatives:*
  - **`MPAS`**: Variable-resolution global mesh refined to ~3 km over the target region.
  - **`ICON-LAM`**: ~2 km limited-area physics model.

### AI Kilometer-Scale Regional & Downscaling Models (Hybrid)

If GPUs are available and AI speed at storm scale is desired:

- **NVIDIA `StormCast`** *(via NVIDIA Earth-2 / PhysicsNeMo)*: Autoregressive regression + diffusion model that emulates 3 km convection-allowing models (trained on NOAA HRRR over the US; open architecture for training/fine-tuning on other regions).
- **NVIDIA `CorrDiff`** *(via Earth-2 / `earth2studio`)*: Diffusion downscaling model that turns coarse ~25 km global forecasts into ~2 km storm-scale precipitation and wind fields (requires training or weights matching the target geographic region).

### Quick Recommendation Summary

| Use Case | Recommended Model / Tool | Typical Resolution / Horizon |
| :--- | :--- | :--- |
| 0–3h rainfall alerts with radar feeds | **`pySTEPS`** (or **`NowcastNet`** for extreme convection) | Radar scale, 0–3 hours |
| 6–48h convective forecasts for any region without training an AI model | **`WRF`** (driven by GFS/ECMWF initial conditions) | 1–3 km, 6–48 hours |
| Custom ML downscaling/emulation with historical high-res archives (radar or WRF) | **`CorrDiff`** or **`StormCast`** | ~2–3 km, GPU-accelerated |

---

## 3. WRF for Local Convective Forecasting: Boundary Conditions & Typical 300 × 300 km Config

### Does WRF Need a Global Model?

For real-world regional forecasting, **WRF cannot run completely on its own**. Because it simulates a limited geographic box, it needs an external source for:

1. **Initial Conditions (ICs):** The 3D state of the atmosphere and surface (temperature, wind, pressure, humidity, soil moisture, SST) across the domain at start time (`t = 0`).
2. **Lateral Boundary Conditions (LBCs):** Periodic updates (typically every 1–6 hours) along the outer edges of the domain so incoming fronts, moisture, and winds enter realistically.

You **do not** have to run a global model yourself — just download free global forecast files (GRIB2), and WRF's built-in preprocessor (**WPS**) converts them for the local grid:

- **NOAA GFS** (0.25°, free, updated every 6h) — most common and easiest input for WRF.
- **ECMWF Open Data (IFS)** (0.25°, free, updated every 6–12h).
- **ERA5** (free reanalysis) — used for historical case studies / past storms.
- **Global AI models** (e.g., AIFS, GraphCast, FourCastNet) — can also generate boundary conditions locally on a GPU.

When lateral boundary conditions aren't needed:

- **Idealized research runs:** WRF has idealized modes (e.g., single-sounding supercell or squall-line experiments) with open/periodic boundaries — useful for physics experiments, not real-world forecasts.
- **Global models (MPAS, ICON, Global WRF):** No *lateral* boundary conditions needed, but they **still require initial conditions** from an operational analysis (e.g., GFS/IFS) or a full data-assimilation system.

### How Lateral Boundary Conditions Work Between Intervals

Boundary conditions are **not** held constant between input times:

1. **Linear interpolation in time:** When `real.exe` builds `wrfbdy_d01`, it stores boundary values and their **tendencies** (rate of change from `t₁` to `t₂`). At every model time step, WRF updates the outer edges linearly so there are no sudden jumps.
2. **Narrow outer buffer zone:** Boundary data is blended into a small strip (typically ~5 grid cells wide) along the edges of the outermost domain (`d01`). Everything inside evolves freely using WRF's full physics.
3. **Nested domains update continuously:** Inner high-resolution domains (e.g., `d01` 9 km → `d02` 3 km → `d03` 1 km) receive boundaries from their parent domain **at every parent time step**.

**Forecast cycle frequency vs. output interval:**

- **NOAA GFS** starts a new forecast *cycle* every **6 hours** (00Z, 06Z, 12Z, 18Z), **but** each run provides **1-hour forecast files** (`f000`, `f001`, `f002`, …, `f120`).
- **ECMWF Open Data** provides **3-hour** steps out to day 6.
- For **local convective rainstorms**, prefer **1-hour (GFS)** or **3-hour (GFS/ECMWF)** boundary intervals over 6-hour intervals to avoid smoothing out fast-moving fronts, low-level jets, or moisture surges.

### Typical WRF-ARW Config for a 300 × 300 km Convective Forecast

The standard practical setup uses a **2-domain nested grid (9 km → 3 km)** rather than placing a single 300 × 300 km box directly inside ~25 km global data (which causes boundary artifacts and poor convective spin-up).

#### Domain & Grid Design

| Setting | `d01` (Outer Buffer) | `d02` (Target Area) | Notes |
| :--- | :--- | :--- | :--- |
| **Resolution (`dx`, `dy`)** | **9 km** | **3 km** | 3:1 nesting ratio from ~25 km GFS/ECMWF |
| **Grid size (`e_we × e_sn`)** | `100 × 100` (~900 × 900 km) | `103 × 103` (~306 × 306 km) | `(e_we - 1)` must be divisible by `parent_grid_ratio` (`3`) |
| **Vertical levels (`e_vert`)** | `45`–`50` | `45`–`50` | Model top `50 hPa`, finer spacing in lowest 2 km |
| **Time step** | `36`–`45 s` | `12`–`15 s` | `≤ 4–5 × dx_km` for stability in strong updrafts / steep terrain |
| **Boundary input (`interval_seconds`)** | `3600` (1h GFS) or `10800` (3h GFS/ECMWF) | From `d01` every step | Prefer 1h or 3h over 6h for convection |
| **Output (`history_interval`)** | `60 min` | `10`–`15 min` | Fast convective cells peak and move quickly |

*(A 3rd nest at 1 km over 300 × 300 km is ~25× more expensive; 3 km is usually the sweet spot unless steep terrain or urban flash-flood micro-basins require it.)*

#### Core Physics Choices (Convection-Allowing)

A proven "HRRR-like" convective physics suite:

- **Cumulus (`cu_physics`):**
  - `d01` (9 km): **`3` (Grell-Freitas)** or **`11` (Multi-Scale Kain-Fritsch)** — scale-aware schemes for the 9 km "gray zone".
  - `d02` (3 km): **`0` (OFF)** — resolves convective updrafts explicitly.
- **Microphysics (`mp_physics`):** **`8` (Thompson)** (operational standard for heavy rain/graupel/hail) or **`10` (Morrison 2-moment)**.
- **PBL + Surface Layer:** **`5` (MYNN 2.5)** + **`5` (MYNN)** *(or **`1` YSU** + **`1` Revised MM5**)*.
- **Land Surface (`sf_surface_physics`):** **`2` (Noah)** or **`4` (Noah-MP)** — soil moisture strongly impacts daytime convective initiation.
- **Radiation (`ra_lw_physics`, `ra_sw_physics`):** **`4` (RRTMG)** for both.

#### Example `namelist.input` Skeleton

```fortran
&time_control
 run_hours                  = 30,          ! e.g. 6h spin-up + 24h forecast
 interval_seconds           = 3600,        ! 1h GFS (or 10800 for 3h)
 history_interval           = 60,   15,    ! min (d01, d02)
/

&domains
 time_step                  = 36,          ! s for d01 (12 s on d02)
 max_dom                    = 2,
 e_we                       = 100,  103,
 e_sn                       = 100,  103,
 e_vert                     = 45,   45,
 p_top_requested            = 5000,        ! 50 hPa
 dx                         = 9000, 3000,
 dy                         = 9000, 3000,
 grid_id                    = 1,    2,
 parent_id                  = 0,    1,
 i_parent_start             = 1,    34,    ! centers d02 inside d01
 j_parent_start             = 1,    34,
 parent_grid_ratio          = 1,    3,
 parent_time_step_ratio     = 1,    3,
 feedback                   = 0,           ! 0 = one-way (clean/stable), 1 = two-way
 smooth_option              = 0,
/

&physics
 mp_physics                 = 8,    8,     ! Thompson
 ra_lw_physics              = 4,    4,     ! RRTMG
 ra_sw_physics              = 4,    4,     ! RRTMG
 radt                       = 9,    9,     ! min (~1 min per km of d01)
 sf_sfclay_physics          = 5,    5,     ! MYNN
 sf_surface_physics         = 2,    2,     ! Noah LSM (num_soil_layers = 4)
 bl_pbl_physics             = 5,    5,     ! MYNN 2.5
 bldt                       = 0,    0,
 cu_physics                 = 3,    0,     ! Grell-Freitas on d01, OFF on d02
 cudt                       = 0,    0,
 num_soil_layers            = 4,
/

&dynamics
 w_damping                  = 1,           ! helps prevent vertical-velocity blowups in deep convection
 diff_opt                   = 1,    1,
 km_opt                     = 4,    4,
 damp_opt                   = 3,
 zdamp                      = 5000., 5000.,
 dampcoef                   = 0.2,  0.2,
/
```

#### Practical Operational Tips

- **Spin-up window:** Treat the first **3–6 hours** as spin-up (cold-start WRF needs time to build vertical motion and cloud microphysics). Run 30h for a clean 24h forecast.
- **Radar assimilation:** Assimilating local Doppler radar reflectivity/radial velocity via **WRFDA** or **GSI** significantly improves convective timing and placement in hours 1–6.
- **Compute footprint:** ~20k total columns; a **24–30h forecast typically takes ~15–40 minutes on 16–32 CPU cores** (MPI) with ~16–32 GB RAM.

---

## 4. Rewriting WRF in a Modern Language

### What Language Is WRF Written In?

WRF is written primarily in **Fortran (Fortran 90/95)**, with a smaller amount of **C** for I/O and utilities, plus **MPI/OpenMP** for parallel execution on multi-core CPUs and clusters.

- Most traditional NWP models (**WRF, MPAS, ICON, UFS/FV3**) use Fortran because of fast native multi-dimensional array math, mature HPC/MPI scaling, and decades of validated atmospheric physics code.
- **For normal forecasting**, you do not need to write Fortran — just compile WRF (or pull a Docker image) and edit plain-text `namelist.wps` / `namelist.input` files. Post-processing and plotting are usually done in **Python** (`wrf-python`, `xarray`, `MetPy`, `Cartopy`).
- You only need Fortran if modifying core physics or dynamics inside WRF itself.
- By contrast, the AI weather models (**GraphCast, GenCast, AIFS, FourCastNet, CorrDiff, StormCast, NowcastNet, pySTEPS, NeuralGCM**) are all **Python** with PyTorch or JAX.

### Rewriting Without Losing Performance (C++, Julia, Rust, C, Zig)

All five languages can match Fortran's raw CPU speed if written well — the key differences are **multi-dimensional array ergonomics, aliasing optimizations, GPU support, and HPC/scientific ecosystem**. *(One reason Fortran is fast: function array arguments are guaranteed non-aliasing by default, allowing aggressive auto-vectorization of 3D stencil loops.)*

| Language | CPU Speed vs. Fortran | GPU Support | 3D Array / Stencil Ergonomics | HPC Ecosystem (MPI, NetCDF) | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **C++** *(C++20/23 + Kokkos)* | Equal (or faster) | **Best** (CUDA, HIP, SYCL, Kokkos) | Good (`std::mdspan`, Kokkos `View`) | **Best** (native) | **Best for production HPC + GPU** |
| **Julia** | Equal *(if allocation-free)* | **Very good** (`CUDA.jl`, `KernelAbstractions.jl`) | **Best** (column-major, 1-indexed like Fortran) | Good (`MPI.jl`, `NCDatasets.jl`) | **Best for research, fast rewrite, & hybrid AI+physics** |
| **Rust** | Equal (`&mut` gives `noalias` like Fortran) | Maturing (`cudarc`, `cubecl`) | Moderate (`ndarray`, manual indexing) | Moderate (C FFI wrappers) | **Best for safe, maintainable CPU systems code** |
| **C** | Equal *(with `restrict`)* | Good via CUDA/OpenACC | Poor (manual stride math, no generics) | **Best** (native) | Too verbose/error-prone at WRF scale |
| **Zig** | Equal | Early / immature | Moderate (`comptime` helps, no native n-D arrays) | Good C interop, tiny HPC ecosystem | Pre-1.0 & too early for full NWP |

#### Recommendations by Goal

1. **Production HPC & GPU portability → `C++` (with Kokkos or CUDA):**
   - Proven in next-gen models like DOE's **SCREAM / E3SM** (rewritten from Fortran into C++ + Kokkos for storm-resolving exascale GPU runs).
   - Native MPI, NetCDF, HDF5, and unmatched GPU tooling.
   - *Catch:* Steep language complexity; requires discipline with `restrict` / Kokkos views to avoid aliasing slowdowns.
2. **Fastest rewrite, scientific readability, & AI integration → `Julia`:**
   - Proven in real open-source atmospheric/ocean models: **CliMA (`ClimaAtmos.jl`)**, **SpeedyWeather.jl**, and **Oceananigans.jl**.
   - Closest mental model to Fortran (1-based, column-major arrays).
   - Native GPU kernels + automatic differentiation (`Enzyme.jl`) for data assimilation and ML-physics hybrids.
   - *Catch:* Inner loops must stay strictly allocation-free to avoid GC pauses, plus JIT compile latency.
3. **Memory safety & clean CPU engineering → `Rust`:**
   - Borrow checker (`&mut` exclusivity) gives LLVM the same `noalias` vectorization freedom Fortran enjoys, with zero memory bugs and great tooling.
   - *Catch:* Less ergonomic for 3D Fortran-style math, and GPU HPC tooling still lags C++ and Julia.
4. **Skip `C` and `Zig` for a full WRF rewrite:**
   - **C** lacks generics/abstractions for handling float32/float64 and physics schemes cleanly.
   - **Zig** has great C interop and `comptime`, but pre-1.0 churn and minimal scientific/GPU libraries make it risky for a large weather model.

### Trimming WRF's Legacy Physics (~1M Lines → ~20k–50k Lines)

WRF's ~100+ parameterizations aren't strictly useless to meteorology — it's a 25-year-old community research sandbox where new schemes are added and almost never removed for backward compatibility. For a **modern, fast 1–3 km local convective rainstorm model**, **~90% of WRF's codebase is redundant or obsolete baggage**:

| Category | What WRF Ships | What to **Drop** for Local Convection | What to **Keep** (Just 1) |
| :--- | :--- | :--- | :--- |
| **Microphysics** (`mp_physics`) | ~25+ schemes | **Kessler** (no ice/hail), **Lin (1983)**, **WSM3/WSM5** (too simple), **Ferrier**, **Eta**, **spectral-bin (SBM)** (10–50× too slow), plus ~15 overlapping variants | **Thompson** *(or Morrison 2-moment)* |
| **Cumulus** (`cu_physics`) | ~15+ schemes | Almost all of them (old **Kain-Fritsch**, **Betts-Miller-Janjic**, **Grell-Devenyi**, **Tiedtke**, **New SAS**, etc.) — turned **OFF** at 1–3 km anyway | **None** at 1–3 km *(at most 1 scale-aware scheme like **Grell-Freitas** for a 9 km outer nest)* |
| **Boundary Layer (PBL)** (`bl_pbl_physics`) | ~15+ schemes | **MRF** (superseded by YSU), **Boulac**, **ACM2**, **UW**, **TEMF**, **GBM**, **KEPS**, etc. | **MYNN 2.5** *(or **YSU**)* + matching surface layer |
| **Radiation** (`ra_lw/sw`) | ~10+ schemes | **Dudhia (1989)**, legacy **RRTM (1997)**, **GFDL**, **CAM**, **Goddard**, **Held-Suarez** (idealized climate toy) | **RRTMG** *(or newer GPU-friendly **RRTMGP**)* |
| **Land Surface** (`sf_surface`) | ~8+ schemes | **5-layer thermal diffusion** (no soil moisture/vegetation), **PX**, **RUC**, **CLM4**, **SSiB** | **Noah** *(or **Noah-MP**)* |
| **Niche / Sub-models** | Dozens of packages | **WRF-Chem**, **WRF-Fire**, **WRF-Solar**, wind-farm drag, lake/sea-ice/polar modules, idealized test cases, legacy I/O & Registry code-gen | Only add **urban canopy** if modeling city heat-island flash floods |

Instead of porting ~1,000,000+ lines, a focused local convective rewrite only needs **6 components** (~20k–50k lines, targeting GPUs from day one):

1. Non-hydrostatic compressible dynamical core (RK3 + split acoustic steps + WENO/monotonic advection)
2. **1** microphysics scheme (Thompson or Morrison)
3. **1** PBL + surface layer (MYNN 2.5 or YSU)
4. **1** land-surface model (Noah)
5. **1** radiation scheme (RRTMGP — open-source GPU-ready implementations exist)
6. Nesting / boundary-condition reader (NetCDF/GRIB2)

### What Is Kokkos?

**Kokkos** is an open-source **C++ performance-portability library** (developed by Sandia National Laboratories and US DOE labs) for scientific/HPC simulations. It lets you write 3D physics and math loops **once in C++** and compile them to run at native speed on **multi-core CPUs (OpenMP/Threads), NVIDIA GPUs (CUDA), AMD GPUs (HIP), or Intel GPUs (SYCL)** — without maintaining separate backend codebases.

Two core abstractions:

1. **Multi-dimensional arrays (`Kokkos::View`):** Replaces raw pointers with N-D arrays and automatically picks the optimal memory layout for the target hardware (e.g., row-major on CPUs for cache/SIMD, column-major on GPUs for coalesced memory access). *(C++23's `std::mdspan` was modeled after Kokkos `View`.)*
2. **Parallel execution patterns (`parallel_for`, `parallel_reduce`):** Express loops as portable lambdas compiled into OpenMP loops on CPUs or CUDA/HIP kernels on GPUs.

```cpp
Kokkos::View<double***> temp("T", nx, ny, nz);
Kokkos::View<double***> tend("dTdt", nx, ny, nz);

Kokkos::parallel_for("update_T",
  Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {nx, ny, nz}),
  KOKKOS_LAMBDA(int i, int j, int k) {
    temp(i, j, k) += dt * tend(i, j, k);
  }
);
```

- **Real-world proof:** US DOE's **SCREAM** (a global 3 km storm-resolving atmosphere model in E3SM) was rewritten from Fortran into **C++ + Kokkos** to run a single codebase across NVIDIA, AMD, and Intel GPU supercomputers as well as standard CPUs.
- **Julia equivalent:** **`KernelAbstractions.jl`** provides similar write-once CPU/NVIDIA/AMD/Apple GPU portability.

---

## 5. Evolution of Physics Models: WRF-ARW vs. WRF-NMM, MPAS, UFS, ERF & SCREAM

### WRF's Two Old Versions: WRF-ARW vs. WRF-NMM

WRF originally supported two dynamical cores maintained by different groups:

1. **WRF-ARW (Advanced Research WRF)** — maintained by **NCAR**:
   - Uses **mass-conserving (flux-form)** Euler equations on an Arakawa C-grid (`dyn_em`).
   - Became the standard for research and high-resolution **convection-allowing** forecasts (e.g., NOAA's 3 km HRRR).
2. **WRF-NMM (Nonhydrostatic Mesoscale Model)** — maintained by **NOAA / NCEP**:
   - Used a **non-flux-form** E-grid solver (`dyn_nmm`) tailored for NCEP's operational regional models (e.g., NAM and HWRF).

**What happened:** They did **not** unite — **WRF-NMM was retired** and removed starting with **WRF v4.0** (2018). Today, "WRF" = **WRF-ARW** (v4.x, maintained by NCAR). Meanwhile, both groups shifted next-generation development to new models:

- **NOAA / NCEP** moved to the **UFS (Unified Forecast System)** using the **FV3** dynamical core (replacing NAM/HWRF and succeeding HRRR with RRFS).
- **NCAR** built **MPAS** as the seamless global-to-regional successor to WRF-ARW.

### MPAS & UFS: Open-Source Status, Adoption & Language

Both **MPAS** (`MPAS-Dev/MPAS-Model`) and **UFS** (`ufs-community/ufs-weather-model`) are **100% open source** on GitHub, and both are still primarily written in **Fortran**:

- **MPAS:** Mostly **Fortran 90/2003+** (+ small C layer for framework/I/O, with **OpenACC** pragmas for GPUs).
- **UFS:** Mostly **Fortran** for the core solver (FV3) and physics (CCPP), with **C/C++** in surrounding infrastructure such as the **JEDI** data-assimilation system.

**Why fewer everyday users run them (compared to WRF):**

1. **25+ years of WRF momentum:** Vast ecosystem of tutorials, Docker images, university courses, `wrf-python`, and existing production pipelines.
2. **MPAS learning curve:** Uses an **unstructured Voronoi (hexagonal) mesh** — scientifically cleaner than nested boxes, but custom mesh generation and plotting are less beginner-friendly than rectangular `(i, j)` grids.
3. **UFS complexity:** Built for NOAA supercomputer suites (coupled atmosphere/ocean/waves, CCPP, JEDI, heavy `spack-stack` dependencies), making a quick single-server 300 × 300 km forecast much harder to stand up.

**Growing institutional adoption:** While **WRF's official core development is effectively frozen** (maintenance mode, no official native GPU support), major funding has moved to UFS and MPAS:

- **UFS** powers major NOAA operational systems including **GFS**, **HAFS** (hurricanes), and **RRFS** (NOAA's 3 km convection-allowing replacement for NAM/HREF/HRRR).
- **MPAS** offers native **GPU support (OpenACC)**, supports **Limited-Area Mode (MPAS-LAM)** for regional domains like WRF, performed strongly on convective storms in NOAA's Hazardous Weather Testbed, and is being integrated into the UFS toward a future global 3 km convection-allowing system.

### Modern C++ GPU-Native Alternatives: ERF & SCREAM

Both **ERF** (`erf-model/ERF`) and **SCREAM** (`E3SM-Project/E3SM`) are **100% open source** (BSD-licensed on GitHub) and written in modern C++:

- **ERF (Energy Research and Forecasting — C++ + AMReX):**
  - **Suitable for local 300 × 300 km convective rainstorms** (especially if seeking a modern C++ + GPU codebase rather than rewriting WRF from scratch).
  - Regional mesoscale-to-microscale model on an Arakawa C-grid; runs natively across CPUs, NVIDIA CUDA, AMD HIP, and Intel SYCL via AMReX.
  - **Can directly read WRF's `wrfinput` and `wrfbdy` files**, so standard GFS/ECMWF data preprocessed with WPS/`real.exe` can drive GPU runs in ERF.
  - Includes convective-capable physics (bulk ice/liquid microphysics, PBL schemes like MYNN/YSU, RRTMGP radiation, Noah-MP land surface) and **Adaptive Mesh Refinement (AMR)**.
  - *Caveat:* Younger ecosystem (born from DOE wind-energy/boundary-layer work), less operationally battle-tested for flash-flood forecasting than WRF, and no turnkey Doppler radar assimilation tool like WRFDA yet.
- **SCREAM (Simple Cloud-Resolving E3SM Atmosphere Model — C++ + Kokkos):**
  - **Not suitable for standalone local forecasting.** Built as a global 3 km climate/atmosphere model inside the full E3SM Earth-system framework, targeting DOE exascale supercomputers.
  - Even in Regionally Refined Mesh (RRM) mode it still simulates the entire globe — overkill for a standalone 300 × 300 km forecast. Best viewed as a C++/Kokkos architecture reference.

*(On the **Julia** side, **`ClimaAtmos.jl`** and **`SpeedyWeather.jl`** are the leading modern non-Fortran physics models.)*

### Quick Summary Takeaway

| Model | Primary Language | GPU Support | Local 300 × 300 km Convective Storm Fit |
| :--- | :--- | :--- | :--- |
| **WRF (WRF-ARW)** | Fortran | Community patches only | **Best turnkey accuracy & ecosystem today** |
| **MPAS (MPAS-LAM)** | Fortran | Native (OpenACC) | **Main modern physics successor to WRF** |
| **UFS (FV3 / RRFS)** | Fortran (+ C++ tools) | High priority in agency stack | Heavy / aimed at large operational agencies |
| **ERF** | Modern C++ (AMReX) | Native (CUDA/HIP/SYCL) | **Best C++/GPU codebase to adopt or build on** |
| **SCREAM** | Modern C++ (Kokkos) | Native (CUDA/HIP/SYCL) | Wrong tool (global supercomputer model; reference only) |

---

### Benchmark Results

- **Fortran WRF v4.8.1 (24h 300 × 300 km convective rainstorm, 9 km / 3 km nested, 8 vCPU High-RAM Colab):** `70.84 min` wall time (`20.33×` real-time speedup, `1.0189 Mcell-steps/s`, peak `83.80 mm` 24h rain / `+19.30 m/s` updraft on `d02`, 0 NaNs/CFL errors). Full report and raw telemetry: [wrf-benchmark/benchmark-report.md](file:///root/downloads/weather-model/wrf-benchmark/benchmark-report.md) ([metrics.json](file:///root/downloads/weather-model/wrf-benchmark/metrics.json)).
- **C++20 WRF-ARW rewrite `wrf_cpp` `v5b_lto` (same 24h real-data inputs, 8 vCPU High-RAM Colab):**
  - **Same-CPU (`AMD EPYC 7B12`, `epyc-probe-2`, matching WRF `9fda98` CPU class):** **`18.57 min` wall time** (`1,114.46 s`, **`77.53×` real-time speedup**, **`88,322 col-steps/s`**, **`3.8862 Mcell-steps/s`** — **`3.81×` faster than Fortran WRF v4.8.1** `70.84 min` and **`1.96×` faster than Xeon**!, **`312.9 MiB` peak RSS** — **`19.7×` less RAM**, `17.48 s` build — `66.7×` faster, `0` NaN/Inf/warnings/CFL across all `25+97` frames, `d02` peak 15-min burst `34.42 mm` vs `31.84 mm`, `>1 mm 18.59%` vs `18.0%`). *(1h same-CPU: `42.32 s`, `85.49×` RT, `4.286 Mcell-steps/s`, `4.18×` vs WRF `177.11 s/hr`.)*
  - **Intel Xeon 2.20 GHz (`wrf-cpp-rewritten`):** `36.48 min` wall time (`2,189.00 s`, `39.47×` RT, `1.9785 Mcell-steps/s` — `1.94×` vs WRF, `2.13×` vs `v4_gold` `77.82 min`, `313.0 MiB` peak RSS, `0` NaN/Inf/warnings/CFL, `d01 PSFC` exact to `0.2 hPa`, `d02` `18.6%` vs `18.0%` `>1 mm`, `4.09%` vs `4.00%` `>10 mm`, peak 15-min burst `34.76 mm` vs `31.84 mm`).
  - *(Note: `wrf_cpp` runs a stripped 6-component convective suite, not the full WRF physics stack.)* Full `v0`–`v5b` report and raw telemetry: [wrf-cpp/benchmark/cpp-benchmark-report.md](file:///root/downloads/weather-model/wrf-cpp/benchmark/cpp-benchmark-report.md) ([metrics_cpp.json](file:///root/downloads/weather-model/wrf-cpp/benchmark/metrics_cpp.json)).


---

## 6. Compiler Watchlist: FTLC (Faster Than Light Compiler)

**FTLC** (`rysana-os/ftlc`, released late December 2026 by Rysana) is an experimental **C23 / C++23** compiler built around a single whole-program pass with its own bundled runtime and standard library.

- **Key highlights:** Reports **40×–400× faster builds** than GCC/Clang by eliminating separate preprocessing, `.o` compilation, and linking; defaults to `-O3` targeting modern x86-64 (Haswell+), ARM64, and WASI; outputs standalone zero-dependency static executables.
- **Why we're waiting for `wrf-cpp`:**
  1. **No OpenMP support:** Explicitly omits OpenMP (`libgomp`/`libomp`), so `wrf-cpp`'s `#pragma omp parallel for` / `#pragma omp simd` loops cannot run multi-threaded under FTLC without refactoring to `std::thread` / a custom thread pool.
  2. **No prebuilt `.so` / `.a` / `.o` linking:** Requires all dependencies as raw source code on one command line, so it cannot link against system `libnetcdf.so` (`io_netcdf.cpp`).
- **Status / Next step:** Hold off on adopting FTLC for `wrf-cpp` **until OpenMP support lands** (optional future experiment before then: single-threaded compile-speed and `test_correctness` benchmark of the NetCDF-free core against `g++ -O3 -march=native -flto`).
