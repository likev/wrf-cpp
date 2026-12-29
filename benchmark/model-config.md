# Model Configuration Reference (`wrf-cpp` & Fortran WRF `v4.8.1`)

Complete reference for the nested 24-hour convective benchmark configuration shared by Fortran WRF `v4.8.1` and C++20 `wrf-cpp`.

- Source configs: [`src/config.hpp`](../src/config.hpp), [`src/boundary.cpp`](../src/boundary.cpp), [`wrf-benchmark/namelist.wps`](wrf-benchmark/namelist.wps), [`wrf-benchmark/namelist.input`](wrf-benchmark/namelist.input)
- Performance & verification results: [cpp-benchmark-report.md](cpp-benchmark-report.md)

---

## 1. Domain Nesting (`d01` vs `d02`)

**Only `d02` is `~300 × 300 km`; `d01` is a `~900 × 900 km` outer parent box** wrapped around `d02`:

```text
+-----------------------------------+  d01: ~891 × 891 km (9 km grid, 99×99×44)
|         driven by GFS (~27 km)    |  dt = 36 s, cumulus ON (cu_physics = 3)
|         +---------------+         |
|         |  d02 (~306km) |         |  d02: ~306 × 306 km (3 km grid, 102×102×44)
|         |  3 km grid    |         |  dt = 12 s (3 substeps / d01 step)
|         |  Oklahoma box |         |  cumulus OFF (explicit storms), driven by d01
|         +---------------+         |
|         (starts at 34,34)         |
+-----------------------------------+
```

| Parameter | `d01` (outer parent) | `d02` (inner nest) |
|---|---|---|
| Physical size | `891 × 891 km` | **`306 × 306 km`** |
| Horizontal spacing (`dx`, `dy`) | `9,000 m` (`9 km`) | `3,000 m` (`3 km`) |
| Staggered WRF dims (`e_we × e_sn × e_vert`) | `100 × 100 × 45` | `103 × 103 × 45` |
| Unstaggered mass cells (`nx × ny × nz`) | `99 × 99 × 44` | `102 × 102 × 44` |
| Columns (`nx × ny`) | `9,801` | `10,404` |
| 3D mass cells (`nx × ny × nz`) | `431,244` | `457,776` |
| Parent domain / nesting start (1-based) | `parent_id=0` | `parent_id=1`, `i_parent_start=34`, `j_parent_start=34` |
| Spatial / temporal nesting ratio | `1:1` | `3:1` (`parent_grid_ratio=3`, `parent_time_step_ratio=3`) |
| Timestep (`dt`) | `36 s` | `12 s` |
| Feedback | — | `feedback=0` (one-way nesting) |
| Lateral BCs | GFS `wrfbdy_d01` (every `3 h`) | Interpolated from `d01` ([`src/boundary.cpp`](../src/boundary.cpp)) |
| Cumulus parameterization | **ON** (`cu_physics=3`, Grell-Freitas) | **OFF** (`cu_physics=0`, explicit convection-permitting) |

**Why both domains are needed:** Jumping directly from global GFS (`0.25° ≈ 27 km`) to `3 km` (`9:1` ratio) creates boundary reflection/noise and slow storm spin-up. Stepping **`27 km (GFS) → 9 km (d01) → 3 km (d02)`** (`3:1` per nest) keeps outer lateral-boundary artifacts `~300 km` outside the Oklahoma target box and supplies dynamically balanced mesoscale inflow to `d02`.

---

## 2. Geographic Projection, Case Window & Forcing Data

- **Map projection:** Lambert Conformal Conic (`map_proj = 'lambert'`)
  - `ref_lat = 35.5°N`, `ref_lon = -97.5°W`
  - `truelat1 = 33.0°N`, `truelat2 = 38.0°N`, `stand_lon = -97.5°W`
- **Target `d02` Oklahoma box:** `34.12–36.88°N`, `-99.19 to -95.81°W` (matches NOAA MRMS & IEM `OK_ASOS` verification box in [observations_ok_20260715.json](observations_ok_20260715.json))
- **Forecast window:** `2026-07-15_00:00:00` → `2026-07-16_00:00:00` UTC (`24 h`, DOY `196`)
- **Initial / boundary forcing:** NOAA GFS `0.25°` GRIB2 (`f000..f024`, 9 files, `interval_seconds = 10800` = every `3 h`, `34` metgrid atmospheric levels, `4` metgrid soil levels)
- **Static geographic fields:** `WPS_GEOG` (`geog_high_res_mandatory.tar.gz`) — `21` MODIS land-use categories (`num_land_cat = 21`), `16` STATSGO soil categories (`soil_cat_stag = 16`), `VEGFRA`, `LAI`, `TMN`, `ALBBCK`, `CANWAT`, terrain `HGT`

---

## 3. Vertical Grid & Soil Layers

- **Atmospheric levels:** `e_vert = 45` staggered `w` levels (`44` mass layers), `p_top = 5,000 Pa` (`50 hPa`), `dzstretch_s = 1.1`
- **Vertical coordinate:** WRF v4 hybrid sigma-pressure (`hybrid_opt = 2`) using `C1H, C2H` (half/mass levels) and `C1F, C2F` (full/`w` levels), following `m_hyb(k) = C1(k) * mut + C2(k)`
- **Lowest model level:** `z_1 ≈ 24.7 m` AGL (domain mean on `d02`)
- **Soil layers (`num_soil_layers = 4`):** thicknesses `dzs = [0.1, 0.3, 0.6, 1.0] m` (`2.0 m` total depth), with deep-soil bottom temperature BC coupled to `TMN`

---

## 4. Time Integration, Dynamics & Boundary Conditions

| Setting | Value | Notes |
|---|---|---|
| Steps per 24 h | `d01`: `2,400`, `d02`: `7,200` | `98,431,200` column-steps; `4,330,972,800` 3D mass cell-steps |
| Time scheme | 3rd-order Runge-Kutta (RK3) | Non-hydrostatic (`non_hydrostatic = .true.`) |
| Acoustic substeps | `6` per RK3 stage | Klemp-Wilhelmson split-explicit; `epssm = 0.1`, `emdiv = 0.1` |
| Advection | 5th-order horiz / 3rd-order vert upwind | Positive-definite moisture & scalars (`moist_adv_opt = 1`, `scalar_adv_opt = 1`); includes `nr, ni, ns, ng` in `wrf-cpp` `v6+` |
| Horizontal diffusion | 2D Smagorinsky (`diff_opt = 1`, `km_opt = 4`) | `d01`: `c_s = 0.25`, `d02`: `c_s = 0.12` (promoted `exp04` default; overridable via `--cs-d02`) |
| Vertical damping | Upper Rayleigh (`damp_opt = 3`, `zdamp = 5,000 m`, `dampcoef = 0.2`) | Plus `w_damping = 1` |
| Lateral boundaries | Davies relaxation (`spec_bdy_width = 5`) | `d01`: specified from `wrfbdy_d01` (`specified = .true.`); `d02`: nested from `d01` (`specified = .false.`) |
| Gravity wave drag (WRF) | `gwd_opt = 1` (`d01`), `0` (`d02`) | WRF baseline only |

### Why `dt = 4×` to `6× dx_km` (CFL Stability Derivation)

`9 km` / `3 km` is the **horizontal grid spacing (`dx`)**, while `dt` (seconds) follows WRF-ARW's **von Neumann / CFL stability limit** (Wicker & Skamarock 2002):

| Rule | `d01` (`dx = 9 km`) | `d02` (`dx = 3 km`) | Notes |
|---|---:|---:|---|
| **`4 × dx_km`** | **`36 s`** | **`12 s`** | Conservative convective default — used by both our Fortran WRF `v4.8.1` baseline and `wrf-cpp` `v0`–`v6.3` (`9,600` steps/24 h) |
| **`6 × dx_km`** | **`54 s`** | **`18 s`** | Standard WRF upper bound over smooth terrain (`1.5×` larger `dt`, `6,400` steps/24 h) |
| `6.67 × dx_km` | `60 s` | `20 s` | Slightly above `6×dx` (`5,760` steps/24 h); viable in weak summer jets (`v7` test) |

1. **Exact RK3 + 5th-order upwind limit:** 1D linear stability reaches $\text{Cr}_{\max} = u_{\max}\Delta t / \Delta x \approx 1.43$. In 3D diagonal flow, keeping per-axis $\text{Cr} \approx 0.6\text{–}1.0$ yields:
   $$\Delta t \le \frac{\text{Cr} \cdot 1000}{u_{\max}} \cdot \Delta x_{\text{km}}$$
2. **Real atmospheric speeds produce `4×`–`6× dx_km`:**
   - Upper-level jet stream ($u_{\max} \approx 80\text{–}100\text{ m/s}$) at $\text{Cr} \approx 0.6$: $\frac{0.6 \times 1000}{100} \approx \mathbf{6 \times \Delta x_{\text{km}}}$.
   - Steep terrain or intense deep convection ($w \approx 25\text{–}35\text{ m/s}$ across $\Delta z \approx 300\text{–}500\text{ m}$) calls for the tighter **`4 × dx_km`** margin.
3. **Acoustic waves are split separately:** Sound waves ($c_s \approx 340\text{ m/s}$) would otherwise force $\Delta t \le 1.5\times\Delta x_{\text{km}}$, so WRF integrates them in fast **Klemp-Wilhelmson acoustic substeps** obeying $c_s\,\Delta t_s / \Delta x \le 1/\sqrt{2} \approx 0.707$.
4. **Why `dt = 60/20 s` stays stable in July Oklahoma:** Weak summer winds ($\max|V| \approx 25\text{–}30\text{ m/s}$) keep horizontal $\text{Cr} \approx 0.20 \ll 1.2$, so the practical ceiling is **vertical updraft CFL** ($w\Delta t/\Delta z \approx 1$, guarded by `w_damping = 1`) and **physics-dynamics splitting accuracy** (avoiding drift between advection and microphysics).

---

## 5. Physics Suite Mapping (Fortran WRF `v4.8.1` vs `wrf-cpp` `v6.3` / `exp04` defaults)

| Component | WRF Namelist | Fortran WRF `v4.8.1` | `wrf-cpp` `v6.3` (`exp04` defaults) |
|---|---|---|---|
| Microphysics | `mp_physics = 8, 8` | Thompson aerosol-aware 2-moment | 2-moment bulk (`qv, qc, qr, qi, qs, qg` + `nr, ni, ns, ng`), KK autoconversion (`kNc = 1e8`), ventilated rain evaporation, size-sorting sedimentation |
| Cumulus | `cu_physics = 3, 0` | Grell-Freitas (`d01`), OFF (`d02`) | Scale-aware Grell-Freitas (`d01`, CIN/depth/lifting trigger + downdraft), OFF (`d02`; optional gray-zone via `--cu-d02-scale`) |
| LW radiation | `ra_lw_physics = 4, 4` | RRTMG LW (`radt = 9 min`) | 6-band correlated-k 2-stream (`D = 1.66`, 8–12 µm window, `radt = 9 min`) |
| SW radiation | `ra_sw_physics = 4, 4` | RRTMG SW (`radt = 9 min`) | 4-band (UV, Vis, NIR-1, NIR-2) Rayleigh/O₃/H₂O + Delta-Eddington clouds, UTC clock parsed from `start_time_str` |
| PBL | `bl_pbl_physics = 5, 5` | MYNN 2.5 | Local Ri-diagnosed PBL (`pblh <= 4,500 m`, `km <= 200`, `kh <= 450 m²/s`) |
| Surface layer | `sf_sfclay_physics = 5, 5` | MYNN surface layer | Beljaars `w*` gustiness, separate unstable `f_h <= 3.5` / `f_m <= 1.2`, WRF `C_zil·κ` thermal roughness `z0h` (`z0_scale = 0.5`), unstable `T2` profile |
| Land surface | `sf_surface_physics = 2, 2` | Noah LSM (4 soil layers) | Noah/Noah-MP-style 4-layer soil + 3-pathway ET (`E_dir` down to `SMCDRY=0.02`, 4-layer Jarvis `E_t` w/ `rcmin_scale=0.8`, wet-canopy `E_c`), deep-soil `TMN` BC, rain interception/infiltration |

---

## 6. Output Schedule & Variables

- **History interval:** `d01` every `60 min` (`frames_per_outfile = 24` → `2` files, `25` frames), `d02` every `15 min` (`frames_per_outfile = 4` → `25` files, `97` frames)
- **Format:** NetCDF4 (classic float32 variables)
- **`wrf-cpp` output variables (`20`):** `Times`, `T2`, `U10`, `V10`, `W`, `T`, `QVAPOR`, `QCLOUD`, `QRAIN`, `QICE`, `QSNOW`, `QGRAUP`, `RAINC`, `RAINNC`, `PSFC`, `SWDOWN`, `GLW`, `HFX`, `QFX`, `TSK`, `PBLH` (`Times` + 20 numeric fields)
- **Typical 24 h disk footprint:** Fortran WRF `6.74 GiB` (`1.32 + 5.42 GiB`); `wrf-cpp` `1.71 GiB` (`0.33 + 1.37 GiB`)

---

## 7. Build Flags, OpenMP Runtime & `v6.3` Tuning CLI Knobs

### CMake Build Options ([`CMakeLists.txt`](../CMakeLists.txt))
- **Standard fast benchmark build (`f32`):**
  ```bash
  cmake -B build_f32 -DCMAKE_BUILD_TYPE=Release \
    -DWRF_USE_FLOAT32=ON -DWRF_OPT_NATIVE=ON -DWRF_OPT_LTO=ON
  ```
- **Precision:** Strict IEEE arithmetic (NO `-ffast-math`). Unit tests run in both `float64` (`WRF_USE_FLOAT32=OFF`) and `float32` (`ON`) — `18/18` (`9/9` each).
- **OpenMP runtime pinning (matching 4c/8t `AMD EPYC 7B12`):**
  ```bash
  OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=ACTIVE \
    ./build_f32/wrf_cpp --input-dir <in> --output-dir <out> --hours 24 --threads 8
  ```

### `PhysicsTuning` CLI Flags (`v6.3`, defaults promoted to `exp04`)

| CLI Flag | Default (`exp04`) | Scope | Purpose |
|---|---:|---|---|
| `--pbl-cloud-cap <0\|1>` | `0` | `d01` + `d02` | Stop `pblh` search below lowest level with `qc > 1e-5` |
| `--pblh-max <m>` | `4500.0` | `d01` + `d02` | Maximum daytime PBL height |
| `--km-max <m²/s>` | `200.0` | `d01` + `d02` | Maximum PBL momentum eddy viscosity |
| `--kh-max <m²/s>` | `450.0` | `d01` + `d02` | Maximum PBL scalar eddy diffusivity |
| `--kbg-free <m²/s>` | `0.5` | `d01` + `d02` | Free-tropospheric background diffusivity |
| `--fm-max <val>` | `1.2` | `d01` + `d02` | Unstable momentum stability-factor cap |
| `--z0-scale <val>` | `0.5` | `d01` + `d02` | Multiplier on land roughness length `z0` |
| `--smcdry <m³/m³>` | `0.02` | `d01` + `d02` | Air-dry bare-soil evaporation floor |
| `--rcmin-scale <val>` | `0.8` | `d01` + `d02` | Multiplier on minimum stomatal resistance `r_cmin` |
| `--phiu-scale <val>` | `0.65` | `d01` + `d02` | Unstable 2-m temperature profile coefficient |
| `--evap-scale <val>` | `1.0` | `d01` + `d02` | Multiplier on ventilated rain evaporation rate |
| `--mp-nc <m⁻³>` | `1.0e8` | `d01` + `d02` | Continental cloud-droplet number concentration `N_c` |
| `--cu-d02-scale <val>` | `0.0` | `d02` only | Optional gray-zone cumulus scaling on `d02` (`0` = OFF) |
| `--cs-d02 <val>` | `0.12` | `d02` only | Smagorinsky horizontal-diffusion constant on `d02` (`d01` = `0.25`) |
