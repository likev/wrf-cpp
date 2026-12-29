# Fortran WRF v4.8.1 Benchmark Report — 300 × 300 km Convective Rainstorm

Real end-to-end CPU benchmark of **WRF-ARW v4.8.1** (`dmpar`, GNU `gfortran`/`gcc 13.3.0`, Open MPI 4.1.6) + **WPS v4.7.0** running a 24-hour two-domain nested convective rainstorm simulation over central Oklahoma (`ref_lat=35.5, ref_lon=-97.5`, `2026-07-15 00:00 UTC` to `2026-07-16 00:00 UTC`).

All raw data, telemetry CSVs, namelists, configure files, and logs are archived alongside this report in [wrf-benchmark/](file:///root/downloads/weather-model/wrf-benchmark/).

---

## 1. Headline Results (24-Hour Production Run, `-np 8`)

| Metric | Value |
| :--- | :--- |
| **Completion status** | `SUCCESS COMPLETE WRF` (`rc=0`, 0 CFL errors, 1 informational warning) |
| **Simulated time** | `24 h` (`86,400 s`) |
| **Wall-clock time** | **`4,250.66 s` (`70.84 min`)** |
| **Real-time speedup** | **`20.33×` faster than real time** |
| **Column-steps / sec** | **`23,156.69 col-steps/s`** (`98,431,200 / 4,250.66 s`) |
| **3D mass cell-steps / sec** | **`1,018,894.2 cell-steps/s` (`1.0189 Mcell-steps/s`)** (`4,330,972,800 / 4,250.66 s`) |
| **CPU utilization (2s `/proc`)** | Avg `770.89%` / Peak `798.6%` (`99.92%` system avg; `/usr/bin/time` `771%`) |
| **Memory (peak RSS tree)** | **`6,150.3 MB`** (avg `6,128.7 MB`, `828,676 KB` max single rank) |
| **Disk I/O (run delta)** | `+6,903 MB` (`6,907.26 MB` written; `wrfout_d01` 1.32 GiB + `wrfout_d02` 5.42 GiB) |
| **Peak `d02` 24h rainfall** | **`83.80 mm`** (peak 15-min burst: **`31.84 mm`** at `2026-07-15_20:45:00`) |
| **Peak `d02` updraft (`W`)** | **`+19.30 m/s`** (downdraft `-8.11 m/s`) |
| **NaN / Inf count (`d01` + `d02`)** | **`0`** across all 25 `d01` + 97 `d02` frames |

> [!NOTE]
> The only warning logged across the entire 24-hour run was informational: `--- WARNING: MYNN is set to mix scalars, turning off scalar_pblmix`.

---

## 2. Hardware & Software Environment

| Component | Details (Colab session `9fda98`, High-RAM CPU) |
| :--- | :--- |
| **CPU** | `AMD EPYC 7B12`, 8 logical CPUs (1 socket × 4 physical cores × 2 threads/core), NUMA node 0 (`0-7`) |
| **Cache** | L1d `4 × 128 KiB`, L1i `4 × 128 KiB`, L2 `4 × 2 MiB`, L3 `16 MiB` shared |
| **ISA flags (key)** | `avx`, `avx2`, `fma`, `f16c`, `sse4_2`, `aes`, `sha_ni` (no AVX-512) |
| **RAM** | `53,467,180 kB` (~`51.0 GiB` total, `0 kB` swap) |
| **Disk** | `226G` overlay (`52G` used / `175G` avail after full run) |
| **OS / Kernel** | Ubuntu `24.04.5 LTS` (Noble), `Linux 6.6.159+ x86_64` |
| **Compilers / MPI** | `gfortran 13.3.0`, `gcc 13.3.0`, `Open MPI 4.1.6` |
| **NetCDF** | `netCDF 4.9.2`, `netCDF-Fortran 4.5.4` |
| **WRF source** | Tag `v4.8.1` (`e209f84a1a811424990a8f2f373a0b77c0d35f0d`) |
| **WPS source** | Tag `v4.7.0` (`5feccecd63384381b6942371c7a837f66e4ccb84`) |

> [!IMPORTANT]
> When comparing against Track B (C++20 rewrite on `wrf-cpp-rewritten`), note the host CPU difference: Track A ran on `AMD EPYC 7B12` (4c/8t, AVX2/FMA), whereas `wrf-cpp-rewritten` runs on `Intel(R) Xeon(R) CPU @ 2.20GHz` (4c/8t, AVX2/FMA).

---

## 3. Model Domain & Physics Configuration

From [namelist.input](file:///root/downloads/weather-model/wrf-benchmark/namelist.input) and [namelist.wps](file:///root/downloads/weather-model/wrf-benchmark/namelist.wps):

- **Projection:** Lambert conformal (`ref_lat=35.5`, `ref_lon=-97.5`, `truelat1=33.0`, `truelat2=38.0`, `stand_lon=-97.5`)
- **Outer domain (`d01`, 9 km):** `e_we=100, e_sn=100, e_vert=45` (`99 × 99 × 44` mass cells), `dx=dy=9000 m`, `dt=36 s` (`2,400` steps / 24h), `history_interval=60 min`, `frames_per_outfile=24`
- **Inner domain (`d02`, 3 km, ~306 × 306 km):** `e_we=103, e_sn=103, e_vert=45` (`102 × 102 × 44` mass cells), `dx=dy=3000 m`, `dt=12 s` (`7,200` steps / 24h), `i_parent_start=34, j_parent_start=34`, `parent_grid_ratio=3`, `parent_time_step_ratio=3`, `feedback=0` (one-way nesting), `history_interval=15 min`, `frames_per_outfile=4`
- **Total work (24h):**
  - Column-steps: `2,400 × (99×99) + 7,200 × (102×102) = 23,522,400 + 74,908,800 = 98,431,200`
  - 3D mass cell-steps: `98,431,200 × 44 = 4,330,972,800`
- **Physics suite:** Thompson microphysics (`mp_physics=8`), Grell-Freitas cumulus (`cu_physics=3` on `d01`, `0` on `d02`), RRTMG LW/SW radiation (`ra_lw=ra_sw=4`, `radt=9 min`), MYNN PBL/surface layer (`bl_pbl_physics=5`, `sf_sfclay_physics=5`), Noah LSM (`sf_surface_physics=2`, 4 soil layers)
- **Dynamics / Boundaries:** non-hydrostatic hybrid vertical (`hybrid_opt=2`, `p_top=5000 Pa`), `w_damping=1`, `damp_opt=3` (`zdamp=5000 m`, `dampcoef=0.2`), 2D Smagorinsky (`diff_opt=1, km_opt=4`), positive-definite moist/scalar advection (`moist_adv_opt=scalar_adv_opt=1`), 5-cell specified lateral boundary (`spec_bdy_width=5`), `interval_seconds=10800` (3-hourly GFS)

---

## 4. Downloads, Compilation & Pipeline Timings

### Data Downloads & Builds
| Step | Wall Time | Peak RSS | Size |
| :--- | ---: | ---: | ---: |
| GFS 3-hourly GRIB2 download | `19.88 s` | — | `4.50 GiB` (`4,834,162,187 B`) |
| `WPS_GEOG` tarball download | `50.01 s` | — | `2.58 GiB` (`2,772,782,816 B`) |
| `WPS_GEOG` extraction | `176.73 s` | — | `28.61 GiB` (`30,721,839,869 B`) |
| Compile **WRF v4.8.1** (`dmpar`) | `19m26.76s` (`1,166.76 s`) | `2,586,992 KB` | `wrf.exe` `54.4 MiB`, `real.exe` `40.0 MiB` |
| Compile **WPS v4.7.0** | `51.56 s` | `163,884 KB` | `geogrid` `0.83 MiB`, `ungrib` `1.29 MiB`, `metgrid` `0.88 MiB` |

### Execution Stages (from `stage_*.json` & `telemetry_*.csv`)
| Stage | Cmd / Ranks | Wall (s) | Avg Proc CPU (%) | Peak Proc CPU (%) | Peak RSS (MB) | Disk Write (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `geogrid` | `mpirun -np 4` | `4.02` | `89.4` | `268.3` | `441.0` | `5.20` |
| `ungrib` | serial (1 rank) | `164.24` | `90.9` | `100.4` | `801.6` | `13,960.47` |
| `metgrid` | `mpirun -np 4` | `150.28` | `388.5` | `400.7` | `187.7` | `250.39` |
| `real` | `mpirun -np 4` | `4.01` | `108.7` | `326.0` | `1,432.9` | `120.61` |
| `probe_1h_np4` (cold) | `mpirun -np 4` | `304.39` | `393.9` | `401.1` | `3,557.6` | `639.86` |
| `probe_1h_np8` (warm) | `mpirun --use-hwthread-cpus -np 8` | `188.49` | `754.5` | `795.8` | `6,128.9` | `283.57` |
| **`wrf_24h` (warm)** | `mpirun --use-hwthread-cpus -np 8` | **`4,250.66`** | **`770.9`** | **`798.6`** | **`6,150.3`** | **`6,907.26`** |

---

## 5. Fair Analysis: `probe_1h_np4` Cold Startup vs `probe_1h_np8` Steady State

A naive wall-time comparison (`304.39 s / 188.49 s = 1.615×`) **overstates** `-np 8` scaling. Inspecting `/content/wrf_bench/run/` and `rsl.out.0000` proves why:

During `probe_1h_np4` (first run with `mp_physics=8`), Thompson microphysics generated **3 binary lookup tables (`373.7 MB` total)** before completing initialization:
- `qr_acr_qg_V4.dat` — `74,966,480 B` (`71.5 MiB`, `2026-12-27 07:54:30 UTC`)
- `qr_acr_qsV2.dat` — `43,764,288 B` (`41.7 MiB`, `2026-12-27 07:54:40 UTC`)
- `freezeH2O.dat` — `254,944,848 B` (`243.1 MiB`, `2026-12-27 07:54:46 UTC`)
*(Pre-linked static file: `CCN_ACTIVATE.BIN`, `35,288 B`.)*

| Run | Wall (s) | `sum(d01)` (s) | Non-step Overhead (s) | `d01` Mean (s) | `d01` Mean excl. 1st 2 (s) | `d02` Mean (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `probe_1h_np4` (cold) | `304.39` | `194.04` | **`110.35`** | `1.9404` | `1.8613` | `0.3872` |
| `probe_1h_np8` (warm) | `188.49` | `185.19` | `3.30` | `1.8519` | `1.7838` | `0.3695` |
| `wrf_24h` (`-np 8`, warm) | `4,250.66` | `4,246.23` | `4.43` | `1.7693` | `1.7665` | `0.3651` |

On actual timestep execution (`sum(d01)`), `-np 8` (hyperthreads on 4 physical cores) is only **`1.048×` faster** than `-np 4` (`194.04 / 185.19`, or `1.043×` excluding the first 2 startup steps). Because the AMD EPYC 7B12 VM has only 4 physical cores, SMT hyperthreading yields ~4.5% extra throughput at ~1.7× higher aggregate MPI RSS (`6.13 GB` vs `3.56 GB`).

---

## 6. Per-Step Timing Statistics (`rsl.out.0000_wrf_24h`)

Parsed from [rsl.out.0000_wrf_24h.txt](file:///root/downloads/weather-model/wrf-benchmark/rsl.out.0000_wrf_24h.txt):

| Domain | Steps | Total (s) | Mean (s) | Median (s) | Min (s) | Max (s) | P95 (s) | First 3 Steps (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`d01` (9 km, includes nested `d02`)** | `2,400` | `4,246.23` | `1.7693` | `1.4839` | `1.1336` | `10.9157` | `3.4313` | `8.46, 1.59, 2.45` |
| **`d02` (3 km, inner nest only)** | `7,200` | `2,629.02` | `0.3651` | `0.3040` | `0.2194` | `4.4458` | `0.5645` | `3.10, 0.27, 0.35` |

- `sum(d01) = 4,246.23 s` vs `wall_s = 4,250.66 s` (`ratio = 0.99896`, diff `-4.43 s`), confirming that WRF's `d01` main step timer wraps its 3 nested `d02` sub-steps.
- `d02` accounts for **`2,629.02 s / 4,246.23 s = 61.9%`** of total integration wall time; `d01` own work + radiation/nesting/I/O accounts for the remaining `38.1%`.
- Radiation spikes (`radt=9 min` = every 15 `d01` steps) explain why `d01` mean (`1.77 s`) > median (`1.48 s`) and P95 reaches `3.43 s`.

---

## 7. Physical Storm Diagnostics (`wrfout_*`)

| Diagnostic | `d02` (3 km, 25 files / 97 frames) | `d01` (9 km, 2 files / 25 frames) |
| :--- | ---: | ---: |
| **NaN / Inf (`T2,U10,V10,W,RAINC,RAINNC,PSFC`)** | **`0`** | **`0`** |
| **Grid shape** | `102 × 102` | `99 × 99` |
| **`T2` min / max** | `290.30 K` (`17.15°C`) / `309.07 K` (`35.92°C`) | `287.94 K` (`14.79°C`) / `309.53 K` (`36.38°C`) |
| **`PSFC` min / max** | `943.89 hPa` / `1,000.19 hPa` | `861.92 hPa` / `1,015.73 hPa` |
| **Max 10 m wind speed** | `13.86 m/s` (`2026-07-15_21:15:00`) | `11.34 m/s` (`2026-07-16_00:00:00`) |
| **Vertical velocity `W` min / max** | `-8.11 m/s` / **`+19.30 m/s`** (`19:30:00`) | `-0.78 m/s` / `+1.38 m/s` (`23:00:00`) |
| **24h total rain max (`RAINC+RAINNC`)** | **`83.80 mm`** | `8.15 mm` |
| **24h total rain mean / p95** | `1.45 mm` / `8.03 mm` | `0.58 mm` / `1.90 mm` |
| **Peak rainfall increment** | **`31.84 mm / 15 min`** (`20:45:00`) | `3.45 mm / 60 min` (`23:00:00`) |
| **Cells `> 1 mm` / `> 10 mm` (24h)** | `17.98%` / `4.00%` | `22.29%` / `0.00%` |

The 3 km convection-allowing nest (`d02`) cleanly resolves an intense afternoon/evening convective storm (`+19.3 m/s` updraft peaking at `19:30 UTC`, `31.8 mm / 15 min` burst at `20:45 UTC`, `13.9 m/s` outflow gusts at `21:15 UTC`, `83.8 mm` 24h peak) that the parameterized 9 km parent grid (`d01`) misses almost entirely (`8.15 mm` peak, `+1.38 m/s` max `W`).

---

## 8. Disk Usage Breakdown (`/content/wrf_bench` on `9fda98`)

| Directory / Artifacts | Exact Bytes | Human Size |
| :--- | ---: | ---: |
| `WPS_GEOG` | `30,721,839,869` | `28.61 GiB` |
| `WPS` (incl. intermediates/binaries) | `7,704,323,553` | `7.18 GiB` |
| `wrfout_d02*` (25 files, 15-min output) | `5,822,723,256` | `5.42 GiB` |
| `data/gfs` (3-hourly GRIB2) | `4,834,162,187` | `4.50 GiB` |
| `wrfout_d01*` (2 files, 60-min output) | `1,413,507,016` | `1.32 GiB` |
| `WRF` (source + build) | `1,265,300,058` | `1.18 GiB` |
| Thompson lookup tables (3 generated `.dat`) | `373,675,616` | `356.37 MiB` |
| `met_em*` | `276,045,912` | `263.26 MiB` |
| `wrfinput_d01` + `wrfinput_d02` + `wrfbdy_d01` | `176,437,396` | `168.26 MiB` |
| **Total `/content/wrf_bench`** | **`55,090,404,888`** | **`51.31 GiB`** |

*Staged real inputs for Track B C++20 rewrite (`wrf-cpp-rewritten:/content/wrf_cpp/real_input/`):*
- `wrfinput_d01`: `47,372,044 B` (`sha256: 74937b2910d834b63274a27137880810b5a0e3c7cf5d619df985be9019c1d163`)
- `wrfinput_d02`: `50,282,104 B` (`sha256: 1a36ca9a6eb18b1c1f05f4b66a4afbfaf754c33e68cbd4e2057819b6161cc293`)
- `wrfbdy_d01`: `78,783,248 B` (`sha256: 80647bb30d0ab9ad20b86a76361e70581f054929d97a8467479d166570a0cb9b`)

---

## 9. Archived Artifacts

- [metrics.json](file:///root/downloads/weather-model/wrf-benchmark/metrics.json)
- [namelist.input](file:///root/downloads/weather-model/wrf-benchmark/namelist.input), [namelist.wps](file:///root/downloads/weather-model/wrf-benchmark/namelist.wps)
- [configure.wrf](file:///root/downloads/weather-model/wrf-benchmark/configure.wrf), [configure.wps](file:///root/downloads/weather-model/wrf-benchmark/configure.wps)
- [rsl.out.0000_wrf_24h.txt](file:///root/downloads/weather-model/wrf-benchmark/rsl.out.0000_wrf_24h.txt)
- Telemetry CSVs: [telemetry_geogrid.csv](file:///root/downloads/weather-model/wrf-benchmark/telemetry_geogrid.csv), [telemetry_ungrib.csv](file:///root/downloads/weather-model/wrf-benchmark/telemetry_ungrib.csv), [telemetry_metgrid.csv](file:///root/downloads/weather-model/wrf-benchmark/telemetry_metgrid.csv), [telemetry_real.csv](file:///root/downloads/weather-model/wrf-benchmark/telemetry_real.csv), [telemetry_probe_1h_np4.csv](file:///root/downloads/weather-model/wrf-benchmark/telemetry_probe_1h_np4.csv), [telemetry_probe_1h_np8.csv](file:///root/downloads/weather-model/wrf-benchmark/telemetry_probe_1h_np8.csv), [telemetry_wrf_24h.csv](file:///root/downloads/weather-model/wrf-benchmark/telemetry_wrf_24h.csv)
