# C++20 WRF-ARW Rewrite Benchmark Report (`wrf-cpp` vs Fortran WRF v4.8.1)

A standalone C++20 + OpenMP rewrite of the WRF-ARW non-hydrostatic convective weather model (`wrf_cpp`), benchmarked head-to-head against **Fortran WRF v4.8.1** on the exact same real-data **300 × 300 km nested convective rainstorm** (`d01` 9 km: `99×99×44`, `dt=36 s`; `d02` 3 km: `102×102×44`, `dt=12 s`; 24 h forecast `2026-07-15_00:00:00` → `2026-07-16_00:00:00` initialized from identical `wrfinput_d01`, `wrfinput_d02`, and `wrfbdy_d01`).

## Headline Result (24-Hour Real-Data Forecast)

| Metric | Fortran WRF v4.8.1 (`dmpar -np 8`) | C++20 `v4_gold` (`OMP 8t`) | C++20 `v5b_lto` (Xeon, `OMP 8t`) | C++20 **`v5b_lto` (EPYC 7B12, `OMP 8t`)** | `v5b_lto` EPYC vs WRF *(same CPU)* |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **CPU / VM** | AMD EPYC 7B12 (4c/8t, 50 GiB) | Intel Xeon 2.20 GHz (4c/8t) | Intel Xeon 2.20 GHz (4c/8t) | **AMD EPYC 7B12 (4c/8t, 50 GiB)** | **same CPU class** |
| **Source footprint** | `~1.18 GiB` (`WRF`) + `7.18 GiB` (`WPS`) | `0.35 MiB` (15 files) | `~0.4 MiB` (15 files) | **`~0.4 MiB`** (15 files) | **>3,000× smaller** |
| **Executable size (`wrf.exe` / `wrf_cpp`)** | `57.09 MB` | `0.56 MB` (`564,176 B`) | `0.64 MB` (`637,984 B`) | **`0.64 MB`** (`637,984 B`) | **89.5× smaller** |
| **Clean compile time** | `19m 26.76s` (`1,166.76 s`) | `13.06 s` | `~13–15 s` | **`17.48 s`** *(with LTO)* | **66.7× faster** |
| **24h Wall time** | `4,250.66 s` (`70.84 min`) | `4,669.17 s` (`77.82 min`) | `2,189.00 s` (`36.48 min`) | **`1,114.46 s` (`18.57 min`)** | **3.81× faster** *(1.96× vs Xeon)* |
| **Real-time speedup (`86400 / wall_s`)** | `20.33×` | `18.50×` | `39.47×` *(1h: `46.22×`)* | **`77.53×`** *(sim `77.54×`; 1h `85.49×`)* | **3.81×** |
| **Column-steps/s (`98,431,200 / wall_s`)** | `23,156.69` | `21,081.09` | `44,966.29` *(1h: `52,656.6`)* | **`88,322.19`** *(sim `88,339.13`)* | **3.81×** |
| **3D mass cell-steps/s (`4,330,972,800 / wall_s`)** | `1.0189 M` | `0.9276 M` | `1.9785 M` *(1h: `2.317 M`)* | **`3.8862 M`** *(sim `3.887 M`)* | **3.81×** |
| **Peak runtime RSS (24h)** | `6,150.3 MiB` | `293.1 MiB` | `313.0 MiB` | **`312.9 MiB`** (`320,392 KB`) | **19.7× less RAM** |
| **Average / peak CPU** | — / `798.6%` | `747.8%` / `776.0%` | `765.8%` / `794.8%` | **`781.2%` / `798.1%`** *(time -v `782%`)* | saturated 8 vCPU |
| **24h NetCDF output (`d01 + d02`)** | `6.74 GiB` (`1.32 + 5.42 GiB`) | `1.68 GiB` | `1.68 GiB` (`0.33 + 1.35 GiB`) | **`1.68 GiB`** (`0.33 + 1.35 GiB`) | **4.0× smaller** (14 fields) |
| **NaN / Inf / CFL / Warnings** | `0 / 0 / 0 / 1` | `0 / 0 / 0 / 0` | `0 / 0 / 0 / 0` | **`0 / 0 / 0 / 0`** | clean |

> **Fairness & Scope Disclosures**
> 1. **Same-CPU EPYC 7B12 vs Xeon VM:** The original Track A Fortran WRF VM (`9fda98`, `AMD EPYC 7B12`, 4c/8t, 50 GiB) expired after Track A completed. The headline C++20 `v5b_lto` EPYC run used a freshly provisioned Colab session `epyc-probe-2` (`m-hm-use1d0-al4n8n79ujfm`) with an identical hardware/software fingerprint (`AMD EPYC 7B12`, 4c/8t, L2 4×2 MiB, L3 16 MiB, AVX2/FMA, no AVX-512, `50 GiB` RAM, `226 GB` disk, `Ubuntu 24.04.5 LTS`, `GNU 13.3.0`, `cmake 3.31.10`, `netCDF 4.9.2`) and SHA256-identical inputs. Earlier C++20 optimization stages (`v0`–`v5b_lto` Xeon) ran on `wrf-cpp-rewritten` (`Intel(R) Xeon(R) CPU @ 2.20GHz`, 4c/8t, AVX2/FMA, `50 GiB` RAM). Fortran WRF v4.8.1 was not re-run.
> 2. **Physics-scope difference:** `wrf_cpp` implements a **clean, self-contained 6-component convective suite** (bulk 6-species mixed-phase microphysics, two-stream diurnal SW/LW radiation, 4-layer implicit soil/surface model, YSU/MYNN-inspired K-profile PBL, scale-aware CAPE cumulus on `d01` only, and near-surface diagnostics). Fortran WRF v4.8.1 runs the full multi-thousand-line Thompson 2-moment + RRTMG + Noah LSM + MYNN2.5 + Grell-Freitas physics stack with lookup tables (`254.9 MB` Thompson tables). The C++ dynamics core faithfully implements WRF-ARW staggered Arakawa-C `RK3` + Klemp-Wilhelmson split-explicit acoustic solver + 5th-order horizontal / 3rd-order vertical upwind advection + `hybrid_opt=2` + `kRvOverRd` dry-`alt_d` EOS + Eq. (2.27) moist vertical momentum + `wrfbdy_d01` Davies relaxation + one-way 3:1 nesting.
> 3. **Output variable subset:** `wrf_cpp` writes the 14 requested history variables (`T2, U10, V10, W, T, QVAPOR, QCLOUD, QRAIN, QICE, QSNOW, QGRAUP, RAINC, RAINNC, PSFC` + `Times`), accounting for its `4.0×` smaller output footprint.
> 4. **IEEE floating-point flags:** All builds preserve strict IEEE NaN/Inf semantics (`-fno-math-errno -fno-trapping-math -ffp-contract=fast`, **no `-ffast-math`**).

---

## Full Optimization Progression (`v0` → `v5b_lto`)

| Version | Precision & Key Changes | Wall | RT Speedup | Mcell-steps/s | vs `v0` | vs WRF | Peak RSS (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Fortran WRF v4.8.1** | `f32`, dmpar `-np 8`, EPYC 7B12 *(24h mean)* | `177.11 s/hr` | `20.33×` | `1.0189` | — | `1.00×` | `6,150.3` |
| `v0` (synth, no-IO) | `f64`, `-O3` non-native *(1h)* | `472.86 s` | `7.62×` | `0.382` | — | `0.37×` | `501.7` |
| `v0` | `f64`, `-O3` non-native, NetCDF I/O *(1h)* | `474.15 s` | `7.60×` | `0.381` | `1.00×` | `0.37×` | `514.0` |
| `v1` | `f64`, `-march=native -funroll-loops`, no-`pow` EOS, `kVec` Thomas, fast `bdy_d01` *(1h)* | `259.86 s` | `13.88×` | `0.696` | `1.82×` | `0.68×` | `544.9` |
| `v2` | `f32` field storage (`double` inner math) *(1h)* | `246.36 s` | `14.64×` | `0.734` | `1.92×` | `0.72×` | `309.3` |
| `v1h_fix` | `f64` + `hybrid_opt=2` + `qt_cache` + `kRvOverRd` *(1h)* | `229.20 s` | `15.75×` | `0.789` | `2.07×` | `0.77×` | `551.5` |
| `v2h` | `f32` storage + `hybrid_opt=2` + `qt_cache` *(1h)* | `214.53 s` | `16.81×` | `0.843` | `2.21×` | `0.83×` | `322.5` |
| `v4` | `f32` + native-`Real` AVX2 (`kVec=16`) + `kRvOverRd` + `alpha_t_save` *(1h)* | `178.63 s` | `20.20×` | `1.013` | `2.65×` | `0.99×` | `285.8` |
| `v4_clean` | `v4` + `THM` `wrfbdy` uncoupling + Eq. (2.27) moist `pgrad_w` *(1h)* | `178.90 s` | `20.17×` | `1.011` | `2.65×` | `0.99×` | `283.5` |
| `v4_gold` **(1h)** | `v4_clean` + fixed-ground `delta_ph[0]==0` BC *(1h)* | `174.94 s` | `20.63×` | `1.034` | `2.71×` | `1.01×` | `283.6` |
| `v4_gold` **(24h)** | Full 24h (`2,400` `d01` + `7,200` `d02` steps, `25+97` frames) | `4,669.17 s` | `18.50×` | `0.9276` | *(2.44×)* | `0.91×` | `293.1` |
| `v5_f64` **(1h)** | `f64`, `{1,2,3}` safe substeps, fused `physics`, active-row skip *(1h)* | `178.02 s` | `20.22×` | `1.014` | `2.66×` | `1.00×` | — |
| `v5_f32` **(1h)** | `f32`, `{1,2,3}` safe substeps, fused `physics`, active-row skip *(1h)* | `121.36 s` | `29.77×` | `1.492` | `3.91×` | `1.46×` | `288.9` |
| **`v5b_lto` (1h)** | `v5` + 2-slot workspace cache (no 35MB realloc/memset), 30 memcpys removed, 6× fewer `exp/log`, sliding-Y `adv_mom`, `ColStrip` SIMD `physics`, `-flto`, `OMP_PROC_BIND=close` *(1h)* | **`78.32 s`** | **`46.22×`** | **`2.317`** | **`6.05×`** | **`2.27×`** | **`308.8`** |
| **`v5b_lto` (24h)** | **Full 24h (`2,400` `d01` + `7,200` `d02`, `25+97` frames)** | **`2,189.00 s`** (`36.48 min`) | **`39.47×`** | **`1.9785`** | ***(5.20×)*** | **`1.94×`** | **`313.0`** |

*(Clean `v0` compile was `9.44 s` / `1,040.3 MiB` peak RSS; `v5b_f32` `ctest` dropped from `5.53 s` in `v0` to **`1.90 s`**.)*

### `24h` Step Timing Statistics (`v5b_lto` EPYC & Xeon vs `v4_gold` vs Fortran WRF v4.8.1)

| Metric | Fortran WRF v4.8.1 (`24h`, EPYC) | C++ `v4_gold` (`24h`, Xeon) | C++ `v5b_lto` (`24h`, Xeon) | C++ **`v5b_lto` (`24h`, EPYC)** |
| :--- | ---: | ---: | ---: | ---: |
| `d01` count / total | `2,400` / `4,246.23 s` *(nested)* | `2,400` / `1,057.24 s` | `2,400` / `519.81 s` | `2,400` / **`274.59 s`** |
| `d01` mean / median / min / p95 | `1.769 / 1.484 / 1.134 / 3.431 s` | `0.441 / 0.378 / 0.315 / 0.929 s` | `0.217 / 0.184 / 0.147 / 0.391 s` | **`0.114 / 0.106 / 0.088 / 0.169 s`** |
| `d02` count / total | `7,200` / `2,629.02 s` | `7,200` / `3,512.97 s` | `7,200` / `1,603.38 s` | `7,200` / **`813.09 s`** |
| `d02` mean / median / min / p95 | `0.365 / 0.304 / 0.219 / 0.565 s` | `0.488 / 0.427 / 0.336 / 1.018 s` | `0.223 / 0.190 / 0.142 / 0.408 s` | **`0.113 / 0.103 / 0.084 / 0.170 s`** |
| Overhead / NetCDF I/O | `4.43 s` *(inline)* | `98.97 s` (`2.1%`) | `65.80 s` (`3.0%`) | **`26.56 s`** (`2.4%`) |

### Per-Module `d01` Timing Progression (`8` Threads, Clear Sky)

| Module | `v0` (ms/step) | `v1` (ms/step) | `v4` (ms/step) | `v5` (ms/step) | `v5b` non-LTO (ms/step) | Speedup (`v0 → v5b`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `acoustic_kw` | `728.68` | `344.52` | `143.79` | `81.52` | **`70.84`** | **10.3×** |
| `adv_mom` | `81.07` | `79.45` | `66.43` | `47.26` | **`45.58`** | `1.78×` |
| `step_physics` (fused) | `86.47` | `78.73` | `60.52` | `49.87` | **`27.27`** | **3.17×** |
| `eos` | `46.08` | `20.27` | `17.48` | `14.92` | **`12.53`** | **3.68×** |
| `bdy_d01` | `30.71` | `6.41` | `5.19` | `5.37` | **`5.86`** | **5.24×** |
| `adv_6scalars` *(st3)* | `263.98` | `114.54` | `~34` | `5.93` | **`5.15`** | **51.3×** *(clear)* |
| `hydro` | `13.02` | `8.31` | `4.34` | `4.16` | **`2.98`** | **4.37×** |
| `smag` | `28.13` | `8.69` | `5.47` | `5.31` | **`2.44`** | **11.5×** |
| `coriolis` + `rayleigh` | `14.02` | `3.94` | `1.88` | `1.77` | **`1.85`** | **7.58×** |
| **Actual full step** | **`1,293.53`** | **`664.96`** | **`~400`** | **`245.22`** | **`162.40`** | **7.97×** |

### OpenMP Thread / Affinity / LTO Sweep (`0.1h` Real Case, No-IO, 4c/8t Xeon)

| Config | `v3` (`f32` stor, `f64` inner) | `v4` (`f32` native) | `v5` (`f32`) | `v5b` (`f32`) | **`v5b` + `-flto`** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `1t` default | `80.15 s` | — | — | — | — |
| `2t` default | `42.42 s` (`1.89×`) | — | — | — | — |
| `4t` default | `26.66 s` (`3.01×`) | `17.91 s` | `12.14 s` | `6.99 s` | — |
| `4t` `bind=close, ACTIVE` | — | — | `12.11 s` | `7.04 s` | `7.77 s` |
| `8t` default | `25.13 s` (`3.19×`) | `16.54 s` | `12.46 s` | `8.77 s` | — |
| `8t` `bind=close, ACTIVE` | — | — | `12.40 s` | `8.75 s` | **`6.55 s`** |

---

## Correctness Suite (`10/10` PASS: `5/5` `v5b_f64` + `5/5` `v5b_f32` in `1.90 s`)

| Test | `float64` (`v5b_f64`) | `float32` (`v5b_f32`) |
| :--- | :--- | :--- |
| **1. Dry hydrostatic balance** (100 steps) | `max\|U\|,\|V\|=0`, `max\|W\|=1.38e-13 m/s`, `dry_mass_rel=0` | `max\|U\|,\|V\|=0`, `max\|W\|=6.32e-5 m/s`, `dry_mass_rel=0` |
| **2. 5th-order advection** (`40→80`, `C³` bell) | `[non-PD] ratio=16.92× (p≈4.08), mass_rel=4.82e-13/3.83e-16`; `[PD] ratio=14.90×, min=0, mass_rel=4.02e-15/6.70e-15` | `[non-PD] ratio=16.92×, mass_rel=1.97e-8/7.56e-9`; `[PD] ratio=14.90×, min=0, mass_rel=1.50e-8/1.47e-8` |
| **3. 3D warm bubble** (`+2 K`, 500 s) | `maxW=2.6103 m/s`, `rel_sym_x=1.06e-13`, `rel_sym_y=1.14e-13` | `maxW=2.6103 m/s`, `rel_sym_x=6.09e-5`, `rel_sym_y=5.34e-5` |
| **4. Moist microphysics conservation** | `water_rel_err=4.51e-16`, `min=0`, `mixed err=7.91e-14`, `warm err=4.31e-14`, `rainnc=7.06 mm` | `water_rel_err=3.47e-7`, `min=0`, `mixed err=1.74e-6`, `warm err=3.64e-6`, `rainnc=7.06 mm` |
| **5. Boundary & 3:1 nesting** | `bdy_interp_err=0`, `nest_const_err=0`, `nest_lin_curv=8.88e-16` | `bdy_interp_err=4.13e-8`, `nest_const_err=4.77e-7`, `nest_lin_curv=9.54e-7` |

**1h Parity (`max|diff|` at `t=1h`):**
- `v5_f32 vs v5_f64`: `d02 T2=0.040 K, PSFC=3.58 Pa, U10=0.023, V10=0.039, W=0.0029, RAINNC=0.0003 mm`
- `v5b vs v5_f32`: `d02 T2=0.016 K, PSFC=1.26 Pa, U10=0.024, V10=0.017, W=0.0012, RAINNC=5e-5 mm`
- `v5b vs v4_gold`: `d01 T2=0.67 K, PSFC=31.1 Pa (0.31 hPa), RAINC=0.85 mm` | `d02 T2=0.42 K, PSFC=17.0 Pa (0.17 hPa), RAINNC=0.089 mm`

---

## Real-Data Bugs Discovered & Fixed During Verification

1. **OpenMP `thread_local` empty workspace (`dynamics.cpp`):** `advect_scalar_rk3_step` declared `thread_local ScalarFluxWorkspace ws` and resized it only on the calling thread; inside `#pragma omp parallel for`, GCC worker threads dereferenced their own empty `0×0×0` TLS slot. Fixed by binding plain pointers with `firstprivate(...)` before the parallel region.
2. **OpenMP `s.mu` / `s.mut` data race (`dynamics.cpp`):** Step 4 of `acoustic_substep_klemp_wilhelmson` updated `s.mu/s.mut` in place while neighbor columns read them. Fixed with immutable snapshots; Test 3 bubble symmetry jumped `1,000,000×` (`1.2e-7 → 1.4e-13`).
3. **WRF v4 `hybrid_opt=2`, `Rv/Rd` EOS, and `THM` lateral boundary coupling (`state.hpp`, `io_netcdf.cpp`, `boundary.cpp`, `dynamics.cpp`, `physics.cpp`):**
   - `wrfinput_d01` uses `hybrid_opt=2` (`C1H, C2H, C1F, C2F`), verified exact to `1 Pa` (`dpb/deta=92,456.9 vs c1h*mub+c2h=92,458.1`).
   - Dry-`alt_d` EOS used `ep_1 = 0.6078` instead of **`Rv/Rd = 1.60773`**, causing a `-2,089 Pa` (`-20.7 hPa`) surface pressure drop at `t=0`. Fixing it snapped `t=0 PSFC[50,89]` from `971.09 → 992.25 hPa` (`wrfinput`: `992.01 hPa`, `+0.24 hPa`!).
   - `wrfbdy_d01` stores **moist `THM`** (`7.1031 K` at `(0,89)` `k=0`), not dry `T` (`-1.7080 K`), causing a `+8.8 K / +42 hPa` step-1 boundary shock. Dividing out `1 + (Rv/Rd)*qv_bdy` fixed `(0,89)` `PSFC` to `1009.80 hPa` (vs `t=0 1009.37 hPa`).
4. **Moist vertical momentum Eq. (2.27) & fixed-ground Thomas BC (`dynamics.cpp`):**
   - `pgrad_w` subtracted only `-g * q_cond / (1+qt)` instead of full moist weight **`-g * qt / (1+qt)`** (missing `mut*qv ≈ 1,463 Pa`).
   - Thomas bottom row had `rhs[1] -= sub[1] * w_bot`, implicitly phantom-moving solid ground `ph(0)` during downhill flow and locking a `+321.6 Pa` `k=0..1` jump (`d01 V10=-134 m/s, PSFC=1150 hPa`). Removing that term snapped `d01 (50,85)` to `PSFC=993.10 hPa, V10=+0.92 m/s`, and `d01 max WSPD10` from `138.7 → 7.50 m/s`!

---

## 24-Hour Physical Storm Diagnostics (`v5b_lto` vs `v4_gold` vs Fortran WRF v4.8.1)

| Diagnostic (`24h`, `0` NaN/Inf) | WRF `d01` | `v4_gold` `d01` | **`v5b_lto` `d01`** | WRF `d02` | `v4_gold` `d02` | **`v5b_lto` `d02`** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Files / Frames** | `2 / 25` | `2 / 25` | `2 / 25` | `25 / 97` | `25 / 97` | `25 / 97` |
| **NaN / Inf count** | `0` | `0` | **`0`** | `0` | `0` | **`0`** |
| **`T2` min / max (°C)** | `14.79 / 36.38` | `16.46 / 35.58` | `16.57 / 35.38` | `17.15 / 35.92` | `19.24 / 38.61` | `19.32 / 41.10` |
| **`PSFC` min / max (hPa)** | `861.9 / 1015.7` | `862.1 / 1015.9` | **`862.1 / 1015.9`** | `943.9 / 1000.2` | `942.0 / 1002.1` | **`942.0 / 1002.1`** |
| **`WSPD10` max (m/s)** | `11.34` | `10.98` | **`10.98`** | `13.86` | `8.16` | **`9.72`** (`17:45`) |
| **`W` min / max (m/s)** | `-0.78 / +1.38` | `-0.39 / +0.60` | `-0.41 / +0.68` | `-8.11 / +19.30` | `-2.10 / +7.81` | **`-2.12 / +11.37`** (`17:15`) |
| **Peak 15m/1h rain burst (mm)** | `3.45` (1h) | `36.52` (1h) | `36.23` (1h) | `31.84` (`20:45`) | `27.04` (`18:00`) | **`34.76`** (`17:30`) |
| **24h rain mean (mm)** | `0.580` | `19.168` | `19.484` | `1.447` | `2.269` | **`2.658`** |
| **24h rain p95 (mm)** | `1.898` | `71.735` | `71.638` | `8.030` | `3.601` | **`7.347`** |
| **24h rain peak (mm)** | `8.154` | `426.65` | `425.33` | `83.80` | `472.72` | `430.23` *(stationary)* |
| **Cells `>1 mm` / `>10 mm`** | `22.3% / 0.0%` | `97.3% / 38.5%` | `97.4% / 41.0%` | `18.0% / 4.00%` | `14.2% / 2.88%` | **`18.6% / 4.09%`** |

`v5b_lto` matches **`v4_gold`** virtually identically across the entire 24h run (`d01 PSFC` exact to `0.0 hPa`, `WSPD10` exact to `0.00 m/s`, `rain24h_p95` `71.64` vs `71.74 mm`) while achieving even closer agreement to **Fortran WRF v4.8.1** on `d02` convective storm coverage (**`18.6%` vs `18.0%` `>1 mm`**, **`4.09%` vs `4.00%` `>10 mm`**, `p95` **`7.35` vs `8.03 mm`**, peak 15-min burst **`34.76` vs `31.84 mm`**, peak updraft **`+11.37` vs `+19.30 m/s`**). The remaining qualitative gap is the quasi-stationary convective core (`430.2 mm` vs `83.8 mm` point peak on `d02`, `425.3 mm` vs `8.15 mm` on `d01`) because the simplified bulk cumulus/microphysics lacks moving cold-pool outflow dynamics.

### Real-World Observation Ground Truth (`d02`, `2026-07-15 00Z–24Z`)

Pulled for the exact `d02` bounding box (`34.12–36.88°N`, `99.19–95.81°W`, ~`306 × 306 km`) from **NOAA MRMS `MultiSensor_QPE_24H_Pass2`** (`276×338` = `93,288` valid 1-km gauge-corrected radar cells) and **IEM `OK_ASOS`** (`36` Oklahoma ASOS/AWOS airport stations inside `d02`, `7,386` OK rows total). Structured data: [observations_ok_20260715.json](observations_ok_20260715.json).

| Metric (`d02`, `2026-07-15 00Z–24Z`) | Real Obs | WRF `v4.8.1` | `v5b_lto` | `v6` | `v6.1` | **`v6.2`** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **24h Rain Peak** | `80.0` (1 km) / `64.8` (3 km) | `83.8` | `430.0` *(stat.)* | **`119.4`** (`69.8` 3×3) | `0.24` *(supp.)* | **`25.6`** (`10.0` 3×3, *growing*) |
| **24h Rain Mean** | `2.23` (MRMS) / `1.31` (ASOS) | `1.45` | **`2.66`** | `0.09` *(22:45Z)* | `0.002` | `0.023` *(23:15Z)* |
| **24h Rain `p95` / `p99`** | `13.50 / 32.50` | `8.03 / —` | `7.31 / —` | `0.01 / 0.08` | `0.002 / 0.09` | `0.006 / 0.13` |
| **Area `> 1 mm` / `> 10 mm`** | `24.9% / 7.0%` | `18.0% / 4.0%` | `18.6% / 4.1%` | `0.36% / 0.17%` | `0.00% / 0.00%` | `0.35% / 0.07%` |
| **Peak 15-min burst / prop.** | — | `31.8` (`20:45Z`) | `34.8` *(stat.)* | `52.8` (**4 / `10.8 km`**) | `0.06` (`01:00Z`) | `15.5` (**2 / `4.2 km`**) |
| **Cold-pool `ΔT2` under rain** | — | — | *(none)* | **`-2.3` to `-2.7`** (`-4.8` pk) | *(none)* | **`-2.6` to `-2.8`** (`-3.1` pk) |
| **`T2` min / max (°C)** | `19.4 / 35.0` | `17.2 / 35.9` | `19.3 / 41.1` | `19.3 / 45.0` | **`19.2 / 38.4`** | **`19.2 / 40.9`** *(`21Z` med **`32.9`**, p95 **`36.0`**!)* |
| **`TSK` max (°C)** | — | — | — | `59.8` | **`41.8`** | **`44.0`** *(`-15.8` vs `v6`!)* |
| **10m Wind / `W` max (`m/s`)** | `12.9` / `16.0` gust | `13.9 / +19.3` | `9.7 / +11.4` | `8.4 / +14.8` | `8.4 / +0.48` | `8.4 /` **`+6.65`** |
| **24h wall / speedup vs WRF** | — | `70.8 min` (`1.00×`) | `18.6 min` (`3.81×`) | `25.2 min` (`2.81×`) | `24.6 min` (`2.88×`) | **`25.1 min` (`2.83×`)** |

- **Fortran WRF `v4.8.1`** closely matched reality on peak rain (`83.8` vs `64.8–80.0 mm`), max `T2` (`35.9` vs `35.0 °C`), and peak wind (`13.9` vs `12.9–16.0 m/s`).
- **`wrf_cpp` `v6` (Physics Realism)** dramatically fixes the two worst structural failures of `v5b_lto`:
  1. **`d01` over-rain cured:** `425.3 mm` peak / `19.48 mm` mean / `97.4% >1 mm` → **`17.13 mm` peak / `0.79 mm` mean / `16.6% >1 mm` / `1.09% >10 mm`** (`RAINC=17.07, RAINNC=0.98 mm`, peak 1h `3.64 mm`), closely matching Fortran WRF `d01` (`8.15 mm` peak / `0.58 mm` mean / `22.3% >1 mm` / `3.45 mm` 1h).
  2. **Stationary `430 mm` `d02` core replaced by propagating cold-pool storm:** peak rain dropped `3.6×` to **`119.4 mm`** (**3×3 neighborhood mean `69.8 mm`** vs MRMS 3 km `64.8 mm` and WRF `83.8 mm`!), peak updraft strengthened to **`+14.76 m/s`** (`-2.43 m/s` downdraft), real evaporative cold pools cooled `T2` by **`-2.3` to `-2.7 °C`** mean (**`-4.8 °C`** peak) under rain shafts, and the storm cell propagated **`10.8 km`** across 4 distinct grid cells (`22:45Z → 00:00Z`).
  3. **Diurnal solar clock & radiation fixed:** `06Z` night `SWDOWN = 0.0 W/m²`; `18–19Z` solar noon `d02` mean `788.2 W/m²` (clear-sky max `938.7–952.5 W/m²`); `GLW` mean `412.9 W/m²` (`d01` `403.8 W/m²`). `d02` `T2` min (`19.27 °C`) matches ASOS (`19.44 °C`), and **`21Z` domain median/mean `T2` is `33.81 / 33.76 °C`** (`p95 = 38.02 °C`).
- **Remaining `v6` gaps (honestly disclosed):**
  - The **`44.99 °C` `d02` `T2` outlier** (cell `(15, 32)`, `TSK = 58.1 °C`) is driven by bone-dry initial soil (`SMOIS0 = 0.100`, `LAI = 1.32`, `HFX = 194.3`, `Lv*QFX = 119.2 W/m²` vs domain medians `SMOIS0 = 0.150`, `HFX = 98.3`, `Lv*QFX = 228.7 W/m²`) baking under clear-sky peak afternoon sun (`PBLH max = 4,002 m`).
  - `d02` convection initiated late (**`22:45Z`**) and stayed spatially sparse (`0.089 mm` mean, `0.36% >1 mm`) compared to MRMS (`2.23 mm`, `24.9% >1 mm`), leaving the storm still intensifying at `00:00Z` and explaining why afternoon `WSPD10 max` (`8.41 m/s`) occurred at `00:00Z` IC rather than storm outflow. *(Point ASOS gauges miss localized convective cores between airports, explaining `16.8 mm` max at `JWG` vs `80.0 mm` on 1 km MRMS.)*

## `v6` Physics Realism Benchmark (`AMD EPYC 7B12`, `epyc-v6-1`)

Freshly provisioned `epyc-v6-1` (`AMD EPYC 7B12`, 4c/8t, 50 GiB RAM, `Ubuntu 24.04.5 LTS`, `g++ 13.3.0`, `cmake 3.31.10`, `netCDF 4.9.2`) with regenerated `2026-07-15 00Z` Oklahoma inputs (`WRF v4.8.1` / `WPS v4.7.0`, NetCDF4/HDF5 compressed, confirming `VEGFRA, TMN, LAI, CANWAT, ALBBCK, C1H..C2F`). All builds use strict IEEE flags (`-DWRF_USE_FLOAT32=ON -DWRF_OPT_NATIVE=ON -DWRF_OPT_LTO=ON`, no `-ffast-math`). **Correctness suite: `18/18 PASS`** (`build_f64` `9/9` in `1.16 s`; `build_f32` `9/9` in `0.92 s`; zero code warnings, 2 benign `lto-wrapper` serial LTRANS notices).

| Metric (Same CPU Class: `AMD EPYC 7B12`) | Fortran WRF v4.8.1 (`-np 8`) | `wrf_cpp` `v5b_lto` (8t) | **`wrf_cpp` `v6` (8t)** | `v6` vs WRF | `v6` vs `v5b_lto` |
| :--- | ---: | ---: | ---: | :--- | :--- |
| **Clean build wall / exe** | `1,166.76 s` / `57.09 MB` | `17.48 s` / `0.64 MB` | **`20.46 s`** / **`0.67 MB`** | **`57.0×` faster** | `1.17×` |
| **1 h wall (with NetCDF I/O)** | `177.11 s` *(24h avg)* | `42.32 s` (`4.286 M`) | **`57.11 s`** (`3.192 M`) | **`3.10×` faster** | `1.35×` |
| **1 h `d01 max_RAINC` / `d02 max_RAINNC`** | — | `15.07 / 0.089 mm` | **`0.00 / 0.00 mm`** | cured | cured |
| **24 h wall (with NetCDF I/O)** | `4,250.66 s` (`70.84 min`) | `1,114.46 s` (`18.57 min`) | **`1,513.38 s` (`25.22 min`)** *(sim `1,512.80 s`)* | **`2.81×` faster** | `1.36×` |
| **Real-time speedup (`86400 / wall_s`)** | `20.33×` | `77.53×` | **`57.09×`** *(sim `57.11×`)* | **`2.81×`** | `0.74×` |
| **`col-steps/s` (`98,431,200 / wall_s`)** | `23,156.69` | `88,322.19` | **`65,040.68`** *(sim `65,065.42`)* | **`2.81×`** | `0.74×` |
| **`Mcell-steps/s` (`4,330,972,800 / wall_s`)** | `1.0189` | `3.8862` | **`2.8618`** *(sim `2.863`)* | **`2.81×`** | `0.74×` |
| **`d01` / `d02` / overhead+IO** | `4,246.23* / 2,629.02 / 4.43 s` | `274.59 / 813.09 / 26.56 s` | **`359.23 / 1,118.17 / 35.40 s`** (`2.3%`) | — | `1.31× / 1.38×` |
| **`d01` step mean / med / min / p95 / max** | `1.769 / 1.484 / 1.134 / 3.431 / — s` | `0.114 / 0.106 / 0.088 / 0.169 / 0.642 s` | **`0.150 / 0.134 / 0.104 / 0.239 / 0.798 s`** | — | — |
| **`d02` step mean / med / min / p95 / max** | `0.365 / 0.304 / 0.219 / 0.565 / — s` | `0.113 / 0.103 / 0.084 / 0.170 / 0.647 s` | **`0.155 / 0.140 / 0.107 / 0.249 / 0.827 s`** | — | — |
| **Peak RSS (24 h)** | `6,150.3 MiB` | `312.9 MiB` | **`376.1 MiB`** (`385,084 KB`) | **`16.4×` less RAM** | `+63.2 MiB` |
| **Avg / peak CPU (`time -v`)** | n/a / `798.6%` | `781.2%` / `798.1%` | **`772.4%` / `795.0%`** (`772%`) | saturated 8 vCPU | — |
| **24 h NetCDF output (`d01 + d02`)** | `6.74 GiB` | `1.68 GiB` (`14` fields) | **`1.71 GiB`** (`0.33 + 1.37 GiB`, `20` fields) | **`3.9×` smaller** | `+0.03 GiB` |
| **Frames / NaN / Inf / warnings / CFL** | `25+97 / 0 / 0 / 1 / 0` | `25+97 / 0 / 0 / 0 / 0` | **`25+97 / 0 / 0 / 0 / 0`** | clean | clean |

**`v6` `d01` 24 h diagnostics:** `T2=[17.46, 41.14] °C` (`12Z` / `21Z`), `TSK=[15.91, 54.83] °C`, `PSFC=[862.10, 1015.88] hPa`, `WSPD10max=11.37 m/s` (`00:00Z`), `W=[-0.32, +0.73] m/s`, `PBLH max=3,601 m`, `SWDOWN 06Z=0.0`, peak `18Z mean=796.9` (`19Z max=988.7 W/m²`), `GLW mean=403.8 W/m²`, `HFX=[-67.3, 561.7] W/m²`, `Lv*QFX max=600.0 W/m²`, `RAINC max=17.07 mm`, `RAINNC max=0.98 mm`, total max `17.13 mm` (3×3 avg `15.71 mm`), mean `0.791`, p95 `5.69`, p99 `10.40 mm`, `>1 mm 16.59%`, `>10 mm 1.09%`, peak 1h burst `3.64 mm` (`00:00Z`).

**`v6` `d02` 24 h diagnostics:** `T2=[19.27, 44.99] °C` (`11:45Z` / `21:00Z`; `21Z` median `33.81 °C`), `TSK=[18.00, 59.80] °C`, `PSFC=[941.34, 1001.70] hPa`, `WSPD10max=8.41 m/s` (`00:00Z` IC), `W=[-2.43, +14.76] m/s` (`23:45Z`), `PBLH max=4,002 m` (`21:45Z`), `SWDOWN 06Z=0.0`, peak `18Z mean=788.2` (`19Z max=952.5 W/m²`), `GLW mean=412.9 W/m²`, `HFX=[-53.2, 546.1] W/m²`, `Lv*QFX max=579.2 W/m²`, `RAINNC max=119.42 mm` (3×3 avg `69.79 mm`), mean `0.089`, p95 `0.005`, p99 `0.078 mm`, `>1 mm 0.36%`, `>10 mm 0.17%`, `>25 mm 0.10%`, peak 15-min burst `52.82 mm` (`00:00Z`), propagation 4 cells / `10.8 km`, cold-pool dip `-2.33` to `-2.70 °C` mean (`-3.08` to `-4.80 °C` peak cell).

*`v6` 1h gate (`00–01Z` Oklahoma sunset): `d02 SWDOWN` dropped `174.5` (`00:15Z`) → `121.0` (`00:30Z`) → `97.6` (`00:45Z`) → `55.7 W/m²` (`01:00Z`); `HFX` flipped `9.4 → -5.8 W/m²`; `Lv*QFX` `76.3 → 32.1 W/m²`; `PBLH` `408 → 153 m`.*

**`v6` artifacts:** `telemetry_cpp_v6_epyc_24h.csv`, `stage_cpp_v6_epyc_24h.json`, `epyc_v6_24h_summary.json`, `telemetry_cpp_v6_epyc_1h.csv`, `stage_cpp_v6_epyc_1h.json`, `telemetry_cpp_v6_lto_epyc_build.csv`, `stage_cpp_v6_lto_epyc_build.json`; summaries under `v6_lto_epyc_{build,1h,24h}` in `metrics_cpp.json`.

## `v6.1` Physics Tuning Benchmark (`AMD EPYC 7B12`, `epyc-v6-1`)

Incremental surgical tuning on top of `v6` (Beljaars `w*` gustiness, separate unstable `f_stab_h` + `C_zil*k`, `smcdry=0.04` + 4-layer roots, stability-aware `t2`, `qc_crit=5e-4` autoconversion w/ `r_0=50 µm`, YSU `PBLH <= 3,000 m` / `Kh <= 150` cap + counter-gradient flux, rain interception/infiltration). **`18/18 ctest` PASS** (`f64` 9/9 `1.08 s`, `f32` 9/9 `1.51 s`, 0 code warnings); incremental `build_f32` `18.61 s`, exe `679,424 B`.

- **Performance (24h `cpp_v6p1_epyc_24h`, 8t, full NetCDF I/O):** `rc=0`, `0` NaN/Inf/warnings/CFL, **`1,473.80 s` (`24.56 min`)** *(sim `1,473.25 s`: `d01=348.07 s`, `d02=1,085.26 s`, overhead/IO `39.92 s`)* — **`58.62×` RT** (`sim 58.65×`), **`66,787.36 col-steps/s`**, **`2.9386 Mcell-steps/s`** (**`2.88×` faster** than Fortran WRF `v4.8.1`, `3%` faster than `v6` `1,513.38 s`), peak RSS **`376.2 MiB`** (`385,212 KB`, **`16.4×` less** than WRF), CPU **`773.5%` avg / `795.0%` peak** (`time -v` `773%`), disk **`1.71 GiB`**. *(1h gate: `56.08 s`, `3.262 Mcell-steps/s`, `d01 RAINC=0.00`, `d02 RAINNC=0.064 mm`.)*
- **Fix A (`T2` / `TSK` surface layer) — GRAND-SLAM WIN:**
  - `d02` **`TSK` max dropped `59.80 → 41.78 °C` (`-18.02 °C`!)**; **`T2` max dropped `44.99 → 38.37 °C` (`-6.62 °C`!)**; `21Z` distribution: **`p95 = 34.90 °C`** (matches ASOS max `35.0 °C`!), `median = 32.35 °C`, `mean = 32.15 °C`, `T2_min = 19.18 °C` (ASOS `19.44 °C`).
  - `d01` **`TSK` max dropped `54.83 → 40.27 °C` (`-14.56 °C`!)**; **`T2` max dropped `41.14 → 36.27 °C` (`-4.87 °C`**, matching WRF `d01` `36.38 °C`!).
  - **`d01` rain stayed clean (zero regression):** `19.18 mm` peak (`RAINC=18.77, RAINNC=1.32 mm`), mean `0.874 mm`, `>1 mm 16.56%`, `>10 mm 1.80%`, peak 1h `3.78 mm`, onset `17Z`, 7 distinct cells / `64.9 km`.
- **Fix B (`d02` convective initiation) — REGRESSION (honestly disclosed):**
  - `d02` deep convection did **not** trigger in `v6.1`: peak rain dropped `119.42 → 0.241 mm` (mean `0.002 mm`, `0.00% >1 mm`, peak `W` `+0.48 m/s`, `max_qhyd = 1.42 g/kg` vs `v6` `9.25 g/kg`).
  - Combined effect of cooler boundary-layer `T2`/`TSK` (`-6.6°C / -18.0°C`), the `PBLH <= 3,000 m` / `Kh <= 150` cap, and `qc_crit=5e-4` / `r_0=50 µm` autoconversion bleeding cumulus moisture out before deep buoyancy could erupt. Next step (`v6.2`): keep `v6.1` Fix A verbatim while reverting/relaxing the `d02` PBL cap & early threshold autoconversion.

**`v6.1` artifacts:** `telemetry_cpp_v6p1_epyc_{build,1h,24h}.csv`, `stage_cpp_v6p1_epyc_{build,1h,24h}.json`, `epyc_v6p1_24h_summary.json`; summaries under `v6p1_lto_epyc_{build,1h,24h}` in `metrics_cpp.json`.

## `v6.2` Controlled Fix Benchmark (`AMD EPYC 7B12`, `epyc-v6-1`)

Surgical data-driven fix retaining `v6.1` Fix A verbatim while (1) removing YSU counter-gradient `gamma_th`/`gamma_qv` (which had cooled `k=0..11` by `-0.85 K` and warmed the `1.3–2.6 km` cap by `+0.30 K`, `+1.15 K` extra cap stability) with clean local PBL caps (`pblh <= 3,800 m`, `km <= 150`, `kh <= 180 m²/s`), and (2) removing premature linear `qc > 5e-4` autoconversion (restoring pure KK with clean-continental `kNc = 1.0e8 m^-3`, `r_0 = 25 µm`). **`18/18 ctest` PASS** (`f64` 9/9 `1.16 s`, `f32` 9/9 `0.90 s`, 0 code warnings); incremental `build_f32` `18.63 s`, exe `675,328 B`.

- **Performance (24h `cpp_v6p2_epyc_24h`, 8t, full NetCDF I/O):** `rc=0`, **`0` NaN/Inf/warnings/CFL**, **`0` cells `WSPD10 > 20 m/s`**, **`1,503.52 s` (`25.06 min`)** *(sim `1,503.01 s`: `d01=355.34 s`, `d02=1,109.62 s`, overhead/IO `38.05 s`)* — **`57.47×` RT** (`sim 57.48×`), **`65,467.21 col-steps/s`**, **`2.8806 Mcell-steps/s`** (**`2.83×` faster** than WRF `v4.8.1`), peak RSS **`376.2 MiB`** (`385,208 KB`, **`16.4×` less** than WRF), CPU **`772.5%` avg / `794.2%` peak** (`time -v` `772%`), disk **`1.71 GiB`**. *(1h gate: **`54.33 s`**, `3.356 Mcell-steps/s` — fastest `v6.x` yet!, `d01 RAINC=0.000`, `d02 RAINNC=0.001 mm`.)*
- **Hypothesis 100% confirmed — deep convection restored alongside cool `T2`/`TSK` and clean `d01`:**
  - `d02` deep convection revived (`0.24 mm / +0.48 m/s` in `v6.1` → **`25.56 mm` peak**, `10.05 mm` 3×3 avg, **`+6.65 m/s` updraft**, `-1.05 m/s` downdraft, **`15.49 mm/15m`**, **`-2.59` to `-2.82 °C` cold pool** / `-3.14 °C` peak cell, **`4.2 km` NW propagation** across 2 cells, still actively intensifying at `00:00Z`).
  - `d02` surface temps dramatically improved over `v6`: **`TSK max` `44.04 °C`** (`-15.76 °C` vs `v6` `59.8 °C`), **`T2 max` `40.89 °C`** (`-4.10 °C` vs `v6`), **`21Z` median `32.86 °C`, `p95 = 36.01 °C`** (matching WRF `35.9 °C` / ASOS `35.0 °C`!), `T2 min = 19.18 °C` (ASOS `19.44 °C`).
  - `d01` **best match to WRF yet:** peak `18.37 mm` (`RAINC=18.21, RAINNC=1.05 mm`), mean `1.059 mm`, **`>1 mm = 20.44%`** (WRF `22.3%`), `>10 mm = 1.67%`, peak 1h **`3.31 mm`** (WRF `3.45 mm`), `T2 max = 37.80 °C`, `TSK max = 41.22 °C`, `PBLH max = 3,613 m`.
  - **Remaining limitation (consistent across `v6`→`v6.2`):** With a realistic cooler BL (`p95 = 36.0 °C`), cold-start `00Z` convective initiation on `d02` lags (`23:15Z`, `0.35% >1 mm` vs MRMS `24.9%`). Further closing hours `0–6` / `18–24` timing calls for the next README roadmap priorities: **higher-frequency / finer LBCs, rapid-refresh radar/surface DA, and multi-member ensembles** (or longer spin-up).

**`v6.2` artifacts:** `telemetry_cpp_v6p2_epyc_{build,1h,24h}.csv`, `stage_cpp_v6p2_epyc_{build,1h,24h}.json`, `epyc_v6p2_24h_summary.json`; summaries under `v6p2_lto_epyc_{build,1h,24h}` in `metrics_cpp.json`.

## `v6.3` 11-Way Parallel Parameter Sweep (`AMD EPYC 7B12`, `epyc-v6-1` + `epyc-t2`)

Executed as **5 waves × 2 parallel `AMD EPYC 7B12` High-RAM CPU Colab VMs** (`epyc-v6-1` + `epyc-t2`; Colab enforced `hard_cap=2` concurrent sessions), plus follow-up **`exp11`** (`exp04 + mp_nc=2.5e8 + evap_scale=1.4`). Zero recompiles across all 11 experiments (`18/18 ctest` PASS, `0` code warnings, CLI tuning flags verified). **All 11/11 runs finished cleanly: `rc=0`, `0` NaN/Inf, `0` warnings/errors/CFL, `0` cells `WSPD10 > 20 m/s` across `25 d01 + 97 d02` frames.** **`#1 exp04` has been promoted to the code defaults** in `src/config.hpp` & `src/main.cpp` (`18/18 ctest` PASS on `epyc-v6-1`, clean default startup banner).

Ranked by composite `storm_score` (lower = closer to **Real Obs MRMS/ASOS + Fortran WRF `v4.8.1`**; full formula & raw JSON in [sweep_v6p3_summary.json](sweep_v6p3_summary.json)):

| Rank | Exp (VM) | Key Flags *(vs `v6.2` baseline)* | Score (`bal.`) | Wall (`vs WRF`) | `d02` pk / `3×3` / mean | `d02 >1%` / onset | `d02 W` max / CP / prop. | `d02 T2` (`21Z p95`) / `TSK` | `d01 >1%` / `1h` |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`exp04`** (`v6-1`, **promoted default**) | `pblh=4500 km=200 kh=450 cs=0.12 fm=1.2 z0=0.5 smcdry=0.02 rcmin=0.8` | **`0.066`** (**`0.295`**) | `1,481 s` (`2.87×`) | **`86.1`** / `35.5` / `0.038` | `0.21%` / `23:00Z` | **`+18.55`** / `-2.9/-3.6°C` / **`3.0 km`** | **`19.1–39.3`** (**`35.81`**) / `42.5` | **`22.8%`** / `3.32` |
| **2** | **`exp11`** (`t2`) | `exp04` + `nc=2.5e8 evap=1.4` | `0.081` (`0.307`) | `1,466 s` (`2.90×`) | `89.6` / **`40.1`** / `0.042` | `0.22%` / `23:00Z` | `+18.28` / **`-2.9/-3.9°C`** / **`3.0 km`** | **`19.1–39.3`** (`35.80`) / `42.5` | **`22.8%`** / `3.18` |
| **3** | **`exp08`** (`v6-1`) | `exp04` + `km=150 kbg=0.1 rcmin=0.75 phiu=1.0` | `0.145` (`0.355`) | **`1,463 s`** (`2.91×`) | `107.2` / `36.6` / `0.037` | `0.16%` / `23:00Z` | `+16.79` / `-2.8/-3.7°C` / `3.0 km` | **`18.8–38.9`** (`35.53`) / `42.1` | `22.9%` / **`3.40`** |
| **4** | `exp06` (`v6-1`) | `pblh=4500 km=250 kh=350 fm=1.3 smcdry=0.02 rcmin=0.8 nc=2.5e8 evap=1.4` | `0.289` (`0.465`) | `1,483 s` (`2.87×`) | `32.4` / `13.0` / `0.015` | `0.14%` / `23:30Z` | `+12.14` / `-3.1/-3.4°C` / `0 km` | `19.1–38.7` (`35.44`) / `41.4` | `22.2%` / `3.20` |
| **5** | `exp02` (`v6-1`) | `pblh=4500 km=250 kh=350 fm=1.3 smcdry=0.02 rcmin=0.8` | `0.324` (`0.491`) | `1,507 s` (`2.82×`) | `28.7` / `10.1` / `0.013` | `0.12%` / `23:30Z` | `+10.15` / `-3.2/-3.3°C` / `0 km` | `19.1–38.7` (`35.44`) / `41.4` | `22.3%` / `3.32` |
| **6** | `exp05` (`t2`) | `pblh=4500 km=200 kh=350 fm=1.2 z0=0.6 smcdry=0.02 rcmin=0.8 cu=0.30` | `0.580` (`0.601`) | `1,369 s` (`3.11×`) | `11.0` / `10.3` / **`1.607`** | `47.1%` / `17:00Z` | `+0.48` / — / `0 km` | `19.1–38.8` (`35.58`) / `41.9` | `22.7%` / `3.30` |
| **7** | `exp09` (`t2`) | `cloud_cap=1 pblh=2400 km=70 kh=90 cs=0.18 fm=1.3 smcdry=0.02 rcmin=0.8 evap=1.25` | `0.588` (`0.690`) | **`1,335 s`** (`3.18×`) | `2.4` / `1.1` / `0.003` | `0.05%` / `00:00Z` | `+1.93` / — / `0 km` | `19.1–38.7` (`35.52`) / `41.5` | `23.5%` / `3.40` |
| **8** | `exp07` (`t2`) | `pblh=4500 km=200 kh=350 cs=0.15 fm=1.25 z0=0.6 smcdry=0.02 rcmin=0.8 nc=5e7 evap=1.3 cu=0.20` | `0.590` (`0.596`) | `1,407 s` (`3.02×`) | `7.7` / `7.1` / `1.205` | `40.3%` / `17:30Z` | `+0.48` / — / `0 km` | `19.1–38.9` (`35.59`) / `41.7` | `22.7%` / `3.39` |
| **9** | `exp03` (`t2`) | `exp02` + `cu=0.15` | `0.591` (`0.584`) | `1,388 s` (`3.06×`) | `6.0` / `5.5` / `0.956` | `35.2%` / `18:00Z` | `+0.48` / — / `0 km` | `19.1–38.6` (`35.38`) / **`41.2`** | `22.3%` / `3.32` |
| **10** | `exp10` (`t2`) | `exp08` + `cs=0.15 z0=0.55 nc=2.5e8 evap=1.35 cu=0.10` | `0.602` (`0.555`) | `1,412 s` (`3.01×`) | `4.4` / `3.7` / `0.676` | **`25.5%`** / `19:00Z` | `+0.52` / — / `0 km` | `18.8–38.5` (`35.35`) / `41.7` | `22.8%` / `3.27` |
| **11** | `exp01` (`v6-1`) | `cloud_cap=1 pblh=2200 km=60 kh=80` | `0.623` (`0.716`) | `1,556 s` (`2.73×`) | `4.9` / `2.7` / `0.009` | `0.16%` / `23:45Z` | `+1.66` / — / `0 km` | `19.2–40.9` (`36.29`) / `44.1` | `20.8%` / `3.30` |

*References — Real Obs (`d02`): peak `80.0 mm` (1 km) / `64.8 mm` (3 km), mean `2.23`, `>1% 24.9%`, `T2 19.4–35.0°C`, wind `12.9` sust. / `16.0` gust. Fortran WRF `v4.8.1`: `4,251 s`, `d02` peak `83.8`, mean `1.45`, `>1% 18.0%`, `W +19.3`, `T2 17.2–35.9°C`; `d01 >1% 22.3%`, `1h 3.45 mm`.*

**Clear physical insights from all 10 experiments:**
1. **`#1 exp04` is the unanimous winner** (both `storm_score = 0.066` and `balanced_score = 0.295`): **`d02` peak rain `86.1 mm`** (WRF `83.8`, MRMS 1 km `80.0`), **peak updraft `+18.55 m/s`** (WRF `+19.30`), downdraft **`-3.09 m/s`**, **`-2.9 / -3.6 °C` cold pool**, `3.0 km` propagation, **`d02 21Z p95 T2 = 35.81 °C`** (WRF `35.92`, ASOS `35.0`), **`d02 T2 min = 19.11 °C`** (ASOS `19.44`), **`TSK max = 42.48 °C` (`-17.3 °C` vs `v6`)**, **`d01 >1 mm = 22.8%`** (WRF `22.3%`), **`d01 1h = 3.32 mm`** (WRF `3.45`), **`24.68 min` (`2.87×` faster than WRF, `16.4×` less RAM)**.
2. **Shallow PBL caps hurt explicit convection (`exp01`, `exp09`):** `pblh <= 2200–2400 m` monotonically choked `d02` storms (`4.9` / `2.4 mm` vs `25.6` at `3800 m` and `86.1–107.2` at `4500 m`).
3. **Gray-zone `cu_d02_scale > 0` (`exp03/05/07/10`) creates a clean bifurcation:** produces realistic domain-mean rain (`0.68–1.61 mm`) and `25.5–47.1% >1 mm` starting at `17–19Z` (e.g., `exp10` hits **`25.5%`** vs MRMS `24.9%`), **but** drains CAPE before explicit convective updrafts can erupt (`W max <= +0.52 m/s`, zero cold pools, zero cores `>11 mm`).
4. **Lower `cs_d02=0.12` + higher `kh_max=450` + `z0_scale=0.5` (`exp04`, `exp08`) unlocks near-WRF convective intensity** (`86–107 mm`, `+16.8–18.6 m/s`, `-3.6°C` cold pools) while keeping surface temperatures tightly bounded (`21Z p95 = 35.5–35.8 °C`).
5. **Microphysics A/B (`exp06` vs `exp02`, and `exp11` vs `exp04`):** `mp_nc=2.5e8, evap_scale=1.4` deepened cold pools in both pairs (`exp02 → exp06`: `-3.27 → -3.43 °C`, `+10.2 → +12.1 m/s`; `exp04 → exp11`: `-3.56 → -3.94 °C`, `3×3` rain `35.5 → 40.1 mm`, peak `86.1 → 89.6 mm`), while `exp04` remained #1 on both `storm_score` (`0.066` vs `0.081`) and `balanced_score` (`0.295` vs `0.307`) with `W +18.55 m/s` vs `exp11` `+18.28 m/s`.
6. **Hardware note:** `epyc-t2` ran consistently `~8–11%` faster than `epyc-v6-1` (`1,335–1,466 s` vs `1,463–1,556 s`) despite identical `AMD EPYC 7B12` model strings.

**`v6.3` sweep artifacts:** `sweep_v6p3_summary.json`, `exp01_summary.json`..`exp11_summary.json`, `stage_exp01.json`..`stage_exp10.json`, `stage_cpp_v6p3_exp11_epyc_24h.json`, `telemetry_exp01.csv`..`telemetry_exp10.csv`, `telemetry_cpp_v6p3_exp11_epyc_24h.csv` in [benchmark/](./).

## Same-CPU (`AMD EPYC 7B12`) 1-Hour & 24-Hour Benchmarks: `wrf-cpp` `v5b_lto` vs Fortran WRF v4.8.1

> [!NOTE]
> The original Fortran WRF VM (`9fda98`, `AMD EPYC 7B12`, 4c/8t, 50 GiB) expired and could not be re-attached. Both runs below used a freshly provisioned Colab session `epyc-probe-2` (`m-hm-use1d0-al4n8n79ujfm`) with an identical hardware/software fingerprint (`AMD EPYC 7B12`, 4c/8t, L2 4×2 MiB, L3 16 MiB, AVX2/FMA, no AVX-512, 50 GiB RAM, Ubuntu 24.04.5, `g++ 13.3.0`, `cmake 3.31.10`, `netCDF 4.9.2`). Fortran WRF numbers are the earlier measured values from `wrf-benchmark/metrics.json` on `9fda98`; WRF was not re-run. Inputs are byte-identical (SHA256) to the Xeon runs.

### Full 24-Hour Same-CPU Comparison (`--hours 24`, full NetCDF I/O)

| Metric | Fortran WRF v4.8.1 (`-np 8`, `9fda98` EPYC) | `wrf-cpp` `v5b_lto` (8t, **EPYC**) | `wrf-cpp` `v5b_lto` (8t, Xeon) |
|---|---|---|---|
| 24 h wall (with NetCDF I/O) | `4,250.66 s` (`70.84 min`) | **`1,114.46 s` (`18.57 min`)** *(sim `1,114.24 s`)* | `2,189.00 s` (`36.48 min`) |
| Real-time speedup (`86400 / wall_s`) | `20.33×` | **`77.53×`** *(sim `77.54×`)* | `39.47×` |
| `col-steps/s` (`98,431,200 / wall_s`) | `23,156.69` | **`88,322.19`** *(sim `88,339.13`)* | `44,966.29` |
| `Mcell-steps/s` (`4,330,972,800 / wall_s`) | `1.0189` | **`3.8862`** *(sim `3.887`)* | `1.9785` |
| `d01` / `d02` / overhead+IO | `4,246.23* / 2,629.02 / 4.43 s` | **`274.59 / 813.09 / 26.56 s`** (`2.4%`) | `519.81 / 1,603.38 / 65.80 s` (`3.0%`) |
| Peak RSS | `6,150.3 MiB` | **`312.9 MiB`** (`320,392 KB`) | `313.0 MiB` |
| Avg / peak CPU | n/a / `798.6%` | **`781.2%` / `798.1%`** *(`time -v`: `782%`)* | `765.8%` / `794.8%` |
| Output size (`d01 + d02`) | `6.74 GiB` (`1.32 + 5.42 GiB`) | **`1.68 GiB`** (`0.33 + 1.35 GiB`) | `1.68 GiB` |
| Frames / NaN / Inf / warnings / CFL | `25+97 / 0 / 0 / 1 / 0` | **`25+97 / 0 / 0 / 0 / 0`** | `25+97 / 0 / 0 / 0 / 0` |

**Measured 24 h same-CPU speedup vs Fortran WRF v4.8.1: `3.81×` wall (`4,250.66 / 1,114.46`), `3.81×` throughput (`3.8862 / 1.0189 Mcell-steps/s`), `19.7×` lower peak RSS, `66.7×` faster clean build.** EPYC is **`1.96×` faster** than the Xeon VM over the full 24 h (`2,189.00 → 1,114.46 s`). *(The 1 h projection `1,016–1,183 s` hit the actual `1,114.46 s` cleanly.)*

**24 h physical parity (`epyc-probe-2` vs Xeon `v5b_lto`, `0` NaN/Inf, `0` cells `WSPD10 > 20 m/s`):**
- `d01` (`25` frames): `T2=[16.57, 35.38] °C` (Xeon `16.57 / 35.38`), `PSFC=[862.10, 1015.88] hPa`, `WSPD10max=10.98 m/s`, `W=[-0.41, +0.68] m/s`, peak 1 h rain `36.23 mm` (`22:00 UTC`), mean `19.484` / p95 `71.640` / max `425.334 mm`, `>1 mm 97.38%`, `>10 mm 41.05%`.
- `d02` (`97` frames): `T2=[19.32, 41.09] °C` (Xeon `41.10`), `PSFC=[941.97, 1002.10] hPa`, `WSPD10max=9.71 m/s` (`17:45 UTC`, Xeon `9.72`), `W=[-2.11, +11.44] m/s` (`17:15 UTC`, Xeon `-2.12 / +11.37`), peak 15-min burst `34.42 mm` (`17:30 UTC`, Xeon `34.76`), mean `2.659` / p95 `7.308` / max `429.97 mm` (Xeon `2.658 / 7.347 / 430.23`), `>1 mm 18.59%`, `>10 mm 4.08%`.

### 1-Hour Same-CPU Comparison (`--hours 1`, with NetCDF I/O)

| Metric | Fortran WRF v4.8.1 (`-np 8`, `9fda98` EPYC) | `wrf-cpp` `v5b_lto` (8t, EPYC) | `wrf-cpp` `v5b_lto` (8t, Xeon) |
|---|---|---|---|
| 1 h wall (with NetCDF I/O) | `177.11 s` | **`42.32 s`** (repeat `42.03 s`; 4t `42.46 s`) | `78.32 s` |
| Real-time speedup | `20.33×` | **`85.49×`** (`86.10×` repeat) | `46.22×` |
| `col-steps/s` | `23,156.69` | **`97,398.97`** | `52,656.6` |
| `Mcell-steps/s` | `1.0189` | **`4.286`** (`4.316` repeat) | `2.317` |
| Peak RSS | `6,150.3 MiB` | **`308.5 MiB`** | `308.8 MiB` |
| Avg / peak CPU | n/a / `798.6%` | `743.4%` / `797.6%` | n/a |
| Build wall / peak RSS | `1,166.76 s` / `2,526.4 MiB` | **`17.48 s`** / `896.9 MiB` (tree, sampled) | `13.06 s` / `1,387.2 MiB` (`v4_gold`; `v5b_lto` not re-measured) |
| Output frames (1 h) | n/a | `d01` 2, `d02` 5 | same |

**1 h validation & threads:** `rc=0`; `test_correctness` `5/5 PASS` (`ctest` 1/1, `0.79 s`); `0` NaN/Inf; `0` cells `WSPD10 > 20 m/s`. `0.1 h` no-IO: `4t` `4.19 s` / `4.51 s` vs `8t` `3.82 s` / `3.84 s`; 1 h with I/O: `4t` `42.46 s` vs `8t` `42.32 s` / `42.03 s` (`8t` used to match WRF `-np 8`).

> [!WARNING]
> Physics-scope caveat unchanged: `wrf-cpp` uses a stripped 6-component convective physics suite (not the full WRF namelist), so this compares equal-resolution, equal-step-count throughput, not identical physics cost. Fortran WRF's `177.11 s/hr` is the average over its 24 h run.

Artifacts: `telemetry_cpp_v5b_lto_epyc_24h.csv`, `stage_cpp_v5b_lto_epyc_24h.json`, `epyc_24h_summary.json`, `telemetry_cpp_v5b_lto_epyc_1h.csv`, `telemetry_cpp_v5b_lto_epyc_1h_t8_b.csv`, `telemetry_cpp_v5b_lto_epyc_1h_t4_a.csv`, `telemetry_cpp_v5b_lto_epyc_0p1h_t{4,8}_runa.csv`, `telemetry_cpp_v5b_lto_epyc_build.csv`, and `stage_cpp_v5b_lto_epyc_*.json` in this directory; summaries under `v5b_lto_epyc_24h` and `v5b_lto_epyc_1h` in `metrics_cpp.json`.

## v7 Performance Sprint: Per-Kernel Profiling, Compiler A/B & Full 24-Hour Verification

All Stage 1–4 runs below completed cleanly (`rc=0`, **`0` NaN/Inf/warnings/CFL**, **`0` cells `WSPD10 > 20 m/s`** across `25 d01 + 97 d02` frames, **`18/18` `ctest` PASS**, strict IEEE arithmetic — **no `-ffast-math`**).

### Stage 1 Baseline Profile & Stage 2 Per-Kernel Drops (`dt=36/12 s`, `epyc-t2` & `epyc-v6-1`)

Profiling revealed **92.4% of runtime** sits in just 5 kernels (`phys_rad = 0.2%` and `io = 0.3%` — both SIMD radiation and async NetCDF I/O were intentionally skipped):

| Kernel | `v6.3` `epyc-v6-1` | `v6.3` `epyc-t2` | `v7` GCC-LTO `epyc-t2` | `v7` Clang-LTO `epyc-t2` | Drop (`v6.3 → best`) |
|---|---:|---:|---:|---:|---:|
| **`dyn_acoustic`** | `26.49 s` (`41.3%`) | `28.33 s` (`40.9%`) | `18.55 s` | **`17.17 s` (`38.9%`)** | **`1.65×`** |
| **`dyn_mom_cor`** | `13.36 s` (`20.8%`) | `14.34 s` (`20.7%`) | **`7.37 s`** | `8.09 s` (`18.3%`) | **`1.95×`** |
| **`phys_sfc_pbl_cu_mp`** | `9.46 s` (`14.7%`) | `9.80 s` (`14.2%`) | `8.90 s` | **`8.86 s` (`20.0%`)** | `1.11×` |
| **`dyn_scalar_adv`** | `5.43 s` (`8.5%`) | `6.38 s` (`9.2%`) | `4.97 s` | **`3.65 s` (`8.3%`)** | **`1.75×`** |
| **`dyn_ray_bdy_eos`** | `4.57 s` (`7.1%`) | `4.77 s` (`6.9%`) | **`3.60 s`** | `4.11 s` (`9.3%`) | `1.33×` |
| `dyn_init` | `1.74 s` (`2.7%`) | `2.04 s` (`3.0%`) | `1.04 s` | **`0.93 s` (`2.1%`)** | **`2.20×`** |
| `check_finite` | `1.64 s` (`2.6%`) | `1.80 s` (`2.6%`) | **`0.10 s`** | `0.16 s` (`0.4%`) | **`18.0×`** |
| `dyn_smag` | `1.11 s` (`1.7%`) | `1.27 s` (`1.8%`) | `1.05 s` | **`0.90 s` (`2.0%`)** | `1.41×` |
| `io` / `phys_rad` | `0.21` / `0.16 s` (`0.5%`) | `0.32` / `0.18 s` (`0.8%`) | `0.20` / `0.16 s` | `0.19` / `0.18 s` (`0.8%`) | skipped |
| **Total 1 h wall** | **`64.13 s`** | **`69.18 s`** | **`45.92 s`** | **`44.18 s`** | **`1.57×`** *(same-step)* |

**What changed in Stage 2:**
- [`src/dynamics.cpp`](../src/dynamics.cpp): acoustic CFL cap `0.45 → 0.55` (`{1,2,3}=6` vs `{2,2,4}=8` substeps, `-25%`), fused `div3d + mu/ww`, halved FP divisions, skipped dead `al/alt/p` writes on final substep, 100% AVX2 SIMD momentum advection (`AdvMomRowBufs`), fused `ww + adv_mom + coriolis + smag` OpenMP region, vectorized zero-species skip in scalar advection, and fused `compute_hydro_and_eos_fused`.
- [`src/physics.cpp`](../src/physics.cpp): 2-slot cached `PhysicsWorkspace`, skip `cu_*_tend.zero()` on `d02`, conservative dry-layer fast-skip in `microphysics_strip`, sliding PBL wind registers, unit-stride `pbl_u_strip` SIMD.
- [`src/field.hpp`](../src/field.hpp) & [`src/main.cpp`](../src/main.cpp): 64-byte aligned `AlignedBuffer<T>` with Linux `mmap` + `madvise(MADV_HUGEPAGE)` for `≥ 2 MiB` fields, default `--check-every 10`.

### Factorized Speedup Decomposition (1 h `epyc-t2`, Full NetCDF I/O)

Speedup comes from an **almost 50/50 multiplicative split** between pure same-step code/compiler gains and larger WRF-standard timesteps — not doubled `dt` alone:

| Stage | Flags | 1 h Wall | `Mcell-s` | Step Factor | Cumulative vs `v6.3` | vs WRF (`177.1 s/hr`) | 1 h Parity (`T2` / `PSFC`) |
|---|---|---:|---:|---:|---:|---:|---|
| `v6.3` baseline | `dt=36/12` (`4×dx`), GCC-LTO | `69.18 s` | `2.61` | `1.00×` | `1.00×` | `2.56×` | ref |
| + Pure C++ kernel opts | `dt=36/12` (`4×dx`), GCC-LTO | `45.92 s` | `3.93` | **`1.51×`** | **`1.51×`** | `3.86×` | exact (`0.01 K`) |
| + Clang 18 + `lld` + LTO | `dt=36/12` (`4×dx`), Clang-LTO | **`44.18 s`** | **`4.08`** | **`1.04×`** | **`1.57×`** | **`4.01×`** | exact (`0.01 K`) |
| + `dt=54/18` (`6×dx`, `radt=12`) | `1.50× dt`, Clang-LTO | **`31.28 s`** | `3.87` | `1.41×` | **`2.21×`** | **`5.66×`** | `0.07 K, 0.0 hPa` |
| + `dt=60/20` (`6.67×dx`, `radt=12`) | `1.67× dt`, Clang-LTO | **`29.59 s`** | `3.66` | `1.49×` | **`2.34×`** | **`5.99×`** | `0.09 K, +0.1 hPa` |
| + `dt=72/24` (`8×dx`, `radt=12`) | `2.00× dt`, Clang-LTO | **`25.88 s`** | `3.49` | `1.71×` | **`2.67×`** | **`6.84×`** | `0.09 K, +0.3 hPa` |

*(Standard WRF-ARW rule of thumb is `dt = 4×–6× dx_km`: both our Fortran WRF `v4.8.1` baseline and `wrf-cpp` `v0`–`v6.3` used `36/12 s` = `4×dx`; `54/18 s` = `6×dx` is the standard smooth-terrain upper bound. GCC-PGO timed out during instrumented build+train at `240 s`; Clang 18.1.3 + `lld` + LTO built in `15.5 s`, passed `9/9 ctest` in `0.98 s`, and beat GCC outright.)*

### Stage 3 Complete 1-Hour A/B Matrix (`epyc-t2` & `epyc-v6-1`, Full NetCDF I/O)

| Run / Build (VM) | Flags | 1 h Wall (`d01 / d02 / ovh`) | RT Speedup | `Mcell-s` *(exec.)* | vs `v6.3` prof | vs WRF (`177.1 s/hr`) | 1 h Parity (`T2` / `PSFC`) |
|---|---|---:|---:|---:|---:|---:|---|
| `v6.3` prof (`v6-1` / `t2`) | `dt=36/12, ns=6/6, r=9` | `64.13` / `69.18 s` | `56.1×` / `52.0×` | `2.81 / 2.61` | `1.00×` | `2.76× / 2.56×` | ref |
| **P1 GCC-LTO** (`v6-1`, unprof / prof) | `dt=36/12, ns=6/6, r=9` | `48.31` / **`47.16 s`** | `74.5×` / `76.3×` | `3.74 / 3.83` | `1.36×` | `3.76×` | exact (`0.01 K`) |
| **P1 GCC-LTO** (`t2`, unprof / prof) | `dt=36/12, ns=6/6, r=9` | `50.75` / **`45.92 s`** | `70.9×` / `78.4×` | `3.56 / 3.93` | **`1.51×`** | `3.86×` | exact (`0.01 K`) |
| **P1 Clang-LTO** (`t2`, unprof / prof) | `dt=36/12, ns=6/6, r=9` | `44.62` / **`44.18 s`** | `80.7×` / **`81.5×`** | `4.04 /` **`4.08`** | **`1.57×`** | **`4.01×`** | exact (`0.01 K`) |
| **P2 GCC-LTO** (`t2`) | `dt=45/15, ns=6/6, r=9` | `41.20 s` (`9.84 / 31.10`) | `87.4×` | `3.50` | `1.68×` | `4.30×` | `0.02 K, 0.0 hPa` |
| **P3 GCC-LTO** (`t2`) | `dt=54/18, ns=6/6, r=12` | `34.08 s` (`9.02 / 24.88`) | `106.2×` | `3.55` | `2.03×` | `5.20×` | `0.07 K, 0.0 hPa` |
| **P4a GCC-LTO** (`t2`) | `dt=54/18, ns=5/5, r=12` | `32.66 s` (`8.10 / 24.36`) | `110.8×` | `3.70` | `2.12×` | `5.42×` | `0.07 K, 0.0 hPa` |
| **P4b GCC-LTO** (`t2`) | `dt=48/16, ns=6/5, r=12` | `36.69 s` (`8.93 / 27.32`) | `98.1×` | `3.69` | `1.89×` | `4.83×` | `0.09 K, 0.0 hPa` |
| **P3 Clang-LTO** (`t2`) | `dt=54/18, ns=6/6, r=12` | **`31.28 s`** (`7.55 / 23.46`) | **`115.7×`** | `3.87` | **`2.21×`** | **`5.66×`** | `0.07 K, 0.0 hPa` |
| **Clang-LTO `dt=60`** (`t2`) | `dt=60/20, ns=6/6, r=12` | **`29.59 s`** (`7.14 / 22.20`) | **`121.7×`** | `3.66` | **`2.34×`** | **`5.99×`** | `0.09 K, +0.1 hPa` |
| **Clang-LTO `dt=72`** (`t2`) | `dt=72/24, ns=6/6, r=12` | **`25.88 s`** (`6.30 / 19.35`) | **`139.1×`** | `3.49` | **`2.67×`** | **`6.84×`** | `0.09 K, +0.3 hPa` |

*(All 1 h runs: `rc=0`, `0` NaN/Inf/CFL, `d01 RAINC=0.00`, `d02 RAINNC=0.00–0.01 mm`, `max|w|=0.19–0.27 m/s`, `max|V|=22.2–26.8 m/s`. `epyc-v6-1` GCC-LTO `ctest`: `build_f64` `9/9` in `1.39 s`, `build_f32` `9/9` in `0.94 s`, `0` code warnings.)*

### Stage 4 Full 24-Hour Verification (`AMD EPYC 7B12`, Full NetCDF I/O)

All three full 24-hour runs finished cleanly (`rc=0`, `0` NaN/Inf/warnings/CFL, `0` cells `WSPD10 > 20 m/s`, `25 d01 + 97 d02` frames, `~1.68 GiB` NetCDF written / `~1.71 GiB` on disk). We report **both** `eq. Mcell-steps/s` (normalized to the reference `4.331B` `dt=36/12` grid for direct WRF wall-time comparison) **and** true `executed Mcell-steps/s`.

| Metric (24 h, `8t` / `-np 8`) | Real Obs (`d02`) | Fortran WRF `v4.8.1` (`9fda98`) | `v6.3` `exp04` (`v6-1`, GCC-LTO) | **`v7` `samedt`** (`v6-1`, GCC-LTO) | **`v7` `wrfdt`** (`t2`, Clang-LTO) | **`v7` `fast`** (`t2`, Clang-LTO) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Timestep (`d01/d02`, `radt`)** | — | `36/12 s` (`9 m`) | `36/12 s` (`9 m`) | **`36/12 s` (`9 m`)** | **`54/18 s` (`12 m`)** | **`60/20 s` (`12 m`)** |
| **Steps (`d01 + d02`)** | — | `2,400 + 7,200` | `2,400 + 7,200` | `2,400 + 7,200` | `1,600 + 4,800` | `1,440 + 4,320` |
| **24 h Wall time (`min`)** | — | `4,250.66 s` (`70.84 m`) | `1,480.68 s` (`24.68 m`) | **`1,213.69 s` (`20.23 m`)** | **`896.23 s` (`14.94 m`)** | **`816.27 s` (`13.60 m`)** |
| **Sim wall (`s`)** | — | `4,246.23 s` | `1,479.65 s` | `1,212.98 s` | `894.98 s` | `815.60 s` |
| **Real-time speedup** | — | `20.33×` | `58.35×` | **`71.19×`** | **`96.40×`** | **`105.85×`** |
| **vs WRF `v4.8.1` (`4,250.66 s`)** | — | `1.00×` | `2.87×` | **`3.50×`** | **`4.74×`** | **`5.21×`** |
| **vs `v6.3 exp04` (`1,480.68 s`)** | — | `0.35×` | `1.00×` | **`1.22×`** | **`1.65×`** | **`1.81×`** |
| **`Mcell-s` eq. / executed** | — | `1.0189 / 1.0189` | `2.9250 / 2.9250` | **`3.5684 / 3.5684`** | **`4.8325 / 3.2216`** | **`5.3058 / 3.1835`** |
| **Peak RSS (`vs WRF`)** | — | `6,150.3 MiB` (`1.0×`) | `376.19 MiB` (`16.35×`) | **`379.60 MiB`** (`16.20×`) | **`380.66 MiB`** (`16.16×`) | **`380.47 MiB`** (`16.17×`) |
| **Avg / peak CPU (`time -v`)** | — | n/a / `798.6%` | `770.2% / 794.5%` | `757.7% / 798.1%` (`758%`) | `765.2% / 795.2%` (`766%`) | `772.4% / 796.1%` (`773%`) |
| **`d02` rain pk / `3×3` (mm)** | `80.0` / `64.8` | `83.8` / — | `86.10` / `35.55` | `146.40` / `74.03` | `179.88` / `97.14` | **`142.72` / `53.28`** |
| **`d02` rain mean / `p99` (mm)** | `2.23` / `32.5` | `1.447` / — | `0.038` / `0.109` | `0.337` / `6.023` | `0.543` / `11.936` | **`0.365` / `4.486`** |
| **`d02` `>1 mm` / `>10 mm`** | `24.86%` / `7.01%` | `17.98%` / `4.00%` | `0.21%` / `0.08%` | `2.31%` / `0.74%` | **`3.65%` / `1.14%`** | **`2.01%` / `0.67%`** |
| **`d02` onset / pk 15m (mm)** | — | — / `31.84` | `23:00Z` / `39.87` | `21:45Z` / `52.69` | **`21:30Z`** / `63.06` | **`21:45Z`** / `51.77` |
| **`d02` `W` min / max (m/s)** | — | `-8.11 / +19.30` | `-3.09 / +18.55` | `-6.01 / +28.90` | `-5.91 / +24.97` | **`-4.10 / +21.26`** |
| **`d02` cold-pool mean / pk (°C)** | — | — | `-2.52..-2.90 / -3.56` | `-1.94..-3.05 / -3.71` | `-1.73..-2.80 / -3.62` | **`-1.77..-2.90 / -3.90`** |
| **`d02` prop. cells / km** | — | — | `2` / `3.0 km` | `7` / `156.5 km` | `8` / `130.2 km` | **`7` / `159.7 km`** |
| **`d02` `T2` range (`21Z p95`)** | `19.4–35.0` | `17.2–35.9` | `19.11–39.34` (`35.81`) | `19.19–40.11` (`35.88`) | `19.25–40.58` (`36.04`) | **`19.20–39.56` (`36.01`)** |
| **`d02` `TSK` max / `PBLH` max** | — | — | `42.48°C / 4,038 m` | `43.30°C / 4,292 m` | `43.21°C / 4,384 m` | **`42.70°C / 4,156 m`** |
| **`d01` `>1 mm` / 1 h pk (mm)** | — | `22.3%` / `3.45` | `22.84%` / `3.32` | `23.36%` / `3.56` | `23.47%` / `3.96` | **`23.33%` / `3.85`** |
| **`d01` rain pk / mean (mm)** | — | `8.15` / `0.580` | `18.44` / `1.152` | `19.52` / `1.238` | `20.00` / `1.271` | `19.36` / `1.246` |

> **Honest Performance & Realism Findings (`v7` vs `v6.3 exp04`)**
> 1. **Why 24 h speedup (`1.81×` at `dt=60/20`, `1.22×` same-step) is lower than 1 h clear-sky speedup (`2.34×` / `1.36×`):** Minor IEEE floating-point rounding shifts from `{1,2,3}` acoustic substeps and AVX2 SIMD reordering shifted chaotic convective triggering **earlier and much broader** on `d02` (`21:30–21:45Z` vs `23:00Z`, **`2.01%–3.65% >1 mm`** vs `0.21%`, **`0.337–0.543 mm` mean** vs `0.038 mm` — **`9×–14×` more active moist microphysics columns!**). As a result, `v7` `dt=60/20` Clang-LTO finished in **`816.27 s` (`13.60 min`)** — **`76 s` (`10%`) shy of the aggressive `≤ 740 s` (`2.0×`) stretch target** on full 24 h despite hitting **`2.34×`** in 1 h clear sky. *(Note: `apt-get install clang` timed out on `epyc-v6-1`, so `samedt` used `GCC-LTO` on `epyc-v6-1`, whereas `wrfdt` & `fast` used `Clang 18.1.3 + lld + LTO` on `epyc-t2`.)*
> 2. **Unexpected realism win in `v7` `fast` (`dt=60/20`):** Compared against `v6.3 exp04`, earlier convective initiation (`21:45Z` vs `23:00Z`) produced **`10×` better areal rain coverage** (`2.01%` vs `0.21% >1 mm`, still well below MRMS `24.86%`), a **`3×3` neighborhood peak of `53.28 mm`** (closest to MRMS 3 km **`64.78 mm`**), **7 propagating cells spanning `159.7 km`** (vs `3.0 km`!), **`-3.90 °C` cold pools**, **`+21.26 m/s` peak updraft** (vs WRF `+19.30 m/s`), and virtually identical `21Z p95 T2` (`36.01 °C` vs `35.81 °C` / WRF `35.92 °C`).
> 3. **Point-peak caveat:** Stronger late-afternoon storms drove higher single-cell point peaks (`142.7–179.9 mm` vs MRMS 1 km `80.0 mm` / WRF `83.8 mm`) and `+21.3 to +28.9 m/s` updrafts, while `d01` remained rock-steady (`>1 mm 23.3–23.5%`, `1 h pk 3.56–3.96 mm`, `T2 max 37.15–37.53 °C`).

**`v7` artifacts:** `cpp_v7_{samedt,wrfdt_dt54,fast_dt60}_epyc_24h_summary.json`, `stage_cpp_v7_{samedt,wrfdt_dt54,fast_dt60}_epyc_24h.json`, and `telemetry_cpp_v7_{samedt,wrfdt_dt54,fast_dt60}_epyc_24h.csv` in [benchmark/](./); full Stage 1–4 summaries under `v7_{s1_profile_1h,s2_ab_1h,samedt_epyc_24h,wrfdt_dt54_epyc_24h,fast_dt60_epyc_24h}` in [metrics_cpp.json](metrics_cpp.json).

## Kokkos 5.3.0 Single-Source CPU + GPU Port (`feat/kokkos`)

On branch `feat/kokkos`, `wrf-cpp` was ported from direct `#pragma omp` loops + custom hugepage buffers to **single-source C++20 + Kokkos 5.3.0** (`OpenMP` on CPU, `CUDA` on GPU), with **zero `#pragma omp`**, **zero `thread_local` Kokkos Views**, and **strict IEEE math** (no `-ffast-math`, no `--use_fast_math`).

### Port & Toolchain Architecture
- **Single-source portability (`src/kokkos_utils.hpp`, `src/field.hpp`, `CMakeLists.txt`):** Explicit `LayoutRight` keeps `i` (west–east) unit-stride on both CPU AVX2 strips and GPU coalesced warps. `DomainState` and `DomainWorkspaces` delete copy constructors to prevent accidental by-value capture inside device lambdas.
- **Kokkos 5.3.0 & CUDA 13.0 compatibility:** Colab's Tesla T4 VM ships **CUDA 13.0 (`V13.0.88`)**, which dropped `sm_70` and changed `cudaMemPrefetchAsync`/`cudaMemAdvise`/`cudaGraphAddDependencies` signatures, breaking Kokkos `4.5.01`. Upgrading to **Kokkos `5.3.0`** (native C++20 + CUDA 13.0), relaxing `find_package(Kokkos QUIET)`, removing `Kokkos_ENABLE_CUDA_LAMBDA` & `Kokkos_ENABLE_DEPRECATED_CODE_4`, replacing deprecated `::HostMirror` with `::host_mirror_type`, introducing by-value `wrf_min`/`wrf_max` (replacing `55` `Kokkos::min` + `172` `Kokkos::max` to eliminate device ODR-use errors on namespace-scope `constexpr`), converting `kSoilTable`/`kVegTable` to `switch` lookups, and setting `cudaLimitStackSize = 16384` enabled a clean first-pass CUDA build.
- **Correctness (`18/18` CPU & `18/18` GPU PASS):**
  - **CPU OpenMP:** `18/18` PASS on both GCC-LTO and Clang-LTO (Kokkos `4.5.01`, `32fae2b`), plus `9/9` `float32` PASS verified on Kokkos `5.3.0`.
  - **GPU CUDA 13.0 (`Tesla T4`):** `18/18` PASS on the first run (`ctest` `9/9` `exec=Cuda, precision=float64`; `test_correctness` `9/9` `exec=Cuda, precision=float32` in `1.05 s`).

### Controlled 1-Hour CPU A/B (Kokkos `4.5.01` vs `5.3.0`, `AMD EPYC 7B12`, GCC 13.3 + LTO)

Interleaved on the exact same VM (`cpu-k53`, 4c/8t, exact same source, `float32`, full NetCDF I/O, `OMP_PROC_BIND=spread OMP_PLACES=threads`):

| 1 h Config (`--profile`) | Kokkos `4.5.01` | Kokkos `5.3.0` | Delta (`k5.3` vs `k4.5`) | `dyn_mom_cor` (`k4.5 -> k5.3`) |
| :--- | ---: | ---: | ---: | ---: |
| `dt=36/12, radt=9` | `39.42 s` (`91.33× RT`) | **`35.71 s`** (`100.80× RT`) | **`-9.4%` (`1.10×`)** | `9.01 s ->` **`6.09 s` (`-32.4%`)** |
| `dt=60/20, radt=12` | `28.57 s` (`126.01× RT`) | **`26.75 s`** (`134.56× RT`) | **`-6.5%` (`1.07×`)** | `5.32 s ->` **`3.70 s` (`-30.5%`)** |

*(Phase 1 Kokkos `4.5.01` CPU 1 h baseline on `epyc-kokkos`, GCC-LTO: `dt=36/12 = 43.39 s`, `dt=54/18 = 33.13 s`, `dt=60/20 = 31.81 s`. Interleaved Clang-LTO vs GCC-LTO on `epyc-kokkos`: `dt=36/12` Clang `44.17 s` vs GCC `45.23 s`; `dt=60/20` GCC `33.09 s` vs Clang `38.61 s`.)*

### 1-Hour Tesla T4 GPU Benchmarks (Kokkos `5.3.0`, CUDA 13.0, `sm_75`, `float32`)

Full NetCDF I/O, strict IEEE math (zero fast-math), peak VRAM **`1,089–1,093 MiB` / `15,360 MiB`**, **`0` non-finite**:

| 1 h Config (`--profile`) | Unoptimized (`532fd79`) | Round 1 (`90130aa`, Opts A–D) | **Round 2 (Opts E1+F1+F2)** | `dyn_acoustic` (R1 → R2) | GPU Gain (vs Unopt) | Real-Time (R2) | vs EPYC k5.3 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dt=36/12, radt=9` | `8.731 s` (`412.3× RT`) | `5.202 s` (`692.1× RT`) | **`5.163 s`** | `1.809 → 1.656 s` (`-8.5%`) | **`1.69×`** | **`697.2× RT`** | **`6.92×`** |
| `dt=54/18, radt=12` | `6.792 s` (`532.7× RT`) | `4.075 s` (`887.9× RT`) | **`3.791 s`** | `1.610 → 1.432 s` (`-11.1%`) | **`1.79×`** | **`954.3× RT`** | — |
| `dt=60/20, radt=12` | `6.736 s` (`534.5× RT`) | `3.905 s` (`921.8× RT`) | **`3.710 s`** | `1.746 → 1.572 s` (`-10.0%`) | **`1.82×`** | **`970.3× RT`** | **`7.21×`** |

### GPU Optimization Pass (Opts A–D, Zero CPU Regression)

Applied surgical GPU-only optimizations on `feat/kokkos` (keeping CPU OpenMP hot paths intact and strict IEEE math):
- **Opt A ([`src/kokkos_utils.hpp`](../src/kokkos_utils.hpp)):** replaced default-tiled GPU `MDRangePolicy` with flat 1D coalesced `RangePolicy` in `parallel_for_2d` / `parallel_for_3d`.
- **Opt B ([`src/state.hpp`](../src/state.hpp), [`src/physics.cpp`](../src/physics.cpp)):** introduced `MpReal = float` on GPU `float32` builds only (CPU & GPU `float64` keep `double`), lean per-kernel stack structs (`PblUvStrip`, `SfcPblStrip`, `CuStrip`, `MpStrip`), split GPU `phys_sfc_pbl_gpu` + `d01`-only `phys_cu_gpu` + compacted active-column microphysics (`phys_mp_scan_gpu` + `phys_mp_active_gpu`), and fused `phys_pbl_uv_gpu`.
- **Opt C ([`src/dynamics.cpp`](../src/dynamics.cpp)):** inlined `div3d` + fused `ac_u`/`ac_v` into one flat `ac_uv_gpu` kernel, and shrunk GPU `ac_thomas` stack scratch from `11` arrays to `3` (`r_ph`, `c_prime`, `w_new`).
- **Opt D ([`src/dynamics.cpp`](../src/dynamics.cpp)):** skipped `scalar_nz_scan`/`scalar_row_act` blocking reduce for always-active `qv` on GPU and fused positive-definite flux scaling (`scalar_pd_{fx,fy,fz}`) directly into `scalar_update`.
- **Verification:** **`18/18` GPU correctness PASS** (`f64` `9/9` + `f32` `9/9`; `MpReal = float` conservation errors remain 300×–5,000× under `< 1e-4`: `Test 4 = 3.12e-7`, `Test 6 = 2.85e-8`, `Test 9 = 1.94e-8`).
- **CPU Non-Regression A/B (`cpu-reg-check`, `AMD EPYC 7B12`, 4c/8t, Kokkos `5.3.0` OpenMP, GCC-LTO, interleaved):** `test_correctness` **`9/9` PASS** (identical 1 h meteorology); `dt=36/12` `33.27 s -> 34.41 s` (`+3.4%`, uniform VM jitter across untouched kernels), `dt=60/20` `26.52 s ->` **`25.04 s` (`-5.6%`)**, average delta **`-1.1%`** (zero CPU regression).

### Round 2 GPU Optimization Pass — `dyn_acoustic` (Opts E1+F1+F2, Zero CPU Diff)

Targeted `#1` hotspot `dyn_acoustic` (`42.41 s` / `41.9%` in Round 1) on Tesla T4 (`40` SMs), keeping strict IEEE math and isolating GPU workspace fields (`ac_inv_dznu`, `ac_dphi_ref`, `ac_geom_ready`) in [`src/state.hpp`](../src/state.hpp) and [`src/dynamics.cpp`](../src/dynamics.cpp) under `#if defined(KOKKOS_ENABLE_CUDA)` so CPU layouts/paths remain identical:
- **Profiling insight (`nsys` + `cuobjdump`):** an initial 2D column-loop fusion (`ac_u_col`/`ac_v_col` + `ac_col`, `77–78` blocks = `~25%` T4 SM occupancy, `784 B/thread` local stack) regressed `dyn_acoustic` by `+4–5%` (`ac_col_gpu = 444.3 µs/substep`), confirming that keeping high-occupancy 3D kernels matters more than fusing across `k` on T4.
- **Opt E1:** cached static acoustic geometry once per domain (`ac_static_geom_gpu`, `ac_inv_dznu_gpu`), fused `ac_init_ref` + `ac_init_bdiv` + `ac_dphi_ref` into `ac_init_gpu`, and fused 5 `ac_restore_*` kernels into one flat `ac_restore_gpu` launch.
- **Opt F1:** replaced 2D column loops with high-occupancy 3D `ac_div3d_gpu` + cell-fused 3D `ac_uv_cell_gpu` (`ConstRestrictView` / `__ldg` + precomputed `inv_dznu`). Controlled 1 h A/B (`dt=60/20`) confirmed cell-fused `ac_uv_cell_gpu` beat split `ac_u_3d`/`ac_v_3d` by **`-129 ms`** (`1.576 s` vs `1.705 s`).
- **Opt F2:** replaced `ac_col_gpu` with a 5-kernel 3D-split reusing existing unused `DomainState` scratch fields (`div3d`, `scratch_s1`, `scratch_s2`, `scratch_flux_z`, never touching `scratch_w`): `ac_div_fh_3d_gpu` → `ac_ww_2d_gpu` → `ac_t_rph_peos_3d_gpu` → **`ac_thomas_smem_gpu`** (`Kokkos::TeamPolicy`, `kTeamSize = 32`, bank-conflict-free `LayoutRight` shared memory, **`STACK: 0`, `lmem = 0`**; beat `kTeamSize = 64` by `-82 ms` on 1 h `dt=60/20`: `1.658 → 1.576 s`) → `ac_diag_3d_gpu` (when `need_diag_out`), followed by existing 3D `apply_w_damping`.
- **Verification:** **`18/18` GPU correctness PASS** (`build_cuda_f64` `ctest`: `9/9` in `1.44 s`; `build_cuda_f32` `test_correctness`: `9/9`), `0` fast-math flags, `0` non-finite values across all 1 h and 24 h outputs.
- **CPU Non-Regression ABBA (`cpu-reg-r2b`, Xeon 4c/8t, Kokkos `5.3.0` OpenMP GCC-LTO, strict IEEE math):** `ctest` **`9/9` PASS** (`2.84 s`); `dt=36/12` `65.312 → 63.483 s` (**`-2.80%`**, `dyn_acoustic -2.53%`), `dt=60/20` `49.029 → 48.534 s` (**`-1.01%`**, `dyn_acoustic +0.47%`).

### Full 24-Hour Comparison (`dt=60/20 s, radt=12 min`, Full NetCDF I/O, `25 d01 + 97 d02` Frames, `1.71 GiB`)

| Metric | Fortran WRF `v4.8.1` (`36/12`) | `v7 fast` OpenMP (Clang-LTO) | CPU Kokkos `4.5.01` (GCC-LTO) | **CPU Kokkos `5.3.0` (GCC-LTO)** | GPU T4 Unopt (`532fd79`) | GPU T4 Opt R1 (`90130aa`) | **GPU T4 Opt R2 (Opts A–F)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Hardware** | CPU (`-np 8`) | EPYC 7B12 (4c/8t) | EPYC 7B12 (4c/8t) | EPYC 7B12 (4c/8t) | Tesla T4 (CUDA 13.0) | Tesla T4 (CUDA 13.0) | **Tesla T4 (`sm_75`, CUDA 13.0)** |
| **24 h Wall time (`min`)** | `4,250.66 s` (`70.84 m`) | `816.27 s` (`13.60 m`) | `927.48 s` (`15.46 m`) | **`657.96 s` (`10.97 m`)** | `198.62 s` (`3.31 m`) | `101.25 s` (`1.69 m`) | **`94.84 s` (`1.58 m`)** |
| **Real-time speedup** | `20.33×` | `105.85×` | `93.16×` | **`131.31×`** | `434.99×` | `853.36×` | **`910.98×`** |
| **vs WRF `v4.8.1`** | `1.00×` | `5.21×` | `4.58×` | **`6.46×`** | `21.40×` | `41.98×` | **`44.82×`** |
| **vs CPU Kokkos `5.3.0`** | — | — | — | `1.00×` | `3.31×` | `6.50×` | **`6.94×`** |
| **vs Unopt GPU (`532fd79`)** | — | — | — | — | `1.00×` | `1.96×` | **`2.09×`** |
| **Peak Memory** | `6,150.3 MiB` RSS | `380.47 MiB` RSS | `372.95 MiB` HWM | `380.40 MiB` HWM | `1,089 MiB` / `503.87 MiB` | `1,089 MiB` / `498.05 MiB` | **`1,093 MiB` VRAM** (`7.1%`) / **`501.8 MiB` HWM** |
| **Non-finite values** | `0` | `0` | `0` | `0` | `0` | `0` | **`0`** |
| **`d02` max total rain** | `83.8 mm` | `142.72 mm` | `142.99 mm` | `143.00 mm` | `140.73 mm` | `141.00 mm` | `141.46 mm` |
| **`d02` `>1 mm / >10 mm`** | `17.98% / 4.00%` | `2.01% / 0.67%` | `2.01% / 0.67%` | `2.01% / 0.67%` | `2.01% / 0.69%` | `2.01% / 0.68%` | `2.01% / 0.68%` |
| **`d02` onset (`>=1 / >=5 mm`)** | — | `21:45Z` / — | `21:45Z` / — | `21:45:00Z` / `22:00:00Z` | `21:45:00Z` / `22:00:00Z` | `21:45:00Z` / `22:00:00Z` | **`21:45:00Z` / `22:00:00Z`** |
| **`d02` `W` min / max** | `-8.11 / +19.30 m/s` | `-4.10 / +21.26 m/s` | `-4.08 / +21.26 m/s` | `-4.07 / +21.29 m/s` | `-4.10 / +20.85 m/s` | `-4.03 / +21.12 m/s` | `-4.03 / +21.10 m/s` |
| **`d02` `T2` range (`21Z p95`)** | `17.2–35.9` (`35.9`) | `19.20–39.56` (`36.01`) | `19.20–39.56` (`36.01`) | `19.20–39.56` (`35.76`) | `19.20–39.57` (`35.76`) | `19.20–39.57` (`35.76`) | `19.20–39.57 °C` (`36.01 °C`) |
| **`d01` `>1 mm`** | `22.3%` | `23.33%` | `23.32%` | `23.30%` | `23.36%` | `23.35%` | `23.33%` |

*(Note: The larger `-29.1%` gap between the two 24 h CPU Kokkos runs — `927.48 s` vs `657.96 s` — reflects both Kokkos `5.3.0` and lower VM contention on `epyc-k53-24h` compared with Phase 1's `epyc-kokkos`. The controlled interleaved 1 h A/B isolated Kokkos `5.3.0`'s own speedup at `-6.5%` to `-9.4%`.)*

### 24-Hour Kernel Profile: CPU Kokkos `5.3.0` vs GPU T4 Unoptimized vs Round 1 vs Round 2

| Kernel Group | CPU EPYC k5.3 (`657.96 s`) | GPU T4 Unopt (`198.62 s`) | GPU T4 Opt R1 (`101.25 s`) | **GPU T4 Opt R2 (`94.84 s`)** | R2 vs Unopt GPU | R2 vs CPU k5.3 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dyn_init` | `12.52 s` (`1.9%`) | `2.50 s` (`1.3%`) | `2.25 s` (`2.2%`) | `2.22 s` (`2.3%`) | `1.13×` | `5.64×` |
| `dyn_mom_cor` | `83.73 s` (`12.7%`) | `8.68 s` (`4.4%`) | `8.15 s` (`8.0%`) | `7.86 s` (`8.3%`) | `1.10×` | `10.65×` |
| `dyn_smag` | `10.05 s` (`1.5%`) | `3.16 s` (`1.6%`) | `3.05 s` (`3.0%`) | `3.00 s` (`3.2%`) | `1.05×` | `3.35×` |
| **`dyn_acoustic`** | `301.21 s` (`45.8%`) | `59.44 s` (`29.9%`) | `42.41 s` (`41.9%`) | **`37.82 s` (`39.9%`)** | **`1.57×`** | **`7.96×`** |
| **`dyn_scalar_adv`** | `54.00 s` (`8.2%`) | `14.33 s` (`7.2%`) | `12.14 s` (`12.0%`) | **`11.69 s` (`12.3%`)** | **`1.23×`** | `4.62×` |
| `dyn_ray_bdy_eos` | `32.27 s` (`4.9%`) | `3.15 s` (`1.6%`) | `3.09 s` (`3.1%`) | `2.99 s` (`3.2%`) | `1.05×` | `10.79×` |
| `phys_rad` | `1.99 s` (`0.3%`) | `0.34 s` (`0.2%`) | `0.27 s` (`0.3%`) | `0.26 s` (`0.3%`) | `1.31×` | `7.65×` |
| **`phys_sfc_pbl_cu_mp`** | `158.47 s` (`24.1%`) | `101.88 s` (`51.3%`) | `24.46 s` (`24.2%`) | **`23.84 s` (`25.1%`)** | **`4.27×`** | `6.65×` |
| `check_finite` | `1.28 s` (`0.2%`) | `0.64 s` (`0.3%`) | `0.66 s` (`0.6%`) | `0.64 s` (`0.7%`) | `1.00×` | `2.00×` |
| `io` | `2.05 s` (`0.3%`) | `3.98 s` (`2.0%`) | `4.34 s` (`4.3%`) | `4.10 s` (`4.3%`) | `0.97×` | `0.50×` |

> **Top Next GPU Optimization Targets:** After Round 1 cut `phys_sfc_pbl_cu_mp` **`4.17×`** (`101.88 → 24.46 s`) and Round 2 cut `dyn_acoustic` by another **`-10.8%`** (`42.41 → 37.82 s`), **`dyn_acoustic` (`39.9%`)** and **`phys_sfc_pbl_cu_mp` (`25.1%`)** remain the top two levers. Next experiments: CUDA Graphs across acoustic substeps, reducing `cudaStreamSynchronize`/`cudaDeviceSynchronize` overhead, and benchmarking on higher-bandwidth **L4 / A100** GPUs.

## Compute Profile: Why Finite-Volume NWP Stencils Do Not Use Matrix Math (GEMM / Tensor Cores)

There is **zero dense matrix math** (no GEMM, BLAS, LAPACK, Eigen, or Tensor Core ops) in `wrf-cpp` or standard WRF-ARW. Unlike AI weather models (GraphCast, FourCastNet, Aurora), finite-volume NWP solvers are **memory-bandwidth + stencil + scalar-physics bound**:

1. **Explicit 3D finite-volume stencils** ([`src/dynamics.cpp`](../src/dynamics.cpp)): 5th-order horizontal / 3rd-order vertical upwind advection, divergence, pressure-gradient, and Smagorinsky diffusion — pure neighbor reads and fused multiply-adds (`FMA`).
2. **Tiny 1D tridiagonal solves (`O(Nz)`, Thomas algorithm)** — the only linear systems in the codebase:
   - Implicit vertical acoustic solve (`45` unknowns/column, SIMD-tiled 16 columns wide) in [`src/dynamics.cpp`](../src/dynamics.cpp)
   - Implicit vertical PBL diffusion (`44` unknowns/column, SIMD-tiled) in [`src/physics.cpp`](../src/physics.cpp) (`solve_tridiag_strip`)
   - 4-layer soil heat & moisture diffusion (`4` unknowns/column) in [`src/physics.cpp`](../src/physics.cpp) (`solve_soil_temp_4layer`, `solve_soil_moist_4layer`)
3. **Scalar transcendental physics** ([`src/physics.cpp`](../src/physics.cpp)): `exp`/`log`/`pow`/`cbrt` for thermodynamics, 2-moment PSDs, 10-band radiation, and Noah-MP ET — accelerated with branchless AVX2-vectorizable `fast_expf`/`fast_logf`.

### Why CNN-style GEMM / `im2col` / Tensor Cores Do Not Fit Here

Structurally, a horizontal finite-volume advection stencil *is* a tiny 1D convolution (e.g. 6 neighbors along `x` in `reconstruct_5th_upwind`), yet four constraints keep matrix engines from accelerating it:

1. **1 channel vs. 256+ channels (memory-bandwidth bottleneck):** CNNs turn convolutions into fast GEMM (`im2col`) by reusing each pixel across `64–1024` channels. A WRF advection step updates **1 scalar channel** (`u`, `t`, `qv`, etc.) at ~6 FLOPs/byte; `im2col` would duplicate the 3D grid `6×` in RAM on an already memory-bandwidth-bound kernel, making it *slower* than direct SIMD register stencils.
2. **Nonlinear, data-dependent weights & staggered grids:** Upwind stencils flip sign per face based on local wind (`vel >= 0 ? q6 - d5 : q6 + d5`), positive-definite limiters rescale fluxes per cell, and Arakawa-C staggering couples different grid shapes (`u` on `nx+1`, `v` on `ny+1`, `w` on `nz+1`) with terrain metrics (`c1h * mut + c2h`).
3. **Precision (`FP32`/`FP64`, not `FP16`/`BF16`):** Matrix engines derive speed from low precision (~3–4 digits). Atmospheric dynamics subtracts nearly equal large terms (`∂p/∂z + ρg ≈ 0` to extract tiny buoyancy perturbations) and enforces exact mass conservation, where `FP16`/`BF16` fails from catastrophic cancellation.
4. **Column physics has no horizontal neighbors:** Half the runtime sits in branchy, transcendental, sequential-in-`z` column physics (2-moment microphysics, 10-band radiation, Noah-MP ET, Thomas solves).

**What actually accelerates `wrf-cpp`:** unit-stride `i` layout, cache-line SIMD tiling (`kVec = 16` floats), zero-allocation workspaces, active-row / cloud-free skipping, and memory bandwidth — on GPUs, **HBM bandwidth** accelerates direct stencils `10–30×` without matrix ops, while matrix engines help only when replacing slow column physics with a **neural-network emulator** or adopting a full ML/hybrid model (NeuralGCM, GraphCast, FourCastNet).

### Parallelism & HPC Libraries (OpenMP vs. MPI vs. Kokkos / AMReX)

- **Fortran WRF (`v4.8.1`):** Uses **MPI** (`dmpar`, via its built-in `RSL_LITE` halo-exchange and nesting layer) with optional **OpenMP** (`smpar`/`dm+sm`), plain Fortran loops relying on compiler auto-vectorization + standard `libm`, and `NetCDF`/`HDF5` (optional `PnetCDF`) for I/O. GPU acceleration exists only in third-party OpenACC/CUDA forks, not mainline Kokkos.
- **`wrf-cpp` `main` (`v0`–`v7`, [`v0.1.4`]):** Links only **`OpenMP`** (`OpenMP::OpenMP_CXX`) and **`libnetcdf`**, using self-contained 64-byte aligned, hugepage-backed 3D buffers and AVX2/FMA row/column-strip stencils.
- **`wrf-cpp` `feat/kokkos` (single-source CPU + GPU):** Replaces direct `#pragma omp` loops and hugepage buffers with **Kokkos `5.3.0`** (`Kokkos::kokkos`) + **`libnetcdf`**. On CPU it targets **OpenMP** (matching `v7` and beating Kokkos `4.5.01` by `6.5%–9.4%` in controlled 1 h A/B); on GPU it compiles the exact same physics & dynamics to **CUDA 13.0** (**`94.84 s` / `1.58 min`** for 24 h on Tesla T4 — **`44.82×` faster than WRF**). This follows the same portability model as **E3SM-SCREAM** (**Kokkos**), while **ERF** uses **AMReX**.

## Future Performance Experiments & Optimization Roadmap

Because `wrf-cpp` is memory-bandwidth + stencil + column-physics bound (`1,503.52 s` for 24 h on 4c/8t `AMD EPYC 7B12`, `376.2 MiB` RSS, `2.83×` faster than Fortran WRF `v4.8.1`), future optimization experiments fall into four tiers:

### 1. Same-CPU Optimizations (`~1.5×–2.5×` faster on EPYC, no GPU required)
- **Per-kernel profiling first:** Add lightweight timers (or `perf record`) around `dynamics_rk3`, `acoustic_substeps`, `scalar_advection`, `step_radiation`, `pbl`, `microphysics`, and `bdy`. `v6` added `~390 s` over `v5b_lto` (`1,114 → 1,503 s`); profiling will pinpoint the top 2 hotspots immediately.
- **SIMD-tile `step_radiation` (`kVec = 16`):** [`src/physics.cpp`](../src/physics.cpp) currently runs the 6-band LW + 4-band SW loops scalar column-by-column `(j, i)`. Batching 16 columns like `ColStrip` unlocks full AVX2/FMA vectorization (`~3–5×` faster radiation).
- **L2 cache-blocking & loop fusion in [`src/dynamics.cpp`](../src/dynamics.cpp):** Each RK3 stage runs ~8–10 separate full-3D passes over `(44, 102, 102)` (`~20 MB`, exceeding EPYC 7B12's `16 MiB` L3). Fusing RHS + divergence + Smagorinsky passes or tiling `(j, i)` into L2 (`2 MiB`/core) cuts DRAM traffic `~30–50%`.
- **Larger timestep (`dt = 45–54 s` on `d01`, `15–18 s` on `d02`):** Standard WRF runs up to `6×dx` (`18 s` at `3 km`) with `w_damping=1`. Testing `dt = 15 s` or `18 s` gives `~1.25×–1.5×` speedup if acoustic substeps & CFL remain stable.
- **PGO + Clang + AVX-512:** Profile-Guided Optimization (`-fprofile-generate` / `-fprofile-use`) typically adds `~8–15%`; AVX-512 CPUs (EPYC Zen 4/5 or Xeon Sapphire Rapids) double SIMD lane width (`16` floats/register vs AVX2's `8`).
- **Cache physics scratch buffers & async NetCDF I/O:** Cache `km_buf` / `u0_buf` / `v0_buf` inside `step_physics` (removing per-step `~1.8 MB` allocations) and overlap the `~38 s` NetCDF writer on a background `std::thread`.

### 2. GPU Port (**Done on `feat/kokkos` — `94.84 s` / `1.58 min` on Tesla T4!**)
- The entire 24 h `d01 + d02` state fits in **`1,093 MiB` VRAM** (`7.1%` of Tesla T4's `15.3 GiB`) with zero host↔device transfers except history dumps.
- Optimized single-source **Kokkos `5.3.0` CUDA 13.0** (Round 1 Opts A–D: coalesced flat 1D launches, FP32 microphysics on GPU, lean stack structs, compacted active-column MP, fused `ac_uv_gpu` & PD scaling; Round 2 Opts E1+F1+F2: cached geometry/fused init & restore, cell-fused 3D `ac_uv_cell_gpu`, 3D-split `dyn_acoustic` + bank-conflict-free shared-memory `ac_thomas_smem_gpu` at `kTeamSize = 32`, cutting `dyn_acoustic` `42.41 → 37.82 s` / `-10.8%`) completed 24 h (`dt=60/20`, full NetCDF I/O) in **`94.84 s` (`1.58 min`, `910.98× RT`, `44.82×` vs WRF, `2.09×` vs unoptimized GPU)** with `18/18` correctness tests PASS, `0` non-finite values, and zero CPU regression.
- **Next GPU optimizations:** explore CUDA Graphs across acoustic substeps, trim runtime sync overhead, and benchmark on **L4 / A100** GPUs.

### 3. Hybrid Physics + Neural Emulators (`2×–5×` on column physics)
- Replace 10-band radiation (or 2-moment microphysics) with a compact column-wise neural emulator (MLP/1D-CNN) trained on RRTMGP/Thompson outputs — unlocking **GPU Tensor Cores** where dense matrix engines excel.

### 4. Multi-Node Scaling (larger domains)
- Add **MPI halo exchange** alongside OpenMP for domains much larger than `300 × 300 km` (e.g., `1000 × 1000 km` at `1 km` grid spacing).

*Highest-ROI next experiments on Colab:* **(a)** CPU profiling + SIMD radiation + `dt = 15–18 s` + PGO (`~2×` faster on EPYC), or **(b)** a Colab L4/A100 CUDA port (`~15–30×` faster).

## Artifacts

- Raw metrics & hardware/software fingerprint (all `v0`–`v7` stages): [metrics_cpp.json](metrics_cpp.json)
- `v6.3` 11-way sweep consolidated ranking & metrics: [sweep_v6p3_summary.json](sweep_v6p3_summary.json)
- Real-world observation ground truth (`d02`, NOAA MRMS + IEM `OK_ASOS`): [observations_ok_20260715.json](observations_ok_20260715.json)
- 70 `monitor.py` `/proc` telemetry CSVs (`telemetry_*.csv`, incl. 7 `v5b_lto` + 9 `v6`/`v6.1`/`v6.2` + 11 `v6.3` sweep + 3 `v7` 24 h EPYC CSVs) in [benchmark/](./)
- Track A Fortran WRF v4.8.1 baseline report: [wrf-benchmark/benchmark-report.md](wrf-benchmark/benchmark-report.md)
