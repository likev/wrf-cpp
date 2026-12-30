#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef KOKKOS_ENABLE_CUDA
#include <cuda_runtime.h>
#endif

#include "boundary.hpp"
#include "config.hpp"
#include "dynamics.hpp"
#include "io_netcdf.hpp"
#include "kokkos_utils.hpp"
#include "physics.hpp"
#include "state.hpp"

namespace {

using Clock = std::chrono::steady_clock;

struct DomainStats {
    double max_abs_w = 0.0;
    double max_wind = 0.0;
    double min_t2 = 1e30;
    double max_t2 = -1e30;
    double min_psfc = 1e30;
    double max_psfc = -1e30;
    double max_rainc = 0.0;
    double max_rainnc = 0.0;
    double max_qhyd = 0.0;
};

DomainStats compute_stats(wrf::DomainState& s) {
    s.sync_outputs_to_host();
    DomainStats st;
    for (int k = 0; k <= s.nz; ++k) {
        for (int j = 0; j < s.ny; ++j) {
            for (int i = 0; i < s.nx; ++i) {
                const double w = std::abs(static_cast<double>(s.w(k, j, i)));
                if (w > st.max_abs_w) st.max_abs_w = w;
            }
        }
    }
    for (int k = 0; k < s.nz; ++k) {
        for (int j = 0; j < s.ny; ++j) {
            for (int i = 0; i < s.nx; ++i) {
                const double u = 0.5 * (static_cast<double>(s.u(k, j, i)) +
                                        static_cast<double>(s.u(k, j, i + 1)));
                const double v = 0.5 * (static_cast<double>(s.v(k, j, i)) +
                                        static_cast<double>(s.v(k, j + 1, i)));
                const double spd = std::sqrt(u * u + v * v);
                if (spd > st.max_wind) st.max_wind = spd;
                const double qh = static_cast<double>(s.qc(k, j, i)) +
                                  static_cast<double>(s.qr(k, j, i)) +
                                  static_cast<double>(s.qi(k, j, i)) +
                                  static_cast<double>(s.qs(k, j, i)) +
                                  static_cast<double>(s.qg(k, j, i));
                if (qh > st.max_qhyd) st.max_qhyd = qh;
            }
        }
    }
    for (int j = 0; j < s.ny; ++j) {
        for (int i = 0; i < s.nx; ++i) {
            const double t2 = static_cast<double>(s.t2(j, i));
            const double ps = static_cast<double>(s.psfc(j, i));
            const double rc = static_cast<double>(s.rainc(j, i));
            const double rnc = static_cast<double>(s.rainnc(j, i));
            if (t2 < st.min_t2) st.min_t2 = t2;
            if (t2 > st.max_t2) st.max_t2 = t2;
            if (ps < st.min_psfc) st.min_psfc = ps;
            if (ps > st.max_psfc) st.max_psfc = ps;
            if (rc > st.max_rainc) st.max_rainc = rc;
            if (rnc > st.max_rainnc) st.max_rainnc = rnc;
        }
    }
    return st;
}

void print_stats(const char* label, const DomainStats& st) {
    std::printf(
        "  [%s] max|w|=%.3f m/s, max|V|=%.2f m/s, T2=[%.2f, %.2f] K, "
        "PSFC=[%.1f, %.1f] hPa, max_RAINC=%.2f mm, max_RAINNC=%.2f mm, max_qhyd=%.3f g/kg\n",
        label,
        st.max_abs_w,
        st.max_wind,
        st.min_t2,
        st.max_t2,
        st.min_psfc * 0.01,
        st.max_psfc * 0.01,
        st.max_rainc,
        st.max_rainnc,
        st.max_qhyd * 1000.0);
}

long long days_from_civil(int y, unsigned m, unsigned d) noexcept {
    y -= m <= 2;
    const int era = (y >= 0 ? y : y - 399) / 400;
    const unsigned yoe = static_cast<unsigned>(y - era * 400);
    const unsigned doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
    const unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return static_cast<long long>(era) * 146097LL + static_cast<long long>(doe) - 719468LL;
}

void civil_from_days(long long z, int& y, unsigned& m, unsigned& d) noexcept {
    z += 719468LL;
    const long long era = (z >= 0 ? z : z - 146096LL) / 146097LL;
    const unsigned doe = static_cast<unsigned>(z - era * 146097LL);
    const unsigned yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    y = static_cast<int>(yoe) + static_cast<int>(era) * 400;
    const unsigned doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    const unsigned mp = (5 * doy + 2) / 153;
    d = doy - (153 * mp + 2) / 5 + 1;
    m = mp + (mp < 10 ? 3 : -9);
    y += (m <= 2);
}

std::string format_wrf_time(const std::string& start_str, double offset_s) {
    int year = 2024, mon = 6, day = 21, hour = 12, min = 0, sec = 0;
    if (std::sscanf(start_str.c_str(), "%d-%d-%d_%d:%d:%d",
                    &year, &mon, &day, &hour, &min, &sec) != 6) {
        year = 2024;
        mon = 6;
        day = 21;
        hour = 12;
        min = 0;
        sec = 0;
    }
    const long long base_days = days_from_civil(year, static_cast<unsigned>(mon), static_cast<unsigned>(day));
    const long long base_s = base_days * 86400LL + hour * 3600LL + min * 60LL + sec;
    const long long cur_s = base_s + static_cast<long long>(std::llround(offset_s));
    long long days = cur_s / 86400LL;
    long long rem = cur_s % 86400LL;
    if (rem < 0) {
        rem += 86400LL;
        --days;
    }
    int oy = 0;
    unsigned om = 0, od = 0;
    civil_from_days(days, oy, om, od);
    const int oh = static_cast<int>(rem / 3600LL);
    const int omin = static_cast<int>((rem % 3600LL) / 60LL);
    const int osec = static_cast<int>(rem % 60LL);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%04d-%02u-%02u_%02d:%02d:%02d",
                  oy, om, od, oh, omin, osec);
    return std::string(buf);
}

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s [options]\n"
        "Options:\n"
        "  --input-dir <dir>      Directory with wrfinput_d01, wrfinput_d02, wrfbdy_d01 (default: .)\n"
        "  --output-dir <dir>     Directory for wrfout_d01/d02 NetCDF files (default: .)\n"
        "  --hours <H>            Simulation length in hours (default: 1.0)\n"
        "  --threads <N>          Number of OpenMP threads (default: OpenMP runtime default)\n"
        "  --synthetic            Use synthetic standard atmosphere with warm bubble\n"
        "  --history-d01 <min>    Override d01 history_interval in minutes (default: 60)\n"
        "  --history-d02 <min>    Override d02 history_interval in minutes (default: 15)\n"
        "  --no-io                Disable NetCDF wrfout writing\n"
        "  --profile              Print per-kernel wall-time breakdown in summary\n"
        "  --dt-d01 <s>           Outer domain dt in s; scales d02 dt by ratio (default: 36)\n"
        "  --ns-d01 <int>         Outer domain acoustic substeps per RK3 stage (default: 6)\n"
        "  --ns-d02 <int>         Nested domain acoustic substeps per RK3 stage (default: 6)\n"
        "  --radt <min>           Radiation call interval in minutes (default: 9)\n"
        "  --check-every <int>    Check state finiteness every N steps (default: 10)\n"
        "  --pbl-cloud-cap <0|1>  Cap PBL diffusion inside clouds (default: 0)\n"
        "  --pblh-max <val>       Maximum PBL height in m (default: 4500)\n"
        "  --km-max <val>         Maximum PBL momentum diffusivity (default: 200)\n"
        "  --kh-max <val>         Maximum PBL heat/moisture diffusivity (default: 450)\n"
        "  --kbg-free <val>       Background free-troposphere diffusivity (default: 0.5)\n"
        "  --fm-max <val>         Max unstable momentum stability factor (default: 1.2)\n"
        "  --z0-scale <val>       Surface roughness z0 scale factor (default: 0.5)\n"
        "  --smcdry <val>         Air-dry soil moisture threshold (default: 0.02)\n"
        "  --rcmin-scale <val>    Stomatal rcmin scale factor (default: 0.8)\n"
        "  --phiu-scale <val>     2-m unstable phi_u scale factor (default: 0.65)\n"
        "  --evap-scale <val>     Rain evaporation scale factor (default: 1.0)\n"
        "  --mp-nc <val>          Cloud droplet number conc m^-3 (default: 1.0e8)\n"
        "  --cu-d02-scale <val>   d02 cumulus scale factor (default: 0.0)\n"
        "  --cs-d02 <val>         d02 Smagorinsky constant c_s (default: 0.12)\n"
        "  --help                 Show this help message\n",
        prog);
}

bool parse_args(int argc, char** argv, wrf::RunConfig& cfg) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_val = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                return nullptr;
            }
            return argv[++i];
        };
        if (arg == "--input-dir") {
            const char* v = need_val("--input-dir");
            if (!v) return false;
            cfg.input_dir = v;
        } else if (arg == "--output-dir") {
            const char* v = need_val("--output-dir");
            if (!v) return false;
            cfg.output_dir = v;
        } else if (arg == "--hours") {
            const char* v = need_val("--hours");
            if (!v) return false;
            cfg.hours = std::atof(v);
        } else if (arg == "--threads") {
            const char* v = need_val("--threads");
            if (!v) return false;
            cfg.threads = std::atoi(v);
        } else if (arg == "--synthetic") {
            cfg.synthetic = true;
        } else if (arg == "--history-d01") {
            const char* v = need_val("--history-d01");
            if (!v) return false;
            cfg.d01.history_interval_min = static_cast<wrf::Real>(std::atof(v));
        } else if (arg == "--history-d02") {
            const char* v = need_val("--history-d02");
            if (!v) return false;
            cfg.d02.history_interval_min = static_cast<wrf::Real>(std::atof(v));
        } else if (arg == "--no-io") {
            cfg.no_io = true;
        } else if (arg == "--profile") {
            cfg.profile = true;
        } else if (arg == "--dt-d01") {
            const char* v = need_val("--dt-d01");
            if (!v) return false;
            const double dt1 = std::atof(v);
            if (dt1 <= 0.0) {
                std::fprintf(stderr, "Error: --dt-d01 must be > 0\n");
                return false;
            }
            cfg.d01.dt = static_cast<wrf::Real>(dt1);
            cfg.d02.dt = static_cast<wrf::Real>(dt1 / std::max(1, cfg.d02.parent_time_step_ratio));
        } else if (arg == "--ns-d01") {
            const char* v = need_val("--ns-d01");
            if (!v) return false;
            cfg.d01.acoustic_substeps = std::atoi(v);
            if (cfg.d01.acoustic_substeps < 1) {
                std::fprintf(stderr, "Error: --ns-d01 must be >= 1\n");
                return false;
            }
        } else if (arg == "--ns-d02") {
            const char* v = need_val("--ns-d02");
            if (!v) return false;
            cfg.d02.acoustic_substeps = std::atoi(v);
            if (cfg.d02.acoustic_substeps < 1) {
                std::fprintf(stderr, "Error: --ns-d02 must be >= 1\n");
                return false;
            }
        } else if (arg == "--radt") {
            const char* v = need_val("--radt");
            if (!v) return false;
            const double radt = std::atof(v);
            if (radt <= 0.0) {
                std::fprintf(stderr, "Error: --radt must be > 0\n");
                return false;
            }
            cfg.d01.radt_min = cfg.d02.radt_min = static_cast<wrf::Real>(radt);
        } else if (arg == "--check-every") {
            const char* v = need_val("--check-every");
            if (!v) return false;
            cfg.check_every = std::atoi(v);
            if (cfg.check_every < 1) {
                std::fprintf(stderr, "Error: --check-every must be >= 1\n");
                return false;
            }
        } else if (arg == "--pbl-cloud-cap") {
            const char* v = need_val("--pbl-cloud-cap");
            if (!v) return false;
            const int flag = std::atoi(v);
            if (flag != 0 && flag != 1) {
                std::fprintf(stderr, "Error: --pbl-cloud-cap must be 0 or 1\n");
                return false;
            }
            cfg.d01.tuning.pbl_cloud_cap = (flag != 0);
            cfg.d02.tuning.pbl_cloud_cap = (flag != 0);
        } else if (arg == "--pblh-max") {
            const char* v = need_val("--pblh-max");
            if (!v) return false;
            cfg.d01.tuning.pblh_max = cfg.d02.tuning.pblh_max = static_cast<wrf::Real>(std::atof(v));
        } else if (arg == "--km-max") {
            const char* v = need_val("--km-max");
            if (!v) return false;
            cfg.d01.tuning.km_max = cfg.d02.tuning.km_max = static_cast<wrf::Real>(std::atof(v));
        } else if (arg == "--kh-max") {
            const char* v = need_val("--kh-max");
            if (!v) return false;
            cfg.d01.tuning.kh_max = cfg.d02.tuning.kh_max = static_cast<wrf::Real>(std::atof(v));
        } else if (arg == "--kbg-free") {
            const char* v = need_val("--kbg-free");
            if (!v) return false;
            cfg.d01.tuning.kbg_free = cfg.d02.tuning.kbg_free = static_cast<wrf::Real>(std::atof(v));
        } else if (arg == "--fm-max") {
            const char* v = need_val("--fm-max");
            if (!v) return false;
            cfg.d01.tuning.fm_max = cfg.d02.tuning.fm_max = static_cast<wrf::Real>(std::atof(v));
        } else if (arg == "--z0-scale") {
            const char* v = need_val("--z0-scale");
            if (!v) return false;
            cfg.d01.tuning.z0_scale = cfg.d02.tuning.z0_scale = static_cast<wrf::Real>(std::atof(v));
        } else if (arg == "--smcdry") {
            const char* v = need_val("--smcdry");
            if (!v) return false;
            cfg.d01.tuning.smcdry = cfg.d02.tuning.smcdry = static_cast<wrf::Real>(std::atof(v));
        } else if (arg == "--rcmin-scale") {
            const char* v = need_val("--rcmin-scale");
            if (!v) return false;
            cfg.d01.tuning.rcmin_scale = cfg.d02.tuning.rcmin_scale = static_cast<wrf::Real>(std::atof(v));
        } else if (arg == "--phiu-scale") {
            const char* v = need_val("--phiu-scale");
            if (!v) return false;
            cfg.d01.tuning.phiu_scale = cfg.d02.tuning.phiu_scale = static_cast<wrf::Real>(std::atof(v));
        } else if (arg == "--evap-scale") {
            const char* v = need_val("--evap-scale");
            if (!v) return false;
            cfg.d01.tuning.evap_scale = cfg.d02.tuning.evap_scale = static_cast<wrf::Real>(std::atof(v));
        } else if (arg == "--mp-nc") {
            const char* v = need_val("--mp-nc");
            if (!v) return false;
            cfg.d01.tuning.mp_nc = cfg.d02.tuning.mp_nc = static_cast<wrf::Real>(std::atof(v));
        } else if (arg == "--cu-d02-scale") {
            const char* v = need_val("--cu-d02-scale");
            if (!v) return false;
            cfg.d02.tuning.cu_d02_scale = static_cast<wrf::Real>(std::atof(v));
        } else if (arg == "--cs-d02") {
            const char* v = need_val("--cs-d02");
            if (!v) return false;
            cfg.d02.c_s = static_cast<wrf::Real>(std::atof(v));
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", arg.c_str());
            print_usage(argv[0]);
            return false;
        }
    }
    if (cfg.hours <= 0.0) {
        std::fprintf(stderr, "Error: --hours must be > 0\n");
        return false;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    // Pre-scan --threads before Kokkos initialization.
    int init_threads = 0;
    for (int i = 1; i < argc - 1; ++i) {
        if (std::string(argv[i]) == "--threads") {
            init_threads = std::atoi(argv[i + 1]);
            break;
        }
    }
    Kokkos::InitializationSettings kokkos_settings;
    if (init_threads > 0) {
        kokkos_settings.set_num_threads(init_threads);
    }
    Kokkos::ScopeGuard kokkos_guard(kokkos_settings);
#ifdef KOKKOS_ENABLE_CUDA
    // ColStrip & radiation use per-thread stack arrays exceeding CUDA's 1 KiB default.
    cudaDeviceSetLimit(cudaLimitStackSize, 16384);
#endif

    {  // Inner scope ensures all Kokkos::View fields are destroyed before Kokkos::finalize().
    wrf::RunConfig run_cfg;
    if (!parse_args(argc, argv, run_cfg)) {
        return 1;
    }

    const int active_threads = wrf::ExecSpace().concurrency();

#ifdef WRF_USE_FLOAT32
    const char* precision_str = "float32";
#else
    const char* precision_str = "float64";
#endif

    const wrf::DomainConfig& d01_cfg = run_cfg.d01;
    const wrf::DomainConfig& d02_cfg = run_cfg.d02;

    std::printf("wrf_cpp starting (%s, Kokkos=%s, threads=%d, hours=%.3f, mode=%s, io=%s)\n",
                precision_str, wrf::ExecSpace::name(), active_threads, run_cfg.hours,
                run_cfg.synthetic ? "synthetic" : "wrfinput",
                run_cfg.no_io ? "off" : "on");
    std::printf("  d01: %dx%dx%d mass (dx=%.0f m, dt=%.1f s, cu=%d, hist=%.1f min)\n",
                d01_cfg.nx, d01_cfg.ny, d01_cfg.nz,
                static_cast<double>(d01_cfg.dx), static_cast<double>(d01_cfg.dt),
                d01_cfg.cu_physics, static_cast<double>(d01_cfg.history_interval_min));
    std::printf("  d02: %dx%dx%d mass (dx=%.0f m, dt=%.1f s, cu=%d, hist=%.1f min, ratio=%d)\n",
                d02_cfg.nx, d02_cfg.ny, d02_cfg.nz,
                static_cast<double>(d02_cfg.dx), static_cast<double>(d02_cfg.dt),
                d02_cfg.cu_physics, static_cast<double>(d02_cfg.history_interval_min),
                d02_cfg.parent_grid_ratio);

    {
        const wrf::PhysicsTuning def{};
        const wrf::PhysicsTuning& t = d01_cfg.tuning;
        std::string overrides;
        auto add_num = [&](const char* name, double val, double dval, const char* fmt) {
            if (std::abs(val - dval) > 1e-12 * std::max(1.0, std::abs(dval))) {
                char b[64];
                std::snprintf(b, sizeof(b), fmt, name, val);
                if (!overrides.empty()) overrides += ", ";
                overrides += b;
            }
        };
        if (t.pbl_cloud_cap != def.pbl_cloud_cap) {
            overrides += t.pbl_cloud_cap ? "pbl_cloud_cap=1" : "pbl_cloud_cap=0";
        }
        add_num("pblh_max", static_cast<double>(t.pblh_max), static_cast<double>(def.pblh_max), "%s=%.1f");
        add_num("km_max", static_cast<double>(t.km_max), static_cast<double>(def.km_max), "%s=%.2f");
        add_num("kh_max", static_cast<double>(t.kh_max), static_cast<double>(def.kh_max), "%s=%.2f");
        add_num("kbg_free", static_cast<double>(t.kbg_free), static_cast<double>(def.kbg_free), "%s=%.3f");
        add_num("fm_max", static_cast<double>(t.fm_max), static_cast<double>(def.fm_max), "%s=%.3f");
        add_num("z0_scale", static_cast<double>(t.z0_scale), static_cast<double>(def.z0_scale), "%s=%.3f");
        add_num("smcdry", static_cast<double>(t.smcdry), static_cast<double>(def.smcdry), "%s=%.4f");
        add_num("rcmin_scale", static_cast<double>(t.rcmin_scale), static_cast<double>(def.rcmin_scale), "%s=%.3f");
        add_num("phiu_scale", static_cast<double>(t.phiu_scale), static_cast<double>(def.phiu_scale), "%s=%.3f");
        add_num("evap_scale", static_cast<double>(t.evap_scale), static_cast<double>(def.evap_scale), "%s=%.3f");
        add_num("mp_nc", static_cast<double>(t.mp_nc), static_cast<double>(def.mp_nc), "%s=%.3e");
        add_num("cu_d02_scale", static_cast<double>(d02_cfg.tuning.cu_d02_scale),
                static_cast<double>(def.cu_d02_scale), "%s=%.3f");
        add_num("cs_d02", static_cast<double>(d02_cfg.c_s),
                static_cast<double>(wrf::make_d02_config().c_s), "%s=%.4f");
        if (!overrides.empty()) {
            std::printf("  tuning: %s\n", overrides.c_str());
        }
        std::string perf_flags;
        auto add_perf = [&](const char* fmt, auto val) {
            char b[64];
            std::snprintf(b, sizeof(b), fmt, val);
            if (!perf_flags.empty()) perf_flags += ", ";
            perf_flags += b;
        };
        if (run_cfg.profile) perf_flags += "profile=1";
        if (std::abs(static_cast<double>(d01_cfg.dt) - 36.0) > 1e-9) {
            add_perf("dt_d01=%.2f", static_cast<double>(d01_cfg.dt));
            add_perf("dt_d02=%.2f", static_cast<double>(d02_cfg.dt));
        }
        if (d01_cfg.acoustic_substeps != 6) add_perf("ns_d01=%d", d01_cfg.acoustic_substeps);
        if (d02_cfg.acoustic_substeps != 6) add_perf("ns_d02=%d", d02_cfg.acoustic_substeps);
        if (std::abs(static_cast<double>(d01_cfg.radt_min) - 9.0) > 1e-9) {
            add_perf("radt=%.2f", static_cast<double>(d01_cfg.radt_min));
        }
        if (run_cfg.check_every != 10) add_perf("check_every=%d", run_cfg.check_every);
        if (!perf_flags.empty()) {
            std::printf("  perf: %s\n", perf_flags.c_str());
        }
    }

    wrf::DomainState s1(d01_cfg);
    wrf::DomainState s2(d02_cfg);
    wrf::BoundaryData bdy;
    const std::string bdy_path = run_cfg.input_dir + "/wrfbdy_d01";

    if (run_cfg.synthetic) {
        s1.start_time_str = run_cfg.start_time_str;
        s2.start_time_str = run_cfg.start_time_str;
        s1.init_synthetic_standard_atmosphere(true);
        s2.init_synthetic_standard_atmosphere(true);
        wrf::compute_hydrostatic_diagnostics(s1);
        wrf::compute_pressure_and_density(s1);
        wrf::update_surface_diagnostics(s1);
        wrf::compute_hydrostatic_diagnostics(s2);
        wrf::compute_pressure_and_density(s2);
        wrf::update_surface_diagnostics(s2);
    } else {
        std::string err;
        const std::string in1 = run_cfg.input_dir + "/wrfinput_d01";
        const std::string in2 = run_cfg.input_dir + "/wrfinput_d02";
        if (!wrf::load_wrfinput(in1, s1, &err)) {
            std::fprintf(stderr, "Failed to load %s: %s\n", in1.c_str(), err.c_str());
            return 1;
        }
        if (!wrf::load_wrfinput(in2, s2, &err)) {
            std::fprintf(stderr, "Failed to load %s: %s\n", in2.c_str(), err.c_str());
            return 1;
        }
        if (!wrf::load_wrfbdy(bdy_path, bdy, static_cast<double>(d01_cfg.interval_seconds), &err)) {
            std::fprintf(stderr, "Failed to load %s: %s\n", bdy_path.c_str(), err.c_str());
            return 1;
        }
        wrf::compute_hydrostatic_diagnostics(s1);
        wrf::compute_pressure_and_density(s1);
        wrf::update_surface_diagnostics(s1);
        wrf::compute_hydrostatic_diagnostics(s2);
        wrf::compute_pressure_and_density(s2);
        wrf::update_surface_diagnostics(s2);
    }

    const std::string start_time = s1.start_time_str.empty() ? run_cfg.start_time_str : s1.start_time_str;
    wrf::WrfOutWriter out_d01(d01_cfg, run_cfg.output_dir, !run_cfg.no_io);
    wrf::WrfOutWriter out_d02(d02_cfg, run_cfg.output_dir, !run_cfg.no_io);

    wrf::StepProfile prof;
    wrf::StepProfile* prof_ptr = run_cfg.profile ? &prof : nullptr;

    std::string io_err;
    if (!run_cfg.no_io) {
        const auto io_t0 = prof_ptr ? Clock::now() : Clock::time_point{};
        if (!out_d01.write_frame(s1, 0.0, &io_err)) {
            std::fprintf(stderr, "Failed writing initial d01 frame: %s\n", io_err.c_str());
            return 1;
        }
        if (!out_d02.write_frame(s2, 0.0, &io_err)) {
            std::fprintf(stderr, "Failed writing initial d02 frame: %s\n", io_err.c_str());
            return 1;
        }
        if (prof_ptr) prof_ptr->io_s += std::chrono::duration<double>(Clock::now() - io_t0).count();
    }

    const double total_sim_s = run_cfg.hours * 3600.0;
    const double dt1 = static_cast<double>(d01_cfg.dt);
    const double dt2 = static_cast<double>(d02_cfg.dt);
    const int ratio_t = std::max(1, d02_cfg.parent_time_step_ratio);
    const int n_steps_d01 = std::max(1, static_cast<int>(std::llround(total_sim_s / dt1)));
    const double radt1_s = std::max(dt1, static_cast<double>(d01_cfg.radt_min) * 60.0);
    const double radt2_s = std::max(dt2, static_cast<double>(d02_cfg.radt_min) * 60.0);
    const double hist1_s = std::max(0.0, static_cast<double>(d01_cfg.history_interval_min) * 60.0);
    const double hist2_s = std::max(0.0, static_cast<double>(d02_cfg.history_interval_min) * 60.0);

    long long last_rad_bucket_1 = -1;
    long long last_rad_bucket_2 = -1;
    long long last_hist_bucket_1 = 0;
    long long last_hist_bucket_2 = 0;

    const wrf::BoundaryData* bdy_ptr = (!run_cfg.synthetic && bdy.loaded) ? &bdy : nullptr;

    double wall_d01_s = 0.0;
    double wall_d02_s = 0.0;
    const auto t_run_start = Clock::now();

    std::string finite_msg;
    const int check_every = std::max(1, run_cfg.check_every);
    long long d02_step_global = 0;
    for (int step = 0; step < n_steps_d01; ++step) {
        const double t1_now = step * dt1;
        const double t1_next = (step + 1) * dt1;

        if (bdy_ptr) {
            wrf::advance_boundary_slice_if_needed(bdy, t1_now, bdy_path);
        }

        const long long rad_b1 = static_cast<long long>(std::floor((t1_now + 1e-6) / radt1_s));
        const bool do_rad_1 = (rad_b1 != last_rad_bucket_1);
        if (do_rad_1) last_rad_bucket_1 = rad_b1;

        const bool want_hist_1 = (!run_cfg.no_io && hist1_s > 0.0) &&
            (static_cast<long long>(std::floor((t1_next + 1e-6) / hist1_s)) > last_hist_bucket_1);

        // Advance outer domain d01
        const auto d1_t0 = Clock::now();
        wrf::rk3_dynamics_step(s1, d01_cfg.dt, d01_cfg.acoustic_substeps, d01_cfg, t1_now,
                               bdy_ptr, nullptr, prof_ptr);
        wrf::step_physics(s1, d01_cfg.dt, t1_now, do_rad_1, d01_cfg, prof_ptr);
        s1.sim_time_s = t1_next;
        const double d1_elapsed = std::chrono::duration<double>(Clock::now() - d1_t0).count();
        wall_d01_s += d1_elapsed;

        std::printf("Timing for main: time %s on domain  1: %10.5f elapsed seconds\n",
                    format_wrf_time(start_time, t1_next).c_str(), d1_elapsed);

        const bool do_check_1 = (step == 0) || (((step + 1) % check_every) == 0) ||
                                (step == n_steps_d01 - 1) || want_hist_1;
        if (do_check_1) {
            const auto cf_t0 = prof_ptr ? Clock::now() : Clock::time_point{};
            const bool ok = wrf::check_state_finite(s1, finite_msg);
            if (prof_ptr) {
                prof_ptr->check_finite_s += std::chrono::duration<double>(Clock::now() - cf_t0).count();
            }
            if (!ok) {
                std::fprintf(stderr, "ERROR: d01 became non-finite at t=%.1f s: %s\n",
                             t1_next, finite_msg.c_str());
                return 2;
            }
        }

        // Advance nested domain d02 (ratio_t substeps per d01 step)
        for (int sub = 0; sub < ratio_t; ++sub) {
            const double t2_now = t1_now + sub * dt2;
            const double t2_next = t1_now + (sub + 1) * dt2;
            ++d02_step_global;

            const long long rad_b2 = static_cast<long long>(std::floor((t2_now + 1e-6) / radt2_s));
            const bool do_rad_2 = (rad_b2 != last_rad_bucket_2);
            if (do_rad_2) last_rad_bucket_2 = rad_b2;

            const bool want_hist_2 = (!run_cfg.no_io && hist2_s > 0.0) &&
                (static_cast<long long>(std::floor((t2_next + 1e-6) / hist2_s)) > last_hist_bucket_2);

            const auto d2_t0 = Clock::now();
            wrf::rk3_dynamics_step(s2, d02_cfg.dt, d02_cfg.acoustic_substeps, d02_cfg, t2_now,
                                   nullptr, &s1, prof_ptr);
            wrf::step_physics(s2, d02_cfg.dt, t2_now, do_rad_2, d02_cfg, prof_ptr);
            s2.sim_time_s = t2_next;
            const double d2_elapsed = std::chrono::duration<double>(Clock::now() - d2_t0).count();
            wall_d02_s += d2_elapsed;

            std::printf("Timing for main: time %s on domain  2: %10.5f elapsed seconds\n",
                        format_wrf_time(start_time, t2_next).c_str(), d2_elapsed);

            const bool do_check_2 = (d02_step_global == 1) || ((d02_step_global % check_every) == 0) ||
                                    (step == n_steps_d01 - 1 && sub == ratio_t - 1) || want_hist_2;
            if (do_check_2) {
                const auto cf_t0 = prof_ptr ? Clock::now() : Clock::time_point{};
                const bool ok = wrf::check_state_finite(s2, finite_msg);
                if (prof_ptr) {
                    prof_ptr->check_finite_s += std::chrono::duration<double>(Clock::now() - cf_t0).count();
                }
                if (!ok) {
                    std::fprintf(stderr, "ERROR: d02 became non-finite at t=%.1f s: %s\n",
                                 t2_next, finite_msg.c_str());
                    return 2;
                }
            }

            if (want_hist_2) {
                last_hist_bucket_2 = static_cast<long long>(std::floor((t2_next + 1e-6) / hist2_s));
                const auto io_t0 = prof_ptr ? Clock::now() : Clock::time_point{};
                if (!out_d02.write_frame(s2, t2_next, &io_err)) {
                    std::fprintf(stderr, "Failed writing d02 frame: %s\n", io_err.c_str());
                    return 1;
                }
                if (prof_ptr) {
                    prof_ptr->io_s += std::chrono::duration<double>(Clock::now() - io_t0).count();
                }
            }
        }

        if (want_hist_1) {
            last_hist_bucket_1 = static_cast<long long>(std::floor((t1_next + 1e-6) / hist1_s));
            const auto io_t0 = prof_ptr ? Clock::now() : Clock::time_point{};
            if (!out_d01.write_frame(s1, t1_next, &io_err)) {
                std::fprintf(stderr, "Failed writing d01 frame: %s\n", io_err.c_str());
                return 1;
            }
            if (prof_ptr) {
                prof_ptr->io_s += std::chrono::duration<double>(Clock::now() - io_t0).count();
            }
        }
    }

    out_d01.close();
    out_d02.close();

    const double total_wall_s = std::chrono::duration<double>(Clock::now() - t_run_start).count();
    const double actual_sim_s = n_steps_d01 * dt1;
    const int n_steps_d02 = n_steps_d01 * ratio_t;

    const double cols_d01 = static_cast<double>(d01_cfg.nx) * d01_cfg.ny;
    const double cols_d02 = static_cast<double>(d02_cfg.nx) * d02_cfg.ny;
    const double col_steps_total = n_steps_d01 * cols_d01 + n_steps_d02 * cols_d02;
    const double cell_steps_total = n_steps_d01 * cols_d01 * d01_cfg.nz +
                                    n_steps_d02 * cols_d02 * d02_cfg.nz;
    const double inv_wall = (total_wall_s > 0.0) ? (1.0 / total_wall_s) : 0.0;

    std::printf("\n=== Simulation Summary ===\n");
    std::printf("  Simulated time : %.1f s (%.3f h)\n", actual_sim_s, actual_sim_s / 3600.0);
    std::printf("  Total wall time: %.3f s (d01=%.3f s, d02=%.3f s, overhead/IO=%.3f s)\n",
                total_wall_s, wall_d01_s, wall_d02_s,
                std::max(0.0, total_wall_s - wall_d01_s - wall_d02_s));
    std::printf("  Speedup        : %.2fx real-time\n", actual_sim_s * inv_wall);
    std::printf("  Throughput     : %.2f column-steps/s | %.3f Mcell-steps/s\n",
                col_steps_total * inv_wall,
                (cell_steps_total * 1e-6) * inv_wall);
    std::printf("  Steps          : d01=%d, d02=%d | Frames written: d01=%d, d02=%d\n",
                n_steps_d01, n_steps_d02,
                out_d01.frames_written(), out_d02.frames_written());
    print_stats("d01", compute_stats(s1));
    print_stats("d02", compute_stats(s2));

    if (prof_ptr) {
        const double pct = (total_wall_s > 0.0) ? (100.0 / total_wall_s) : 0.0;
        const double sum_s = prof.dyn_init_s + prof.dyn_mom_cor_s + prof.dyn_smag_s +
                             prof.dyn_acoustic_s + prof.dyn_scalar_adv_s +
                             prof.dyn_ray_bdy_eos_s + prof.phys_rad_s +
                             prof.phys_sfc_pbl_cu_mp_s + prof.check_finite_s + prof.io_s;
        std::printf("\n=== Kernel Profile (d01+d02 cumulative) ===\n");
        auto row = [&](const char* name, double sec) {
            std::printf("  %-22s: %9.4f s (%5.1f%%)\n", name, sec, sec * pct);
        };
        row("dyn_init", prof.dyn_init_s);
        row("dyn_mom_cor", prof.dyn_mom_cor_s);
        row("dyn_smag", prof.dyn_smag_s);
        row("dyn_acoustic", prof.dyn_acoustic_s);
        row("dyn_scalar_adv", prof.dyn_scalar_adv_s);
        row("dyn_ray_bdy_eos", prof.dyn_ray_bdy_eos_s);
        row("phys_rad", prof.phys_rad_s);
        row("phys_sfc_pbl_cu_mp", prof.phys_sfc_pbl_cu_mp_s);
        row("check_finite", prof.check_finite_s);
        row("io", prof.io_s);
        row("instrumented_sum", sum_s);
        row("unaccounted", std::max(0.0, total_wall_s - sum_s));
    }
    }  // end Kokkos scope
    return 0;
}
