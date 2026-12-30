#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#ifdef KOKKOS_ENABLE_CUDA
#include <cuda_runtime.h>
#endif

#include "boundary.hpp"
#include "config.hpp"
#include "dynamics.hpp"
#include "field.hpp"
#include "io_netcdf.hpp"
#include "physics.hpp"
#include "state.hpp"

namespace {

using wrf::BoundaryData;
using wrf::DomainConfig;
using wrf::DomainState;
using wrf::Field3D;
using wrf::Real;

#ifdef WRF_USE_FLOAT32
constexpr bool kUseFloat32 = true;
constexpr double kTolHydroVel = 1.0e-3;
constexpr double kTolHydroMass = 1.0e-5;
constexpr double kTolAdvMass = 1.0e-6;
constexpr double kTolAdvMin = -1.0e-7;
constexpr double kTolBubbleSym = 1.0e-3;
constexpr double kTolMicroWater = 1.0e-4;
constexpr double kTolNestConst = 1.0e-5;
constexpr double kTolNestLin = 1.0e-3;
#else
constexpr bool kUseFloat32 = false;
constexpr double kTolHydroVel = 1.0e-8;
constexpr double kTolHydroMass = 1.0e-11;
constexpr double kTolAdvMass = 1.0e-11;
constexpr double kTolAdvMin = 0.0;
constexpr double kTolBubbleSym = 1.0e-5;
constexpr double kTolMicroWater = 1.0e-6;
constexpr double kTolNestConst = 1.0e-11;
constexpr double kTolNestLin = 1.0e-6;
#endif

constexpr double kPi = 3.14159265358979323846;

double max_abs_3d(const Field3D<Real>& f) {
    double m = 0.0;
    const Real* p = f.data();
    const std::size_t n = f.size();
    for (std::size_t i = 0; i < n; ++i) {
        const double v = std::abs(static_cast<double>(p[i]));
        if (std::isnan(v) || std::isinf(v)) return std::numeric_limits<double>::infinity();
        if (v > m) m = v;
    }
    return m;
}

double min_val_3d(const Field3D<Real>& f) {
    double m = std::numeric_limits<double>::infinity();
    const Real* p = f.data();
    const std::size_t n = f.size();
    for (std::size_t i = 0; i < n; ++i) {
        const double v = static_cast<double>(p[i]);
        if (std::isnan(v) || std::isinf(v)) return -std::numeric_limits<double>::infinity();
        if (v < m) m = v;
    }
    return m;
}

double max_val_3d(const Field3D<Real>& f) {
    double m = -std::numeric_limits<double>::infinity();
    const Real* p = f.data();
    const std::size_t n = f.size();
    for (std::size_t i = 0; i < n; ++i) {
        const double v = static_cast<double>(p[i]);
        if (std::isnan(v) || std::isinf(v)) return std::numeric_limits<double>::infinity();
        if (v > m) m = v;
    }
    return m;
}

double total_dry_mass(const DomainState& s) {
    double sum = 0.0;
    const double area = static_cast<double>(s.dx) * static_cast<double>(s.dy);
    for (int j = 0; j < s.ny; ++j) {
        for (int i = 0; i < s.nx; ++i) {
            sum += (static_cast<double>(s.mub(j, i)) + static_cast<double>(s.mu(j, i))) * area;
        }
    }
    return sum;
}

double total_tracer_mass(const DomainState& s, const Field3D<Real>& q) {
    double sum = 0.0;
    const double area = static_cast<double>(s.dx) * static_cast<double>(s.dy);
    for (int k = 0; k < s.nz; ++k) {
        const double d_eta = std::abs(static_cast<double>(s.dnw(k)));
        for (int j = 0; j < s.ny; ++j) {
            for (int i = 0; i < s.nx; ++i) {
                const double dm = (static_cast<double>(s.mub(j, i)) + static_cast<double>(s.mu(j, i))) * d_eta;
                sum += dm * static_cast<double>(q(k, j, i)) * area;
            }
        }
    }
    return sum;
}

void init_neutral_dry_atmosphere(DomainState& s, double theta0 = 300.0, double ps_ref = 100000.0) {
    constexpr double g = 9.81;
    constexpr double Rd = 287.05;
    constexpr double Cp = 1004.5;
    constexpr double p0 = 100000.0;
    constexpr double kappa = Rd / Cp;

    for (int k = 0; k <= s.nz; ++k) {
        const double frac = static_cast<double>(k) / static_cast<double>(s.nz);
        s.znw(k) = static_cast<Real>(1.0 - frac);
    }
    s.znw(0) = static_cast<Real>(1.0);
    s.znw(s.nz) = static_cast<Real>(0.0);

    for (int k = 0; k < s.nz; ++k) {
        s.dnw(k) = s.znw(k + 1) - s.znw(k);
        s.rdnw(k) = static_cast<Real>(1.0) / s.dnw(k);
        s.znu(k) = static_cast<Real>(0.5) * (s.znw(k) + s.znw(k + 1));
    }
    for (int k = 0; k < s.nz; ++k) {
        s.dn(k) = (k == 0) ? s.dnw(k) : (s.znu(k) - s.znu(k - 1));
        s.rdn(k) = static_cast<Real>(1.0) / s.dn(k);
    }

    const double mub_val = ps_ref - static_cast<double>(s.p_top);
    s.hgt.zero();
    s.msft.fill(static_cast<Real>(1.0));
    s.msfu.fill(static_cast<Real>(1.0));
    s.msfv.fill(static_cast<Real>(1.0));
    s.f.zero();
    s.e.zero();
    s.mub.fill(static_cast<Real>(mub_val));
    s.mu.zero();
    s.mut.fill(static_cast<Real>(mub_val));
    s.psfc.fill(static_cast<Real>(ps_ref));

    s.u.zero();
    s.v.zero();
    s.w.zero();
    s.ww.zero();
    s.qv.zero();
    s.qc.zero();
    s.qr.zero();
    s.qi.zero();
    s.qs.zero();
    s.qg.zero();
    s.p.zero();
    s.al.zero();
    s.ph.zero();

    for (int j = 0; j < s.ny; ++j) {
        for (int i = 0; i < s.nx; ++i) {
            s.phb(0, j, i) = static_cast<Real>(0.0);
            for (int k = 0; k < s.nz; ++k) {
                const double pb_k = static_cast<double>(s.znu(k)) * mub_val + static_cast<double>(s.p_top);
                const double exner_k = std::pow(pb_k / p0, kappa);
                const double tk = theta0 * exner_k;
                const double alb_k = Rd * tk / pb_k;
                const double dphb = -mub_val * alb_k * static_cast<double>(s.dnw(k));

                s.pb(k, j, i) = static_cast<Real>(pb_k);
                s.alb(k, j, i) = static_cast<Real>(alb_k);
                s.alt(k, j, i) = static_cast<Real>(alb_k);
                s.rho(k, j, i) = static_cast<Real>(1.0 / alb_k);
                s.temp(k, j, i) = static_cast<Real>(tk);
                s.t(k, j, i) = static_cast<Real>(theta0 - 300.0);
                s.phb(k + 1, j, i) = static_cast<Real>(static_cast<double>(s.phb(k, j, i)) + dphb);
                s.z(k, j, i) = static_cast<Real>(
                    0.5 * (static_cast<double>(s.phb(k, j, i)) + static_cast<double>(s.phb(k + 1, j, i))) / g);
            }
        }
    }
    s.sync_all_to_device();
}

void report_result(const char* name, bool ok) {
    std::cout << (ok ? "[PASS] " : "[FAIL] ") << name << "\n";
}

// Test 1: Dry hydrostatic balance over flat terrain for 100 steps.
bool test_dry_hydrostatic_balance() {
    std::cout << "\n=== Test 1: Dry Hydrostatic Balance (100 steps) ===\n";
    DomainConfig cfg = wrf::make_d01_config();
    cfg.nx = 24;
    cfg.ny = 24;
    cfg.nz = 24;
    cfg.e_we = cfg.nx + 1;
    cfg.e_sn = cfg.ny + 1;
    cfg.e_vert = cfg.nz + 1;
    cfg.dx = static_cast<Real>(9000.0);
    cfg.dy = static_cast<Real>(9000.0);
    cfg.dt = static_cast<Real>(20.0);
    cfg.acoustic_substeps = 6;
    cfg.w_damping = true;

    DomainState s(cfg);
    s.init_synthetic_standard_atmosphere(false);
    s.u.zero();
    s.v.zero();
    s.w.zero();
    s.ww.zero();
    s.qv.zero();
    s.qc.zero();
    s.qr.zero();
    s.qi.zero();
    s.qs.zero();
    s.qg.zero();
    s.f.zero();
    s.e.zero();

    wrf::compute_hydrostatic_diagnostics(s);
    wrf::compute_pressure_and_density(s);

    const double m0 = total_dry_mass(s);
    double sim_time = 0.0;
    for (int step = 0; step < 100; ++step) {
        wrf::rk3_dynamics_step(s, cfg.dt, cfg.acoustic_substeps, cfg, sim_time, nullptr, nullptr);
        sim_time += static_cast<double>(cfg.dt);
    }

    std::string msg;
    const bool finite_ok = wrf::check_state_finite(s, msg);
    s.sync_all_to_host();
    const double max_u = max_abs_3d(s.u);
    const double max_v = max_abs_3d(s.v);
    const double max_w = max_abs_3d(s.w);
    const double m1 = total_dry_mass(s);
    const double rel_mass_drift = std::abs(m1 - m0) / std::max(1.0, m0);

    std::cout << std::scientific << std::setprecision(4)
              << "  finite       = " << (finite_ok ? "true" : msg) << "\n"
              << "  max|U|       = " << max_u << " m/s (tol < " << kTolHydroVel << ")\n"
              << "  max|V|       = " << max_v << " m/s (tol < " << kTolHydroVel << ")\n"
              << "  max|W|       = " << max_w << " m/s (tol < " << kTolHydroVel << ")\n"
              << "  dry_mass_rel = " << rel_mass_drift << " (tol < " << kTolHydroMass << ")\n";

    const bool ok = finite_ok &&
                    max_u < kTolHydroVel &&
                    max_v < kTolHydroVel &&
                    max_w < kTolHydroVel &&
                    rel_mass_drift < kTolHydroMass;
    report_result("Dry hydrostatic balance", ok);
    return ok;
}

struct AdvRunResult {
    double l2_err = 0.0;
    double min_q = 0.0;
    double rel_mass_drift = 0.0;
    bool finite_ok = true;
};

AdvRunResult run_advection_case(int nxy, double L, double total_time, double dt, bool positive_definite) {
    DomainConfig cfg = wrf::make_d01_config();
    cfg.nx = nxy;
    cfg.ny = nxy;
    cfg.nz = 16;
    cfg.e_we = cfg.nx + 1;
    cfg.e_sn = cfg.ny + 1;
    cfg.e_vert = cfg.nz + 1;
    cfg.dx = static_cast<Real>(L / static_cast<double>(nxy));
    cfg.dy = static_cast<Real>(L / static_cast<double>(nxy));
    cfg.dt = static_cast<Real>(dt);

    DomainState s(cfg);
    init_neutral_dry_atmosphere(s, 300.0, 100000.0);

    const double u0 = 12.0;
    const double v0 = 8.0;
    s.u.fill(static_cast<Real>(u0));
    s.v.fill(static_cast<Real>(v0));
    s.w.zero();
    s.ww.zero();
    wrf::compute_hydrostatic_diagnostics(s);

    const double x0 = 0.44 * L;
    const double y0 = 0.44 * L;
    const double r_bell = 0.10 * L;
    const int k_mid = s.nz / 2;

    auto eval_exact = [&](double x, double y, int k) -> double {
        const double rx = (x - (x0 + u0 * total_time)) / r_bell;
        const double ry = (y - (y0 + v0 * total_time)) / r_bell;
        const double r = std::sqrt(rx * rx + ry * ry);
        if (r >= 1.0) return 0.0;
        const double c = std::cos(0.5 * kPi * r);
        const double z_fac = std::exp(-0.5 * std::pow((k - k_mid) / 2.2, 2));
        return c * c * c * c * z_fac;
    };

    Field3D<Real> q(s.nz, s.ny, s.nx);
    Field3D<Real> q_stage1(s.nz, s.ny, s.nx);
    Field3D<Real> q_stage2(s.nz, s.ny, s.nx);
    Field3D<Real> q_next(s.nz, s.ny, s.nx);

    for (int k = 0; k < s.nz; ++k) {
        for (int j = 0; j < s.ny; ++j) {
            const double y = (j + 0.5) * static_cast<double>(s.dy);
            for (int i = 0; i < s.nx; ++i) {
                const double x = (i + 0.5) * static_cast<double>(s.dx);
                const double rx = (x - x0) / r_bell;
                const double ry = (y - y0) / r_bell;
                const double r = std::sqrt(rx * rx + ry * ry);
                if (r < 1.0) {
                    const double c = std::cos(0.5 * kPi * r);
                    const double z_fac = std::exp(-0.5 * std::pow((k - k_mid) / 2.2, 2));
                    q(k, j, i) = static_cast<Real>(c * c * c * c * z_fac);
                } else {
                    q(k, j, i) = static_cast<Real>(0.0);
                }
            }
        }
    }

    const double m0 = total_tracer_mass(s, q);
    q.sync_to_device();
    const int nsteps = static_cast<int>(std::llround(total_time / dt));
    const Real rdt = static_cast<Real>(dt);
    const Real rdt3 = static_cast<Real>(dt / 3.0);
    const Real rdt2 = static_cast<Real>(dt / 2.0);

    for (int step = 0; step < nsteps; ++step) {
        wrf::advect_scalar_rk3_step(s, q, q, q_stage1, rdt3, positive_definite);
        wrf::advect_scalar_rk3_step(s, q, q_stage1, q_stage2, rdt2, positive_definite);
        wrf::advect_scalar_rk3_step(s, q, q_stage2, q_next, rdt, positive_definite);
        q.swap(q_next);
    }

    q.sync_to_host();
    AdvRunResult res;
    res.min_q = min_val_3d(q);
    res.finite_ok = std::isfinite(res.min_q) && std::isfinite(max_val_3d(q));
    const double m1 = total_tracer_mass(s, q);
    res.rel_mass_drift = std::abs(m1 - m0) / std::max(1.0e-30, m0);

    double err2 = 0.0;
    double ref2 = 0.0;
    for (int k = 0; k < s.nz; ++k) {
        for (int j = 0; j < s.ny; ++j) {
            const double y = (j + 0.5) * static_cast<double>(s.dy);
            for (int i = 0; i < s.nx; ++i) {
                const double x = (i + 0.5) * static_cast<double>(s.dx);
                const double exact = eval_exact(x, y, k);
                const double diff = static_cast<double>(q(k, j, i)) - exact;
                err2 += diff * diff;
                ref2 += exact * exact;
            }
        }
    }
    res.l2_err = std::sqrt(err2 / std::max(1.0e-30, ref2));
    return res;
}

// Test 2: 5th-order advection accuracy, convergence, positivity & mass conservation.
bool test_advection_accuracy_positivity_mass() {
    std::cout << "\n=== Test 2: 5th-Order Advection Convergence, Positivity & Mass ===\n";
    constexpr double L = 240000.0;
    constexpr double total_time = 1000.0;  // Shifts bell by (12 km, 8 km), deep inside interior

    const AdvRunResult coarse_std = run_advection_case(40, L, total_time, 100.0, false);
    const AdvRunResult fine_std   = run_advection_case(80, L, total_time, 50.0, false);
    const AdvRunResult coarse_pd  = run_advection_case(40, L, total_time, 100.0, true);
    const AdvRunResult fine_pd    = run_advection_case(80, L, total_time, 50.0, true);

    const double conv_ratio_std = coarse_std.l2_err / std::max(1.0e-30, fine_std.l2_err);
    const double conv_order_std = std::log2(std::max(1.0e-30, conv_ratio_std));
    const double conv_ratio_pd  = coarse_pd.l2_err / std::max(1.0e-30, fine_pd.l2_err);
    const double conv_order_pd  = std::log2(std::max(1.0e-30, conv_ratio_pd));

    std::cout << std::scientific << std::setprecision(4)
              << "  [non-PD] coarse L2   = " << coarse_std.l2_err << ", fine L2 = " << fine_std.l2_err
              << ", ratio = " << std::fixed << std::setprecision(2) << conv_ratio_std
              << " (order ~" << conv_order_std << ")\n"
              << std::scientific << std::setprecision(4)
              << "  [non-PD] mass_rel    = coarse " << coarse_std.rel_mass_drift
              << ", fine " << fine_std.rel_mass_drift << " (tol < " << kTolAdvMass << ")\n"
              << "  [PD]     coarse L2   = " << coarse_pd.l2_err << ", fine L2 = " << fine_pd.l2_err
              << ", ratio = " << std::fixed << std::setprecision(2) << conv_ratio_pd
              << " (order ~" << conv_order_pd << ")\n"
              << std::scientific << std::setprecision(4)
              << "  [PD]     min(q)      = coarse " << coarse_pd.min_q
              << ", fine " << fine_pd.min_q << " (tol >= " << kTolAdvMin << ")\n"
              << "  [PD]     mass_rel    = coarse " << coarse_pd.rel_mass_drift
              << ", fine " << fine_pd.rel_mass_drift << " (tol < " << kTolAdvMass << ")\n";

    // Expect high-order convergence (> 4x error drop on 2x refinement, i.e., order > 2.0)
    const bool finite_ok = coarse_std.finite_ok && fine_std.finite_ok &&
                           coarse_pd.finite_ok && fine_pd.finite_ok;
    const bool conv_ok = (conv_ratio_std > 4.0) && (fine_std.l2_err < coarse_std.l2_err);
    const bool pos_ok = (coarse_pd.min_q >= kTolAdvMin) && (fine_pd.min_q >= kTolAdvMin);
    const bool mass_ok = (coarse_std.rel_mass_drift < kTolAdvMass) &&
                         (fine_std.rel_mass_drift < kTolAdvMass) &&
                         (coarse_pd.rel_mass_drift < kTolAdvMass) &&
                         (fine_pd.rel_mass_drift < kTolAdvMass);

    const bool ok = finite_ok && conv_ok && pos_ok && mass_ok;
    report_result("5th-order advection accuracy, convergence, positivity & mass", ok);
    return ok;
}

// Test 3: 3D rising thermal bubble (+2 K in neutral atmosphere).
bool test_rising_thermal_bubble() {
    std::cout << "\n=== Test 3: 3D Rising Thermal Bubble (+2 K) ===\n";
    DomainConfig cfg = wrf::make_d02_config();
    cfg.nx = 25;
    cfg.ny = 25;
    cfg.nz = 32;
    cfg.e_we = cfg.nx + 1;
    cfg.e_sn = cfg.ny + 1;
    cfg.e_vert = cfg.nz + 1;
    cfg.dx = static_cast<Real>(1000.0);
    cfg.dy = static_cast<Real>(1000.0);
    cfg.dt = static_cast<Real>(5.0);
    cfg.p_top = static_cast<Real>(20000.0);
    cfg.acoustic_substeps = 6;
    cfg.w_damping = true;
    cfg.zdamp = static_cast<Real>(2000.0);

    DomainState s(cfg);
    init_neutral_dry_atmosphere(s, 300.0, 100000.0);

    const double cx = 0.5 * static_cast<double>(s.nx - 1) * static_cast<double>(s.dx);
    const double cy = 0.5 * static_cast<double>(s.ny - 1) * static_cast<double>(s.dy);
    const double cz = 2000.0;
    const double rx = 4000.0;
    const double ry = 4000.0;
    const double rz = 1500.0;
    const double dtheta_max = 2.0;

    for (int k = 0; k < s.nz; ++k) {
        for (int j = 0; j < s.ny; ++j) {
            const double y = static_cast<double>(j) * static_cast<double>(s.dy) - cy;
            for (int i = 0; i < s.nx; ++i) {
                const double x = static_cast<double>(i) * static_cast<double>(s.dx) - cx;
                const double z = static_cast<double>(s.z(k, j, i)) - cz;
                const double r2 = (x * x) / (rx * rx) + (y * y) / (ry * ry) + (z * z) / (rz * rz);
                if (r2 < 1.0) {
                    const double c = std::cos(0.5 * kPi * std::sqrt(r2));
                    s.t(k, j, i) = static_cast<Real>(static_cast<double>(s.t(k, j, i)) + dtheta_max * c * c);
                }
            }
        }
    }

    s.t.sync_to_device();
    wrf::compute_hydrostatic_diagnostics(s);
    wrf::compute_pressure_and_density(s);

    double sim_time = 0.0;
    constexpr int nsteps = 100;  // 500 s simulated
    for (int step = 0; step < nsteps; ++step) {
        wrf::rk3_dynamics_step(s, cfg.dt, cfg.acoustic_substeps, cfg, sim_time, nullptr, nullptr);
        sim_time += static_cast<double>(cfg.dt);
    }

    std::string msg;
    const bool finite_ok = wrf::check_state_finite(s, msg);
    s.sync_all_to_host();
    const double max_w = max_val_3d(s.w);
    const double min_w = min_val_3d(s.w);

    double sym_err_x = 0.0;
    double sym_err_y = 0.0;
    for (int k = 0; k <= s.nz; ++k) {
        for (int j = 0; j < s.ny; ++j) {
            for (int i = 0; i < s.nx; ++i) {
                const double w_ijk = static_cast<double>(s.w(k, j, i));
                const double w_mx = static_cast<double>(s.w(k, j, s.nx - 1 - i));
                const double w_my = static_cast<double>(s.w(k, s.ny - 1 - j, i));
                sym_err_x = std::max(sym_err_x, std::abs(w_ijk - w_mx));
                sym_err_y = std::max(sym_err_y, std::abs(w_ijk - w_my));
            }
        }
    }
    const double w_scale = std::max(1.0e-12, std::max(std::abs(max_w), std::abs(min_w)));
    const double rel_sym_x = sym_err_x / w_scale;
    const double rel_sym_y = sym_err_y / w_scale;

    std::cout << std::scientific << std::setprecision(4)
              << "  finite       = " << (finite_ok ? "true" : msg) << "\n"
              << "  max(W)       = " << max_w << " m/s (expect 0.5 < max(W) < 40.0)\n"
              << "  min(W)       = " << min_w << " m/s\n"
              << "  rel_sym_x    = " << rel_sym_x << " (tol < " << kTolBubbleSym << ")\n"
              << "  rel_sym_y    = " << rel_sym_y << " (tol < " << kTolBubbleSym << ")\n";

    const bool ok = finite_ok &&
                    max_w > 0.5 &&
                    max_w < 40.0 &&
                    rel_sym_x < kTolBubbleSym &&
                    rel_sym_y < kTolBubbleSym;
    report_result("3D rising thermal bubble", ok);
    return ok;
}

double tetens_es_pa(double t_k) {
    const double tc = t_k - 273.15;
    if (tc >= 0.0) {
        return 611.2 * std::exp(17.67 * tc / (tc + 243.5));
    }
    return 611.2 * std::exp(21.8745584 * tc / (tc + 265.5));
}

// Test 4: Moist microphysics water & energy conservation.
bool test_microphysics_conservation() {
    std::cout << "\n=== Test 4: Moist Microphysics Water & Energy Conservation ===\n";
    DomainConfig cfg = wrf::make_d02_config();
    cfg.nx = 8;
    cfg.ny = 8;
    cfg.nz = 44;
    cfg.e_we = cfg.nx + 1;
    cfg.e_sn = cfg.ny + 1;
    cfg.e_vert = cfg.nz + 1;
    cfg.dt = static_cast<Real>(12.0);

    DomainState s(cfg);
    s.init_synthetic_standard_atmosphere(false);
    s.u.zero();
    s.v.zero();
    s.w.zero();
    s.ww.zero();
    s.qc.zero();
    s.qr.zero();
    s.qi.zero();
    s.qs.zero();
    s.qg.zero();
    s.rainnc.zero();

    // Build a supersaturated convective column spanning warm cloud through ice/graupel layers.
    for (int k = 0; k < s.nz; ++k) {
        for (int j = 0; j < s.ny; ++j) {
            for (int i = 0; i < s.nx; ++i) {
                const double p_tot = static_cast<double>(s.pb(k, j, i)) + static_cast<double>(s.p(k, j, i));
                const double exner = std::pow(p_tot / static_cast<double>(wrf::phys_const::p0),
                                              static_cast<double>(wrf::phys_const::kappa));
                const double t_k = (static_cast<double>(s.t(k, j, i)) + 300.0) * exner;
                const double zk = static_cast<double>(s.z(k, j, i));
                const double es = tetens_es_pa(t_k);
                const double qvs = static_cast<double>(wrf::phys_const::ep_2) * es /
                                   std::max(1.0, p_tot - es);

                if (zk >= 1000.0 && zk <= 11000.0) {
                    const double rh = (t_k > 273.15) ? 1.35 : 1.45;
                    s.qv(k, j, i) = static_cast<Real>(rh * qvs);
                    if (t_k > 270.0 && zk >= 1500.0 && zk <= 4500.0) {
                        s.qc(k, j, i) = static_cast<Real>(1.5e-3);
                        s.qr(k, j, i) = static_cast<Real>(8.0e-4);
                    }
                    if (t_k <= 268.0 && zk >= 4500.0 && zk <= 9500.0) {
                        s.qi(k, j, i) = static_cast<Real>(4.0e-4);
                        s.qs(k, j, i) = static_cast<Real>(6.0e-4);
                        s.qg(k, j, i) = static_cast<Real>(5.0e-4);
                    }
                } else {
                    s.qv(k, j, i) = static_cast<Real>(0.6 * qvs);
                }
            }
        }
    }

    auto col_water_kgm2 = [&](int j, int i) -> double {
        double wcol = static_cast<double>(s.rainnc(j, i));  // 1 mm == 1 kg/m^2
        const double mut_ji = static_cast<double>(s.mub(j, i)) + static_cast<double>(s.mu(j, i));
        for (int k = 0; k < s.nz; ++k) {
            const double dm_g = mut_ji * std::abs(static_cast<double>(s.dnw(k))) /
                                static_cast<double>(wrf::phys_const::g);
            const double qtot = static_cast<double>(s.qv(k, j, i)) +
                                static_cast<double>(s.qc(k, j, i)) +
                                static_cast<double>(s.qr(k, j, i)) +
                                static_cast<double>(s.qi(k, j, i)) +
                                static_cast<double>(s.qs(k, j, i)) +
                                static_cast<double>(s.qg(k, j, i));
            wcol += qtot * dm_g;
        }
        return wcol;
    };

    auto col_moist_props = [&](int j, int i, double& int_qv, double& int_liq, double& int_ice, double& int_cpT) {
        int_qv = 0.0;
        int_liq = 0.0;
        int_ice = 0.0;
        int_cpT = 0.0;
        const double mut_ji = static_cast<double>(s.mub(j, i)) + static_cast<double>(s.mu(j, i));
        for (int k = 0; k < s.nz; ++k) {
            const double dm_g = mut_ji * std::abs(static_cast<double>(s.dnw(k))) /
                                static_cast<double>(wrf::phys_const::g);
            const double p_tot = static_cast<double>(s.pb(k, j, i)) + static_cast<double>(s.p(k, j, i));
            const double exner = std::pow(p_tot / static_cast<double>(wrf::phys_const::p0),
                                          static_cast<double>(wrf::phys_const::kappa));
            const double t_k = (static_cast<double>(s.t(k, j, i)) + 300.0) * exner;
            int_qv += static_cast<double>(s.qv(k, j, i)) * dm_g;
            int_liq += (static_cast<double>(s.qc(k, j, i)) + static_cast<double>(s.qr(k, j, i))) * dm_g;
            int_ice += (static_cast<double>(s.qi(k, j, i)) + static_cast<double>(s.qs(k, j, i)) +
                        static_cast<double>(s.qg(k, j, i))) * dm_g;
            int_cpT += static_cast<double>(wrf::phys_const::Cp) * t_k * dm_g;
        }
    };

    const int cj = s.ny / 2;
    const int ci = s.nx / 2;
    const double w0 = col_water_kgm2(cj, ci);
    double qv0 = 0.0, liq0 = 0.0, ice0 = 0.0, cpT0 = 0.0;
    col_moist_props(cj, ci, qv0, liq0, ice0, cpT0);
    s.sync_all_to_device();

    for (int step = 0; step < 50; ++step) {
        wrf::step_microphysics(s, cfg.dt);
    }

    std::string msg;
    const bool finite_ok = wrf::check_state_finite(s, msg);
    s.sync_all_to_host();

    double max_rel_water_err = 0.0;
    for (int j = 0; j < s.ny; ++j) {
        for (int i = 0; i < s.nx; ++i) {
            const double wf = col_water_kgm2(j, i);
            const double rel = std::abs(wf - w0) / std::max(1.0e-12, w0);
            max_rel_water_err = std::max(max_rel_water_err, rel);
        }
    }

    const double min_q = std::min({min_val_3d(s.qv), min_val_3d(s.qc), min_val_3d(s.qr),
                                   min_val_3d(s.qi), min_val_3d(s.qs), min_val_3d(s.qg)});
    const double max_qc = max_val_3d(s.qc);
    const double max_qr = max_val_3d(s.qr);
    const double max_qi = max_val_3d(s.qi);
    const double max_qs = max_val_3d(s.qs);
    const double max_qg = max_val_3d(s.qg);
    const double rain_mm = static_cast<double>(s.rainnc(cj, ci));

    double qv1 = 0.0, liq1 = 0.0, ice1 = 0.0, cpT1 = 0.0;
    col_moist_props(cj, ci, qv1, liq1, ice1, cpT1);
    const double d_cpT = cpT1 - cpT0;
    const double d_qv = qv1 - qv0;
    const double d_ice = ice1 - ice0;
    const double expected_latent = (-static_cast<double>(wrf::phys_const::Lv) * d_qv) +
                                   (static_cast<double>(wrf::phys_const::Lf) * d_ice);
    const double latent_sign_ok = (d_cpT * expected_latent > 0.0);
    // Allow modest margin if ice falls directly into rainnc without surface melting term
    const double latent_rel_err = std::abs(d_cpT - expected_latent) /
                                  std::max(1.0, std::abs(expected_latent));

    // Warm-only energy check (T > 275 K everywhere -> exact Lv conservation with zero ice fallout)
    DomainState sw(cfg);
    sw.init_synthetic_standard_atmosphere(false);
    sw.u.zero();
    sw.v.zero();
    sw.w.zero();
    sw.qc.zero();
    sw.qr.zero();
    sw.qi.zero();
    sw.qs.zero();
    sw.qg.zero();
    sw.rainnc.zero();
    for (int k = 0; k < sw.nz; ++k) {
        for (int j = 0; j < sw.ny; ++j) {
            for (int i = 0; i < sw.nx; ++i) {
                const double p_tot = static_cast<double>(sw.pb(k, j, i));
                const double exner = std::pow(p_tot / static_cast<double>(wrf::phys_const::p0),
                                              static_cast<double>(wrf::phys_const::kappa));
                const double t_k = (static_cast<double>(sw.t(k, j, i)) + 300.0) * exner;
                const double es = tetens_es_pa(t_k);
                const double qvs = static_cast<double>(wrf::phys_const::ep_2) * es /
                                   std::max(1.0, p_tot - es);
                sw.qv(k, j, i) = (t_k > 278.0) ? static_cast<Real>(1.25 * qvs)
                                               : static_cast<Real>(0.2 * qvs);
            }
        }
    }
    auto warm_props = [&](double& qv_s, double& cpT_s, double& w_s) {
        qv_s = 0.0;
        cpT_s = 0.0;
        w_s = static_cast<double>(sw.rainnc(cj, ci));
        const double mut_ji = static_cast<double>(sw.mub(cj, ci)) + static_cast<double>(sw.mu(cj, ci));
        for (int k = 0; k < sw.nz; ++k) {
            const double dm_g = mut_ji * std::abs(static_cast<double>(sw.dnw(k))) /
                                static_cast<double>(wrf::phys_const::g);
            const double p_tot = static_cast<double>(sw.pb(k, cj, ci));
            const double exner = std::pow(p_tot / static_cast<double>(wrf::phys_const::p0),
                                          static_cast<double>(wrf::phys_const::kappa));
            const double t_k = (static_cast<double>(sw.t(k, cj, ci)) + 300.0) * exner;
            qv_s += static_cast<double>(sw.qv(k, cj, ci)) * dm_g;
            cpT_s += static_cast<double>(wrf::phys_const::Cp) * t_k * dm_g;
            w_s += (static_cast<double>(sw.qv(k, cj, ci)) + static_cast<double>(sw.qc(k, cj, ci)) +
                    static_cast<double>(sw.qr(k, cj, ci)) + static_cast<double>(sw.qi(k, cj, ci)) +
                    static_cast<double>(sw.qs(k, cj, ci)) + static_cast<double>(sw.qg(k, cj, ci))) * dm_g;
        }
    };
    double wqv0 = 0.0, wcpT0 = 0.0, ww0 = 0.0;
    warm_props(wqv0, wcpT0, ww0);
    sw.sync_all_to_device();
    for (int step = 0; step < 30; ++step) {
        wrf::step_microphysics(sw, cfg.dt);
    }
    sw.sync_all_to_host();
    double wqv1 = 0.0, wcpT1 = 0.0, ww1 = 0.0;
    warm_props(wqv1, wcpT1, ww1);
    const double warm_water_err = std::abs(ww1 - ww0) / std::max(1.0e-12, ww0);
    const double warm_d_cpT = wcpT1 - wcpT0;
    const double warm_latent = -static_cast<double>(wrf::phys_const::Lv) * (wqv1 - wqv0);
    const double warm_latent_rel_err = std::abs(warm_d_cpT - warm_latent) /
                                       std::max(1.0, std::abs(warm_latent));

    std::cout << std::scientific << std::setprecision(4)
              << "  finite           = " << (finite_ok ? "true" : msg) << "\n"
              << "  water_rel_err    = " << max_rel_water_err << " (tol < " << kTolMicroWater << ")\n"
              << "  min(all_q)       = " << min_q << " (tol >= 0)\n"
              << "  max(qc,qr)       = " << max_qc << ", " << max_qr << "\n"
              << "  max(qi,qs,qg)    = " << max_qi << ", " << max_qs << ", " << max_qg << "\n"
              << "  rainnc(mid)      = " << rain_mm << " mm\n"
              << "  mixed dCpT/Qlat  = " << d_cpT << " / " << expected_latent
              << " (rel_err = " << latent_rel_err << ")\n"
              << "  warm water_err   = " << warm_water_err << "\n"
              << "  warm dCpT/Qlat   = " << warm_d_cpT << " / " << warm_latent
              << " (rel_err = " << warm_latent_rel_err << ")\n";

    const bool ok = finite_ok &&
                    max_rel_water_err < kTolMicroWater &&
                    warm_water_err < kTolMicroWater &&
                    min_q >= 0.0 &&
                    (max_qc > 0.0 || max_qr > 0.0) &&
                    rain_mm > 0.0 &&
                    latent_sign_ok &&
                    latent_rel_err < 0.15 &&
                    warm_latent_rel_err < 0.05;
    report_result("Moist microphysics water & energy conservation", ok);
    return ok;
}

// Test 5: Boundary relaxation & 3:1 nesting consistency.
bool test_boundary_and_nesting() {
    std::cout << "\n=== Test 5: Boundary Relaxation & 3:1 Nesting Consistency ===\n";
    constexpr int bdy_w = 5;

    // --- Part A: Lateral boundary linear tendency + 5-cell Davies blending ---
    DomainConfig cfg1 = wrf::make_d01_config();
    cfg1.nx = 30;
    cfg1.ny = 30;
    cfg1.nz = 12;
    cfg1.e_we = cfg1.nx + 1;
    cfg1.e_sn = cfg1.ny + 1;
    cfg1.e_vert = cfg1.nz + 1;
    cfg1.spec_bdy_width = bdy_w;

    DomainState p(cfg1);
    init_neutral_dry_atmosphere(p, 300.0, 100000.0);
    p.t.fill(static_cast<Real>(0.0));
    p.u.fill(static_cast<Real>(0.0));
    p.v.fill(static_cast<Real>(0.0));
    p.w.fill(static_cast<Real>(0.0));
    p.ph.fill(static_cast<Real>(0.0));
    p.mu.fill(static_cast<Real>(0.0));
    p.qv.fill(static_cast<Real>(0.005));

    BoundaryData bdy;
    bdy.allocate_for_domain(cfg1);
    bdy.loaded = true;
    bdy.num_times = 2;
    bdy.current_slice = 0;
    bdy.interval_seconds = 10800.0;
    bdy.slice_start_time_s = 0.0;

    const double t_base = 5.0;
    const double t_rate = 0.001;
    const double u_base = 10.0;
    const double u_rate = 0.002;
    const double mu_base = 100.0;
    const double mu_rate = 0.01;
    const double qv_base = 0.010;
    const double qv_rate = 1.0e-6;

    auto fill_slab3 = [](wrf::LateralSlab3D& sl, double v0, double dv) {
        sl.bxs.fill(static_cast<Real>(v0));
        sl.bxe.fill(static_cast<Real>(v0));
        sl.bys.fill(static_cast<Real>(v0));
        sl.bye.fill(static_cast<Real>(v0));
        sl.btxs.fill(static_cast<Real>(dv));
        sl.btxe.fill(static_cast<Real>(dv));
        sl.btys.fill(static_cast<Real>(dv));
        sl.btye.fill(static_cast<Real>(dv));
    };
    fill_slab3(bdy.t, t_base, t_rate);
    fill_slab3(bdy.u, u_base, u_rate);
    fill_slab3(bdy.v, 2.0, 0.0005);
    fill_slab3(bdy.w, 0.0, 0.0);
    fill_slab3(bdy.ph, 0.0, 0.0);
    fill_slab3(bdy.qv, qv_base, qv_rate);
    bdy.mu.bxs.fill(static_cast<Real>(mu_base));
    bdy.mu.bxe.fill(static_cast<Real>(mu_base));
    bdy.mu.bys.fill(static_cast<Real>(mu_base));
    bdy.mu.bye.fill(static_cast<Real>(mu_base));
    bdy.mu.btxs.fill(static_cast<Real>(mu_rate));
    bdy.mu.btxe.fill(static_cast<Real>(mu_rate));
    bdy.mu.btys.fill(static_cast<Real>(mu_rate));
    bdy.mu.btye.fill(static_cast<Real>(mu_rate));

    const double sim_t = 1800.0;
    const double expected_t_bdy = t_base + t_rate * sim_t;
    const double expected_u_bdy = u_base + u_rate * sim_t;
    const double expected_mu_bdy = mu_base + mu_rate * sim_t;
    const double expected_qv_bdy = qv_base + qv_rate * sim_t;

    const bool slice_noop = !wrf::advance_boundary_slice_if_needed(bdy, sim_t, "");
    bdy.sync_to_device();
    wrf::apply_lateral_boundary_d01(p, bdy, sim_t, bdy_w, cfg1.dt);

    std::string msg_bdy;
    const bool finite_bdy = wrf::check_state_finite(p, msg_bdy);
    p.sync_all_to_host();
    const int mid_k = p.nz / 2;
    const int mid_j = p.ny / 2;

    const double t_b0 = static_cast<double>(p.t(mid_k, mid_j, 0));
    const double t_b0_e = static_cast<double>(p.t(mid_k, mid_j, p.nx - 1));
    const double t_int = static_cast<double>(p.t(mid_k, mid_j, bdy_w + 1));
    const double u_b0 = static_cast<double>(p.u(mid_k, mid_j, 0));
    const double mu_b0 = static_cast<double>(p.mu(mid_j, 0));
    const double qv_b0 = static_cast<double>(p.qv(mid_k, mid_j, 0));

    // Check monotonic blending across 5-cell Davies zone from i=0 inward to i=bdy_w
    bool davies_mono = true;
    for (int i = 0; i < bdy_w; ++i) {
        const double v_curr = static_cast<double>(p.t(mid_k, mid_j, i));
        const double v_next = static_cast<double>(p.t(mid_k, mid_j, i + 1));
        if (v_curr < v_next - 1.0e-12) davies_mono = false;
    }

    const double bdy_interp_err = std::max({
        std::abs(t_b0 - expected_t_bdy) / expected_t_bdy,
        std::abs(t_b0_e - expected_t_bdy) / expected_t_bdy,
        std::abs(u_b0 - expected_u_bdy) / expected_u_bdy,
        std::abs(mu_b0 - expected_mu_bdy) / expected_mu_bdy,
        std::abs(qv_b0 - expected_qv_bdy) / expected_qv_bdy
    });
    const bool interior_untouched = (std::abs(t_int) < 1.0e-12);

    // --- Part B: 3:1 nesting constant reproduction ---
    DomainConfig cfg2 = wrf::make_d02_config();
    cfg2.nx = 30;
    cfg2.ny = 30;
    cfg2.nz = 12;
    cfg2.e_we = cfg2.nx + 1;
    cfg2.e_sn = cfg2.ny + 1;
    cfg2.e_vert = cfg2.nz + 1;
    cfg2.i_parent_start = 5;
    cfg2.j_parent_start = 5;
    cfg2.parent_grid_ratio = 3;
    cfg2.parent_time_step_ratio = 3;
    cfg2.spec_bdy_width = bdy_w;

    DomainState parent(cfg1);
    DomainState child(cfg2);
    init_neutral_dry_atmosphere(parent, 300.0, 100000.0);
    init_neutral_dry_atmosphere(child, 300.0, 100000.0);

    parent.t.fill(static_cast<Real>(4.25));
    parent.u.fill(static_cast<Real>(7.5));
    parent.v.fill(static_cast<Real>(-3.25));
    parent.w.fill(static_cast<Real>(0.125));
    parent.ph.fill(static_cast<Real>(12.5));
    parent.mu.fill(static_cast<Real>(55.0));
    parent.qv.fill(static_cast<Real>(0.011));

    child.t.fill(static_cast<Real>(-2.0));
    child.u.fill(static_cast<Real>(0.0));
    child.v.fill(static_cast<Real>(0.0));
    child.w.fill(static_cast<Real>(0.0));
    child.ph.fill(static_cast<Real>(0.0));
    child.mu.fill(static_cast<Real>(0.0));
    child.qv.fill(static_cast<Real>(0.002));

    wrf::apply_nested_boundary_d02(child, parent, cfg2, bdy_w);

    std::string msg_nest_c;
    const bool finite_nest_c = wrf::check_state_finite(child, msg_nest_c);
    child.sync_all_to_host();
    const double nest_const_err = std::max({
        std::abs(static_cast<double>(child.t(6, 15, 0)) - 4.25),
        std::abs(static_cast<double>(child.t(6, 15, child.nx - 1)) - 4.25),
        std::abs(static_cast<double>(child.t(6, 0, 15)) - 4.25),
        std::abs(static_cast<double>(child.t(6, child.ny - 1, 15)) - 4.25),
        std::abs(static_cast<double>(child.u(6, 15, 0)) - 7.5),
        std::abs(static_cast<double>(child.v(6, 0, 15)) - (-3.25)),
        std::abs(static_cast<double>(child.w(6, 15, 0)) - 0.125),
        std::abs(static_cast<double>(child.ph(6, 15, 0)) - 12.5),
        std::abs(static_cast<double>(child.mu(15, 0)) - 55.0),
        std::abs(static_cast<double>(child.qv(6, 15, 0)) - 0.011)
    });
    const bool nest_int_untouched = (std::abs(static_cast<double>(child.t(6, 15, 15)) - (-2.0)) < 1.0e-12);

    // --- Part C: 3:1 nesting linear-field reproduction (exact zero curvature & gradient check) ---
    constexpr double a0 = 1.5;
    constexpr double bx = 0.4;
    constexpr double cy = -0.25;
    for (int k = 0; k < parent.nz; ++k) {
        for (int j = 0; j < parent.ny; ++j) {
            for (int i = 0; i < parent.nx; ++i) {
                parent.t(k, j, i) = static_cast<Real>(a0 + bx * i + cy * j);
                parent.qv(k, j, i) = static_cast<Real>(0.005 + 1.0e-4 * i + 5.0e-5 * j);
            }
        }
    }
    for (int j = 0; j < parent.ny; ++j) {
        for (int i = 0; i < parent.nx; ++i) {
            parent.mu(j, i) = static_cast<Real>(10.0 + 2.0 * i - 1.0 * j);
        }
    }
    for (int k = 0; k < parent.nz; ++k) {
        for (int j = 0; j < parent.ny; ++j) {
            for (int i = 0; i <= parent.nx; ++i) {
                parent.u(k, j, i) = static_cast<Real>(3.0 + 0.3 * i + 0.1 * j);
            }
        }
        for (int j = 0; j <= parent.ny; ++j) {
            for (int i = 0; i < parent.nx; ++i) {
                parent.v(k, j, i) = static_cast<Real>(-2.0 + 0.15 * i + 0.25 * j);
            }
        }
    }
    for (int k = 0; k <= parent.nz; ++k) {
        for (int j = 0; j < parent.ny; ++j) {
            for (int i = 0; i < parent.nx; ++i) {
                parent.w(k, j, i) = static_cast<Real>(0.05 * i - 0.02 * j);
                parent.ph(k, j, i) = static_cast<Real>(5.0 + 1.0 * i + 0.5 * j);
            }
        }
    }
    child.t.zero();
    child.qv.zero();
    child.mu.zero();
    child.u.zero();
    child.v.zero();
    child.w.zero();
    child.ph.zero();
    parent.sync_all_to_device();

    wrf::apply_nested_boundary_d02(child, parent, cfg2, bdy_w);

    std::string msg_nest_l;
    const bool finite_nest_l = wrf::check_state_finite(child, msg_nest_l);
    child.sync_all_to_host();

    // Along south (j=0) and west (i=0) edges, a bilinearly interpolated linear field must have
    // zero second finite difference (exact linearity) and exact slope = parent_slope / ratio.
    double max_curv_t = 0.0;
    double max_slope_err_t = 0.0;
    const double expected_dt_di = bx / static_cast<double>(cfg2.parent_grid_ratio);
    const double expected_dt_dj = cy / static_cast<double>(cfg2.parent_grid_ratio);
    for (int i = 1; i < child.nx - 1; ++i) {
        const double tm = static_cast<double>(child.t(6, 0, i - 1));
        const double t0 = static_cast<double>(child.t(6, 0, i));
        const double tp = static_cast<double>(child.t(6, 0, i + 1));
        max_curv_t = std::max(max_curv_t, std::abs(tp - 2.0 * t0 + tm));
        max_slope_err_t = std::max(max_slope_err_t, std::abs((tp - t0) - expected_dt_di));
    }
    for (int j = 1; j < child.ny - 1; ++j) {
        const double tm = static_cast<double>(child.t(6, j - 1, 0));
        const double t0 = static_cast<double>(child.t(6, j, 0));
        const double tp = static_cast<double>(child.t(6, j + 1, 0));
        max_curv_t = std::max(max_curv_t, std::abs(tp - 2.0 * t0 + tm));
        max_slope_err_t = std::max(max_slope_err_t, std::abs((tp - t0) - expected_dt_dj));
    }

    // Also verify smooth monotonic relaxation inside the child Davies zone (west edge).
    const double t_c0 = static_cast<double>(child.t(6, 15, 0));
    bool nest_davies_smooth = true;
    for (int i = 0; i < bdy_w; ++i) {
        const double vc = static_cast<double>(child.t(6, 15, i));
        const double vn = static_cast<double>(child.t(6, 15, i + 1));
        if (t_c0 > 0.0 && vn > vc + 1.0e-5) nest_davies_smooth = false;
    }

    std::cout << std::scientific << std::setprecision(4)
              << "  finite (bdy/c/l) = " << finite_bdy << "/" << finite_nest_c << "/" << finite_nest_l << "\n"
              << "  slice_noop       = " << slice_noop << "\n"
              << "  bdy_interp_err   = " << bdy_interp_err << " (tol < " << kTolNestConst << ")\n"
              << "  davies_mono      = " << davies_mono << ", interior_untouched = " << interior_untouched << "\n"
              << "  nest_const_err   = " << nest_const_err << " (tol < " << kTolNestConst << ")\n"
              << "  nest_int_untouch = " << nest_int_untouched << ", nest_davies_smooth = " << nest_davies_smooth << "\n"
              << "  nest_lin_curv    = " << max_curv_t << " (tol < " << kTolNestLin << ")\n"
              << "  nest_lin_slope_e = " << max_slope_err_t << " (tol < " << kTolNestLin << ")\n";

    const bool ok = finite_bdy && finite_nest_c && finite_nest_l &&
                    slice_noop &&
                    bdy_interp_err < kTolNestConst &&
                    davies_mono &&
                    interior_untouched &&
                    nest_const_err < kTolNestConst &&
                    nest_int_untouched &&
                    nest_davies_smooth &&
                    max_curv_t < kTolNestLin &&
                    max_slope_err_t < kTolNestLin;
    report_result("Boundary relaxation & 3:1 nesting consistency", ok);
    return ok;
}

// Test 6: 2-moment microphysics cold-pool evaporation, conservation & size sorting.
bool test_microphysics_2moment_coldpool() {
    std::cout << "\n=== Test 6: 2-Moment Microphysics Cold-Pool Evaporation & Size Sorting ===\n";
    DomainConfig cfg = wrf::make_d02_config();
    cfg.nx = 6;
    cfg.ny = 6;
    cfg.nz = 44;
    cfg.e_we = cfg.nx + 1;
    cfg.e_sn = cfg.ny + 1;
    cfg.e_vert = cfg.nz + 1;
    cfg.dt = static_cast<Real>(12.0);

    // --- Part A: Subsaturated rain shaft evaporation (T=298 K, RH=55%, qr=2.5 g/kg, nr=1e4 #/kg) ---
    DomainState s(cfg);
    s.init_synthetic_standard_atmosphere(false);
    s.u.zero();
    s.v.zero();
    s.w.zero();
    s.ww.zero();
    s.qc.zero();
    s.qr.zero();
    s.qi.zero();
    s.qs.zero();
    s.qg.zero();
    s.nr.zero();
    s.ni.zero();
    s.ns.zero();
    s.ng.zero();
    s.rainnc.zero();

    const int cj = s.ny / 2;
    const int ci = s.nx / 2;

    for (int k = 0; k < s.nz; ++k) {
        for (int j = 0; j < s.ny; ++j) {
            for (int i = 0; i < s.nx; ++i) {
                const double p_tot = static_cast<double>(s.pb(k, j, i)) + static_cast<double>(s.p(k, j, i));
                const double exner = std::pow(p_tot / static_cast<double>(wrf::phys_const::p0),
                                              static_cast<double>(wrf::phys_const::kappa));
                const double zk = static_cast<double>(s.z(k, j, i));
                if (zk <= 2500.0) {
                    const double t_k = 298.0;
                    const double es = tetens_es_pa(t_k);
                    const double qvs = static_cast<double>(wrf::phys_const::ep_2) * es /
                                       std::max(1.0, p_tot - es);
                    s.t(k, j, i) = static_cast<Real>(t_k / exner - 300.0);
                    s.temp(k, j, i) = static_cast<Real>(t_k);
                    s.qv(k, j, i) = static_cast<Real>(0.55 * qvs);
                    s.qr(k, j, i) = static_cast<Real>(2.5e-3);
                    s.nr(k, j, i) = static_cast<Real>(1.0e4);
                } else {
                    const double t_k = (static_cast<double>(s.t(k, j, i)) + 300.0) * exner;
                    const double es = tetens_es_pa(t_k);
                    const double qvs = static_cast<double>(wrf::phys_const::ep_2) * es /
                                       std::max(1.0, p_tot - es);
                    s.qv(k, j, i) = static_cast<Real>(0.30 * qvs);
                }
            }
        }
    }
    s.sync_all_to_device();
    wrf::compute_pressure_and_density(s);
    s.sync_all_to_host();

    auto col_water = [&](const DomainState& st, int j, int i) -> double {
        double wcol = static_cast<double>(st.rainnc(j, i));
        const double mut_ji = static_cast<double>(st.mub(j, i)) + static_cast<double>(st.mu(j, i));
        for (int k = 0; k < st.nz; ++k) {
            const double dm_g = mut_ji * std::abs(static_cast<double>(st.dnw(k))) /
                                static_cast<double>(wrf::phys_const::g);
            wcol += dm_g * (static_cast<double>(st.qv(k, j, i)) +
                            static_cast<double>(st.qc(k, j, i)) +
                            static_cast<double>(st.qr(k, j, i)) +
                            static_cast<double>(st.qi(k, j, i)) +
                            static_cast<double>(st.qs(k, j, i)) +
                            static_cast<double>(st.qg(k, j, i)));
        }
        return wcol;
    };

    auto level_temp_k = [&](const DomainState& st, int k, int j, int i) -> double {
        const double p_tot = static_cast<double>(st.pb(k, j, i)) + static_cast<double>(st.p(k, j, i));
        const double exner = std::pow(p_tot / static_cast<double>(wrf::phys_const::p0),
                                      static_cast<double>(wrf::phys_const::kappa));
        return (static_cast<double>(st.t(k, j, i)) + 300.0) * exner;
    };

    std::vector<double> t0_col(s.nz, 0.0);
    for (int k = 0; k < s.nz; ++k) t0_col[k] = level_temp_k(s, k, cj, ci);
    const double w0 = col_water(s, cj, ci);

    for (int step = 0; step < 20; ++step) {
        wrf::step_microphysics(s, cfg.dt);
    }

    std::string msg_a;
    const bool finite_a = wrf::check_state_finite(s, msg_a);
    s.sync_all_to_host();
    const double w1 = col_water(s, cj, ci);
    const double water_rel_err = std::abs(w1 - w0) / std::max(1.0e-12, w0);
    const double dT_k0 = level_temp_k(s, 0, cj, ci) - t0_col[0];
    double min_dT = 1.0e9;
    for (int k = 0; k < s.nz; ++k) {
        if (static_cast<double>(s.z(k, cj, ci)) <= 2500.0) {
            min_dT = std::min(min_dT, level_temp_k(s, k, cj, ci) - t0_col[k]);
        }
    }
    const double min_qr = min_val_3d(s.qr);
    const double min_nr = min_val_3d(s.nr);

    // --- Part B: Size sorting (mass-weighted rain centroid falls faster than number-weighted) ---
    DomainState ss(cfg);
    ss.init_synthetic_standard_atmosphere(false);
    ss.u.zero();
    ss.v.zero();
    ss.w.zero();
    ss.ww.zero();
    ss.qc.zero();
    ss.qr.zero();
    ss.qi.zero();
    ss.qs.zero();
    ss.qg.zero();
    ss.nr.zero();
    ss.ni.zero();
    ss.ns.zero();
    ss.ng.zero();
    ss.rainnc.zero();

    for (int k = 0; k < ss.nz; ++k) {
        for (int j = 0; j < ss.ny; ++j) {
            for (int i = 0; i < ss.nx; ++i) {
                const double p_tot = static_cast<double>(ss.pb(k, j, i)) + static_cast<double>(ss.p(k, j, i));
                const double exner = std::pow(p_tot / static_cast<double>(wrf::phys_const::p0),
                                              static_cast<double>(wrf::phys_const::kappa));
                const double t_k = (static_cast<double>(ss.t(k, j, i)) + 300.0) * exner;
                const double es = tetens_es_pa(t_k);
                const double qvs = static_cast<double>(wrf::phys_const::ep_2) * es /
                                   std::max(1.0, p_tot - es);
                const double zk = static_cast<double>(ss.z(k, j, i));
                ss.qv(k, j, i) = static_cast<Real>(qvs);  // Saturated -> minimize evaporation
                if (zk >= 4000.0 && zk <= 5500.0) {
                    ss.qr(k, j, i) = static_cast<Real>(2.0e-3);
                    ss.nr(k, j, i) = static_cast<Real>(2.0e4);
                }
            }
        }
    }
    ss.sync_all_to_device();
    wrf::compute_pressure_and_density(ss);
    ss.sync_all_to_host();

    auto centroids = [&](const DomainState& st, double& z_q, double& z_n) {
        double sq = 0.0, szq = 0.0, sn = 0.0, szn = 0.0;
        const double mut_ji = static_cast<double>(st.mub(cj, ci)) + static_cast<double>(st.mu(cj, ci));
        for (int k = 0; k < st.nz; ++k) {
            const double dm_g = mut_ji * std::abs(static_cast<double>(st.dnw(k))) /
                                static_cast<double>(wrf::phys_const::g);
            const double zk = static_cast<double>(st.z(k, cj, ci));
            const double qr_k = static_cast<double>(st.qr(k, cj, ci));
            const double nr_k = static_cast<double>(st.nr(k, cj, ci));
            sq += dm_g * qr_k;
            szq += dm_g * qr_k * zk;
            sn += dm_g * nr_k;
            szn += dm_g * nr_k * zk;
        }
        z_q = (sq > 0.0) ? (szq / sq) : 0.0;
        z_n = (sn > 0.0) ? (szn / sn) : 0.0;
    };

    double zq0 = 0.0, zn0 = 0.0;
    centroids(ss, zq0, zn0);
    for (int step = 0; step < 15; ++step) {
        wrf::step_microphysics(ss, cfg.dt);
    }
    std::string msg_b;
    const bool finite_b = wrf::check_state_finite(ss, msg_b);
    ss.sync_all_to_host();
    double zq1 = 0.0, zn1 = 0.0;
    centroids(ss, zq1, zn1);
    const double drop_q = zq0 - zq1;
    const double drop_n = zn0 - zn1;
    const bool sorting_ok = (drop_q > 0.0) && (drop_n > 0.0) && (drop_q > drop_n);

    std::cout << std::scientific << std::setprecision(4)
              << "  finite (evap/ss) = " << finite_a << "/" << finite_b << "\n"
              << "  dT(k=0) / min_dT = " << dT_k0 << " K / " << min_dT << " K (expect < -1.5 K)\n"
              << "  min(qr) / min(nr)= " << min_qr << " / " << min_nr << " (tol >= 0)\n"
              << "  water_rel_err    = " << water_rel_err << " (tol < " << kTolMicroWater << ")\n"
              << "  rain drop (q/n)  = " << drop_q << " m / " << drop_n << " m (expect drop_q > drop_n > 0)\n";

    const bool ok = finite_a && finite_b &&
                    min_dT < -1.5 &&
                    dT_k0 < -1.5 &&
                    min_qr >= 0.0 &&
                    min_nr >= 0.0 &&
                    water_rel_err < kTolMicroWater &&
                    sorting_ok &&
                    min_val_3d(ss.qr) >= 0.0 &&
                    min_val_3d(ss.nr) >= 0.0;
    report_result("2-moment microphysics cold-pool evaporation & size sorting", ok);
    return ok;
}

// Test 7: Multi-band radiation diurnal phase & atmospheric window.
bool test_multiband_radiation_diurnal() {
    std::cout << "\n=== Test 7: Multi-Band Radiation Diurnal Phase & Atmospheric Window ===\n";
    DomainConfig cfg = wrf::make_d01_config();
    cfg.nx = 4;
    cfg.ny = 4;
    cfg.nz = 44;
    cfg.e_we = cfg.nx + 1;
    cfg.e_sn = cfg.ny + 1;
    cfg.e_vert = cfg.nz + 1;
    cfg.cen_lat = static_cast<Real>(35.5);
    cfg.cen_lon = static_cast<Real>(-97.5);

    DomainState s(cfg);
    s.init_synthetic_standard_atmosphere(false);
    s.start_time_str = "2026-07-15_00:00:00";
    s.xlat.fill(static_cast<Real>(35.5));
    s.xlong.fill(static_cast<Real>(-97.5));
    s.qc.zero();
    s.qr.zero();
    s.qi.zero();
    s.qs.zero();
    s.qg.zero();
    s.albedo.fill(static_cast<Real>(0.20));
    wrf::compute_pressure_and_density(s);

    const int cj = s.ny / 2;
    const int ci = s.nx / 2;
    // Pass julian_day=172 intentionally so parsed DOY 196 from start_time_str is exercised if supported.
    wrf::step_radiation(s, static_cast<Real>(540.0), 6.0 * 3600.0, 172);
    std::string msg_n;
    const bool finite_n = wrf::check_state_finite(s, msg_n);
    s.sync_all_to_host();
    const double sw_night = static_cast<double>(s.swdown(cj, ci));
    const double glw_night = static_cast<double>(s.glw(cj, ci));
    const double max_lw_tend_night = max_abs_3d(s.lw_tend);
    const double max_sw_tend_night = max_abs_3d(s.sw_tend);

    wrf::step_radiation(s, static_cast<Real>(540.0), 18.5 * 3600.0, 172);
    std::string msg_d;
    const bool finite_d = wrf::check_state_finite(s, msg_d);
    s.sync_all_to_host();
    const double sw_noon = static_cast<double>(s.swdown(cj, ci));
    const double glw_noon = static_cast<double>(s.glw(cj, ci));
    const double max_lw_tend_noon = max_abs_3d(s.lw_tend);
    const double max_sw_tend_noon = max_abs_3d(s.sw_tend);

    constexpr double kMaxRadTend = 5.0e-4;  // ~43 K/day generous physical bound
    const bool night_ok = (sw_night == 0.0) &&
                          (glw_night >= 250.0 && glw_night <= 430.0) &&
                          (max_sw_tend_night == 0.0) &&
                          (max_lw_tend_night <= kMaxRadTend);
    const bool noon_ok = (sw_noon >= 820.0 && sw_noon <= 1020.0) &&
                         (glw_noon >= 250.0 && glw_noon <= 450.0) &&
                         (max_sw_tend_noon > 0.0 && max_sw_tend_noon <= kMaxRadTend) &&
                         (max_lw_tend_noon <= kMaxRadTend);

    std::cout << std::scientific << std::setprecision(4)
              << "  finite (n/d)     = " << finite_n << "/" << finite_d << "\n"
              << std::fixed << std::setprecision(2)
              << "  06Z  SWDOWN/GLW  = " << sw_night << " / " << glw_night
              << " W/m^2 (expect SW=0, GLW in [250,430])\n"
              << "  18.5Z SWDOWN/GLW = " << sw_noon << " / " << glw_noon
              << " W/m^2 (expect SW in [820,1020])\n"
              << std::scientific << std::setprecision(3)
              << "  max|lw_t| (n/d)  = " << max_lw_tend_night << " / " << max_lw_tend_noon << " K/s\n"
              << "  max|sw_t| (n/d)  = " << max_sw_tend_night << " / " << max_sw_tend_noon << " K/s\n";

    const bool ok = finite_n && finite_d && night_ok && noon_ok;
    report_result("Multi-band radiation diurnal phase & atmospheric window", ok);
    return ok;
}

// Test 8: Noah-MP evapotranspiration vs bare-soil temperature cap.
bool test_noahmp_evapotranspiration() {
    std::cout << "\n=== Test 8: Noah-MP Evapotranspiration vs Bare-Soil Temp Cap ===\n";
    DomainConfig cfg = wrf::make_d01_config();
    cfg.nx = 4;
    cfg.ny = 4;
    cfg.nz = 24;
    cfg.e_we = cfg.nx + 1;
    cfg.e_sn = cfg.ny + 1;
    cfg.e_vert = cfg.nz + 1;
    cfg.dt = static_cast<Real>(36.0);

    auto make_lsm_state = [&](double vegfra_pct, double lai_val, double smois_val) {
        DomainState st(cfg);
        st.init_synthetic_standard_atmosphere(false);
        st.xland.fill(static_cast<Real>(1.0));
        st.ivgtyp.fill(10);
        st.isltyp.fill(6);
        st.swdown.fill(static_cast<Real>(920.0));
        st.glw.fill(static_cast<Real>(380.0));
        st.albedo.fill(static_cast<Real>(0.20));
        st.emiss.fill(static_cast<Real>(0.95));
        st.z0.fill(static_cast<Real>(0.10));
        st.tsk.fill(static_cast<Real>(300.0));
        st.tmn.fill(static_cast<Real>(292.0));
        st.canwat.fill(static_cast<Real>(0.0));
        st.vegfra.fill(static_cast<Real>(vegfra_pct));
        st.lai.fill(static_cast<Real>(lai_val));
        st.smois.fill(static_cast<Real>(smois_val));
        for (int j = 0; j < st.ny; ++j) {
            for (int i = 0; i < st.nx; ++i) {
                st.tslb(0, j, i) = static_cast<Real>(299.0);
                st.tslb(1, j, i) = static_cast<Real>(297.0);
                st.tslb(2, j, i) = static_cast<Real>(295.0);
                st.tslb(3, j, i) = static_cast<Real>(293.5);
            }
        }
        st.u.fill(static_cast<Real>(4.0));
        st.v.fill(static_cast<Real>(0.0));
        st.w.zero();
        st.qv.fill(static_cast<Real>(0.010));
        st.sync_all_to_device();
        wrf::compute_pressure_and_density(st);
        return st;
    };

    DomainState s_veg = make_lsm_state(75.0, 3.0, 0.30);
    DomainState s_bare = make_lsm_state(0.0, 0.0, 0.08);
    const int cj = s_veg.ny / 2;
    const int ci = s_veg.nx / 2;
    const double tslb3_init = static_cast<double>(s_veg.tslb(3, cj, ci));

    for (int step = 0; step < 60; ++step) {
        wrf::step_surface_and_soil(s_veg, cfg.dt);
        wrf::step_surface_and_soil(s_bare, cfg.dt);
    }

    std::string msg_v, msg_b;
    const bool finite_v = wrf::check_state_finite(s_veg, msg_v);
    const bool finite_b = wrf::check_state_finite(s_bare, msg_b);
    s_veg.sync_all_to_host();
    s_bare.sync_all_to_host();

    const double lv = static_cast<double>(wrf::phys_const::Lv);
    const double lh_veg = lv * static_cast<double>(s_veg.qfx(cj, ci));
    const double lh_bare = lv * static_cast<double>(s_bare.qfx(cj, ci));
    const double tsk_veg = static_cast<double>(s_veg.tsk(cj, ci));
    const double tsk_bare = static_cast<double>(s_bare.tsk(cj, ci));
    const double delta_tsk = tsk_veg - tsk_bare;
    const double tslb3_veg = static_cast<double>(s_veg.tslb(3, cj, ci));
    const double tslb3_bare = static_cast<double>(s_bare.tslb(3, cj, ci));
    const double tmn_val = static_cast<double>(s_veg.tmn(cj, ci));

    const bool soil_ok = (tslb3_veg > 250.0 && tslb3_veg < 340.0) &&
                         (tslb3_bare > 250.0 && tslb3_bare < 340.0) &&
                         (std::abs(tslb3_veg - tmn_val) <= std::abs(tslb3_init - tmn_val) + 0.5);

    std::cout << std::fixed << std::setprecision(2)
              << "  finite (v/b)     = " << finite_v << "/" << finite_b << "\n"
              << "  Lv*QFX (veg/bare)= " << lh_veg << " / " << lh_bare
              << " W/m^2 (expect veg > 150)\n"
              << "  TSK (veg/bare)   = " << tsk_veg << " / " << tsk_bare
              << " K (delta = " << delta_tsk << " K, expect < -2.0)\n"
              << "  TSLB3 (v/b/tmn)  = " << tslb3_veg << " / " << tslb3_bare
              << " / " << tmn_val << " K (init " << tslb3_init << " K)\n";

    const bool ok = finite_v && finite_b &&
                    lh_veg > 150.0 &&
                    delta_tsk < -2.0 &&
                    soil_ok;
    report_result("Noah-MP evapotranspiration vs bare-soil temperature cap", ok);
    return ok;
}

// Test 9: Grell-Freitas scale-aware cumulus trigger, CIN cap & conservation.
bool test_grell_freitas_cumulus() {
    std::cout << "\n=== Test 9: Grell-Freitas Scale-Aware Cumulus Trigger, CIN Cap & Conservation ===\n";

    auto build_cu_state = [&](double dx_m, int cu_id, double cap_k, double w_low) {
        DomainConfig cfg = (dx_m <= 3500.0) ? wrf::make_d02_config() : wrf::make_d01_config();
        cfg.nx = 6;
        cfg.ny = 6;
        cfg.nz = 44;
        cfg.e_we = cfg.nx + 1;
        cfg.e_sn = cfg.ny + 1;
        cfg.e_vert = cfg.nz + 1;
        cfg.dx = static_cast<Real>(dx_m);
        cfg.dy = static_cast<Real>(dx_m);
        cfg.dt = static_cast<Real>(36.0);
        cfg.cu_physics = cu_id;

        DomainState st(cfg);
        st.init_synthetic_standard_atmosphere(false);
        st.u.fill(static_cast<Real>(2.0));
        st.v.zero();
        st.w.zero();
        st.qc.zero();
        st.qr.zero();
        st.qi.zero();
        st.qs.zero();
        st.qg.zero();
        st.rainc.zero();
        st.pblh.fill(static_cast<Real>(900.0));

        for (int k = 0; k < st.nz; ++k) {
            for (int j = 0; j < st.ny; ++j) {
                for (int i = 0; i < st.nx; ++i) {
                    const double zk = static_cast<double>(st.z(k, j, i));
                    double theta = 306.0;
                    double qv_val = 0.0175;
                    if (zk <= 600.0) {
                        theta = 306.0;
                        qv_val = 0.0175;
                    } else if (zk <= 12000.0) {
                        theta = 306.0 + 3.2 * (zk - 600.0) / 1000.0;
                        qv_val = 0.013 * std::exp(-(zk - 600.0) / 3000.0);
                    } else {
                        theta = 306.0 + 3.2 * 11.4 + 15.0 * (zk - 12000.0) / 1000.0;
                        qv_val = 1.0e-5;
                    }
                    if (cap_k > 0.0) {
                        const double dz_cap = (zk - 1300.0) / 400.0;
                        theta += cap_k * std::exp(-0.5 * dz_cap * dz_cap);
                    }
                    st.t(k, j, i) = static_cast<Real>(theta - 300.0);
                    st.qv(k, j, i) = static_cast<Real>(qv_val);
                    if (k > 0 && zk <= 2000.0) {
                        st.w(k, j, i) = static_cast<Real>(w_low);
                    }
                }
            }
        }
        st.sync_all_to_device();
        wrf::compute_pressure_and_density(st);
        return st;
    };

    const Real dt = static_cast<Real>(36.0);
    // Case A: dx = 3 km (scale-aware GF must suppress cumulus to zero)
    DomainState s_3km = build_cu_state(3000.0, 3, 0.0, 0.10);
    wrf::step_cumulus(s_3km, dt);
    s_3km.sync_all_to_host();
    const int cj = s_3km.ny / 2;
    const int ci = s_3km.nx / 2;
    const double rain_3km = static_cast<double>(s_3km.rainc(cj, ci));

    // Case B: dx = 9 km with strong +10 K elevated cap (|CIN| >> 100 J/kg)
    DomainState s_cap = build_cu_state(9000.0, 3, 10.0, 0.10);
    wrf::step_cumulus(s_cap, dt);
    s_cap.sync_all_to_host();
    const double rain_cap = static_cast<double>(s_cap.rainc(cj, ci));

    // Case C: dx = 9 km uncapped convective sounding (CAPE > 1000, CIN ~ 0, w = 0.10 m/s)
    DomainState s_uncap = build_cu_state(9000.0, 3, 0.0, 0.10);
    wrf::step_cumulus(s_uncap, dt);
    std::string msg_c;
    const bool finite_c = wrf::check_state_finite(s_uncap, msg_c);
    s_uncap.sync_all_to_host();
    const double rain_uncap = static_cast<double>(s_uncap.rainc(cj, ci));

    // Check exact column water conservation: sum_k dm_g * (cu_qv_tend + cu_qc_tend) * dt + rain_step == 0
    double d_col_water = rain_uncap;
    double d_col_scale = std::max(1.0e-12, std::abs(rain_uncap));
    double d_enthalpy = 0.0;
    double d_enthalpy_scale = 1.0;
    const double mut_ji = static_cast<double>(s_uncap.mub(cj, ci)) + static_cast<double>(s_uncap.mu(cj, ci));
    for (int k = 0; k < s_uncap.nz; ++k) {
        const double dm_g = mut_ji * std::abs(static_cast<double>(s_uncap.dnw(k))) /
                            static_cast<double>(wrf::phys_const::g);
        const double p_tot = static_cast<double>(s_uncap.pb(k, cj, ci)) +
                             static_cast<double>(s_uncap.p(k, cj, ci));
        const double exner = std::pow(p_tot / static_cast<double>(wrf::phys_const::p0),
                                      static_cast<double>(wrf::phys_const::kappa));
        const double dqv = static_cast<double>(s_uncap.cu_qv_tend(k, cj, ci)) * static_cast<double>(dt);
        const double dqc = static_cast<double>(s_uncap.cu_qc_tend(k, cj, ci)) * static_cast<double>(dt);
        const double dT = static_cast<double>(s_uncap.cu_t_tend(k, cj, ci)) * exner * static_cast<double>(dt);
        d_col_water += dm_g * (dqv + dqc);
        d_col_scale = std::max(d_col_scale, dm_g * (std::abs(dqv) + std::abs(dqc)));
        d_enthalpy += dm_g * (static_cast<double>(wrf::phys_const::Cp) * dT +
                              static_cast<double>(wrf::phys_const::Lv) * dqv);
        d_enthalpy_scale = std::max(d_enthalpy_scale,
                                    dm_g * (static_cast<double>(wrf::phys_const::Cp) * std::abs(dT) +
                                            static_cast<double>(wrf::phys_const::Lv) * std::abs(dqv)));
    }
    const double water_rel_err = std::abs(d_col_water) / d_col_scale;
    const double enth_rel_err = std::abs(d_enthalpy) / d_enthalpy_scale;

    std::cout << std::scientific << std::setprecision(4)
              << "  finite (uncap)   = " << (finite_c ? "true" : msg_c) << "\n"
              << "  rainc (3km/cap)  = " << rain_3km << " / " << rain_cap << " mm (expect 0 / 0)\n"
              << "  rainc (9km uncap)= " << rain_uncap << " mm/step (expect in (0, 5))\n"
              << "  water_rel_err    = " << water_rel_err << " (tol < " << kTolMicroWater << ")\n"
              << "  enthalpy_rel_err = " << enth_rel_err << "\n";

    const bool ok = finite_c &&
                    rain_3km == 0.0 &&
                    rain_cap == 0.0 &&
                    rain_uncap > 0.0 && rain_uncap < 5.0 &&
                    water_rel_err < kTolMicroWater;
    report_result("Grell-Freitas scale-aware cumulus trigger, CIN cap & conservation", ok);
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    Kokkos::ScopeGuard kokkos_guard(argc, argv);
#ifdef KOKKOS_ENABLE_CUDA
    cudaDeviceSetLimit(cudaLimitStackSize, 16384);
#endif
    int failures = 0;
    {
        std::cout << "WRF-C++20 Kokkos Correctness Suite (exec="
                  << wrf::ExecSpace::name()
                  << ", precision=" << (kUseFloat32 ? "float32" : "float64") << ")\n";

        if (!test_dry_hydrostatic_balance()) ++failures;
        if (!test_advection_accuracy_positivity_mass()) ++failures;
        if (!test_rising_thermal_bubble()) ++failures;
        if (!test_microphysics_conservation()) ++failures;
        if (!test_boundary_and_nesting()) ++failures;
        if (!test_microphysics_2moment_coldpool()) ++failures;
        if (!test_multiband_radiation_diurnal()) ++failures;
        if (!test_noahmp_evapotranspiration()) ++failures;
        if (!test_grell_freitas_cumulus()) ++failures;

        std::cout << "\nSummary: " << (9 - failures) << "/9 tests PASSED.\n";
    }
    return (failures == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
