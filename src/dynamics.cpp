#include "dynamics.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "boundary.hpp"

namespace wrf {
namespace {

constexpr Real kG = static_cast<Real>(9.81);
constexpr Real kRd = static_cast<Real>(287.05);
constexpr Real kRv = static_cast<Real>(461.5);
constexpr Real kCp = static_cast<Real>(1004.5);
constexpr Real kCv = kCp - kRd;
constexpr Real kGamma = kCp / kCv;
constexpr Real kP0 = static_cast<Real>(100000.0);
constexpr Real kRdOverP0 = kRd / kP0;
constexpr Real kInvRd = static_cast<Real>(1.0) / kRd;
constexpr Real kTBase = static_cast<Real>(300.0);
constexpr Real kRvOverRd = kRv / kRd;
constexpr Real kPi = static_cast<Real>(3.14159265358979323846);
constexpr Real kZero = static_cast<Real>(0.0);
constexpr Real kOne = static_cast<Real>(1.0);
constexpr Real kHalf = static_cast<Real>(0.5);
constexpr Real kQuarter = static_cast<Real>(0.25);

KOKKOS_INLINE_FUNCTION Real mut_hyb(Real mut_col, Real c1, Real c2) noexcept {
    const Real v = c1 * mut_col + c2;
    return (v > kOne) ? v : kOne;
}

inline Real compute_inv_c1h_integral(const DomainState& s) noexcept {
    auto c1h = s.c1h.host_view();
    auto dnw = s.dnw.host_view();
    double sum = 0.0;
    for (int k = 0; k < s.nz; ++k) {
        sum += -static_cast<double>(c1h(k)) * static_cast<double>(dnw(k));
    }
    return static_cast<Real>((sum > 1e-12) ? (1.0 / sum) : 1.0);
}

KOKKOS_INLINE_FUNCTION Real pow_gamma_1p_poly(Real eps) noexcept {
    constexpr Real c1 = kGamma;
    constexpr Real c2 = (kGamma - kOne) * kHalf;
    constexpr Real c3 = (kGamma - static_cast<Real>(2.0)) / static_cast<Real>(3.0);
    constexpr Real c4 = (kGamma - static_cast<Real>(3.0)) * kQuarter;
    constexpr Real c5 = (kGamma - static_cast<Real>(4.0)) / static_cast<Real>(5.0);
    return kOne + c1 * eps * (kOne + c2 * eps * (kOne + c3 * eps * (kOne + c4 * eps * (kOne + c5 * eps))));
}

KOKKOS_INLINE_FUNCTION Real reconstruct_5th_upwind(
    Real qm3, Real qm2, Real qm1,
    Real qp0, Real qp1, Real qp2,
    Real vel_pos) noexcept {
    constexpr Real kInv60 = static_cast<Real>(1.0 / 60.0);
    constexpr Real c37 = static_cast<Real>(37.0);
    constexpr Real c8 = static_cast<Real>(8.0);
    constexpr Real c5 = static_cast<Real>(5.0);
    constexpr Real c10 = static_cast<Real>(10.0);
    const Real q6 = kInv60 * (c37 * (qm1 + qp0) - c8 * (qm2 + qp1) + (qm3 + qp2));
    const Real d5 = kInv60 * ((qp2 - qm3) - c5 * (qp1 - qm2) + c10 * (qp0 - qm1));
    return (vel_pos >= kZero) ? (q6 - d5) : (q6 + d5);
}

KOKKOS_INLINE_FUNCTION Real reconstruct_3rd_upwind(
    Real qm2, Real qm1, Real qp0, Real qp1, Real vel_pos) noexcept {
    constexpr Real kInv12 = static_cast<Real>(1.0 / 12.0);
    constexpr Real c7 = static_cast<Real>(7.0);
    constexpr Real c3 = static_cast<Real>(3.0);
    const Real q4 = kInv12 * (c7 * (qm1 + qp0) - (qm2 + qp1));
    const Real d3 = kInv12 * (c3 * (qp0 - qm1) - (qp1 - qm2));
    return (vel_pos >= kZero) ? (q4 - d3) : (q4 + d3);
}

template <typename Getter>
KOKKOS_INLINE_FUNCTION Real face_val_1d_h(int m, int n, Real vel_pos, Getter&& get) noexcept {
    if (m >= 3 && m <= n - 3) {
        return reconstruct_5th_upwind(
            get(m - 3), get(m - 2), get(m - 1),
            get(m), get(m + 1), get(m + 2),
            vel_pos);
    }
    if (m >= 2 && m <= n - 2) {
        return reconstruct_3rd_upwind(get(m - 2), get(m - 1), get(m), get(m + 1), vel_pos);
    }
    if (m == 0) return get(0);
    if (m == n) return get(n - 1);
    return (vel_pos >= kZero) ? get(m - 1) : get(m);
}

template <typename Getter>
KOKKOS_INLINE_FUNCTION Real face_val_1d_v(int m, int n, Real vel_pos, Getter&& get) noexcept {
    if (m >= 2 && m <= n - 2) {
        return reconstruct_3rd_upwind(get(m - 2), get(m - 1), get(m), get(m + 1), vel_pos);
    }
    if (m == 0) return get(0);
    if (m == n) return get(n - 1);
    return (vel_pos >= kZero) ? get(m - 1) : get(m);
}

// Lambda-free device-safe face reconstruction helpers for GPU kernels.
KOKKOS_INLINE_FUNCTION Real face_x_3d(ConstView3D<Real> f, int k, int j, int m, int n, Real vel) noexcept {
    if (m >= 3 && m <= n - 3) {
        return reconstruct_5th_upwind(f(k, j, m - 3), f(k, j, m - 2), f(k, j, m - 1),
                                      f(k, j, m), f(k, j, m + 1), f(k, j, m + 2), vel);
    }
    if (m >= 2 && m <= n - 2) {
        return reconstruct_3rd_upwind(f(k, j, m - 2), f(k, j, m - 1), f(k, j, m), f(k, j, m + 1), vel);
    }
    if (m == 0) return f(k, j, 0);
    if (m == n) return f(k, j, n - 1);
    return (vel >= kZero) ? f(k, j, m - 1) : f(k, j, m);
}

KOKKOS_INLINE_FUNCTION Real face_y_3d(ConstView3D<Real> f, int k, int m, int i, int n, Real vel) noexcept {
    if (m >= 3 && m <= n - 3) {
        return reconstruct_5th_upwind(f(k, m - 3, i), f(k, m - 2, i), f(k, m - 1, i),
                                      f(k, m, i), f(k, m + 1, i), f(k, m + 2, i), vel);
    }
    if (m >= 2 && m <= n - 2) {
        return reconstruct_3rd_upwind(f(k, m - 2, i), f(k, m - 1, i), f(k, m, i), f(k, m + 1, i), vel);
    }
    if (m == 0) return f(k, 0, i);
    if (m == n) return f(k, n - 1, i);
    return (vel >= kZero) ? f(k, m - 1, i) : f(k, m, i);
}

KOKKOS_INLINE_FUNCTION Real face_z_3d(ConstView3D<Real> f, int m, int j, int i, int n, Real vel) noexcept {
    if (m >= 2 && m <= n - 2) {
        return reconstruct_3rd_upwind(f(m - 2, j, i), f(m - 1, j, i), f(m, j, i), f(m + 1, j, i), vel);
    }
    if (m == 0) return f(0, j, i);
    if (m == n) return f(n - 1, j, i);
    return (vel >= kZero) ? f(m - 1, j, i) : f(m, j, i);
}

KOKKOS_INLINE_FUNCTION Real face_x_sum_3d(ConstView3D<Real> a, ConstView3D<Real> b,
                                          int k, int j, int m, int n, Real vel) noexcept {
    if (m >= 3 && m <= n - 3) {
        return reconstruct_5th_upwind(a(k, j, m - 3) + b(k, j, m - 3), a(k, j, m - 2) + b(k, j, m - 2),
                                      a(k, j, m - 1) + b(k, j, m - 1), a(k, j, m) + b(k, j, m),
                                      a(k, j, m + 1) + b(k, j, m + 1), a(k, j, m + 2) + b(k, j, m + 2), vel);
    }
    if (m >= 2 && m <= n - 2) {
        return reconstruct_3rd_upwind(a(k, j, m - 2) + b(k, j, m - 2), a(k, j, m - 1) + b(k, j, m - 1),
                                      a(k, j, m) + b(k, j, m), a(k, j, m + 1) + b(k, j, m + 1), vel);
    }
    if (m == 0) return a(k, j, 0) + b(k, j, 0);
    if (m == n) return a(k, j, n - 1) + b(k, j, n - 1);
    return (vel >= kZero) ? (a(k, j, m - 1) + b(k, j, m - 1)) : (a(k, j, m) + b(k, j, m));
}

KOKKOS_INLINE_FUNCTION Real face_y_sum_3d(ConstView3D<Real> a, ConstView3D<Real> b,
                                          int k, int m, int i, int n, Real vel) noexcept {
    if (m >= 3 && m <= n - 3) {
        return reconstruct_5th_upwind(a(k, m - 3, i) + b(k, m - 3, i), a(k, m - 2, i) + b(k, m - 2, i),
                                      a(k, m - 1, i) + b(k, m - 1, i), a(k, m, i) + b(k, m, i),
                                      a(k, m + 1, i) + b(k, m + 1, i), a(k, m + 2, i) + b(k, m + 2, i), vel);
    }
    if (m >= 2 && m <= n - 2) {
        return reconstruct_3rd_upwind(a(k, m - 2, i) + b(k, m - 2, i), a(k, m - 1, i) + b(k, m - 1, i),
                                      a(k, m, i) + b(k, m, i), a(k, m + 1, i) + b(k, m + 1, i), vel);
    }
    if (m == 0) return a(k, 0, i) + b(k, 0, i);
    if (m == n) return a(k, n - 1, i) + b(k, n - 1, i);
    return (vel >= kZero) ? (a(k, m - 1, i) + b(k, m - 1, i)) : (a(k, m, i) + b(k, m, i));
}

KOKKOS_INLINE_FUNCTION Real get_mut_v(ConstView2D<Real> mut, ConstView2D<Real> mub, ConstView2D<Real> mu,
                                      int j, int i) noexcept {
    const Real m = mut(j, i);
    if (m > kZero) return m;
    const Real sum = mub(j, i) + mu(j, i);
    return (sum > kZero) ? sum : kOne;
}

inline int compute_safe_acoustic_substeps(const DomainState& s, Real dt_rk, int ns_stage) noexcept {
    const double hmin = std::min(static_cast<double>(s.dx), static_cast<double>(s.dy));
    const double max_dt_s = 0.55 * hmin / 360.0;
    if (max_dt_s <= 0.0) return std::max(1, ns_stage);
    const int needed = std::max(1, static_cast<int>(std::ceil(static_cast<double>(dt_rk) / max_dt_s)));
    return std::max(1, std::min(ns_stage, needed));
}

void update_mut_kernel(DomainState& s) {
    const int ny = s.ny, nx = s.nx;
    auto mub = s.mub.const_view();
    auto mu = s.mu.const_view();
    auto mut = s.mut.view();
    parallel_for_2d("update_mut", 0, ny, 0, nx, KOKKOS_LAMBDA(int j, int i) {
        mut(j, i) = wrf_max(kOne, mub(j, i) + mu(j, i));
    });
}

void update_z_kernel(DomainState& s) {
    const int nz = s.nz, ny = s.ny, nx = s.nx;
    auto phb = s.phb.const_view();
    auto ph = s.ph.const_view();
    auto z = s.z.view();
    constexpr Real kHalfInvG = kHalf / kG;
    parallel_for_3d("update_z", 0, nz, 0, ny, 0, nx, KOKKOS_LAMBDA(int k, int j, int i) {
        z(k, j, i) = ((phb(k, j, i) + ph(k, j, i)) + (phb(k + 1, j, i) + ph(k + 1, j, i))) * kHalfInvG;
    });
}

void p_and_rho_kernel(DomainState& s, bool save_t0_old) {
    const int nz = s.nz, ny = s.ny, nx = s.nx;
    auto rdnw = s.rdnw.const_view();
    auto c1h = s.c1h.const_view();
    auto c2h = s.c2h.const_view();
    auto pb = s.pb.const_view();
    auto alb = s.alb.const_view();
    auto ph = s.ph.const_view();
    auto t = s.t.const_view();
    auto qv = s.qv.const_view();
    auto qc = s.qc.const_view();
    auto qr = s.qr.const_view();
    auto qi = s.qi.const_view();
    auto qs = s.qs.const_view();
    auto qg = s.qg.const_view();
    auto mu = s.mu.const_view();
    auto mut = s.mut.const_view();
    auto al = s.al.view();
    auto alt = s.alt.view();
    auto p = s.p.view();
    auto rho = s.rho.view();
    auto temp = s.temp.view();
    auto t_old = s.t_old.view();
    auto ph_old = s.ph_old.view();
    auto phb = s.phb.const_view();
    auto z = s.z.view();
    constexpr Real kMinAlt = static_cast<Real>(1e-4);
    constexpr Real kMinTheta = static_cast<Real>(50.0);
    constexpr Real kHalfInvG = kHalf / kG;

#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP) && !defined(KOKKOS_ENABLE_SYCL)
    if constexpr (kIsHostExec) {
        parallel_for_kj("p_and_rho_eos", 0, nz, 0, ny, KOKKOS_LAMBDA(int k, int j) {
            const Real rdnw_k = rdnw(k);
            const Real c1h_k = c1h(k);
            const Real c2h_k = c2h(k);
            const Real* __restrict__ pb_r = &pb(k, j, 0);
            const Real* __restrict__ alb_r = &alb(k, j, 0);
            const Real* __restrict__ ph_lo = &ph(k, j, 0);
            const Real* __restrict__ ph_hi = &ph(k + 1, j, 0);
            const Real* __restrict__ phb_lo = &phb(k, j, 0);
            const Real* __restrict__ phb_hi = &phb(k + 1, j, 0);
            const Real* __restrict__ t_r = &t(k, j, 0);
            const Real* __restrict__ qv_r = &qv(k, j, 0);
            const Real* __restrict__ qc_r = &qc(k, j, 0);
            const Real* __restrict__ qr_r = &qr(k, j, 0);
            const Real* __restrict__ qi_r = &qi(k, j, 0);
            const Real* __restrict__ qs_r = &qs(k, j, 0);
            const Real* __restrict__ qg_r = &qg(k, j, 0);
            const Real* __restrict__ mu_r = &mu(j, 0);
            const Real* __restrict__ mut_r = &mut(j, 0);
            Real* __restrict__ al_r = &al(k, j, 0);
            Real* __restrict__ alt_r = &alt(k, j, 0);
            Real* __restrict__ p_r = &p(k, j, 0);
            Real* __restrict__ rho_r = &rho(k, j, 0);
            Real* __restrict__ temp_r = &temp(k, j, 0);
            Real* __restrict__ z_r = &z(k, j, 0);

            WRF_IVDEP
            for (int i = 0; i < nx; ++i) {
                const Real mu_val = mu_r[i];
                const Real mut_val = mut_hyb(mut_r[i], c1h_k, c2h_k);
                const Real pb_k = pb_r[i];
                const Real alb_k = alb_r[i];
                const Real dph = ph_hi[i] - ph_lo[i];
                const Real al_k = (-rdnw_k * dph - (c1h_k * mu_val) * alb_k) / mut_val;
                const Real alt_k = wrf_max(kMinAlt, alb_k + al_k);
                const Real t_k = t_r[i];
                const Real theta = wrf_max(kMinTheta, t_k + kTBase);
                const Real qv_k = wrf_max(kZero, qv_r[i]);
                const Real qt_k = qv_k + wrf_max(kZero, qc_r[i]) + wrf_max(kZero, qr_r[i]) +
                                  wrf_max(kZero, qi_r[i]) + wrf_max(kZero, qs_r[i]) +
                                  wrf_max(kZero, qg_r[i]);
                const Real moist_fac = kOne + kRvOverRd * qv_k;
                const Real ratio = (kRdOverP0 * theta * moist_fac) / alt_k;
                const Real p_full = kP0 * wrf_fast_pow_exp_log(ratio, kGamma);
                al_r[i] = al_k;
                alt_r[i] = alt_k;
                p_r[i] = p_full - pb_k;
                rho_r[i] = (kOne + qt_k) / alt_k;
                temp_r[i] = (p_full * alt_k) * kInvRd / moist_fac;
                z_r[i] = ((phb_lo[i] + ph_lo[i]) + (phb_hi[i] + ph_hi[i])) * kHalfInvG;
            }
            if (save_t0_old) {
                Real* __restrict__ t_old_r = &t_old(k, j, 0);
                Real* __restrict__ ph_old_r = &ph_old(k, j, 0);
                WRF_IVDEP
                for (int i = 0; i < nx; ++i) {
                    t_old_r[i] = t_r[i];
                    ph_old_r[i] = ph_lo[i];
                }
                if (k == nz - 1) {
                    Real* __restrict__ ph_old_top = &ph_old(nz, j, 0);
                    WRF_IVDEP
                    for (int i = 0; i < nx; ++i) ph_old_top[i] = ph_hi[i];
                }
            }
        });
        return;
    }
#endif
    {
        parallel_for_3d("p_and_rho_eos", 0, nz, 0, ny, 0, nx, KOKKOS_LAMBDA(int k, int j, int i) {
            const Real mu_val = mu(j, i);
            const Real c1h_k = c1h(k), c2h_k = c2h(k);
            const Real mut_val = mut_hyb(mut(j, i), c1h_k, c2h_k);
            const Real alb_k = alb(k, j, i);
            const Real ph_lo = ph(k, j, i), ph_hi = ph(k + 1, j, i);
            const Real al_k = (-rdnw(k) * (ph_hi - ph_lo) - (c1h_k * mu_val) * alb_k) / mut_val;
            const Real alt_k = wrf_max(kMinAlt, alb_k + al_k);
            const Real t_k = t(k, j, i);
            const Real theta = wrf_max(kMinTheta, t_k + kTBase);
            const Real qv_k = wrf_max(kZero, qv(k, j, i));
            const Real qt_k = qv_k + wrf_max(kZero, qc(k, j, i)) + wrf_max(kZero, qr(k, j, i)) +
                              wrf_max(kZero, qi(k, j, i)) + wrf_max(kZero, qs(k, j, i)) +
                              wrf_max(kZero, qg(k, j, i));
            const Real moist_fac = kOne + kRvOverRd * qv_k;
            const Real p_full = kP0 * wrf_fast_pow_exp_log((kRdOverP0 * theta * moist_fac) / alt_k, kGamma);
            al(k, j, i) = al_k;
            alt(k, j, i) = alt_k;
            p(k, j, i) = p_full - pb(k, j, i);
            rho(k, j, i) = (kOne + qt_k) / alt_k;
            temp(k, j, i) = (p_full * alt_k) * kInvRd / moist_fac;
            z(k, j, i) = ((phb(k, j, i) + ph_lo) + (phb(k + 1, j, i) + ph_hi)) * kHalfInvG;
            if (save_t0_old) {
                t_old(k, j, i) = t_k;
                ph_old(k, j, i) = ph_lo;
                if (k == nz - 1) ph_old(nz, j, i) = ph_hi;
            }
        });
    }
}

void compute_ww_kernel(DomainState& s, Real inv_dx, Real inv_dy, Real inv_c1h_int) {
    const int nz = s.nz, ny = s.ny, nx = s.nx;
    auto c1h = s.c1h.const_view();
    auto c2h = s.c2h.const_view();
    auto dnw = s.dnw.const_view();
    auto mut = s.mut.const_view();
    auto msft = s.msft.const_view();
    auto msfu = s.msfu.const_view();
    auto msfv = s.msfv.const_view();
    auto u = s.u.const_view();
    auto v = s.v.const_view();
    auto div3d = s.div3d.view();
    auto ww = s.ww.view();

#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP) && !defined(KOKKOS_ENABLE_SYCL)
    if constexpr (kIsHostExec) {
        if (nz <= kMaxNz && nx <= kMaxStackNx) {
            Kokkos::parallel_for("ww_fused", Kokkos::RangePolicy<ExecSpace>(0, ny), KOKKOS_LAMBDA(int j) {
                const int jm1 = (j > 0) ? (j - 1) : 0;
                const int jp1 = (j + 1 < ny) ? (j + 1) : (ny - 1);
                const Real* __restrict__ mut_c_r = &mut(j, 0);
                const Real* __restrict__ mut_s_r = &mut(jm1, 0);
                const Real* __restrict__ mut_n_r = &mut(jp1, 0);
                const Real* __restrict__ msft_r = &msft(j, 0);
                const Real* __restrict__ msfu_r = &msfu(j, 0);
                const Real* __restrict__ msfv_s = &msfv(j, 0);
                const Real* __restrict__ msfv_n = &msfv(j + 1, 0);
                Real div_row[kMaxNz * kMaxStackNx];

                for (int k = 0; k < nz; ++k) {
                    const Real c1h_k = c1h(k), c2h_k = c2h(k);
                    const Real* __restrict__ u_r = &u(k, j, 0);
                    const Real* __restrict__ vs_r = &v(k, j, 0);
                    const Real* __restrict__ vn_r = &v(k, j + 1, 0);
                    Real* __restrict__ dr = div_row + k * nx;
                    if (nx > 0) {
                        const int ip1 = (nx > 1) ? 1 : 0;
                        const Real mut_c = mut_hyb(mut_c_r[0], c1h_k, c2h_k);
                        const Real uc_w = mut_c * u_r[0] / msfu_r[0];
                        const Real uc_e = kHalf * (mut_c + mut_hyb(mut_c_r[ip1], c1h_k, c2h_k)) * u_r[1] / msfu_r[1];
                        const Real vc_s = kHalf * (mut_hyb(mut_s_r[0], c1h_k, c2h_k) + mut_c) * vs_r[0] / msfv_s[0];
                        const Real vc_n = kHalf * (mut_c + mut_hyb(mut_n_r[0], c1h_k, c2h_k)) * vn_r[0] / msfv_n[0];
                        const Real m = msft_r[0];
                        dr[0] = (m * m) * ((uc_e - uc_w) * inv_dx + (vc_n - vc_s) * inv_dy);
                    }
                    WRF_IVDEP
                    for (int i = 1; i < nx - 1; ++i) {
                        const Real mut_c = mut_hyb(mut_c_r[i], c1h_k, c2h_k);
                        const Real mut_uw = kHalf * (mut_hyb(mut_c_r[i - 1], c1h_k, c2h_k) + mut_c);
                        const Real mut_ue = kHalf * (mut_c + mut_hyb(mut_c_r[i + 1], c1h_k, c2h_k));
                        const Real mut_vs = kHalf * (mut_hyb(mut_s_r[i], c1h_k, c2h_k) + mut_c);
                        const Real mut_vn = kHalf * (mut_c + mut_hyb(mut_n_r[i], c1h_k, c2h_k));
                        const Real m = msft_r[i];
                        dr[i] = (m * m) * ((mut_ue * u_r[i + 1] / msfu_r[i + 1] - mut_uw * u_r[i] / msfu_r[i]) * inv_dx +
                                           (mut_vn * vn_r[i] / msfv_n[i] - mut_vs * vs_r[i] / msfv_s[i]) * inv_dy);
                    }
                    if (nx > 1) {
                        const int i = nx - 1;
                        const Real mut_c = mut_hyb(mut_c_r[i], c1h_k, c2h_k);
                        const Real uc_w = kHalf * (mut_hyb(mut_c_r[i - 1], c1h_k, c2h_k) + mut_c) * u_r[i] / msfu_r[i];
                        const Real uc_e = mut_c * u_r[i + 1] / msfu_r[i + 1];
                        const Real vc_s = kHalf * (mut_hyb(mut_s_r[i], c1h_k, c2h_k) + mut_c) * vs_r[i] / msfv_s[i];
                        const Real vc_n = kHalf * (mut_c + mut_hyb(mut_n_r[i], c1h_k, c2h_k)) * vn_r[i] / msfv_n[i];
                        const Real m = msft_r[i];
                        dr[i] = (m * m) * ((uc_e - uc_w) * inv_dx + (vc_n - vc_s) * inv_dy);
                    }
                }
                Real dmu_dt[kMaxStackNx];
                Real ww_c[kMaxStackNx];
                WRF_IVDEP
                for (int i = 0; i < nx; ++i) { dmu_dt[i] = kZero; ww_c[i] = kZero; }
                for (int k = 0; k < nz; ++k) {
                    const Real dnw_k = dnw(k);
                    const Real* __restrict__ dr = div_row + k * nx;
                    WRF_IVDEP
                    for (int i = 0; i < nx; ++i) dmu_dt[i] += dr[i] * dnw_k;
                }
                Real* __restrict__ ww0 = &ww(0, j, 0);
                WRF_IVDEP
                for (int i = 0; i < nx; ++i) ww0[i] = kZero;
                for (int k = 0; k < nz; ++k) {
                    const Real dnw_k = dnw(k);
                    const Real w_c1h = c1h(k) * inv_c1h_int;
                    const Real* __restrict__ dr = div_row + k * nx;
                    Real* __restrict__ wwp = &ww(k + 1, j, 0);
                    WRF_IVDEP
                    for (int i = 0; i < nx; ++i) {
                        ww_c[i] -= (w_c1h * dmu_dt[i] + dr[i]) * dnw_k;
                        wwp[i] = ww_c[i];
                    }
                }
                Real* __restrict__ wwt = &ww(nz, j, 0);
                WRF_IVDEP
                for (int i = 0; i < nx; ++i) wwt[i] = kZero;
            });
            return;
        }
    }
#endif

    parallel_for_3d("ww_div", 0, nz, 0, ny, 0, nx, KOKKOS_LAMBDA(int k, int j, int i) {
        const int jm1 = (j > 0) ? (j - 1) : 0;
        const int jp1 = (j + 1 < ny) ? (j + 1) : (ny - 1);
        const int im1 = (i > 0) ? (i - 1) : 0;
        const int ip1 = (i + 1 < nx) ? (i + 1) : (nx - 1);
        const Real c1h_k = c1h(k), c2h_k = c2h(k);
        const Real mut_c = mut_hyb(mut(j, i), c1h_k, c2h_k);
        const Real mut_uw = kHalf * (mut_hyb(mut(j, im1), c1h_k, c2h_k) + mut_c);
        const Real mut_ue = kHalf * (mut_c + mut_hyb(mut(j, ip1), c1h_k, c2h_k));
        const Real mut_vs = kHalf * (mut_hyb(mut(jm1, i), c1h_k, c2h_k) + mut_c);
        const Real mut_vn = kHalf * (mut_c + mut_hyb(mut(jp1, i), c1h_k, c2h_k));
        const Real msft_c = msft(j, i);
        div3d(k, j, i) = (msft_c * msft_c) * (
            (mut_ue * u(k, j, i + 1) / msfu(j, i + 1) - mut_uw * u(k, j, i) / msfu(j, i)) * inv_dx +
            (mut_vn * v(k, j + 1, i) / msfv(j + 1, i) - mut_vs * v(k, j, i) / msfv(j, i)) * inv_dy);
    });
    parallel_for_2d("ww_integrate", 0, ny, 0, nx, KOKKOS_LAMBDA(int j, int i) {
        Real dmu_dt = kZero;
        for (int k = 0; k < nz; ++k) dmu_dt += div3d(k, j, i) * dnw(k);
        Real ww_k = kZero;
        ww(0, j, i) = kZero;
        for (int k = 0; k < nz; ++k) {
            ww_k -= (c1h(k) * inv_c1h_int * dmu_dt + div3d(k, j, i)) * dnw(k);
            ww(k + 1, j, i) = ww_k;
        }
        ww(nz, j, i) = kZero;
    });
}

void compute_hydro_and_eos_fused(DomainState& s, bool save_t0_old) {
    const Real inv_dx = kOne / s.dx;
    const Real inv_dy = kOne / s.dy;
    const Real inv_c1h_int = compute_inv_c1h_integral(s);
    update_mut_kernel(s);
    p_and_rho_kernel(s, save_t0_old);
    if (save_t0_old) {
#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP) && !defined(KOKKOS_ENABLE_SYCL)
        if constexpr (kIsHostExec) {
            const int nz = s.nz, ny = s.ny, nx = s.nx;
            auto u_d = s.u_old.view(), v_d = s.v_old.view(), w_d = s.w_old.view();
            auto u_s = s.u.const_view(), v_s = s.v.const_view(), w_s = s.w.const_view();
            auto mu_d = s.mu_old.view();
            auto mu_s = s.mu.const_view();
            Kokkos::parallel_for("save_t0_uvwm", Kokkos::RangePolicy<ExecSpace>(0, nz + 1), KOKKOS_LAMBDA(int k) {
                if (k < nz) {
                    std::memcpy(&u_d(k, 0, 0), &u_s(k, 0, 0), static_cast<std::size_t>(ny) * static_cast<std::size_t>(nx + 1) * sizeof(Real));
                    std::memcpy(&v_d(k, 0, 0), &v_s(k, 0, 0), static_cast<std::size_t>(ny + 1) * static_cast<std::size_t>(nx) * sizeof(Real));
                }
                std::memcpy(&w_d(k, 0, 0), &w_s(k, 0, 0), static_cast<std::size_t>(ny) * static_cast<std::size_t>(nx) * sizeof(Real));
                if (k == 0) {
                    std::memcpy(&mu_d(0, 0), &mu_s(0, 0), static_cast<std::size_t>(ny) * static_cast<std::size_t>(nx) * sizeof(Real));
                }
            });
        } else {
            Kokkos::deep_copy(s.u_old.view(), s.u.view());
            Kokkos::deep_copy(s.v_old.view(), s.v.view());
            Kokkos::deep_copy(s.w_old.view(), s.w.view());
            Kokkos::deep_copy(s.mu_old.view(), s.mu.view());
        }
#else
        Kokkos::deep_copy(s.u_old.view(), s.u.view());
        Kokkos::deep_copy(s.v_old.view(), s.v.view());
        Kokkos::deep_copy(s.w_old.view(), s.w.view());
        Kokkos::deep_copy(s.mu_old.view(), s.mu.view());
#endif
    }
    compute_ww_kernel(s, inv_dx, inv_dy, inv_c1h_int);
    if (save_t0_old) {
        Kokkos::deep_copy(s.scratch_w.view(), s.ww.view());
    }
}

void advect_momentum_impl(DomainState& s) {
    const int nz = s.nz, ny = s.ny, nx = s.nx;
    const Real inv_dx = kOne / s.dx;
    const Real inv_dy = kOne / s.dy;
    constexpr Real kMinD = static_cast<Real>(1e-12);

    auto u = s.u.const_view();
    auto v = s.v.const_view();
    auto w = s.w.const_view();
    auto ww = s.ww.const_view();
    auto ph = s.ph.const_view();
    auto phb = s.phb.const_view();
    auto t = s.t.const_view();
    auto mut = s.mut.const_view();
    auto mub = s.mub.const_view();
    auto mu = s.mu.const_view();
    auto msft = s.msft.const_view();
    auto msfu = s.msfu.const_view();
    auto msfv = s.msfv.const_view();
    auto c1h = s.c1h.const_view();
    auto c2h = s.c2h.const_view();
    auto c1f = s.c1f.const_view();
    auto c2f = s.c2f.const_view();
    auto dnw = s.dnw.const_view();
    auto dn = s.dn.const_view();
    auto u_tend = s.u_tend.view();
    auto v_tend = s.v_tend.view();
    auto w_tend = s.w_tend.view();
    auto ph_tend = s.ph_tend.view();
    auto t_tend = s.t_tend.view();

#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP) && !defined(KOKKOS_ENABLE_SYCL)
    if constexpr (kIsHostExec) {
        if (nx + 2 <= kMaxStackNx) {
            // Fused 5-field momentum & theta advection in ONE parallel launch (5*nz+2 tasks, ~2% imbalance, -4 barriers/stage!)
            const int total_tasks = 5 * nz + 2;
            Kokkos::parallel_for("adv_mom_all_h", Kokkos::RangePolicy<ExecSpace>(0, total_tasks), KOKKOS_LAMBDA(int task) {
                Real xv[kMaxStackNx], xf[kMaxStackNx];
                Real y_a[kMaxStackNx], y_b[kMaxStackNx];
                Real vn_a[kMaxStackNx], vn_b[kMaxStackNx];
                Real* yp = y_a; Real* yn = y_b;
                Real* vnp = vn_a; Real* vnn = vn_b;

                if (task < nz) {
                    // 1. U-momentum advection
                    const int k = task;
                    const Real inv_dnw_abs = kOne / wrf_max(kMinD, Kokkos::abs(dnw(k)));
                    const Real c1h_k = c1h(k), c2h_k = c2h(k);
                    const bool z_int = (k >= 2 && k <= nz - 3);
                    const int i_lo = (nx < 3) ? nx : 3;
                    const int i_hi = (nx - 2 > i_lo) ? (nx - 2) : i_lo;
                    bool have_y_prev = false;

                    for (int j = 0; j < ny; ++j) {
                        const Real* __restrict__ u_r = &u(k, j, 0);
                        const Real* __restrict__ v_s = &v(k, j, 0);
                        const Real* __restrict__ v_n = &v(k, j + 1, 0);
                        const Real* __restrict__ ww_b = &ww(k, j, 0);
                        const Real* __restrict__ ww_t = &ww(k + 1, j, 0);
                        const Real* __restrict__ msfu_r = &msfu(j, 0);
                        const Real* __restrict__ mut_r = &mut(j, 0);
                        Real* __restrict__ out_r = &u_tend(k, j, 0);
                        out_r[0] = kZero;
                        out_r[nx] = kZero;

                        auto do_u = [&](int i) {
                            const Real uc = u_r[i];
                            const Real msfu_c = msfu_r[i];
                            const Real inv_mut_u = kOne / mut_hyb(kHalf * (mut_r[i - 1] + mut_r[i]), c1h_k, c2h_k);
                            const Real u_l = kHalf * (u_r[i - 1] + uc);
                            const Real u_rgt = kHalf * (uc + u_r[i + 1]);
                            const Real ul_f = face_val_1d_h(i, nx + 1, u_l, [&](int ii) { return u_r[ii]; });
                            const Real ur_f = face_val_1d_h(i + 1, nx + 1, u_rgt, [&](int ii) { return u_r[ii]; });
                            const Real adv_x = -msfu_c * ((u_rgt * (ur_f - uc) - u_l * (ul_f - uc)) * inv_dx);
                            const Real v_s_c = kHalf * (v_s[i - 1] + v_s[i]);
                            const Real v_n_c = kHalf * (v_n[i - 1] + v_n[i]);
                            const Real us_f = face_val_1d_h(j, ny, v_s_c, [&](int jj) { return u(k, jj, i); });
                            const Real un_f = face_val_1d_h(j + 1, ny, v_n_c, [&](int jj) { return u(k, jj, i); });
                            const Real adv_y = -msfu_c * ((v_n_c * (un_f - uc) - v_s_c * (us_f - uc)) * inv_dy);
                            const Real wb = -kHalf * (ww_b[i - 1] + ww_b[i]) * inv_mut_u;
                            const Real wt = -kHalf * (ww_t[i - 1] + ww_t[i]) * inv_mut_u;
                            const Real ub_f = (k == 0) ? uc : face_val_1d_v(k, nz, wb, [&](int kk) { return u(kk, j, i); });
                            const Real ut_f = (k == nz - 1) ? uc : face_val_1d_v(k + 1, nz, wt, [&](int kk) { return u(kk, j, i); });
                            out_r[i] = adv_x + adv_y - ((wt * (ut_f - uc) - wb * (ub_f - uc)) * inv_dnw_abs);
                        };

                        if (j >= 3 && j <= ny - 4 && z_int && i_hi > i_lo) {
                            Real* __restrict__ yp_r = yp;
                            Real* __restrict__ yn_r = yn;
                            Real* __restrict__ vnp_r = vnp;
                            Real* __restrict__ vnn_r = vnn;
                            Real* __restrict__ xv_r = xv;
                            Real* __restrict__ xf_r = xf;
                            const Real* __restrict__ u_ym3 = &u(k, j - 3, 0);
                            const Real* __restrict__ u_ym2 = &u(k, j - 2, 0);
                            const Real* __restrict__ u_ym1 = &u(k, j - 1, 0);
                            const Real* __restrict__ u_yp1 = &u(k, j + 1, 0);
                            const Real* __restrict__ u_yp2 = &u(k, j + 2, 0);
                            const Real* __restrict__ u_yp3 = &u(k, j + 3, 0);
                            const Real* __restrict__ u_zm2 = &u(k - 2, j, 0);
                            const Real* __restrict__ u_zm1 = &u(k - 1, j, 0);
                            const Real* __restrict__ u_zp1 = &u(k + 1, j, 0);
                            const Real* __restrict__ u_zp2 = &u(k + 2, j, 0);
                            for (int i = 1; i < i_lo; ++i) do_u(i);
                            if (!have_y_prev) {
                                WRF_IVDEP
                                for (int i = i_lo; i < i_hi; ++i) {
                                    const Real vsc = kHalf * (v_s[i - 1] + v_s[i]);
                                    vnp_r[i] = vsc;
                                    yp_r[i] = reconstruct_5th_upwind(u_ym3[i], u_ym2[i], u_ym1[i], u_r[i], u_yp1[i], u_yp2[i], vsc);
                                }
                                have_y_prev = true;
                            }
                            WRF_IVDEP
                            for (int i = i_lo; i <= i_hi; ++i) {
                                const Real vel = kHalf * (u_r[i - 1] + u_r[i]);
                                xv_r[i] = vel;
                                xf_r[i] = reconstruct_5th_upwind(u_r[i - 3], u_r[i - 2], u_r[i - 1], u_r[i], u_r[i + 1], u_r[i + 2], vel);
                            }
                            WRF_IVDEP
                            for (int i = i_lo; i < i_hi; ++i) {
                                const Real uc = u_r[i];
                                const Real msfu_c = msfu_r[i];
                                const Real inv_mut_u = kOne / mut_hyb(kHalf * (mut_r[i - 1] + mut_r[i]), c1h_k, c2h_k);
                                const Real adv_x = -msfu_c * ((xv_r[i + 1] * (xf_r[i + 1] - uc) - xv_r[i] * (xf_r[i] - uc)) * inv_dx);
                                const Real vnc = kHalf * (v_n[i - 1] + v_n[i]);
                                const Real unf = reconstruct_5th_upwind(u_ym2[i], u_ym1[i], uc, u_yp1[i], u_yp2[i], u_yp3[i], vnc);
                                yn_r[i] = unf; vnn_r[i] = vnc;
                                const Real adv_y = -msfu_c * ((vnc * (unf - uc) - vnp_r[i] * (yp_r[i] - uc)) * inv_dy);
                                const Real wb = -kHalf * (ww_b[i - 1] + ww_b[i]) * inv_mut_u;
                                const Real wt = -kHalf * (ww_t[i - 1] + ww_t[i]) * inv_mut_u;
                                const Real ub_f = reconstruct_3rd_upwind(u_zm2[i], u_zm1[i], uc, u_zp1[i], wb);
                                const Real ut_f = reconstruct_3rd_upwind(u_zm1[i], uc, u_zp1[i], u_zp2[i], wt);
                                out_r[i] = adv_x + adv_y - ((wt * (ut_f - uc) - wb * (ub_f - uc)) * inv_dnw_abs);
                            }
                            std::swap(yp, yn); std::swap(vnp, vnn);
                            for (int i = i_hi; i < nx; ++i) do_u(i);
                        } else {
                            for (int i = 1; i < nx; ++i) do_u(i);
                            have_y_prev = false;
                        }
                    }
                } else if (task < 2 * nz) {
                    // 2. V-momentum advection
                    const int k = task - nz;
                    const Real inv_dnw_abs = kOne / wrf_max(kMinD, Kokkos::abs(dnw(k)));
                    const Real c1h_k = c1h(k), c2h_k = c2h(k);
                    const bool z_int = (k >= 2 && k <= nz - 3);
                    const int i_lo = (nx < 3) ? nx : 3;
                    const int i_hi = (nx - 3 > i_lo) ? (nx - 3) : i_lo;
                    bool have_y_prev = false;
                    Real* __restrict__ vt0 = &v_tend(k, 0, 0);
                    Real* __restrict__ vtn = &v_tend(k, ny, 0);
                    WRF_IVDEP
                    for (int i = 0; i < nx; ++i) { vt0[i] = kZero; vtn[i] = kZero; }

                    for (int j = 1; j < ny; ++j) {
                        const Real* __restrict__ v_r = &v(k, j, 0);
                        const Real* __restrict__ u_s = &u(k, j - 1, 0);
                        const Real* __restrict__ u_n = &u(k, j, 0);
                        const Real* __restrict__ ww_bs = &ww(k, j - 1, 0);
                        const Real* __restrict__ ww_bn = &ww(k, j, 0);
                        const Real* __restrict__ ww_ts = &ww(k + 1, j - 1, 0);
                        const Real* __restrict__ ww_tn = &ww(k + 1, j, 0);
                        const Real* __restrict__ msfv_r = &msfv(j, 0);
                        const Real* __restrict__ mut_s = &mut(j - 1, 0);
                        const Real* __restrict__ mut_n = &mut(j, 0);
                        Real* __restrict__ out_r = &v_tend(k, j, 0);

                        auto do_v = [&](int i) {
                            const Real vc = v_r[i];
                            const Real msfv_c = msfv_r[i];
                            const Real inv_mut_v = kOne / mut_hyb(kHalf * (mut_s[i] + mut_n[i]), c1h_k, c2h_k);
                            const Real u_w = kHalf * (u_s[i] + u_n[i]);
                            const Real u_e = kHalf * (u_s[i + 1] + u_n[i + 1]);
                            const Real vw_f = face_val_1d_h(i, nx, u_w, [&](int ii) { return v_r[ii]; });
                            const Real ve_f = face_val_1d_h(i + 1, nx, u_e, [&](int ii) { return v_r[ii]; });
                            const Real adv_x = -msfv_c * ((u_e * (ve_f - vc) - u_w * (vw_f - vc)) * inv_dx);
                            const Real vsc = kHalf * (v(k, j - 1, i) + vc);
                            const Real vnc = kHalf * (vc + v(k, j + 1, i));
                            const Real vs_f = face_val_1d_h(j, ny + 1, vsc, [&](int jj) { return v(k, jj, i); });
                            const Real vn_f = face_val_1d_h(j + 1, ny + 1, vnc, [&](int jj) { return v(k, jj, i); });
                            const Real adv_y = -msfv_c * ((vnc * (vn_f - vc) - vsc * (vs_f - vc)) * inv_dy);
                            const Real wb = -kHalf * (ww_bs[i] + ww_bn[i]) * inv_mut_v;
                            const Real wt = -kHalf * (ww_ts[i] + ww_tn[i]) * inv_mut_v;
                            const Real vb_f = (k == 0) ? vc : face_val_1d_v(k, nz, wb, [&](int kk) { return v(kk, j, i); });
                            const Real vt_f = (k == nz - 1) ? vc : face_val_1d_v(k + 1, nz, wt, [&](int kk) { return v(kk, j, i); });
                            out_r[i] = adv_x + adv_y - ((wt * (vt_f - vc) - wb * (vb_f - vc)) * inv_dnw_abs);
                        };

                        if (j >= 3 && j <= ny - 3 && z_int && i_hi > i_lo) {
                            Real* __restrict__ yp_r = yp;
                            Real* __restrict__ yn_r = yn;
                            Real* __restrict__ vnp_r = vnp;
                            Real* __restrict__ vnn_r = vnn;
                            Real* __restrict__ xv_r = xv;
                            Real* __restrict__ xf_r = xf;
                            const Real* __restrict__ v_ym3 = &v(k, j - 3, 0);
                            const Real* __restrict__ v_ym2 = &v(k, j - 2, 0);
                            const Real* __restrict__ v_ym1 = &v(k, j - 1, 0);
                            const Real* __restrict__ v_yp1 = &v(k, j + 1, 0);
                            const Real* __restrict__ v_yp2 = &v(k, j + 2, 0);
                            const Real* __restrict__ v_yp3 = &v(k, j + 3, 0);
                            const Real* __restrict__ v_zm2 = &v(k - 2, j, 0);
                            const Real* __restrict__ v_zm1 = &v(k - 1, j, 0);
                            const Real* __restrict__ v_zp1 = &v(k + 1, j, 0);
                            const Real* __restrict__ v_zp2 = &v(k + 2, j, 0);
                            for (int i = 0; i < i_lo; ++i) do_v(i);
                            if (!have_y_prev) {
                                WRF_IVDEP
                                for (int i = i_lo; i < i_hi; ++i) {
                                    const Real vsc = kHalf * (v_ym1[i] + v_r[i]);
                                    vnp_r[i] = vsc;
                                    yp_r[i] = reconstruct_5th_upwind(v_ym3[i], v_ym2[i], v_ym1[i], v_r[i], v_yp1[i], v_yp2[i], vsc);
                                }
                                have_y_prev = true;
                            }
                            WRF_IVDEP
                            for (int i = i_lo; i <= i_hi; ++i) {
                                const Real vel = kHalf * (u_s[i] + u_n[i]);
                                xv_r[i] = vel;
                                xf_r[i] = reconstruct_5th_upwind(v_r[i - 3], v_r[i - 2], v_r[i - 1], v_r[i], v_r[i + 1], v_r[i + 2], vel);
                            }
                            WRF_IVDEP
                            for (int i = i_lo; i < i_hi; ++i) {
                                const Real vc = v_r[i];
                                const Real msfv_c = msfv_r[i];
                                const Real inv_mut_v = kOne / mut_hyb(kHalf * (mut_s[i] + mut_n[i]), c1h_k, c2h_k);
                                const Real adv_x = -msfv_c * ((xv_r[i + 1] * (xf_r[i + 1] - vc) - xv_r[i] * (xf_r[i] - vc)) * inv_dx);
                                const Real vnc = kHalf * (vc + v_yp1[i]);
                                const Real vnf = reconstruct_5th_upwind(v_ym2[i], v_ym1[i], vc, v_yp1[i], v_yp2[i], v_yp3[i], vnc);
                                yn_r[i] = vnf; vnn_r[i] = vnc;
                                const Real adv_y = -msfv_c * ((vnc * (vnf - vc) - vnp_r[i] * (yp_r[i] - vc)) * inv_dy);
                                const Real wb = -kHalf * (ww_bs[i] + ww_bn[i]) * inv_mut_v;
                                const Real wt = -kHalf * (ww_ts[i] + ww_tn[i]) * inv_mut_v;
                                const Real vb_f = reconstruct_3rd_upwind(v_zm2[i], v_zm1[i], vc, v_zp1[i], wb);
                                const Real vt_f = reconstruct_3rd_upwind(v_zm1[i], vc, v_zp1[i], v_zp2[i], wt);
                                out_r[i] = adv_x + adv_y - ((wt * (vt_f - vc) - wb * (vb_f - vc)) * inv_dnw_abs);
                            }
                            std::swap(yp, yn); std::swap(vnp, vnn);
                            for (int i = i_hi; i < nx; ++i) do_v(i);
                        } else {
                            for (int i = 0; i < nx; ++i) do_v(i);
                            have_y_prev = false;
                        }
                    }
                } else if (task < 3 * nz + 1) {
                    // 3. W-momentum advection
                    const int k = task - 2 * nz;
                    if (k == 0 || k == nz) {
                        std::memset(&w_tend(k, 0, 0), 0, static_cast<std::size_t>(ny) * static_cast<std::size_t>(nx) * sizeof(Real));
                        return;
                    }
                    const Real inv_dn_abs = kOne / wrf_max(kMinD, Kokkos::abs(dn(k)));
                    const Real c1f_k = c1f(k), c2f_k = c2f(k);
                    const bool z_int = (k >= 2 && k <= nz - 2);
                    const int i_lo = (nx < 3) ? nx : 3;
                    const int i_hi = (nx - 3 > i_lo) ? (nx - 3) : i_lo;
                    bool have_y_prev = false;

                    for (int j = 0; j < ny; ++j) {
                        const Real* __restrict__ w_r = &w(k, j, 0);
                        const Real* __restrict__ u_lo = &u(k - 1, j, 0);
                        const Real* __restrict__ u_hi = &u(k, j, 0);
                        const Real* __restrict__ v_ls = &v(k - 1, j, 0);
                        const Real* __restrict__ v_hs = &v(k, j, 0);
                        const Real* __restrict__ v_ln = &v(k - 1, j + 1, 0);
                        const Real* __restrict__ v_hn = &v(k, j + 1, 0);
                        const Real* __restrict__ ww_m = &ww(k - 1, j, 0);
                        const Real* __restrict__ ww_0 = &ww(k, j, 0);
                        const Real* __restrict__ ww_p = &ww(k + 1, j, 0);
                        const Real* __restrict__ msft_r = &msft(j, 0);
                        const Real* __restrict__ mut_r = &mut(j, 0);
                        Real* __restrict__ out_r = &w_tend(k, j, 0);

                        auto do_w = [&](int i) {
                            const Real wc = w_r[i];
                            const Real msft_c = msft_r[i];
                            const Real inv_mut_c = kOne / mut_hyb(mut_r[i], c1f_k, c2f_k);
                            const Real u_w = kHalf * (u_lo[i] + u_hi[i]);
                            const Real u_e = kHalf * (u_lo[i + 1] + u_hi[i + 1]);
                            const Real ww_f = face_val_1d_h(i, nx, u_w, [&](int ii) { return w_r[ii]; });
                            const Real we_f = face_val_1d_h(i + 1, nx, u_e, [&](int ii) { return w_r[ii]; });
                            const Real adv_x = -msft_c * ((u_e * (we_f - wc) - u_w * (ww_f - wc)) * inv_dx);
                            const Real vsc = kHalf * (v_ls[i] + v_hs[i]);
                            const Real vnc = kHalf * (v_ln[i] + v_hn[i]);
                            const Real ws_f = face_val_1d_h(j, ny, vsc, [&](int jj) { return w(k, jj, i); });
                            const Real wn_f = face_val_1d_h(j + 1, ny, vnc, [&](int jj) { return w(k, jj, i); });
                            const Real adv_y = -msft_c * ((vnc * (wn_f - wc) - vsc * (ws_f - wc)) * inv_dy);
                            const Real wb = -kHalf * (ww_m[i] + ww_0[i]) * inv_mut_c;
                            const Real wt = -kHalf * (ww_0[i] + ww_p[i]) * inv_mut_c;
                            const Real wzb = face_val_1d_v(k, nz + 1, wb, [&](int kk) { return w(kk, j, i); });
                            const Real wzt = face_val_1d_v(k + 1, nz + 1, wt, [&](int kk) { return w(kk, j, i); });
                            out_r[i] = adv_x + adv_y - ((wt * (wzt - wc) - wb * (wzb - wc)) * inv_dn_abs);
                        };

                        if (j >= 3 && j <= ny - 4 && z_int && i_hi > i_lo) {
                            Real* __restrict__ yp_r = yp;
                            Real* __restrict__ yn_r = yn;
                            Real* __restrict__ vnp_r = vnp;
                            Real* __restrict__ vnn_r = vnn;
                            Real* __restrict__ xv_r = xv;
                            Real* __restrict__ xf_r = xf;
                            const Real* __restrict__ w_ym3 = &w(k, j - 3, 0);
                            const Real* __restrict__ w_ym2 = &w(k, j - 2, 0);
                            const Real* __restrict__ w_ym1 = &w(k, j - 1, 0);
                            const Real* __restrict__ w_yp1 = &w(k, j + 1, 0);
                            const Real* __restrict__ w_yp2 = &w(k, j + 2, 0);
                            const Real* __restrict__ w_yp3 = &w(k, j + 3, 0);
                            const Real* __restrict__ w_zm2 = &w(k - 2, j, 0);
                            const Real* __restrict__ w_zm1 = &w(k - 1, j, 0);
                            const Real* __restrict__ w_zp1 = &w(k + 1, j, 0);
                            const Real* __restrict__ w_zp2 = &w(k + 2, j, 0);
                            for (int i = 0; i < i_lo; ++i) do_w(i);
                            if (!have_y_prev) {
                                WRF_IVDEP
                                for (int i = i_lo; i < i_hi; ++i) {
                                    const Real vsc = kHalf * (v_ls[i] + v_hs[i]);
                                    vnp_r[i] = vsc;
                                    yp_r[i] = reconstruct_5th_upwind(w_ym3[i], w_ym2[i], w_ym1[i], w_r[i], w_yp1[i], w_yp2[i], vsc);
                                }
                                have_y_prev = true;
                            }
                            WRF_IVDEP
                            for (int i = i_lo; i <= i_hi; ++i) {
                                const Real vel = kHalf * (u_lo[i] + u_hi[i]);
                                xv_r[i] = vel;
                                xf_r[i] = reconstruct_5th_upwind(w_r[i - 3], w_r[i - 2], w_r[i - 1], w_r[i], w_r[i + 1], w_r[i + 2], vel);
                            }
                            WRF_IVDEP
                            for (int i = i_lo; i < i_hi; ++i) {
                                const Real wc = w_r[i];
                                const Real msft_c = msft_r[i];
                                const Real inv_mut_c = kOne / mut_hyb(mut_r[i], c1f_k, c2f_k);
                                const Real adv_x = -msft_c * ((xv_r[i + 1] * (xf_r[i + 1] - wc) - xv_r[i] * (xf_r[i] - wc)) * inv_dx);
                                const Real vnc = kHalf * (v_ln[i] + v_hn[i]);
                                const Real wnf = reconstruct_5th_upwind(w_ym2[i], w_ym1[i], wc, w_yp1[i], w_yp2[i], w_yp3[i], vnc);
                                yn_r[i] = wnf; vnn_r[i] = vnc;
                                const Real adv_y = -msft_c * ((vnc * (wnf - wc) - vnp_r[i] * (yp_r[i] - wc)) * inv_dy);
                                const Real wb = -kHalf * (ww_m[i] + ww_0[i]) * inv_mut_c;
                                const Real wt = -kHalf * (ww_0[i] + ww_p[i]) * inv_mut_c;
                                const Real wzb = reconstruct_3rd_upwind(w_zm2[i], w_zm1[i], wc, w_zp1[i], wb);
                                const Real wzt = reconstruct_3rd_upwind(w_zm1[i], wc, w_zp1[i], w_zp2[i], wt);
                                out_r[i] = adv_x + adv_y - ((wt * (wzt - wc) - wb * (wzb - wc)) * inv_dn_abs);
                            }
                            std::swap(yp, yn); std::swap(vnp, vnn);
                            for (int i = i_hi; i < nx; ++i) do_w(i);
                        } else {
                            for (int i = 0; i < nx; ++i) do_w(i);
                            have_y_prev = false;
                        }
                    }
                } else if (task < 4 * nz + 2) {
                    // 4. Geopotential advection
                    const int k = task - (3 * nz + 1);
                    if (k == 0) {
                        std::memset(&ph_tend(0, 0, 0), 0, static_cast<std::size_t>(ny) * static_cast<std::size_t>(nx) * sizeof(Real));
                        return;
                    }
                    const int km1 = k - 1;
                    const int kp0 = (k < nz) ? k : (nz - 1);
                    const int i_lo = (nx < 3) ? nx : 3;
                    const int i_hi = (nx - 3 > i_lo) ? (nx - 3) : i_lo;
                    bool have_y_prev = false;

                    for (int j = 0; j < ny; ++j) {
                        const Real* __restrict__ pb_r = &phb(k, j, 0);
                        const Real* __restrict__ ph_r = &ph(k, j, 0);
                        const Real* __restrict__ u_lo = &u(km1, j, 0);
                        const Real* __restrict__ u_hi = &u(kp0, j, 0);
                        const Real* __restrict__ v_ls = &v(km1, j, 0);
                        const Real* __restrict__ v_hs = &v(kp0, j, 0);
                        const Real* __restrict__ v_ln = &v(km1, j + 1, 0);
                        const Real* __restrict__ v_hn = &v(kp0, j + 1, 0);
                        const Real* __restrict__ msft_r = &msft(j, 0);
                        Real* __restrict__ out_r = &ph_tend(k, j, 0);

                        auto do_ph = [&](int i) {
                            const Real msft_c = msft_r[i];
                            const Real phc = pb_r[i] + ph_r[i];
                            const Real u_w = kHalf * (u_lo[i] + u_hi[i]);
                            const Real u_e = kHalf * (u_lo[i + 1] + u_hi[i + 1]);
                            const Real phw = face_val_1d_h(i, nx, u_w, [&](int ii) { return pb_r[ii] + ph_r[ii]; });
                            const Real phe = face_val_1d_h(i + 1, nx, u_e, [&](int ii) { return pb_r[ii] + ph_r[ii]; });
                            const Real adv_x = -msft_c * ((u_e * (phe - phc) - u_w * (phw - phc)) * inv_dx);
                            const Real vsc = kHalf * (v_ls[i] + v_hs[i]);
                            const Real vnc = kHalf * (v_ln[i] + v_hn[i]);
                            const Real phs = face_val_1d_h(j, ny, vsc, [&](int jj) { return phb(k, jj, i) + ph(k, jj, i); });
                            const Real phn = face_val_1d_h(j + 1, ny, vnc, [&](int jj) { return phb(k, jj, i) + ph(k, jj, i); });
                            out_r[i] = adv_x - msft_c * ((vnc * (phn - phc) - vsc * (phs - phc)) * inv_dy);
                        };

                        if (j >= 3 && j <= ny - 4 && i_hi > i_lo) {
                            Real* __restrict__ yp_r = yp;
                            Real* __restrict__ yn_r = yn;
                            Real* __restrict__ vnp_r = vnp;
                            Real* __restrict__ vnn_r = vnn;
                            Real* __restrict__ xv_r = xv;
                            Real* __restrict__ xf_r = xf;
                            const Real* __restrict__ pb_m3 = &phb(k, j - 3, 0); const Real* __restrict__ p_m3 = &ph(k, j - 3, 0);
                            const Real* __restrict__ pb_m2 = &phb(k, j - 2, 0); const Real* __restrict__ p_m2 = &ph(k, j - 2, 0);
                            const Real* __restrict__ pb_m1 = &phb(k, j - 1, 0); const Real* __restrict__ p_m1 = &ph(k, j - 1, 0);
                            const Real* __restrict__ pb_p1 = &phb(k, j + 1, 0); const Real* __restrict__ p_p1 = &ph(k, j + 1, 0);
                            const Real* __restrict__ pb_p2 = &phb(k, j + 2, 0); const Real* __restrict__ p_p2 = &ph(k, j + 2, 0);
                            const Real* __restrict__ pb_p3 = &phb(k, j + 3, 0); const Real* __restrict__ p_p3 = &ph(k, j + 3, 0);
                            for (int i = 0; i < i_lo; ++i) do_ph(i);
                            if (!have_y_prev) {
                                WRF_IVDEP
                                for (int i = i_lo; i < i_hi; ++i) {
                                    const Real vsc = kHalf * (v_ls[i] + v_hs[i]);
                                    vnp_r[i] = vsc;
                                    yp_r[i] = reconstruct_5th_upwind(
                                        pb_m3[i] + p_m3[i], pb_m2[i] + p_m2[i], pb_m1[i] + p_m1[i],
                                        pb_r[i] + ph_r[i], pb_p1[i] + p_p1[i], pb_p2[i] + p_p2[i], vsc);
                                }
                                have_y_prev = true;
                            }
                            WRF_IVDEP
                            for (int i = i_lo; i <= i_hi; ++i) {
                                const Real vel = kHalf * (u_lo[i] + u_hi[i]);
                                xv_r[i] = vel;
                                xf_r[i] = reconstruct_5th_upwind(
                                    pb_r[i - 3] + ph_r[i - 3], pb_r[i - 2] + ph_r[i - 2], pb_r[i - 1] + ph_r[i - 1],
                                    pb_r[i] + ph_r[i], pb_r[i + 1] + ph_r[i + 1], pb_r[i + 2] + ph_r[i + 2], vel);
                            }
                            WRF_IVDEP
                            for (int i = i_lo; i < i_hi; ++i) {
                                const Real msft_c = msft_r[i];
                                const Real phc = pb_r[i] + ph_r[i];
                                const Real adv_x = -msft_c * ((xv_r[i + 1] * (xf_r[i + 1] - phc) - xv_r[i] * (xf_r[i] - phc)) * inv_dx);
                                const Real vnc = kHalf * (v_ln[i] + v_hn[i]);
                                const Real phn = reconstruct_5th_upwind(
                                    pb_m2[i] + p_m2[i], pb_m1[i] + p_m1[i], phc,
                                    pb_p1[i] + p_p1[i], pb_p2[i] + p_p2[i], pb_p3[i] + p_p3[i], vnc);
                                yn_r[i] = phn; vnn_r[i] = vnc;
                                out_r[i] = adv_x - msft_c * ((vnc * (phn - phc) - vnp_r[i] * (yp_r[i] - phc)) * inv_dy);
                            }
                            std::swap(yp, yn); std::swap(vnp, vnn);
                            for (int i = i_hi; i < nx; ++i) do_ph(i);
                        } else {
                            for (int i = 0; i < nx; ++i) do_ph(i);
                            have_y_prev = false;
                        }
                    }
                } else {
                    // 5. Potential temperature perturbation `t` advection
                    const int k = task - (4 * nz + 2);
                    const Real inv_dnw_abs = kOne / wrf_max(kMinD, Kokkos::abs(dnw(k)));
                    const Real c1h_k = c1h(k), c2h_k = c2h(k);
                    const bool z_int = (k >= 2 && k <= nz - 3);
                    const int i_lo = (nx < 3) ? nx : 3;
                    const int i_hi = (nx - 3 > i_lo) ? (nx - 3) : i_lo;
                    bool have_y_prev = false;

                    for (int j = 0; j < ny; ++j) {
                        const Real* __restrict__ q_c = &t(k, j, 0);
                        const Real* __restrict__ u_r = &u(k, j, 0);
                        const Real* __restrict__ v_s = &v(k, j, 0);
                        const Real* __restrict__ v_n = &v(k, j + 1, 0);
                        const Real* __restrict__ ww_b = &ww(k, j, 0);
                        const Real* __restrict__ ww_t = &ww(k + 1, j, 0);
                        const Real* __restrict__ msft_r = &msft(j, 0);
                        const Real* __restrict__ mut_r = &mut(j, 0);
                        Real* __restrict__ out_r = &t_tend(k, j, 0);

                        auto do_t = [&](int i) {
                            const Real qc = q_c[i];
                            const Real msft_c = msft_r[i];
                            const Real inv_mut_c = kOne / mut_hyb(get_mut_v(mut, mub, mu, j, i), c1h_k, c2h_k);
                            const Real uw = u_r[i], ue = u_r[i + 1];
                            const Real qxw = face_val_1d_h(i, nx, uw, [&](int ii) { return q_c[ii]; });
                            const Real qxe = face_val_1d_h(i + 1, nx, ue, [&](int ii) { return q_c[ii]; });
                            const Real adv_x = -msft_c * ((ue * (qxe - qc) - uw * (qxw - qc)) * inv_dx);
                            const Real vs = v_s[i], vn = v_n[i];
                            const Real qys = face_val_1d_h(j, ny, vs, [&](int jj) { return t(k, jj, i); });
                            const Real qyn = face_val_1d_h(j + 1, ny, vn, [&](int jj) { return t(k, jj, i); });
                            const Real adv_y = -msft_c * ((vn * (qyn - qc) - vs * (qys - qc)) * inv_dy);
                            const Real wb = -ww_b[i] * inv_mut_c, wt = -ww_t[i] * inv_mut_c;
                            const Real qzb = (k == 0) ? qc : face_val_1d_v(k, nz, wb, [&](int kk) { return t(kk, j, i); });
                            const Real qzt = (k == nz - 1) ? qc : face_val_1d_v(k + 1, nz, wt, [&](int kk) { return t(kk, j, i); });
                            out_r[i] = adv_x + adv_y - ((wt * (qzt - qc) - wb * (qzb - qc)) * inv_dnw_abs);
                        };

                        if (j >= 3 && j <= ny - 4 && z_int && i_hi > i_lo) {
                            Real* __restrict__ yp_r = yp;
                            Real* __restrict__ yn_r = yn;
                            Real* __restrict__ xf_r = xf;
                            const Real* __restrict__ q_ym3 = &t(k, j - 3, 0);
                            const Real* __restrict__ q_ym2 = &t(k, j - 2, 0);
                            const Real* __restrict__ q_ym1 = &t(k, j - 1, 0);
                            const Real* __restrict__ q_yp1 = &t(k, j + 1, 0);
                            const Real* __restrict__ q_yp2 = &t(k, j + 2, 0);
                            const Real* __restrict__ q_yp3 = &t(k, j + 3, 0);
                            const Real* __restrict__ q_zm2 = &t(k - 2, j, 0);
                            const Real* __restrict__ q_zm1 = &t(k - 1, j, 0);
                            const Real* __restrict__ q_zp1 = &t(k + 1, j, 0);
                            const Real* __restrict__ q_zp2 = &t(k + 2, j, 0);
                            for (int i = 0; i < i_lo; ++i) do_t(i);
                            if (!have_y_prev) {
                                WRF_IVDEP
                                for (int i = i_lo; i < i_hi; ++i)
                                    yp_r[i] = reconstruct_5th_upwind(q_ym3[i], q_ym2[i], q_ym1[i], q_c[i], q_yp1[i], q_yp2[i], v_s[i]);
                                have_y_prev = true;
                            }
                            WRF_IVDEP
                            for (int i = i_lo; i <= i_hi; ++i)
                                xf_r[i] = reconstruct_5th_upwind(q_c[i - 3], q_c[i - 2], q_c[i - 1], q_c[i], q_c[i + 1], q_c[i + 2], u_r[i]);
                            WRF_IVDEP
                            for (int i = i_lo; i < i_hi; ++i) {
                                const Real qc = q_c[i];
                                const Real msft_c = msft_r[i];
                                const Real inv_mut_c = kOne / mut_hyb(mut_r[i], c1h_k, c2h_k);
                                const Real adv_x = -msft_c * ((u_r[i + 1] * (xf_r[i + 1] - qc) - u_r[i] * (xf_r[i] - qc)) * inv_dx);
                                const Real vn = v_n[i];
                                const Real qyn = reconstruct_5th_upwind(q_ym2[i], q_ym1[i], qc, q_yp1[i], q_yp2[i], q_yp3[i], vn);
                                yn_r[i] = qyn;
                                const Real adv_y = -msft_c * ((vn * (qyn - qc) - v_s[i] * (yp_r[i] - qc)) * inv_dy);
                                const Real wb = -ww_b[i] * inv_mut_c, wt = -ww_t[i] * inv_mut_c;
                                const Real qzb = reconstruct_3rd_upwind(q_zm2[i], q_zm1[i], qc, q_zp1[i], wb);
                                const Real qzt = reconstruct_3rd_upwind(q_zm1[i], qc, q_zp1[i], q_zp2[i], wt);
                                out_r[i] = adv_x + adv_y - ((wt * (qzt - qc) - wb * (qzb - qc)) * inv_dnw_abs);
                            }
                            std::swap(yp, yn);
                            for (int i = i_hi; i < nx; ++i) do_t(i);
                        } else {
                            for (int i = 0; i < nx; ++i) do_t(i);
                            have_y_prev = false;
                        }
                    }
                }
            });
            return;
        }
    }
#endif

    // General GPU / wide-grid path
    parallel_for_3d("adv_u", 0, nz, 0, ny, 0, nx + 1, KOKKOS_LAMBDA(int k, int j, int i) {
        if (i == 0 || i == nx) { u_tend(k, j, i) = kZero; return; }
        const Real inv_dnw_abs = kOne / wrf_max(kMinD, Kokkos::abs(dnw(k)));
        const Real uc = u(k, j, i);
        const Real msfu_c = msfu(j, i);
        const Real inv_mut_u = kOne / mut_hyb(kHalf * (mut(j, i - 1) + mut(j, i)), c1h(k), c2h(k));
        const Real u_l = kHalf * (u(k, j, i - 1) + uc), u_rgt = kHalf * (uc + u(k, j, i + 1));
        const Real ul_f = face_x_3d(u, k, j, i, nx + 1, u_l);
        const Real ur_f = face_x_3d(u, k, j, i + 1, nx + 1, u_rgt);
        const Real vsc = kHalf * (v(k, j, i - 1) + v(k, j, i));
        const Real vnc = kHalf * (v(k, j + 1, i - 1) + v(k, j + 1, i));
        const Real us_f = face_y_3d(u, k, j, i, ny, vsc);
        const Real un_f = face_y_3d(u, k, j + 1, i, ny, vnc);
        const Real wb = -kHalf * (ww(k, j, i - 1) + ww(k, j, i)) * inv_mut_u;
        const Real wt = -kHalf * (ww(k + 1, j, i - 1) + ww(k + 1, j, i)) * inv_mut_u;
        const Real ub_f = (k == 0) ? uc : face_z_3d(u, k, j, i, nz, wb);
        const Real ut_f = (k == nz - 1) ? uc : face_z_3d(u, k + 1, j, i, nz, wt);
        u_tend(k, j, i) = -msfu_c * ((u_rgt * (ur_f - uc) - u_l * (ul_f - uc)) * inv_dx +
                                     (vnc * (un_f - uc) - vsc * (us_f - uc)) * inv_dy) -
                          ((wt * (ut_f - uc) - wb * (ub_f - uc)) * inv_dnw_abs);
    });
    parallel_for_3d("adv_v", 0, nz, 0, ny + 1, 0, nx, KOKKOS_LAMBDA(int k, int j, int i) {
        if (j == 0 || j == ny) { v_tend(k, j, i) = kZero; return; }
        const Real inv_dnw_abs = kOne / wrf_max(kMinD, Kokkos::abs(dnw(k)));
        const Real vc = v(k, j, i);
        const Real msfv_c = msfv(j, i);
        const Real inv_mut_v = kOne / mut_hyb(kHalf * (mut(j - 1, i) + mut(j, i)), c1h(k), c2h(k));
        const Real u_w = kHalf * (u(k, j - 1, i) + u(k, j, i)), u_e = kHalf * (u(k, j - 1, i + 1) + u(k, j, i + 1));
        const Real vw_f = face_x_3d(v, k, j, i, nx, u_w);
        const Real ve_f = face_x_3d(v, k, j, i + 1, nx, u_e);
        const Real vsc = kHalf * (v(k, j - 1, i) + vc), vnc = kHalf * (vc + v(k, j + 1, i));
        const Real vs_f = face_y_3d(v, k, j, i, ny + 1, vsc);
        const Real vn_f = face_y_3d(v, k, j + 1, i, ny + 1, vnc);
        const Real wb = -kHalf * (ww(k, j - 1, i) + ww(k, j, i)) * inv_mut_v;
        const Real wt = -kHalf * (ww(k + 1, j - 1, i) + ww(k + 1, j, i)) * inv_mut_v;
        const Real vb_f = (k == 0) ? vc : face_z_3d(v, k, j, i, nz, wb);
        const Real vt_f = (k == nz - 1) ? vc : face_z_3d(v, k + 1, j, i, nz, wt);
        v_tend(k, j, i) = -msfv_c * ((u_e * (ve_f - vc) - u_w * (vw_f - vc)) * inv_dx +
                                     (vnc * (vn_f - vc) - vsc * (vs_f - vc)) * inv_dy) -
                          ((wt * (vt_f - vc) - wb * (vb_f - vc)) * inv_dnw_abs);
    });
    parallel_for_3d("adv_w", 0, nz + 1, 0, ny, 0, nx, KOKKOS_LAMBDA(int k, int j, int i) {
        if (k == 0 || k == nz) { w_tend(k, j, i) = kZero; return; }
        const Real inv_dn_abs = kOne / wrf_max(kMinD, Kokkos::abs(dn(k)));
        const Real wc = w(k, j, i);
        const Real msft_c = msft(j, i);
        const Real inv_mut_c = kOne / mut_hyb(mut(j, i), c1f(k), c2f(k));
        const Real u_w = kHalf * (u(k - 1, j, i) + u(k, j, i)), u_e = kHalf * (u(k - 1, j, i + 1) + u(k, j, i + 1));
        const Real ww_f = face_x_3d(w, k, j, i, nx, u_w);
        const Real we_f = face_x_3d(w, k, j, i + 1, nx, u_e);
        const Real vsc = kHalf * (v(k - 1, j, i) + v(k, j, i)), vnc = kHalf * (v(k - 1, j + 1, i) + v(k, j + 1, i));
        const Real ws_f = face_y_3d(w, k, j, i, ny, vsc);
        const Real wn_f = face_y_3d(w, k, j + 1, i, ny, vnc);
        const Real wb = -kHalf * (ww(k - 1, j, i) + ww(k, j, i)) * inv_mut_c;
        const Real wt = -kHalf * (ww(k, j, i) + ww(k + 1, j, i)) * inv_mut_c;
        const Real wzb = face_z_3d(w, k, j, i, nz + 1, wb);
        const Real wzt = face_z_3d(w, k + 1, j, i, nz + 1, wt);
        w_tend(k, j, i) = -msft_c * ((u_e * (we_f - wc) - u_w * (ww_f - wc)) * inv_dx +
                                     (vnc * (wn_f - wc) - vsc * (ws_f - wc)) * inv_dy) -
                          ((wt * (wzt - wc) - wb * (wzb - wc)) * inv_dn_abs);
    });
    parallel_for_3d("adv_ph", 0, nz + 1, 0, ny, 0, nx, KOKKOS_LAMBDA(int k, int j, int i) {
        if (k == 0) { ph_tend(0, j, i) = kZero; return; }
        const int km1 = k - 1, kp0 = (k < nz) ? k : (nz - 1);
        const Real msft_c = msft(j, i);
        const Real phc = phb(k, j, i) + ph(k, j, i);
        const Real u_w = kHalf * (u(km1, j, i) + u(kp0, j, i)), u_e = kHalf * (u(km1, j, i + 1) + u(kp0, j, i + 1));
        const Real phw = face_x_sum_3d(phb, ph, k, j, i, nx, u_w);
        const Real phe = face_x_sum_3d(phb, ph, k, j, i + 1, nx, u_e);
        const Real vsc = kHalf * (v(km1, j, i) + v(kp0, j, i)), vnc = kHalf * (v(km1, j + 1, i) + v(kp0, j + 1, i));
        const Real phs = face_y_sum_3d(phb, ph, k, j, i, ny, vsc);
        const Real phn = face_y_sum_3d(phb, ph, k, j + 1, i, ny, vnc);
        ph_tend(k, j, i) = -msft_c * ((u_e * (phe - phc) - u_w * (phw - phc)) * inv_dx +
                                      (vnc * (phn - phc) - vsc * (phs - phc)) * inv_dy);
    });
    parallel_for_3d("adv_t", 0, nz, 0, ny, 0, nx, KOKKOS_LAMBDA(int k, int j, int i) {
        const Real inv_dnw_abs = kOne / wrf_max(kMinD, Kokkos::abs(dnw(k)));
        const Real qc = t(k, j, i), msft_c = msft(j, i);
        const Real inv_mut_c = kOne / mut_hyb(get_mut_v(mut, mub, mu, j, i), c1h(k), c2h(k));
        const Real uw = u(k, j, i), ue = u(k, j, i + 1);
        const Real qxw = face_x_3d(t, k, j, i, nx, uw);
        const Real qxe = face_x_3d(t, k, j, i + 1, nx, ue);
        const Real vs = v(k, j, i), vn = v(k, j + 1, i);
        const Real qys = face_y_3d(t, k, j, i, ny, vs);
        const Real qyn = face_y_3d(t, k, j + 1, i, ny, vn);
        const Real wb = -ww(k, j, i) * inv_mut_c, wt = -ww(k + 1, j, i) * inv_mut_c;
        const Real qzb = (k == 0) ? qc : face_z_3d(t, k, j, i, nz, wb);
        const Real qzt = (k == nz - 1) ? qc : face_z_3d(t, k + 1, j, i, nz, wt);
        t_tend(k, j, i) = -msft_c * ((ue * (qxe - qc) - uw * (qxw - qc)) * inv_dx +
                                     (vn * (qyn - qc) - vs * (qys - qc)) * inv_dy) -
                          ((wt * (qzt - qc) - wb * (qzb - qc)) * inv_dnw_abs);
    });
}

void apply_coriolis_impl(DomainState& s) {
    const int nz = s.nz, ny = s.ny, nx = s.nx;
    auto f = s.f.const_view();
    auto e = s.e.const_view();
    auto u = s.u.const_view();
    auto v = s.v.const_view();
    auto w = s.w.const_view();
    auto u_tend = s.u_tend.view();
    auto v_tend = s.v_tend.view();
    auto w_tend = s.w_tend.view();

#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP) && !defined(KOKKOS_ENABLE_SYCL)
    if constexpr (kIsHostExec) {
        parallel_for_kj("coriolis_h", 0, nz, 0, ny, KOKKOS_LAMBDA(int k, int j) {
            const Real* __restrict__ f_r = &f(j, 0);
            const Real* __restrict__ e_r = &e(j, 0);
            const Real* __restrict__ vs = &v(k, j, 0);
            const Real* __restrict__ vn = &v(k, j + 1, 0);
            const Real* __restrict__ wb = &w(k, j, 0);
            const Real* __restrict__ wt = &w(k + 1, j, 0);
            Real* __restrict__ out_u = &u_tend(k, j, 0);
            WRF_IVDEP
            for (int i = 1; i < nx; ++i) {
                out_u[i] += kHalf * (f_r[i - 1] + f_r[i]) * kQuarter * (vs[i - 1] + vs[i] + vn[i - 1] + vn[i]) -
                            kHalf * (e_r[i - 1] + e_r[i]) * kQuarter * (wb[i - 1] + wb[i] + wt[i - 1] + wt[i]);
            }
            if (j >= 1) {
                const Real* __restrict__ fs = &f(j - 1, 0);
                const Real* __restrict__ us = &u(k, j - 1, 0);
                const Real* __restrict__ un = &u(k, j, 0);
                Real* __restrict__ out_v = &v_tend(k, j, 0);
                WRF_IVDEP
                for (int i = 0; i < nx; ++i) {
                    out_v[i] -= kHalf * (fs[i] + f_r[i]) * kQuarter * (us[i] + us[i + 1] + un[i] + un[i + 1]);
                }
            }
            if (k >= 1) {
                const Real* __restrict__ ulo = &u(k - 1, j, 0);
                const Real* __restrict__ uhi = &u(k, j, 0);
                Real* __restrict__ out_w = &w_tend(k, j, 0);
                WRF_IVDEP
                for (int i = 0; i < nx; ++i) {
                    out_w[i] += e_r[i] * kQuarter * (ulo[i] + ulo[i + 1] + uhi[i] + uhi[i + 1]);
                }
            }
        });
        return;
    }
#endif
    {
        parallel_for_3d("coriolis_u", 0, nz, 0, ny, 1, nx, KOKKOS_LAMBDA(int k, int j, int i) {
            u_tend(k, j, i) += kHalf * (f(j, i - 1) + f(j, i)) * kQuarter *
                                   (v(k, j, i - 1) + v(k, j, i) + v(k, j + 1, i - 1) + v(k, j + 1, i)) -
                               kHalf * (e(j, i - 1) + e(j, i)) * kQuarter *
                                   (w(k, j, i - 1) + w(k, j, i) + w(k + 1, j, i - 1) + w(k + 1, j, i));
        });
        parallel_for_3d("coriolis_v", 0, nz, 1, ny, 0, nx, KOKKOS_LAMBDA(int k, int j, int i) {
            v_tend(k, j, i) -= kHalf * (f(j - 1, i) + f(j, i)) * kQuarter *
                               (u(k, j - 1, i) + u(k, j - 1, i + 1) + u(k, j, i) + u(k, j, i + 1));
        });
        parallel_for_3d("coriolis_w", 1, nz, 0, ny, 0, nx, KOKKOS_LAMBDA(int k, int j, int i) {
            w_tend(k, j, i) += e(j, i) * kQuarter *
                               (u(k - 1, j, i) + u(k - 1, j, i + 1) + u(k, j, i) + u(k, j, i + 1));
        });
    }
}

void apply_smagorinsky_impl(DomainState& s, const DomainConfig& cfg) {
    const int nz = s.nz, ny = s.ny, nx = s.nx;
    const Real dx = s.dx, dy = s.dy;
    const Real inv_dx = kOne / dx, inv_dy = kOne / dy;
    const Real inv_2dx = kHalf * inv_dx;
    const Real inv_dx2 = inv_dx * inv_dx, inv_dy2 = inv_dy * inv_dy;
    const Real cs2 = cfg.c_s * cfg.c_s;
    const Real dt_ref = std::max(kOne, cfg.dt);
    const Real dxdy = dx * dy;
    const Real min_d2_dt = std::min(dx * dx, dy * dy) / dt_ref;
    constexpr Real k005 = static_cast<Real>(0.05);
    constexpr Real k008 = static_cast<Real>(0.08);
    constexpr Real k1p5 = static_cast<Real>(1.5);

    auto u = s.u.const_view();
    auto v = s.v.const_view();
    auto w = s.w.const_view();
    auto t = s.t.const_view();
    auto msft = s.msft.const_view();
    auto msfu = s.msfu.const_view();
    auto msfv = s.msfv.const_view();
    auto eddy_k = s.eddy_k.view();
    auto u_tend = s.u_tend.view();
    auto v_tend = s.v_tend.view();
    auto w_tend = s.w_tend.view();
    auto t_tend = s.t_tend.view();

#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP) && !defined(KOKKOS_ENABLE_SYCL)
    if constexpr (kIsHostExec) {
        parallel_for_kj("smag_km", 0, nz, 0, ny, KOKKOS_LAMBDA(int k, int j) {
            const int jm1 = (j > 0) ? (j - 1) : 0;
            const int jp1 = (j + 1 < ny) ? (j + 1) : (ny - 1);
            const Real inv_span_y = kOne / (static_cast<Real>((jp1 - jm1) > 1 ? (jp1 - jm1) : 1) * dy);
            const Real* __restrict__ u_r = &u(k, j, 0);
            const Real* __restrict__ u_s = &u(k, jm1, 0);
            const Real* __restrict__ u_n = &u(k, jp1, 0);
            const Real* __restrict__ v_s = &v(k, j, 0);
            const Real* __restrict__ v_n = &v(k, j + 1, 0);
            const Real* __restrict__ msft_r = &msft(j, 0);
            Real* __restrict__ km_r = &eddy_k(k, j, 0);
            auto do_km = [&](int i, int im1, int ip1) {
                const Real m = msft_r[i];
                const Real d11 = m * ((u_r[i + 1] - u_r[i]) * inv_dx - (v_n[i] - v_s[i]) * inv_dy);
                const Real dudy = m * (kHalf * (u_n[i] + u_n[i + 1]) - kHalf * (u_s[i] + u_s[i + 1])) * inv_span_y;
                const Real dvdx = m * (kHalf * (v_s[ip1] + v_n[ip1]) - kHalf * (v_s[im1] + v_n[im1])) /
                                  (static_cast<Real>((ip1 - im1) > 1 ? (ip1 - im1) : 1) * dx);
                const Real inv_m2 = kOne / (m * m);
                km_r[i] = wrf_min(cs2 * (dxdy * inv_m2) * Kokkos::sqrt(d11 * d11 + (dudy + dvdx) * (dudy + dvdx)),
                                      (k005 * min_d2_dt) * inv_m2);
            };
            if (nx > 0) do_km(0, 0, (nx > 1) ? 1 : 0);
            WRF_IVDEP
            for (int i = 1; i < nx - 1; ++i) {
                const Real m = msft_r[i];
                const Real d11 = m * ((u_r[i + 1] - u_r[i]) * inv_dx - (v_n[i] - v_s[i]) * inv_dy);
                const Real dudy = m * (kHalf * (u_n[i] + u_n[i + 1]) - kHalf * (u_s[i] + u_s[i + 1])) * inv_span_y;
                const Real dvdx = m * (kHalf * (v_s[i + 1] + v_n[i + 1]) - kHalf * (v_s[i - 1] + v_n[i - 1])) * inv_2dx;
                const Real inv_m2 = kOne / (m * m);
                const Real d12 = dudy + dvdx;
                km_r[i] = wrf_min(cs2 * (dxdy * inv_m2) * Kokkos::sqrt(d11 * d11 + d12 * d12),
                                      (k005 * min_d2_dt) * inv_m2);
            }
            if (nx > 1) do_km(nx - 1, nx - 2, nx - 1);
        });
        auto km = s.eddy_k.const_view();
        parallel_for_kj("smag_diff_h", 0, nz, 1, ny, KOKKOS_LAMBDA(int k, int j) {
            const Real* __restrict__ kms = &km(k, j - 1, 0);
            const Real* __restrict__ kmn = &km(k, j, 0);
            {
                const Real* __restrict__ vs = &v(k, j - 1, 0);
                const Real* __restrict__ vc = &v(k, j, 0);
                const Real* __restrict__ vn = &v(k, j + 1, 0);
                const Real* __restrict__ mr = &msfv(j, 0);
                Real* __restrict__ out = &v_tend(k, j, 0);
                WRF_IVDEP
                for (int i = 1; i < nx - 1; ++i) {
                    const Real m = mr[i], kn = kmn[i], ks = kms[i];
                    const Real ke = kQuarter * (ks + kn + kms[i + 1] + kmn[i + 1]);
                    const Real kw = kQuarter * (kms[i - 1] + kmn[i - 1] + ks + kn);
                    const Real v0 = vc[i];
                    out[i] += (m * m) * ((ke * (vc[i + 1] - v0) - kw * (v0 - vc[i - 1])) * inv_dx2 +
                                         (kn * (vn[i] - v0) - ks * (v0 - vs[i])) * inv_dy2);
                }
            }
            if (j < ny - 1) {
                const Real* __restrict__ kmc = kmn;
                const Real* __restrict__ kmnp = &km(k, j + 1, 0);
                const Real* __restrict__ us = &u(k, j - 1, 0);
                const Real* __restrict__ uc = &u(k, j, 0);
                const Real* __restrict__ un = &u(k, j + 1, 0);
                const Real* __restrict__ mur = &msfu(j, 0);
                Real* __restrict__ out_u = &u_tend(k, j, 0);
                WRF_IVDEP
                for (int i = 1; i < nx; ++i) {
                    const Real m = mur[i], ke = kmc[i], kw = kmc[i - 1];
                    const Real kn = kQuarter * (kw + ke + kmnp[i - 1] + kmnp[i]);
                    const Real ks = kQuarter * (kms[i - 1] + kms[i] + kw + ke);
                    const Real u0 = uc[i];
                    out_u[i] += (m * m) * ((ke * (uc[i + 1] - u0) - kw * (u0 - uc[i - 1])) * inv_dx2 +
                                           (kn * (un[i] - u0) - ks * (u0 - us[i])) * inv_dy2);
                }
                const Real* __restrict__ mr = &msft(j, 0);
                if (k >= 1) {
                    const Real* __restrict__ kls = &km(k - 1, j - 1, 0);
                    const Real* __restrict__ klc = &km(k - 1, j, 0);
                    const Real* __restrict__ kln = &km(k - 1, j + 1, 0);
                    const Real* __restrict__ ws = &w(k, j - 1, 0);
                    const Real* __restrict__ wc = &w(k, j, 0);
                    const Real* __restrict__ wn = &w(k, j + 1, 0);
                    Real* __restrict__ out_w = &w_tend(k, j, 0);
                    WRF_IVDEP
                    for (int i = 1; i < nx - 1; ++i) {
                        const Real m = mr[i];
                        const Real kc = kHalf * (klc[i] + kmc[i]);
                        const Real ke = kHalf * (kc + kHalf * (klc[i + 1] + kmc[i + 1]));
                        const Real kw = kHalf * (kc + kHalf * (klc[i - 1] + kmc[i - 1]));
                        const Real kn = kHalf * (kc + kHalf * (kln[i] + kmnp[i]));
                        const Real ks = kHalf * (kc + kHalf * (kls[i] + kms[i]));
                        const Real w0 = wc[i];
                        out_w[i] += (m * m) * ((ke * (wc[i + 1] - w0) - kw * (w0 - wc[i - 1])) * inv_dx2 +
                                               (kn * (wn[i] - w0) - ks * (w0 - ws[i])) * inv_dy2);
                    }
                }
                const Real* __restrict__ ts = &t(k, j - 1, 0);
                const Real* __restrict__ tc = &t(k, j, 0);
                const Real* __restrict__ tn = &t(k, j + 1, 0);
                Real* __restrict__ out_t = &t_tend(k, j, 0);
                WRF_IVDEP
                for (int i = 1; i < nx - 1; ++i) {
                    const Real m = mr[i], kc = kmc[i];
                    const Real kh_max = (k008 * min_d2_dt) / (m * m);
                    const Real ke = wrf_min(kh_max, k1p5 * (kc + kmc[i + 1]));
                    const Real kw = wrf_min(kh_max, k1p5 * (kmc[i - 1] + kc));
                    const Real kn = wrf_min(kh_max, k1p5 * (kc + kmnp[i]));
                    const Real ks = wrf_min(kh_max, k1p5 * (kms[i] + kc));
                    const Real t0 = tc[i];
                    out_t[i] += (m * m) * ((ke * (tc[i + 1] - t0) - kw * (t0 - tc[i - 1])) * inv_dx2 +
                                           (kn * (tn[i] - t0) - ks * (t0 - ts[i])) * inv_dy2);
                }
            }
        });
        return;
    }
#endif

    // General GPU path
    parallel_for_3d("smag_km", 0, nz, 0, ny, 0, nx, KOKKOS_LAMBDA(int k, int j, int i) {
        const int jm1 = (j > 0) ? (j - 1) : 0, jp1 = (j + 1 < ny) ? (j + 1) : (ny - 1);
        const int im1 = (i > 0) ? (i - 1) : 0, ip1 = (i + 1 < nx) ? (i + 1) : (nx - 1);
        const Real m = msft(j, i);
        const Real d11 = m * ((u(k, j, i + 1) - u(k, j, i)) * inv_dx - (v(k, j + 1, i) - v(k, j, i)) * inv_dy);
        const Real dudy = m * (kHalf * (u(k, jp1, i) + u(k, jp1, i + 1)) - kHalf * (u(k, jm1, i) + u(k, jm1, i + 1))) /
                          (static_cast<Real>((jp1 - jm1) > 1 ? (jp1 - jm1) : 1) * dy);
        const Real dvdx = m * (kHalf * (v(k, j, ip1) + v(k, j + 1, ip1)) - kHalf * (v(k, j, im1) + v(k, j + 1, im1))) /
                          (static_cast<Real>((ip1 - im1) > 1 ? (ip1 - im1) : 1) * dx);
        const Real inv_m2 = kOne / (m * m);
        eddy_k(k, j, i) = wrf_min(cs2 * (dxdy * inv_m2) * Kokkos::sqrt(d11 * d11 + (dudy + dvdx) * (dudy + dvdx)),
                                      (k005 * min_d2_dt) * inv_m2);
    });
    auto km = s.eddy_k.const_view();
    parallel_for_3d("smag_u", 0, nz, 1, ny - 1, 1, nx, KOKKOS_LAMBDA(int k, int j, int i) {
        const Real m = msfu(j, i), ke = km(k, j, i), kw = km(k, j, i - 1);
        const Real kn = kQuarter * (kw + ke + km(k, j + 1, i - 1) + km(k, j + 1, i));
        const Real ks = kQuarter * (km(k, j - 1, i - 1) + km(k, j - 1, i) + kw + ke);
        const Real u0 = u(k, j, i);
        u_tend(k, j, i) += (m * m) * ((ke * (u(k, j, i + 1) - u0) - kw * (u0 - u(k, j, i - 1))) * inv_dx2 +
                                      (kn * (u(k, j + 1, i) - u0) - ks * (u0 - u(k, j - 1, i))) * inv_dy2);
    });
    parallel_for_3d("smag_v", 0, nz, 1, ny, 1, nx - 1, KOKKOS_LAMBDA(int k, int j, int i) {
        const Real m = msfv(j, i), kn = km(k, j, i), ks = km(k, j - 1, i);
        const Real ke = kQuarter * (ks + kn + km(k, j - 1, i + 1) + km(k, j, i + 1));
        const Real kw = kQuarter * (km(k, j - 1, i - 1) + km(k, j, i - 1) + ks + kn);
        const Real v0 = v(k, j, i);
        v_tend(k, j, i) += (m * m) * ((ke * (v(k, j, i + 1) - v0) - kw * (v0 - v(k, j, i - 1))) * inv_dx2 +
                                      (kn * (v(k, j + 1, i) - v0) - ks * (v0 - v(k, j - 1, i))) * inv_dy2);
    });
    parallel_for_3d("smag_w", 1, nz, 1, ny - 1, 1, nx - 1, KOKKOS_LAMBDA(int k, int j, int i) {
        const Real m = msft(j, i), kc = kHalf * (km(k - 1, j, i) + km(k, j, i));
        const Real ke = kHalf * (kc + kHalf * (km(k - 1, j, i + 1) + km(k, j, i + 1)));
        const Real kw = kHalf * (kc + kHalf * (km(k - 1, j, i - 1) + km(k, j, i - 1)));
        const Real kn = kHalf * (kc + kHalf * (km(k - 1, j + 1, i) + km(k, j + 1, i)));
        const Real ks = kHalf * (kc + kHalf * (km(k - 1, j - 1, i) + km(k, j - 1, i)));
        const Real w0 = w(k, j, i);
        w_tend(k, j, i) += (m * m) * ((ke * (w(k, j, i + 1) - w0) - kw * (w0 - w(k, j, i - 1))) * inv_dx2 +
                                      (kn * (w(k, j + 1, i) - w0) - ks * (w0 - w(k, j - 1, i))) * inv_dy2);
    });
    parallel_for_3d("smag_t", 0, nz, 1, ny - 1, 1, nx - 1, KOKKOS_LAMBDA(int k, int j, int i) {
        const Real m = msft(j, i), kc = km(k, j, i);
        const Real kh_max = (k008 * min_d2_dt) / (m * m);
        const Real ke = wrf_min(kh_max, k1p5 * (kc + km(k, j, i + 1)));
        const Real kw = wrf_min(kh_max, k1p5 * (km(k, j, i - 1) + kc));
        const Real kn = wrf_min(kh_max, k1p5 * (kc + km(k, j + 1, i)));
        const Real ks = wrf_min(kh_max, k1p5 * (km(k, j - 1, i) + kc));
        const Real t0 = t(k, j, i);
        t_tend(k, j, i) += (m * m) * ((ke * (t(k, j, i + 1) - t0) - kw * (t0 - t(k, j, i - 1))) * inv_dx2 +
                                      (kn * (t(k, j + 1, i) - t0) - ks * (t0 - t(k, j - 1, i))) * inv_dy2);
    });
}

bool advect_scalar_rk3_impl(
    const DomainState& s,
    const Field3D<Real>& phi_old,
    const Field3D<Real>& phi_adv,
    Field3D<Real>& phi_out,
    Real dt_rk,
    bool positive_definite,
    bool skip_zero_write,
    bool always_active = false) {
    const int nz = s.nz, ny = s.ny, nx = s.nx;
    const Real dx = s.dx, dy = s.dy, dxdy = dx * dy;
    const bool same_in = (&phi_old == &phi_adv);

    s.ws.ensure_scalar(nz, ny, nx);
    auto fx = s.ws.sc_fx.view();
    auto fy = s.ws.sc_fy.view();
    auto fz = s.ws.sc_fz.view();
    auto scale = s.ws.sc_scale.view();
    auto row_nz = s.ws.sc_row_nz.view();
    auto row_act = s.ws.sc_row_active.view();

    auto q0 = phi_old.const_view();
    auto qa = phi_adv.const_view();
    auto out = phi_out.view();
    auto u = s.u.const_view();
    auto v = s.v.const_view();
    auto ww = s.ww.const_view();
    auto msft = s.msft.const_view();
    auto msfu = s.msfu.const_view();
    auto msfv = s.msfv.const_view();
    auto mut = s.mut.const_view();
    auto mub = s.mub.const_view();
    auto mu = s.mu.const_view();
    auto c1h = s.c1h.const_view();
    auto c2h = s.c2h.const_view();
    auto dnw = s.dnw.const_view();

    bool skip_scan = false;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
    skip_scan = always_active;
#else
    (void)always_active;
#endif
    if (!skip_scan) {
        int any_active = 0;
        Kokkos::parallel_reduce(
            "scalar_nz_scan",
            Kokkos::RangePolicy<ExecSpace>(0, nz * ny),
            KOKKOS_LAMBDA(int kj, int& l_any) {
                const int k = kj / ny, j = kj % ny;
                const Real* __restrict__ q0r = &q0(k, j, 0);
                int nz_flag = 0;
                if (same_in) {
                    WRF_IVDEP
                    for (int i = 0; i < nx; ++i) nz_flag |= (q0r[i] != kZero) ? 1 : 0;
                } else {
                    const Real* __restrict__ qar = &qa(k, j, 0);
                    WRF_IVDEP
                    for (int i = 0; i < nx; ++i) nz_flag |= (q0r[i] != kZero || qar[i] != kZero) ? 1 : 0;
                }
                row_nz(k, j) = static_cast<std::uint8_t>(nz_flag);
                l_any |= nz_flag;
            },
            Kokkos::BOr<int>(any_active));

        if (!any_active) {
            if (!skip_zero_write) Kokkos::deep_copy(out, kZero);
            return false;
        }

        parallel_for_kj("scalar_row_act", 0, nz, 0, ny, KOKKOS_LAMBDA(int k, int j) {
            std::uint8_t act = 0;
            const int j0 = (j > 3) ? (j - 3) : 0, j1 = (j + 3 < ny) ? (j + 3) : (ny - 1);
            for (int jj = j0; jj <= j1 && !act; ++jj)
                if (row_nz(k, jj)) act = 1;
            const int k0 = (k > 2) ? (k - 2) : 0, k1 = (k + 2 < nz) ? (k + 2) : (nz - 1);
            for (int kk = k0; kk <= k1 && !act; ++kk)
                if (row_nz(kk, j)) act = 1;
            row_act(k, j) = act;
        });
    }

#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP) && !defined(KOKKOS_ENABLE_SYCL)
    if constexpr (kIsHostExec) {
        const int i_lo = (nx + 1 < 3) ? (nx + 1) : 3;
        const int i_hi = (nx - 2 > i_lo) ? (nx - 2) : i_lo;

        parallel_for_kj("scalar_fx_h", 0, nz, 0, ny, KOKKOS_LAMBDA(int k, int j) {
            Real* __restrict__ fx_r = &fx(k, j, 0);
            if (!row_nz(k, j)) {
                std::memset(fx_r, 0, static_cast<std::size_t>(nx + 1) * sizeof(Real));
                return;
            }
            const Real dy_dnw = dy * Kokkos::abs(dnw(k));
            const Real c1h_k = c1h(k), c2h_k = c2h(k);
            const Real* __restrict__ qr = &qa(k, j, 0);
            const Real* __restrict__ ur = &u(k, j, 0);
            const Real* __restrict__ msfu_r = &msfu(j, 0);
            const Real* __restrict__ mut_r = &mut(j, 0);
            auto do_x = [&](int i) {
                const int il = (i > 0) ? (i - 1) : 0, ir = (i < nx) ? i : (nx - 1);
                const Real mut_u = kHalf * (mut_hyb(get_mut_v(mut, mub, mu, j, il), c1h_k, c2h_k) +
                                            mut_hyb(get_mut_v(mut, mub, mu, j, ir), c1h_k, c2h_k));
                Real qf = face_val_1d_h(i, nx, ur[i], [&](int ii) { return qr[ii]; });
                if (positive_definite && qf < kZero) qf = kZero;
                fx_r[i] = (mut_u * ur[i] * dy_dnw / msfu_r[i]) * qf;
            };
            for (int i = 0; i < i_lo; ++i) do_x(i);
            WRF_IVDEP
            for (int i = i_lo; i < i_hi; ++i) {
                const Real mut_u = kHalf * (mut_hyb(mut_r[i - 1], c1h_k, c2h_k) + mut_hyb(mut_r[i], c1h_k, c2h_k));
                const Real uf = ur[i];
                Real qf = reconstruct_5th_upwind(qr[i - 3], qr[i - 2], qr[i - 1], qr[i], qr[i + 1], qr[i + 2], uf);
                if (positive_definite && qf < kZero) qf = kZero;
                fx_r[i] = (mut_u * uf * dy_dnw / msfu_r[i]) * qf;
            }
            for (int i = i_hi; i <= nx; ++i) do_x(i);
        });

        parallel_for_kj("scalar_fy_h", 0, nz, 0, ny + 1, KOKKOS_LAMBDA(int k, int j) {
            Real* __restrict__ fy_r = &fy(k, j, 0);
            const int j0 = (j > 3) ? (j - 3) : 0, j1 = (j + 2 < ny) ? (j + 2) : (ny - 1);
            bool act = false;
            for (int jj = j0; jj <= j1; ++jj) if (row_nz(k, jj)) { act = true; break; }
            if (!act) {
                std::memset(fy_r, 0, static_cast<std::size_t>(nx) * sizeof(Real));
                return;
            }
            const Real dx_dnw = dx * Kokkos::abs(dnw(k));
            const Real c1h_k = c1h(k), c2h_k = c2h(k);
            const int jl = (j > 0) ? (j - 1) : 0, jr = (j < ny) ? j : (ny - 1);
            const Real* __restrict__ ml_r = &mut(jl, 0);
            const Real* __restrict__ mr_r = &mut(jr, 0);
            const Real* __restrict__ msfv_r = &msfv(j, 0);
            const Real* __restrict__ vr = &v(k, j, 0);
            if (j >= 3 && j <= ny - 3) {
                const Real* __restrict__ qm3 = &qa(k, j - 3, 0);
                const Real* __restrict__ qm2 = &qa(k, j - 2, 0);
                const Real* __restrict__ qm1 = &qa(k, j - 1, 0);
                const Real* __restrict__ qp0 = &qa(k, j, 0);
                const Real* __restrict__ qp1 = &qa(k, j + 1, 0);
                const Real* __restrict__ qp2 = &qa(k, j + 2, 0);
                WRF_IVDEP
                for (int i = 0; i < nx; ++i) {
                    const Real mut_v = kHalf * (mut_hyb(ml_r[i], c1h_k, c2h_k) + mut_hyb(mr_r[i], c1h_k, c2h_k));
                    const Real vf = vr[i];
                    Real qf = reconstruct_5th_upwind(qm3[i], qm2[i], qm1[i], qp0[i], qp1[i], qp2[i], vf);
                    if (positive_definite && qf < kZero) qf = kZero;
                    fy_r[i] = (mut_v * vf * dx_dnw / msfv_r[i]) * qf;
                }
            } else {
                for (int i = 0; i < nx; ++i) {
                    const Real mut_v = kHalf * (mut_hyb(get_mut_v(mut, mub, mu, jl, i), c1h_k, c2h_k) +
                                                mut_hyb(get_mut_v(mut, mub, mu, jr, i), c1h_k, c2h_k));
                    Real qf = face_val_1d_h(j, ny, vr[i], [&](int jj) { return qa(k, jj, i); });
                    if (positive_definite && qf < kZero) qf = kZero;
                    fy_r[i] = (mut_v * vr[i] * dx_dnw / msfv_r[i]) * qf;
                }
            }
        });

        parallel_for_kj("scalar_fz_h", 0, nz + 1, 0, ny, KOKKOS_LAMBDA(int k, int j) {
            Real* __restrict__ fz_r = &fz(k, j, 0);
            if (k == 0 || k == nz) {
                std::memset(fz_r, 0, static_cast<std::size_t>(nx) * sizeof(Real));
                return;
            }
            const int k0 = (k > 2) ? (k - 2) : 0, k1 = (k + 1 < nz) ? (k + 1) : (nz - 1);
            bool act = false;
            for (int kk = k0; kk <= k1; ++kk) if (row_nz(kk, j)) { act = true; break; }
            if (!act) {
                std::memset(fz_r, 0, static_cast<std::size_t>(nx) * sizeof(Real));
                return;
            }
            const Real* __restrict__ msft_r = &msft(j, 0);
            const Real* __restrict__ wwr = &ww(k, j, 0);
            if (k >= 2 && k <= nz - 2) {
                const Real* __restrict__ qm2 = &qa(k - 2, j, 0);
                const Real* __restrict__ qm1 = &qa(k - 1, j, 0);
                const Real* __restrict__ qp0 = &qa(k, j, 0);
                const Real* __restrict__ qp1 = &qa(k + 1, j, 0);
                WRF_IVDEP
                for (int i = 0; i < nx; ++i) {
                    const Real m = msft_r[i], wup = -wwr[i];
                    Real qf = reconstruct_3rd_upwind(qm2[i], qm1[i], qp0[i], qp1[i], wup);
                    if (positive_definite && qf < kZero) qf = kZero;
                    fz_r[i] = (wup * dxdy / (m * m)) * qf;
                }
            } else {
                const Real* __restrict__ qm1 = &qa(k - 1, j, 0);
                const Real* __restrict__ qp0 = &qa(k, j, 0);
                WRF_IVDEP
                for (int i = 0; i < nx; ++i) {
                    const Real m = msft_r[i], wup = -wwr[i];
                    Real qf = (wup >= kZero) ? qm1[i] : qp0[i];
                    if (positive_definite && qf < kZero) qf = kZero;
                    fz_r[i] = (wup * dxdy / (m * m)) * qf;
                }
            }
        });

        if (positive_definite) {
            parallel_for_kj("scalar_pd_scale_h", 0, nz, 0, ny, KOKKOS_LAMBDA(int k, int j) {
                Real* __restrict__ scr = &scale(k, j, 0);
                if (!row_act(k, j)) {
                    WRF_IVDEP
                    for (int i = 0; i < nx; ++i) scr[i] = kOne;
                    return;
                }
                const Real dnw_dxdy = Kokkos::abs(dnw(k)) * dxdy;
                const Real c1h_k = c1h(k), c2h_k = c2h(k);
                const Real* __restrict__ mr = &msft(j, 0);
                const Real* __restrict__ mut_r = &mut(j, 0);
                const Real* __restrict__ q0r = &q0(k, j, 0);
                const Real* __restrict__ fxr = &fx(k, j, 0);
                const Real* __restrict__ fys = &fy(k, j, 0);
                const Real* __restrict__ fyn = &fy(k, j + 1, 0);
                const Real* __restrict__ fzb = &fz(k, j, 0);
                const Real* __restrict__ fzt = &fz(k + 1, j, 0);
                WRF_IVDEP
                for (int i = 0; i < nx; ++i) {
                    const Real m = mr[i];
                    const Real mass = mut_hyb(mut_r[i], c1h_k, c2h_k) * dnw_dxdy / (m * m);
                    const Real avail = wrf_max(kZero, q0r[i]) * mass;
                    const Real tout = dt_rk * (wrf_max(kZero, fxr[i + 1]) + wrf_max(kZero, -fxr[i]) +
                                               wrf_max(kZero, fyn[i]) + wrf_max(kZero, -fys[i]) +
                                               wrf_max(kZero, fzt[i]) + wrf_max(kZero, -fzb[i]));
                    scr[i] = (tout > avail && tout > kZero) ? (avail / tout) : kOne;
                }
            });
            parallel_for_kj("scalar_pd_fx_h", 0, nz, 0, ny, KOKKOS_LAMBDA(int k, int j) {
                if (!row_nz(k, j)) return;
                Real* __restrict__ fxr = &fx(k, j, 0);
                const Real* __restrict__ scr = &scale(k, j, 0);
                if (nx > 0 && fxr[0] < kZero) fxr[0] *= scr[0];
                WRF_IVDEP
                for (int i = 1; i < nx; ++i) {
                    const Real f = fxr[i];
                    fxr[i] = (f > kZero) ? (f * scr[i - 1]) : (f * scr[i]);
                }
                if (nx > 0 && fxr[nx] > kZero) fxr[nx] *= scr[nx - 1];
            });
            parallel_for_kj("scalar_pd_fy_h", 0, nz, 0, ny + 1, KOKKOS_LAMBDA(int k, int j) {
                const bool al = (j > 0 && row_act(k, j - 1)), ar = (j < ny && row_act(k, j));
                if (!al && !ar) return;
                Real* __restrict__ fyr = &fy(k, j, 0);
                if (j > 0 && j < ny) {
                    const Real* __restrict__ sl = &scale(k, j - 1, 0);
                    const Real* __restrict__ sr = &scale(k, j, 0);
                    WRF_IVDEP
                    for (int i = 0; i < nx; ++i) {
                        const Real f = fyr[i];
                        fyr[i] = (f > kZero) ? (f * sl[i]) : (f * sr[i]);
                    }
                } else if (j == 0) {
                    const Real* __restrict__ sr = &scale(k, 0, 0);
                    WRF_IVDEP
                    for (int i = 0; i < nx; ++i) if (fyr[i] < kZero) fyr[i] *= sr[i];
                } else {
                    const Real* __restrict__ sl = &scale(k, ny - 1, 0);
                    WRF_IVDEP
                    for (int i = 0; i < nx; ++i) if (fyr[i] > kZero) fyr[i] *= sl[i];
                }
            });
            parallel_for_kj("scalar_pd_fz_h", 1, nz, 0, ny, KOKKOS_LAMBDA(int k, int j) {
                if (!row_act(k - 1, j) && !row_act(k, j)) return;
                Real* __restrict__ fzr = &fz(k, j, 0);
                const Real* __restrict__ sb = &scale(k - 1, j, 0);
                const Real* __restrict__ st = &scale(k, j, 0);
                WRF_IVDEP
                for (int i = 0; i < nx; ++i) {
                    const Real f = fzr[i];
                    fzr[i] = (f > kZero) ? (f * sb[i]) : (f * st[i]);
                }
            });
        }

        parallel_for_kj("scalar_upd_h", 0, nz, 0, ny, KOKKOS_LAMBDA(int k, int j) {
            Real* __restrict__ out_r = &out(k, j, 0);
            if (!row_act(k, j)) {
                std::memset(out_r, 0, static_cast<std::size_t>(nx) * sizeof(Real));
                return;
            }
            const Real dnw_abs = Kokkos::abs(dnw(k));
            const Real c1h_k = c1h(k), c2h_k = c2h(k);
            const Real dy_dnw = dy * dnw_abs, dx_dnw = dx * dnw_abs;
            const int jm1 = (j > 0) ? (j - 1) : 0, jp1 = (j + 1 < ny) ? (j + 1) : (ny - 1);
            const bool has_b = (k > 0), has_t = (k < nz - 1);
            const Real* __restrict__ mr = &msft(j, 0);
            const Real* __restrict__ mur = &msfu(j, 0);
            const Real* __restrict__ mvs = &msfv(j, 0);
            const Real* __restrict__ mvn = &msfv(j + 1, 0);
            const Real* __restrict__ mc = &mut(j, 0);
            const Real* __restrict__ ms = &mut(jm1, 0);
            const Real* __restrict__ mn = &mut(jp1, 0);
            const Real* __restrict__ ur = &u(k, j, 0);
            const Real* __restrict__ vs = &v(k, j, 0);
            const Real* __restrict__ vn = &v(k, j + 1, 0);
            const Real* __restrict__ wwb = &ww(k, j, 0);
            const Real* __restrict__ wwt = &ww(k + 1, j, 0);
            const Real* __restrict__ q0r = &q0(k, j, 0);
            const Real* __restrict__ fxr = &fx(k, j, 0);
            const Real* __restrict__ fys = &fy(k, j, 0);
            const Real* __restrict__ fyn = &fy(k, j + 1, 0);
            const Real* __restrict__ fzb = &fz(k, j, 0);
            const Real* __restrict__ fzt = &fz(k + 1, j, 0);
            auto do_i = [&](int i, int im1, int ip1) {
                const Real m = mr[i], area = dxdy / (m * m);
                const Real mut_c = mut_hyb(mc[i], c1h_k, c2h_k);
                const Real cm_old = mut_c * dnw_abs * area;
                const Real mfw = kHalf * (mut_hyb(mc[im1], c1h_k, c2h_k) + mut_c) * ur[i] * (dy_dnw / mur[i]);
                const Real mfe = kHalf * (mut_c + mut_hyb(mc[ip1], c1h_k, c2h_k)) * ur[i + 1] * (dy_dnw / mur[i + 1]);
                const Real mfs = kHalf * (mut_hyb(ms[i], c1h_k, c2h_k) + mut_c) * vs[i] * (dx_dnw / mvs[i]);
                const Real mfn = kHalf * (mut_c + mut_hyb(mn[i], c1h_k, c2h_k)) * vn[i] * (dx_dnw / mvn[i]);
                const Real mfb = has_b ? (-wwb[i] * area) : kZero;
                const Real mft = has_t ? (-wwt[i] * area) : kZero;
                const Real cm_new = wrf_max(kHalf * cm_old, cm_old - dt_rk * ((mfe - mfw) + (mfn - mfs) + (mft - mfb)));
                const Real qv0 = positive_definite ? wrf_max(kZero, q0r[i]) : q0r[i];
                const Real dq = (fxr[i + 1] - fxr[i]) + (fyn[i] - fys[i]) + (fzt[i] - fzb[i]);
                Real qn = (qv0 * cm_old - dt_rk * dq) / cm_new;
                if (positive_definite && qn < kZero) qn = kZero;
                out_r[i] = qn;
            };
            if (nx > 0) do_i(0, 0, (nx > 1) ? 1 : 0);
            WRF_IVDEP
            for (int i = 1; i < nx - 1; ++i) {
                const Real m = mr[i], area = dxdy / (m * m);
                const Real mut_c = mut_hyb(mc[i], c1h_k, c2h_k);
                const Real cm_old = mut_c * dnw_abs * area;
                const Real mfw = kHalf * (mut_hyb(mc[i - 1], c1h_k, c2h_k) + mut_c) * ur[i] * (dy_dnw / mur[i]);
                const Real mfe = kHalf * (mut_c + mut_hyb(mc[i + 1], c1h_k, c2h_k)) * ur[i + 1] * (dy_dnw / mur[i + 1]);
                const Real mfs = kHalf * (mut_hyb(ms[i], c1h_k, c2h_k) + mut_c) * vs[i] * (dx_dnw / mvs[i]);
                const Real mfn = kHalf * (mut_c + mut_hyb(mn[i], c1h_k, c2h_k)) * vn[i] * (dx_dnw / mvn[i]);
                const Real mfb = has_b ? (-wwb[i] * area) : kZero;
                const Real mft = has_t ? (-wwt[i] * area) : kZero;
                const Real cm_new = wrf_max(kHalf * cm_old, cm_old - dt_rk * ((mfe - mfw) + (mfn - mfs) + (mft - mfb)));
                const Real qv0 = positive_definite ? wrf_max(kZero, q0r[i]) : q0r[i];
                const Real dq = (fxr[i + 1] - fxr[i]) + (fyn[i] - fys[i]) + (fzt[i] - fzb[i]);
                Real qn = (qv0 * cm_old - dt_rk * dq) / cm_new;
                if (positive_definite && qn < kZero) qn = kZero;
                out_r[i] = qn;
            }
            if (nx > 1) do_i(nx - 1, nx - 2, nx - 1);
        });
        return true;
    }
#endif

    // General GPU path (Opt D: skip scan/act for always-active qv; fuse PD flux scaling into scalar_update)
    parallel_for_3d("scalar_fx", 0, nz, 0, ny, 0, nx + 1, KOKKOS_LAMBDA(int k, int j, int i) {
        if (!skip_scan && !row_nz(k, j)) { fx(k, j, i) = kZero; return; }
        const Real dy_dnw = dy * Kokkos::abs(dnw(k));
        const int il = (i > 0) ? (i - 1) : 0, ir = (i < nx) ? i : (nx - 1);
        const Real mut_u = kHalf * (mut_hyb(get_mut_v(mut, mub, mu, j, il), c1h(k), c2h(k)) +
                                    mut_hyb(get_mut_v(mut, mub, mu, j, ir), c1h(k), c2h(k)));
        Real qf = face_x_3d(qa, k, j, i, nx, u(k, j, i));
        if (positive_definite && qf < kZero) qf = kZero;
        fx(k, j, i) = (mut_u * u(k, j, i) * dy_dnw / msfu(j, i)) * qf;
    });
    parallel_for_3d("scalar_fy", 0, nz, 0, ny + 1, 0, nx, KOKKOS_LAMBDA(int k, int j, int i) {
        if (!skip_scan) {
            const int j0 = (j > 3) ? (j - 3) : 0, j1 = (j + 2 < ny) ? (j + 2) : (ny - 1);
            bool act = false;
            for (int jj = j0; jj <= j1; ++jj) if (row_nz(k, jj)) { act = true; break; }
            if (!act) { fy(k, j, i) = kZero; return; }
        }
        const Real dx_dnw = dx * Kokkos::abs(dnw(k));
        const int jl = (j > 0) ? (j - 1) : 0, jr = (j < ny) ? j : (ny - 1);
        const Real mut_v = kHalf * (mut_hyb(get_mut_v(mut, mub, mu, jl, i), c1h(k), c2h(k)) +
                                    mut_hyb(get_mut_v(mut, mub, mu, jr, i), c1h(k), c2h(k)));
        Real qf = face_y_3d(qa, k, j, i, ny, v(k, j, i));
        if (positive_definite && qf < kZero) qf = kZero;
        fy(k, j, i) = (mut_v * v(k, j, i) * dx_dnw / msfv(j, i)) * qf;
    });
    parallel_for_3d("scalar_fz", 0, nz + 1, 0, ny, 0, nx, KOKKOS_LAMBDA(int k, int j, int i) {
        if (k == 0 || k == nz) { fz(k, j, i) = kZero; return; }
        if (!skip_scan) {
            const int k0 = (k > 2) ? (k - 2) : 0, k1 = (k + 1 < nz) ? (k + 1) : (nz - 1);
            bool act = false;
            for (int kk = k0; kk <= k1; ++kk) if (row_nz(kk, j)) { act = true; break; }
            if (!act) { fz(k, j, i) = kZero; return; }
        }
        const Real m = msft(j, i), wup = -ww(k, j, i);
        Real qf = face_z_3d(qa, k, j, i, nz, wup);
        if (positive_definite && qf < kZero) qf = kZero;
        fz(k, j, i) = (wup * dxdy / (m * m)) * qf;
    });
    if (positive_definite) {
        parallel_for_3d("scalar_pd_scale", 0, nz, 0, ny, 0, nx, KOKKOS_LAMBDA(int k, int j, int i) {
            if (!skip_scan && !row_act(k, j)) { scale(k, j, i) = kOne; return; }
            const Real m = msft(j, i);
            const Real avail = wrf_max(kZero, q0(k, j, i)) *
                               (mut_hyb(get_mut_v(mut, mub, mu, j, i), c1h(k), c2h(k)) * Kokkos::abs(dnw(k)) * dxdy / (m * m));
            const Real tout = dt_rk * (wrf_max(kZero, fx(k, j, i + 1)) + wrf_max(kZero, -fx(k, j, i)) +
                                       wrf_max(kZero, fy(k, j + 1, i)) + wrf_max(kZero, -fy(k, j, i)) +
                                       wrf_max(kZero, fz(k + 1, j, i)) + wrf_max(kZero, -fz(k, j, i)));
            scale(k, j, i) = (tout > avail && tout > kZero) ? (avail / tout) : kOne;
        });
    }
    parallel_for_3d("scalar_update", 0, nz, 0, ny, 0, nx, KOKKOS_LAMBDA(int k, int j, int i) {
        if (!skip_scan && !row_act(k, j)) { out(k, j, i) = kZero; return; }
        const Real dnw_abs = Kokkos::abs(dnw(k)), dy_dnw = dy * dnw_abs, dx_dnw = dx * dnw_abs;
        const int jm1 = (j > 0) ? (j - 1) : 0, jp1 = (j + 1 < ny) ? (j + 1) : (ny - 1);
        const int im1 = (i > 0) ? (i - 1) : 0, ip1 = (i + 1 < nx) ? (i + 1) : (nx - 1);
        const Real m = msft(j, i), area = dxdy / (m * m), c1h_k = c1h(k), c2h_k = c2h(k);
        const Real mut_c = mut_hyb(get_mut_v(mut, mub, mu, j, i), c1h_k, c2h_k);
        const Real cm_old = mut_c * dnw_abs * area;
        const Real mfw = kHalf * (mut_hyb(get_mut_v(mut, mub, mu, j, im1), c1h_k, c2h_k) + mut_c) * u(k, j, i) * (dy_dnw / msfu(j, i));
        const Real mfe = kHalf * (mut_c + mut_hyb(get_mut_v(mut, mub, mu, j, ip1), c1h_k, c2h_k)) * u(k, j, i + 1) * (dy_dnw / msfu(j, i + 1));
        const Real mfs = kHalf * (mut_hyb(get_mut_v(mut, mub, mu, jm1, i), c1h_k, c2h_k) + mut_c) * v(k, j, i) * (dx_dnw / msfv(j, i));
        const Real mfn = kHalf * (mut_c + mut_hyb(get_mut_v(mut, mub, mu, jp1, i), c1h_k, c2h_k)) * v(k, j + 1, i) * (dx_dnw / msfv(j + 1, i));
        const Real mfb = (k > 0) ? (-ww(k, j, i) * area) : kZero;
        const Real mft = (k < nz - 1) ? (-ww(k + 1, j, i) * area) : kZero;
        const Real cm_new = wrf_max(kHalf * cm_old, cm_old - dt_rk * ((mfe - mfw) + (mfn - mfs) + (mft - mfb)));
        const Real qv0 = positive_definite ? wrf_max(kZero, q0(k, j, i)) : q0(k, j, i);
        Real fw = fx(k, j, i), fe = fx(k, j, i + 1);
        Real fs = fy(k, j, i), fn = fy(k, j + 1, i);
        Real fb = fz(k, j, i), ft = fz(k + 1, j, i);
        if (positive_definite) {
            const Real sc = scale(k, j, i);
            fw = (fw > kZero) ? ((i > 0) ? fw * scale(k, j, i - 1) : fw) : (fw * sc);
            fe = (fe > kZero) ? (fe * sc) : ((i + 1 < nx) ? fe * scale(k, j, i + 1) : fe);
            fs = (fs > kZero) ? ((j > 0) ? fs * scale(k, j - 1, i) : fs) : (fs * sc);
            fn = (fn > kZero) ? (fn * sc) : ((j + 1 < ny) ? fn * scale(k, j + 1, i) : fn);
            if (k > 0) fb = (fb > kZero) ? (fb * scale(k - 1, j, i)) : (fb * sc);
            if (k + 1 < nz) ft = (ft > kZero) ? (ft * sc) : (ft * scale(k + 1, j, i));
        }
        const Real dq = (fe - fw) + (fn - fs) + (ft - fb);
        Real qn = (qv0 * cm_old - dt_rk * dq) / cm_new;
        if (positive_definite && qn < kZero) qn = kZero;
        out(k, j, i) = qn;
    });
    return true;
}

void acoustic_substep_impl(
    DomainState& s,
    const Field3D<Real>& u_ref_f,
    const Field3D<Real>& v_ref_f,
    const Field3D<Real>& ph_ref_f,
    const Field3D<Real>& t_ref_f,
    const Field3D<Real>& ww_ref_f,
    Real dt_rk,
    int ns,
    const DomainConfig& cfg,
    bool init_ref_cache,
    bool restore_from_ref,
    bool do_fused_w_damp,
    bool update_diag_on_last) {
    const int nsub = std::max(1, ns);
    const Real dt_s = dt_rk / static_cast<Real>(nsub);
    const int nz = s.nz, ny = s.ny, nx = s.nx;
    assert(nz <= kMaxNz);
    const Real dx = s.dx, dy = s.dy;
    const Real inv_dx = kOne / dx, inv_dy = kOne / dy;
    const Real inv_c1h_int = compute_inv_c1h_integral(s);

    const Real epssm = std::clamp(cfg.epssm, kZero, kHalf);
    const Real fp = kHalf * (kOne + epssm), fm = kHalf * (kOne - epssm);
    const Real emdiv = std::clamp(cfg.emdiv, kZero, static_cast<Real>(0.08));
    const Real div_u_scale = emdiv * (dx * dx / dt_s) * inv_dx;
    const Real div_v_scale = emdiv * (dy * dy / dt_s) * inv_dy;
    const Real dt_g_fp = dt_s * kG * fp, g_fm = kG * fm;
    constexpr Real kMinAlt = static_cast<Real>(1e-4);
    constexpr Real kMinTheta = static_cast<Real>(50.0);
    constexpr Real kPowTol = static_cast<Real>(0.05);

    s.ws.ensure_acoustic(nz, ny, nx);
    auto& aws = s.ws;
    auto p_full_save = aws.ac_p_full_save.view();
    auto alpha_t_save = aws.ac_alpha_t_save.view();
    auto c_coef = aws.ac_c_coef.view();
    auto mt_init = aws.ac_mt_init.view();
    auto mt_save = aws.ac_mt_save.view();
    auto base_div_t = aws.ac_base_div_t.view();
    auto t_rhs_base = aws.ac_t_rhs_base.view();
    auto qt_cache = aws.ac_qt_cache.view();
    auto p_old = aws.ac_p_old.view();
    auto al_old = aws.ac_al_old.view();
    auto alt_old = aws.ac_alt_old.view();
    auto mut_t0 = aws.ac_mut_t0.view();
    auto mut_cur = aws.ac_mut_a.view();
    auto mut_next = aws.ac_mut_b.view();
    auto mu_new = aws.ac_mu_new.view();
    auto inv_msfu = aws.ac_inv_msfu.view();
    auto inv_msfv = aws.ac_inv_msfv.view();
    auto msft2 = aws.ac_msft2.view();
    auto dhx = aws.ac_w_bot_dhx.view();
    auto dhy = aws.ac_w_bot_dhy.view();
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
    auto inv_dznu_v = aws.ac_inv_dznu.view();
    auto dphi_ref = aws.ac_dphi_ref.view();
#endif

    auto u_ref = u_ref_f.const_view(), v_ref = v_ref_f.const_view();
    auto ph_ref = ph_ref_f.const_view(), t_ref = t_ref_f.const_view(), ww_ref = ww_ref_f.const_view();
    auto c1h = s.c1h.const_view(), c2h = s.c2h.const_view(), c1f = s.c1f.const_view(), c2f = s.c2f.const_view();
    auto znu = s.znu.const_view(), dnw = s.dnw.const_view(), rdnw = s.rdnw.const_view(), rdn = s.rdn.const_view();
    auto hgt = s.hgt.const_view(), msft = s.msft.const_view(), msfu = s.msfu.const_view(), msfv = s.msfv.const_view();
    auto mub = s.mub.const_view();
    auto pb = s.pb.const_view(), phb = s.phb.const_view(), alb = s.alb.const_view();
    auto qv = s.qv.const_view(), qc = s.qc.const_view(), qr = s.qr.const_view();
    auto qi = s.qi.const_view(), qs = s.qs.const_view(), qg = s.qg.const_view();
    auto u_tend = s.u_tend.const_view(), v_tend = s.v_tend.const_view();
    auto w_tend = s.w_tend.const_view(), ph_tend = s.ph_tend.const_view(), t_tend = s.t_tend.const_view();

    if (restore_from_ref) {
        auto u_d = s.u.view(), v_d = s.v.view(), w_d = s.w.view(), ph_d = s.ph.view();
        auto t_d = s.t.view();
        auto mu_d = s.mu.view(), mut_d = s.mut.view();
        auto p_d = s.p.view(), al_d = s.al.view(), alt_d = s.alt.view(), ww_d = s.ww.view();
        auto u_o = s.u_old.const_view(), v_o = s.v_old.const_view(), w_o = s.w_old.const_view();
        auto ph_o = s.ph_old.const_view(), t_o = s.t_old.const_view();
        auto mu_o = s.mu_old.const_view();

#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP) && !defined(KOKKOS_ENABLE_SYCL)
        if constexpr (kIsHostExec) {
            Kokkos::parallel_for("ac_restore_h", Kokkos::RangePolicy<ExecSpace>(0, nz + 1), KOKKOS_LAMBDA(int k) {
                const std::size_t n_m = static_cast<std::size_t>(ny) * static_cast<std::size_t>(nx);
                if (k == 0) {
                    Real* __restrict__ mud = &mu_d(0, 0);
                    Real* __restrict__ mutd = &mut_d(0, 0);
                    Real* __restrict__ mutc = &mut_cur(0, 0);
                    const Real* __restrict__ muo = &mu_o(0, 0);
                    const Real* __restrict__ mt0 = &mut_t0(0, 0);
                    WRF_IVDEP
                    for (std::size_t idx = 0; idx < n_m; ++idx) {
                        mud[idx] = muo[idx];
                        const Real m0 = mt0[idx];
                        mutd[idx] = m0;
                        mutc[idx] = m0;
                    }
                }
                if (k < nz) {
                    const Real c1h_k = c1h(k), c2h_k = c2h(k);
                    std::memcpy(&u_d(k, 0, 0), &u_o(k, 0, 0), static_cast<std::size_t>(ny) * static_cast<std::size_t>(nx + 1) * sizeof(Real));
                    std::memcpy(&v_d(k, 0, 0), &v_o(k, 0, 0), static_cast<std::size_t>(ny + 1) * static_cast<std::size_t>(nx) * sizeof(Real));
                    std::memcpy(&t_d(k, 0, 0), &t_o(k, 0, 0), n_m * sizeof(Real));
                    std::memcpy(&p_d(k, 0, 0), &p_old(k, 0, 0), n_m * sizeof(Real));
                    std::memcpy(&al_d(k, 0, 0), &al_old(k, 0, 0), n_m * sizeof(Real));
                    std::memcpy(&alt_d(k, 0, 0), &alt_old(k, 0, 0), n_m * sizeof(Real));
                    const Real* __restrict__ mt0 = &mut_t0(0, 0);
                    const Real* __restrict__ ttr = &t_tend(k, 0, 0);
                    const Real* __restrict__ bdr = &base_div_t(k, 0, 0);
                    Real* __restrict__ rhsr = &t_rhs_base(k, 0, 0);
                    WRF_IVDEP
                    for (std::size_t idx = 0; idx < n_m; ++idx) {
                        rhsr[idx] = mut_hyb(mt0[idx], c1h_k, c2h_k) * ttr[idx] - bdr[idx];
                    }
                }
                std::memcpy(&w_d(k, 0, 0), &w_o(k, 0, 0), n_m * sizeof(Real));
                std::memcpy(&ph_d(k, 0, 0), &ph_o(k, 0, 0), n_m * sizeof(Real));
                std::memcpy(&ww_d(k, 0, 0), &ww_ref(k, 0, 0), n_m * sizeof(Real));
            });
        } else {
            parallel_for_2d("ac_restore_2d", 0, ny, 0, nx, KOKKOS_LAMBDA(int j, int i) {
                mu_d(j, i) = mu_o(j, i);
                const Real m0 = mut_t0(j, i);
                mut_d(j, i) = m0;
                mut_cur(j, i) = m0;
            });
            parallel_for_3d("ac_restore_mass", 0, nz, 0, ny, 0, nx, KOKKOS_LAMBDA(int k, int j, int i) {
                t_d(k, j, i) = t_o(k, j, i);
                p_d(k, j, i) = p_old(k, j, i);
                al_d(k, j, i) = al_old(k, j, i);
                alt_d(k, j, i) = alt_old(k, j, i);
                t_rhs_base(k, j, i) = mut_hyb(mut_t0(j, i), c1h(k), c2h(k)) * t_tend(k, j, i) - base_div_t(k, j, i);
            });
            parallel_for_3d("ac_restore_u", 0, nz, 0, ny, 0, nx + 1, KOKKOS_LAMBDA(int k, int j, int i) { u_d(k, j, i) = u_o(k, j, i); });
            parallel_for_3d("ac_restore_v", 0, nz, 0, ny + 1, 0, nx, KOKKOS_LAMBDA(int k, int j, int i) { v_d(k, j, i) = v_o(k, j, i); });
            parallel_for_3d("ac_restore_wph", 0, nz + 1, 0, ny, 0, nx, KOKKOS_LAMBDA(int k, int j, int i) {
                w_d(k, j, i) = w_o(k, j, i);
                ph_d(k, j, i) = ph_o(k, j, i);
                ww_d(k, j, i) = ww_ref(k, j, i);
            });
        }
#else
        // Opt E1: single flat fused restore kernel on GPU (5 launches -> 1 launch)
        const int n_2d = ny * nx;
        const int n_mass = nz * n_2d;
        const int n_u = nz * ny * (nx + 1);
        const int n_v = nz * (ny + 1) * nx;
        const int n_wph = (nz + 1) * n_2d;
        const int o_mass = n_2d;
        const int o_u = o_mass + n_mass;
        const int o_v = o_u + n_u;
        const int o_wph = o_v + n_v;
        const int total = o_wph + n_wph;
        Kokkos::parallel_for("ac_restore_gpu", Kokkos::RangePolicy<ExecSpace>(0, total),
                             KOKKOS_LAMBDA(int idx) {
            if (idx < o_mass) {
                const int j = idx / nx, i = idx % nx;
                mu_d(j, i) = mu_o(j, i);
                const Real m0 = mut_t0(j, i);
                mut_d(j, i) = m0;
                mut_cur(j, i) = m0;
            } else if (idx < o_u) {
                const int r = idx - o_mass;
                const int kj = r / nx, i = r % nx;
                const int k = kj / ny, j = kj % ny;
                t_d(k, j, i) = t_o(k, j, i);
                p_d(k, j, i) = p_old(k, j, i);
                al_d(k, j, i) = al_old(k, j, i);
                alt_d(k, j, i) = alt_old(k, j, i);
                t_rhs_base(k, j, i) = mut_hyb(mut_t0(j, i), c1h(k), c2h(k)) * t_tend(k, j, i) - base_div_t(k, j, i);
            } else if (idx < o_v) {
                const int r = idx - o_u;
                const int nxp1 = nx + 1;
                const int kj = r / nxp1, i = r % nxp1;
                const int k = kj / ny, j = kj % ny;
                u_d(k, j, i) = u_o(k, j, i);
            } else if (idx < o_wph) {
                const int r = idx - o_v;
                const int nyp1 = ny + 1;
                const int kj = r / nx, i = r % nx;
                const int k = kj / nyp1, j = kj % nyp1;
                v_d(k, j, i) = v_o(k, j, i);
            } else {
                const int r = idx - o_wph;
                const int kj = r / nx, i = r % nx;
                const int k = kj / ny, j = kj % ny;
                w_d(k, j, i) = w_o(k, j, i);
                ph_d(k, j, i) = ph_o(k, j, i);
                ww_d(k, j, i) = ww_ref(k, j, i);
            }
        });
#endif
    }

    if (init_ref_cache) {
        auto mut_in = s.mut.const_view();
        auto p_cur = s.p.const_view(), al_cur = s.al.const_view(), alt_cur = s.alt.const_view();
#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP) && !defined(KOKKOS_ENABLE_SYCL)
        parallel_for_2d("ac_init_geom", 0, ny + 1, 0, nx + 1, KOKKOS_LAMBDA(int j, int i) {
            if (j < ny) inv_msfu(j, i) = kOne / msfu(j, i);
            if (i < nx) inv_msfv(j, i) = kOne / msfv(j, i);
            if (j < ny && i < nx) {
                const int jm1 = (j > 0) ? (j - 1) : 0, jp1 = (j + 1 < ny) ? (j + 1) : (ny - 1);
                const int im1 = (i > 0) ? (i - 1) : 0, ip1 = (i + 1 < nx) ? (i + 1) : (nx - 1);
                const Real m = msft(j, i);
                msft2(j, i) = m * m;
                dhx(j, i) = m * (hgt(j, ip1) - hgt(j, im1)) / (static_cast<Real>((ip1 - im1) > 1 ? (ip1 - im1) : 1) * dx);
                dhy(j, i) = m * (hgt(jp1, i) - hgt(jm1, i)) / (static_cast<Real>((jp1 - jm1) > 1 ? (jp1 - jm1) : 1) * dy);
                const Real m0 = mut_in(j, i);
                mut_t0(j, i) = m0;
                mut_cur(j, i) = m0;
            }
        });
        parallel_for_3d("ac_init_ref", 0, nz, 0, ny, 0, nx, KOKKOS_LAMBDA(int k, int j, int i) {
            p_old(k, j, i) = p_cur(k, j, i);
            al_old(k, j, i) = al_cur(k, j, i);
            alt_old(k, j, i) = alt_cur(k, j, i);
            const Real mut0 = mut_hyb(mut_t0(j, i), c1h(k), c2h(k));
            const Real t0 = t_ref(k, j, i);
            const Real theta0 = wrf_max(kMinTheta, t0 + kTBase);
            const Real qt0 = wrf_max(kZero, qv(k, j, i)) + wrf_max(kZero, qc(k, j, i)) +
                             wrf_max(kZero, qr(k, j, i)) + wrf_max(kZero, qi(k, j, i)) +
                             wrf_max(kZero, qs(k, j, i)) + wrf_max(kZero, qg(k, j, i));
            const Real pf = wrf_max(kOne, pb(k, j, i) + p_cur(k, j, i));
            const Real alt0 = wrf_max(kMinAlt, alt_cur(k, j, i));
            p_full_save(k, j, i) = pf;
            alpha_t_save(k, j, i) = alt0 / theta0;
            c_coef(k, j, i) = (kGamma * pf) / (alt0 * mut0);
            mt_init(k, j, i) = mut0 * t0;
            qt_cache(k, j, i) = qt0;
        });
        parallel_for_3d("ac_init_bdiv", 0, nz, 0, ny, 0, nx, KOKKOS_LAMBDA(int k, int j, int i) {
            const int jm1 = (j > 0) ? (j - 1) : 0, jp1 = (j + 1 < ny) ? (j + 1) : (ny - 1);
            const int im1 = (i > 0) ? (i - 1) : 0, ip1 = (i + 1 < nx) ? (i + 1) : (nx - 1);
            const Real c1h_k = c1h(k), c2h_k = c2h(k);
            const Real mut_old_c = mut_hyb(mut_t0(j, i), c1h_k, c2h_k);
            const Real mut_uw = kHalf * (mut_hyb(mut_t0(j, im1), c1h_k, c2h_k) + mut_old_c);
            const Real mut_ue = kHalf * (mut_old_c + mut_hyb(mut_t0(j, ip1), c1h_k, c2h_k));
            const Real mut_vs = kHalf * (mut_hyb(mut_t0(jm1, i), c1h_k, c2h_k) + mut_old_c);
            const Real mut_vn = kHalf * (mut_old_c + mut_hyb(mut_t0(jp1, i), c1h_k, c2h_k));
            const Real base_div_h = msft2(j, i) * (
                (mut_ue * u_ref(k, j, i + 1) * inv_msfu(j, i + 1) - mut_uw * u_ref(k, j, i) * inv_msfu(j, i)) * inv_dx +
                (mut_vn * v_ref(k, j + 1, i) * inv_msfv(j + 1, i) - mut_vs * v_ref(k, j, i) * inv_msfv(j, i)) * inv_dy);
            const Real bd = (base_div_h + (ww_ref(k + 1, j, i) - ww_ref(k, j, i)) * rdnw(k)) * t_ref(k, j, i);
            base_div_t(k, j, i) = bd;
            t_rhs_base(k, j, i) = mut_old_c * t_tend(k, j, i) - bd;
        });
#else
        // Opt E1: compute static geometry once per domain; fuse ref + bdiv + dphi_ref into 1 GPU launch.
        if (!aws.ac_geom_ready) {
            parallel_for_2d("ac_static_geom_gpu", 0, ny + 1, 0, nx + 1, KOKKOS_LAMBDA(int j, int i) {
                if (j < ny) inv_msfu(j, i) = kOne / msfu(j, i);
                if (i < nx) inv_msfv(j, i) = kOne / msfv(j, i);
                if (j < ny && i < nx) {
                    const int jm1 = (j > 0) ? (j - 1) : 0, jp1 = (j + 1 < ny) ? (j + 1) : (ny - 1);
                    const int im1 = (i > 0) ? (i - 1) : 0, ip1 = (i + 1 < nx) ? (i + 1) : (nx - 1);
                    const Real m = msft(j, i);
                    msft2(j, i) = m * m;
                    dhx(j, i) = m * (hgt(j, ip1) - hgt(j, im1)) / (static_cast<Real>((ip1 - im1) > 1 ? (ip1 - im1) : 1) * dx);
                    dhy(j, i) = m * (hgt(jp1, i) - hgt(jm1, i)) / (static_cast<Real>((jp1 - jm1) > 1 ? (jp1 - jm1) : 1) * dy);
                }
            });
            parallel_for_1d("ac_inv_dznu_gpu", 0, nz, KOKKOS_LAMBDA(int k) {
                const int km1 = (k > 0) ? (k - 1) : 0, kp1 = (k + 1 < nz) ? (k + 1) : (nz - 1);
                inv_dznu_v(k) = kOne / (znu(kp1) - znu(km1));
            });
            aws.ac_geom_ready = true;
        }
        parallel_for_3d("ac_init_gpu", 0, nz + 1, 0, ny, 0, nx, KOKKOS_LAMBDA(int k, int j, int i) {
            if (k == 0) {
                const Real m0 = mut_in(j, i);
                mut_t0(j, i) = m0;
                mut_cur(j, i) = m0;
            }
            if (k < nz) {
                const int jm1 = (j > 0) ? (j - 1) : 0, jp1 = (j + 1 < ny) ? (j + 1) : (ny - 1);
                const int im1 = (i > 0) ? (i - 1) : 0, ip1 = (i + 1 < nx) ? (i + 1) : (nx - 1);
                const Real c1h_k = c1h(k), c2h_k = c2h(k);
                const Real m_c = mut_in(j, i);
                const Real mut0 = mut_hyb(m_c, c1h_k, c2h_k);
                const Real pk = p_cur(k, j, i);
                const Real altk = alt_cur(k, j, i);
                p_old(k, j, i) = pk;
                al_old(k, j, i) = al_cur(k, j, i);
                alt_old(k, j, i) = altk;
                const Real t0 = t_ref(k, j, i);
                const Real theta0 = wrf_max(kMinTheta, t0 + kTBase);
                const Real qt0 = wrf_max(kZero, qv(k, j, i)) + wrf_max(kZero, qc(k, j, i)) +
                                 wrf_max(kZero, qr(k, j, i)) + wrf_max(kZero, qi(k, j, i)) +
                                 wrf_max(kZero, qs(k, j, i)) + wrf_max(kZero, qg(k, j, i));
                const Real pf = wrf_max(kOne, pb(k, j, i) + pk);
                const Real alt0 = wrf_max(kMinAlt, altk);
                p_full_save(k, j, i) = pf;
                alpha_t_save(k, j, i) = alt0 / theta0;
                c_coef(k, j, i) = (kGamma * pf) / (alt0 * mut0);
                mt_init(k, j, i) = mut0 * t0;
                qt_cache(k, j, i) = qt0;

                const Real mut_uw = kHalf * (mut_hyb(mut_in(j, im1), c1h_k, c2h_k) + mut0);
                const Real mut_ue = kHalf * (mut0 + mut_hyb(mut_in(j, ip1), c1h_k, c2h_k));
                const Real mut_vs = kHalf * (mut_hyb(mut_in(jm1, i), c1h_k, c2h_k) + mut0);
                const Real mut_vn = kHalf * (mut0 + mut_hyb(mut_in(jp1, i), c1h_k, c2h_k));
                const Real base_div_h = msft2(j, i) * (
                    (mut_ue * u_ref(k, j, i + 1) * inv_msfu(j, i + 1) - mut_uw * u_ref(k, j, i) * inv_msfu(j, i)) * inv_dx +
                    (mut_vn * v_ref(k, j + 1, i) * inv_msfv(j + 1, i) - mut_vs * v_ref(k, j, i) * inv_msfv(j, i)) * inv_dy);
                const Real bd = (base_div_h + (ww_ref(k + 1, j, i) - ww_ref(k, j, i)) * rdnw(k)) * t0;
                base_div_t(k, j, i) = bd;
                t_rhs_base(k, j, i) = mut0 * t_tend(k, j, i) - bd;
            }
            if (k >= 1) {
                Real dphi = kZero;
                if (k < nz) {
                    dphi = kHalf * ((phb(k + 1, j, i) + ph_ref(k + 1, j, i)) -
                                    (phb(k - 1, j, i) + ph_ref(k - 1, j, i))) * rdn(k);
                } else {
                    dphi = ((phb(nz, j, i) + ph_ref(nz, j, i)) -
                            (phb(nz - 1, j, i) + ph_ref(nz - 1, j, i))) * rdnw(nz - 1);
                }
                dphi_ref(k, j, i) = dphi;
            }
        });
#endif
    }

    auto div3d = s.div3d.view();

    for (int step = 0; step < nsub; ++step) {
        const bool need_diag_out = (step + 1 < nsub) || update_diag_on_last;
        auto mt_src = (step == 0) ? ConstView3D<Real>(mt_init) : ConstView3D<Real>(mt_save);
        auto u_v = s.u.view(), v_v = s.v.view(), w_v = s.w.view(), ph_v = s.ph.view();
        auto t_v = s.t.view();
        auto mu_v = s.mu.view(), mut_v = s.mut.view();
        auto p_v = s.p.view(), al_v = s.al.view(), alt_v = s.alt.view(), ww_v = s.ww.view();
        auto u_out = s.scratch_u.view(), v_out = s.scratch_v.view();

#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP) && !defined(KOKKOS_ENABLE_SYCL)
        if constexpr (kIsHostExec) {
            parallel_for_kj("ac_div3d_h", 0, nz, 0, ny, KOKKOS_LAMBDA(int k, int j) {
                const Real* __restrict__ ur = &u_v(k, j, 0);
                const Real* __restrict__ vs = &v_v(k, j, 0);
                const Real* __restrict__ vn = &v_v(k, j + 1, 0);
                const Real* __restrict__ mr = &msft(j, 0);
                Real* __restrict__ dr = &div3d(k, j, 0);
                WRF_IVDEP
                for (int i = 0; i < nx; ++i)
                    dr[i] = mr[i] * ((ur[i + 1] - ur[i]) * inv_dx + (vn[i] - vs[i]) * inv_dy);
            });
            const int u_rows = nz * ny;
            const int v_rows = nz * (ny + 1);
            Kokkos::parallel_for("ac_uv_h", Kokkos::RangePolicy<ExecSpace>(0, u_rows + v_rows), KOKKOS_LAMBDA(int idx) {
                if (idx < u_rows) {
                    const int k = idx / ny, j = idx % ny;
                    const int km1 = (k > 0) ? (k - 1) : 0, kp1 = (k + 1 < nz) ? (k + 1) : (nz - 1);
                    const Real inv_dznu = kOne / (znu(kp1) - znu(km1)), c1h_k = c1h(k), c2h_k = c2h(k);
                    const Real* __restrict__ ur = &u_v(k, j, 0);
                    const Real* __restrict__ utr = &u_tend(k, j, 0);
                    const Real* __restrict__ pr = &p_v(k, j, 0);
                    const Real* __restrict__ plo = &p_v(km1, j, 0);
                    const Real* __restrict__ phi = &p_v(kp1, j, 0);
                    const Real* __restrict__ pbr = &pb(k, j, 0);
                    const Real* __restrict__ altr = &alt_v(k, j, 0);
                    const Real* __restrict__ alr = &al_v(k, j, 0);
                    const Real* __restrict__ phlo = &ph_v(k, j, 0);
                    const Real* __restrict__ phhi = &ph_v(k + 1, j, 0);
                    const Real* __restrict__ phblo = &phb(k, j, 0);
                    const Real* __restrict__ phbhi = &phb(k + 1, j, 0);
                    const Real* __restrict__ qtr = &qt_cache(k, j, 0);
                    const Real* __restrict__ dr = &div3d(k, j, 0);
                    const Real* __restrict__ mfur = &msfu(j, 0);
                    const Real* __restrict__ imfur = &inv_msfu(j, 0);
                    const Real* __restrict__ mur = &mu_v(j, 0);
                    const Real* __restrict__ mutr = &mut_cur(j, 0);
                    Real* __restrict__ outr = &u_out(k, j, 0);
                    WRF_IVDEP
                    for (int i = 1; i < nx; ++i) {
                        const Real mut_u = mut_hyb(kHalf * (mutr[i - 1] + mutr[i]), c1h_k, c2h_k);
                        const Real mu_u = c1h_k * kHalf * (mur[i - 1] + mur[i]);
                        const Real inv_1pqt_mut = kOne / ((kOne + kHalf * (qtr[i - 1] + qtr[i])) * mut_u);
                        const Real ph_w = kHalf * (phlo[i - 1] + phhi[i - 1]), ph_e = kHalf * (phlo[i] + phhi[i]);
                        const Real phb_w = kHalf * (phblo[i - 1] + phbhi[i - 1]), phb_e = kHalf * (phblo[i] + phbhi[i]);
                        const Real dphdx = (ph_e - ph_w) * inv_dx;
                        const Real dph_full_dx = ((phb_e + ph_e) - (phb_w + ph_w)) * inv_dx;
                        const Real dp_deta = kHalf * ((phi[i - 1] + phi[i]) - (plo[i - 1] + plo[i])) * inv_dznu;
                        const Real pgf_u = -mfur[i] * inv_1pqt_mut * (
                            mut_u * (dphdx + kHalf * (altr[i - 1] + altr[i]) * (pr[i] - pr[i - 1]) * inv_dx +
                                     kHalf * (alr[i - 1] + alr[i]) * (pbr[i] - pbr[i - 1]) * inv_dx) +
                            dph_full_dx * (dp_deta - mu_u));
                        outr[i] = ur[i] + dt_s * (utr[i] + pgf_u + (div_u_scale * imfur[i]) * (dr[i] - dr[i - 1]));
                    }
                    outr[0] = ur[0];
                    outr[nx] = ur[nx];
                } else {
                    const int idx2 = idx - u_rows;
                    const int k = idx2 / (ny + 1), j = idx2 % (ny + 1);
                    const Real* __restrict__ vr = &v_v(k, j, 0);
                    Real* __restrict__ outr = &v_out(k, j, 0);
                    if (j == 0 || j == ny) {
                        std::memcpy(outr, vr, static_cast<std::size_t>(nx) * sizeof(Real));
                        return;
                    }
                    const int km1 = (k > 0) ? (k - 1) : 0, kp1 = (k + 1 < nz) ? (k + 1) : (nz - 1);
                    const Real inv_dznu = kOne / (znu(kp1) - znu(km1)), c1h_k = c1h(k), c2h_k = c2h(k);
                    const Real* __restrict__ vtr = &v_tend(k, j, 0);
                    const Real* __restrict__ ps = &p_v(k, j - 1, 0), * __restrict__ pn = &p_v(k, j, 0);
                    const Real* __restrict__ plos = &p_v(km1, j - 1, 0), * __restrict__ plon = &p_v(km1, j, 0);
                    const Real* __restrict__ phis = &p_v(kp1, j - 1, 0), * __restrict__ phin = &p_v(kp1, j, 0);
                    const Real* __restrict__ pbs = &pb(k, j - 1, 0), * __restrict__ pbn = &pb(k, j, 0);
                    const Real* __restrict__ alts = &alt_v(k, j - 1, 0), * __restrict__ altn = &alt_v(k, j, 0);
                    const Real* __restrict__ als = &al_v(k, j - 1, 0), * __restrict__ aln = &al_v(k, j, 0);
                    const Real* __restrict__ phlos = &ph_v(k, j - 1, 0), * __restrict__ phhis = &ph_v(k + 1, j - 1, 0);
                    const Real* __restrict__ phlon = &ph_v(k, j, 0), * __restrict__ phhin = &ph_v(k + 1, j, 0);
                    const Real* __restrict__ phblos = &phb(k, j - 1, 0), * __restrict__ phbhis = &phb(k + 1, j - 1, 0);
                    const Real* __restrict__ phblon = &phb(k, j, 0), * __restrict__ phbhin = &phb(k + 1, j, 0);
                    const Real* __restrict__ qts = &qt_cache(k, j - 1, 0), * __restrict__ qtn = &qt_cache(k, j, 0);
                    const Real* __restrict__ ds = &div3d(k, j - 1, 0), * __restrict__ dn_r = &div3d(k, j, 0);
                    const Real* __restrict__ mfvr = &msfv(j, 0), * __restrict__ imfvr = &inv_msfv(j, 0);
                    const Real* __restrict__ mus = &mu_v(j - 1, 0), * __restrict__ mun = &mu_v(j, 0);
                    const Real* __restrict__ muts = &mut_cur(j - 1, 0), * __restrict__ mutn = &mut_cur(j, 0);
                    WRF_IVDEP
                    for (int i = 0; i < nx; ++i) {
                        const Real mut_vc = mut_hyb(kHalf * (muts[i] + mutn[i]), c1h_k, c2h_k);
                        const Real mu_vc = c1h_k * kHalf * (mus[i] + mun[i]);
                        const Real inv_1pqt_mut = kOne / ((kOne + kHalf * (qts[i] + qtn[i])) * mut_vc);
                        const Real ph_sc = kHalf * (phlos[i] + phhis[i]), ph_nc = kHalf * (phlon[i] + phhin[i]);
                        const Real phb_sc = kHalf * (phblos[i] + phbhis[i]), phb_nc = kHalf * (phblon[i] + phbhin[i]);
                        const Real dphdy = (ph_nc - ph_sc) * inv_dy;
                        const Real dph_full_dy = ((phb_nc + ph_nc) - (phb_sc + ph_sc)) * inv_dy;
                        const Real dp_deta = kHalf * ((phis[i] + phin[i]) - (plos[i] + plon[i])) * inv_dznu;
                        const Real pgf_v = -mfvr[i] * inv_1pqt_mut * (
                            mut_vc * (dphdy + kHalf * (alts[i] + altn[i]) * (pn[i] - ps[i]) * inv_dy +
                                      kHalf * (als[i] + aln[i]) * (pbn[i] - pbs[i]) * inv_dy) +
                            dph_full_dy * (dp_deta - mu_vc));
                        outr[i] = vr[i] + dt_s * (vtr[i] + pgf_v + (div_v_scale * imfvr[i]) * (dn_r[i] - ds[i]));
                    }
                }
            });
        } else {
            parallel_for_3d("ac_div3d", 0, nz, 0, ny, 0, nx, KOKKOS_LAMBDA(int k, int j, int i) {
                div3d(k, j, i) = msft(j, i) * ((u_v(k, j, i + 1) - u_v(k, j, i)) * inv_dx +
                                               (v_v(k, j + 1, i) - v_v(k, j, i)) * inv_dy);
            });
            parallel_for_3d("ac_u", 0, nz, 0, ny, 0, nx + 1, KOKKOS_LAMBDA(int k, int j, int i) {
                if (i == 0 || i == nx) { u_out(k, j, i) = u_v(k, j, i); return; }
                const int km1 = (k > 0) ? (k - 1) : 0, kp1 = (k + 1 < nz) ? (k + 1) : (nz - 1);
                const Real inv_dznu = kOne / (znu(kp1) - znu(km1)), c1h_k = c1h(k), c2h_k = c2h(k);
                const Real mut_u = mut_hyb(kHalf * (mut_cur(j, i - 1) + mut_cur(j, i)), c1h_k, c2h_k);
                const Real mu_u = c1h_k * kHalf * (mu_v(j, i - 1) + mu_v(j, i));
                const Real inv_1pqt_mut = kOne / ((kOne + kHalf * (qt_cache(k, j, i - 1) + qt_cache(k, j, i))) * mut_u);
                const Real ph_w = kHalf * (ph_v(k, j, i - 1) + ph_v(k + 1, j, i - 1)), ph_e = kHalf * (ph_v(k, j, i) + ph_v(k + 1, j, i));
                const Real phb_w = kHalf * (phb(k, j, i - 1) + phb(k + 1, j, i - 1)), phb_e = kHalf * (phb(k, j, i) + phb(k + 1, j, i));
                const Real dp_deta = kHalf * ((p_v(kp1, j, i - 1) + p_v(kp1, j, i)) - (p_v(km1, j, i - 1) + p_v(km1, j, i))) * inv_dznu;
                const Real pgf_u = -msfu(j, i) * inv_1pqt_mut * (
                    mut_u * ((ph_e - ph_w) * inv_dx + kHalf * (alt_v(k, j, i - 1) + alt_v(k, j, i)) * (p_v(k, j, i) - p_v(k, j, i - 1)) * inv_dx +
                             kHalf * (al_v(k, j, i - 1) + al_v(k, j, i)) * (pb(k, j, i) - pb(k, j, i - 1)) * inv_dx) +
                    ((phb_e + ph_e) - (phb_w + ph_w)) * inv_dx * (dp_deta - mu_u));
                u_out(k, j, i) = u_v(k, j, i) + dt_s * (u_tend(k, j, i) + pgf_u + (div_u_scale * inv_msfu(j, i)) * (div3d(k, j, i) - div3d(k, j, i - 1)));
            });
            parallel_for_3d("ac_v", 0, nz, 0, ny + 1, 0, nx, KOKKOS_LAMBDA(int k, int j, int i) {
                if (j == 0 || j == ny) { v_out(k, j, i) = v_v(k, j, i); return; }
                const int km1 = (k > 0) ? (k - 1) : 0, kp1 = (k + 1 < nz) ? (k + 1) : (nz - 1);
                const Real inv_dznu = kOne / (znu(kp1) - znu(km1)), c1h_k = c1h(k), c2h_k = c2h(k);
                const Real mut_vc = mut_hyb(kHalf * (mut_cur(j - 1, i) + mut_cur(j, i)), c1h_k, c2h_k);
                const Real mu_vc = c1h_k * kHalf * (mu_v(j - 1, i) + mu_v(j, i));
                const Real inv_1pqt_mut = kOne / ((kOne + kHalf * (qt_cache(k, j - 1, i) + qt_cache(k, j, i))) * mut_vc);
                const Real ph_sc = kHalf * (ph_v(k, j - 1, i) + ph_v(k + 1, j - 1, i)), ph_nc = kHalf * (ph_v(k, j, i) + ph_v(k + 1, j, i));
                const Real phb_sc = kHalf * (phb(k, j - 1, i) + phb(k + 1, j - 1, i)), phb_nc = kHalf * (phb(k, j, i) + phb(k + 1, j, i));
                const Real dp_deta = kHalf * ((p_v(kp1, j - 1, i) + p_v(kp1, j, i)) - (p_v(km1, j - 1, i) + p_v(km1, j, i))) * inv_dznu;
                const Real pgf_v = -msfv(j, i) * inv_1pqt_mut * (
                    mut_vc * ((ph_nc - ph_sc) * inv_dy + kHalf * (alt_v(k, j - 1, i) + alt_v(k, j, i)) * (p_v(k, j, i) - p_v(k, j - 1, i)) * inv_dy +
                              kHalf * (al_v(k, j - 1, i) + al_v(k, j, i)) * (pb(k, j, i) - pb(k, j - 1, i)) * inv_dy) +
                    ((phb_nc + ph_nc) - (phb_sc + ph_sc)) * inv_dy * (dp_deta - mu_vc));
                v_out(k, j, i) = v_v(k, j, i) + dt_s * (v_tend(k, j, i) + pgf_v + (div_v_scale * inv_msfv(j, i)) * (div3d(k, j, i) - div3d(k, j - 1, i)));
            });
        }
#else
        // Opt F1: high-occupancy 3D ac_div3d_gpu + cell-fused 3D ac_uv_cell_gpu with __ldg & inv_dznu.
        {
            ConstRestrictView1D<Real> r_c1h = c1h, r_c2h = c2h, r_inv_dznu = inv_dznu_v;
            ConstRestrictView2D<Real> r_mut_cur = mut_cur, r_mu = mu_v, r_msft = msft;
            ConstRestrictView2D<Real> r_msfu = msfu, r_msfv = msfv;
            ConstRestrictView2D<Real> r_inv_msfu = inv_msfu, r_inv_msfv = inv_msfv;
            ConstRestrictView3D<Real> r_u = u_v, r_v = v_v, r_ph = ph_v, r_phb = phb;
            ConstRestrictView3D<Real> r_p = p_v, r_pb = pb, r_al = al_v, r_alt = alt_v;
            ConstRestrictView3D<Real> r_qt = qt_cache, r_ut = u_tend, r_vt = v_tend;

            parallel_for_3d("ac_div3d_gpu", 0, nz, 0, ny, 0, nx, KOKKOS_LAMBDA(int k, int j, int i) {
                div3d(k, j, i) = r_msft(j, i) * ((r_u(k, j, i + 1) - r_u(k, j, i)) * inv_dx +
                                                 (r_v(k, j + 1, i) - r_v(k, j, i)) * inv_dy);
            });

            ConstRestrictView3D<Real> r_div = div3d;
            parallel_for_3d("ac_uv_cell_gpu", 0, nz, 0, ny, 0, nx, KOKKOS_LAMBDA(int k, int j, int i) {
                const int km1 = (k > 0) ? (k - 1) : 0;
                const int kp1 = (k + 1 < nz) ? (k + 1) : (nz - 1);
                const Real c1h_k = r_c1h(k), c2h_k = r_c2h(k), inv_dznu_k = r_inv_dznu(k);
                const Real mut_c = r_mut_cur(j, i);
                const Real mu_c = r_mu(j, i);
                const Real qt_c = r_qt(k, j, i);
                const Real ph_c = kHalf * (r_ph(k, j, i) + r_ph(k + 1, j, i));
                const Real phb_c = kHalf * (r_phb(k, j, i) + r_phb(k + 1, j, i));
                const Real p_c = r_p(k, j, i);
                const Real pm_c = r_p(km1, j, i);
                const Real pp_c = r_p(kp1, j, i);
                const Real pb_c = r_pb(k, j, i);
                const Real alt_c = r_alt(k, j, i);
                const Real al_c = r_al(k, j, i);
                const Real div_c = r_div(k, j, i);

                if (i == 0) {
                    u_out(k, j, 0) = r_u(k, j, 0);
                } else {
                    const Real mut_u = mut_hyb(kHalf * (r_mut_cur(j, i - 1) + mut_c), c1h_k, c2h_k);
                    const Real mu_u = c1h_k * kHalf * (r_mu(j, i - 1) + mu_c);
                    const Real inv_1pqt_mut = kOne / ((kOne + kHalf * (r_qt(k, j, i - 1) + qt_c)) * mut_u);
                    const Real ph_w = kHalf * (r_ph(k, j, i - 1) + r_ph(k + 1, j, i - 1));
                    const Real phb_w = kHalf * (r_phb(k, j, i - 1) + r_phb(k + 1, j, i - 1));
                    const Real dp_deta = kHalf * ((r_p(kp1, j, i - 1) + pp_c) - (r_p(km1, j, i - 1) + pm_c)) * inv_dznu_k;
                    const Real pgf_u = -r_msfu(j, i) * inv_1pqt_mut * (
                        mut_u * ((ph_c - ph_w) * inv_dx +
                                 kHalf * (r_alt(k, j, i - 1) + alt_c) * (p_c - r_p(k, j, i - 1)) * inv_dx +
                                 kHalf * (r_al(k, j, i - 1) + al_c) * (pb_c - r_pb(k, j, i - 1)) * inv_dx) +
                        ((phb_c + ph_c) - (phb_w + ph_w)) * inv_dx * (dp_deta - mu_u));
                    u_out(k, j, i) = r_u(k, j, i) + dt_s * (r_ut(k, j, i) + pgf_u + (div_u_scale * r_inv_msfu(j, i)) * (div_c - r_div(k, j, i - 1)));
                }
                if (i == nx - 1) {
                    u_out(k, j, nx) = r_u(k, j, nx);
                }

                if (j == 0) {
                    v_out(k, 0, i) = r_v(k, 0, i);
                } else {
                    const Real mut_vc = mut_hyb(kHalf * (r_mut_cur(j - 1, i) + mut_c), c1h_k, c2h_k);
                    const Real mu_vc = c1h_k * kHalf * (r_mu(j - 1, i) + mu_c);
                    const Real inv_1pqt_mut = kOne / ((kOne + kHalf * (r_qt(k, j - 1, i) + qt_c)) * mut_vc);
                    const Real ph_sc = kHalf * (r_ph(k, j - 1, i) + r_ph(k + 1, j - 1, i));
                    const Real phb_sc = kHalf * (r_phb(k, j - 1, i) + r_phb(k + 1, j - 1, i));
                    const Real dp_deta = kHalf * ((r_p(kp1, j - 1, i) + pp_c) - (r_p(km1, j - 1, i) + pm_c)) * inv_dznu_k;
                    const Real pgf_v = -r_msfv(j, i) * inv_1pqt_mut * (
                        mut_vc * ((ph_c - ph_sc) * inv_dy +
                                  kHalf * (r_alt(k, j - 1, i) + alt_c) * (p_c - r_p(k, j - 1, i)) * inv_dy +
                                  kHalf * (r_al(k, j - 1, i) + al_c) * (pb_c - r_pb(k, j - 1, i)) * inv_dy) +
                        ((phb_c + ph_c) - (phb_sc + ph_sc)) * inv_dy * (dp_deta - mu_vc));
                    v_out(k, j, i) = r_v(k, j, i) + dt_s * (r_vt(k, j, i) + pgf_v + (div_v_scale * r_inv_msfv(j, i)) * (div_c - r_div(k, j - 1, i)));
                }
                if (j == ny - 1) {
                    v_out(k, ny, i) = r_v(k, ny, i);
                }
            });
        }
#endif

        s.u.swap(s.scratch_u);
        s.v.swap(s.scratch_v);
        auto u_new = s.u.const_view(), v_new = s.v.const_view();

        bool ran_mass_host = false;
#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP) && !defined(KOKKOS_ENABLE_SYCL)
        if constexpr (kIsHostExec) {
            if (nz <= kMaxNz && nx <= kMaxStackNx) {
                ran_mass_host = true;
                Kokkos::parallel_for("ac_mass_ww_h", Kokkos::RangePolicy<ExecSpace>(0, ny), KOKKOS_LAMBDA(int j) {
                    const int jm1 = (j > 0) ? (j - 1) : 0, jp1 = (j + 1 < ny) ? (j + 1) : (ny - 1);
                    const Real* __restrict__ mut_cr = &mut_cur(j, 0);
                    const Real* __restrict__ mut_sr = &mut_cur(jm1, 0);
                    const Real* __restrict__ mut_nr = &mut_cur(jp1, 0);
                    const Real* __restrict__ msft2_r = &msft2(j, 0);
                    const Real* __restrict__ imsfu_r = &inv_msfu(j, 0);
                    const Real* __restrict__ imsfv_s = &inv_msfv(j, 0);
                    const Real* __restrict__ imsfv_n = &inv_msfv(j + 1, 0);
                    Real div_row[kMaxNz * kMaxStackNx];

                    for (int k = 0; k < nz; ++k) {
                        const Real c1h_k = c1h(k), c2h_k = c2h(k);
                        const Real* __restrict__ ur = &u_new(k, j, 0);
                        const Real* __restrict__ vsr = &v_new(k, j, 0);
                        const Real* __restrict__ vnr = &v_new(k, j + 1, 0);
                        Real* __restrict__ dr = div_row + k * nx;
                        auto do_d = [&](int i, int im1, int ip1) {
                            const Real mc = mut_hyb(mut_cr[i], c1h_k, c2h_k);
                            const Real muw = kHalf * (mut_hyb(mut_cr[im1], c1h_k, c2h_k) + mc);
                            const Real mue = kHalf * (mc + mut_hyb(mut_cr[ip1], c1h_k, c2h_k));
                            const Real mvs = kHalf * (mut_hyb(mut_sr[i], c1h_k, c2h_k) + mc);
                            const Real mvn = kHalf * (mc + mut_hyb(mut_nr[i], c1h_k, c2h_k));
                            dr[i] = msft2_r[i] * ((mue * ur[i + 1] * imsfu_r[i + 1] - muw * ur[i] * imsfu_r[i]) * inv_dx +
                                                  (mvn * vnr[i] * imsfv_n[i] - mvs * vsr[i] * imsfv_s[i]) * inv_dy);
                        };
                        if (nx > 0) do_d(0, 0, (nx > 1) ? 1 : 0);
                        WRF_IVDEP
                        for (int i = 1; i < nx - 1; ++i) {
                            const Real mc = mut_hyb(mut_cr[i], c1h_k, c2h_k);
                            const Real muw = kHalf * (mut_hyb(mut_cr[i - 1], c1h_k, c2h_k) + mc);
                            const Real mue = kHalf * (mc + mut_hyb(mut_cr[i + 1], c1h_k, c2h_k));
                            const Real mvs = kHalf * (mut_hyb(mut_sr[i], c1h_k, c2h_k) + mc);
                            const Real mvn = kHalf * (mc + mut_hyb(mut_nr[i], c1h_k, c2h_k));
                            dr[i] = msft2_r[i] * ((mue * ur[i + 1] * imsfu_r[i + 1] - muw * ur[i] * imsfu_r[i]) * inv_dx +
                                                  (mvn * vnr[i] * imsfv_n[i] - mvs * vsr[i] * imsfv_s[i]) * inv_dy);
                        }
                        if (nx > 1) do_d(nx - 1, nx - 2, nx - 1);
                    }
                    Real dmu_dt[kMaxStackNx], ww_c[kMaxStackNx];
                    WRF_IVDEP
                    for (int i = 0; i < nx; ++i) { dmu_dt[i] = kZero; ww_c[i] = kZero; }
                    for (int k = 0; k < nz; ++k) {
                        const Real dnw_k = dnw(k);
                        const Real* __restrict__ dr = div_row + k * nx;
                        WRF_IVDEP
                        for (int i = 0; i < nx; ++i) dmu_dt[i] += dr[i] * dnw_k;
                    }
                    const Real* __restrict__ mur = &mu_v(j, 0);
                    const Real* __restrict__ mubr = &mub(j, 0);
                    Real* __restrict__ mun_r = &mu_new(j, 0);
                    Real* __restrict__ mutn_r = &mut_next(j, 0);
                    Real* __restrict__ ww0 = &ww_v(0, j, 0);
                    WRF_IVDEP
                    for (int i = 0; i < nx; ++i) {
                        const Real mun = mur[i] + dt_s * dmu_dt[i];
                        mun_r[i] = mun;
                        mutn_r[i] = wrf_max(kOne, mubr[i] + mun);
                        ww0[i] = kZero;
                    }
                    for (int k = 0; k < nz; ++k) {
                        const Real dnw_k = dnw(k), w_c1h = c1h(k) * inv_c1h_int;
                        const Real* __restrict__ dr = div_row + k * nx;
                        Real* __restrict__ wwp = &ww_v(k + 1, j, 0);
                        WRF_IVDEP
                        for (int i = 0; i < nx; ++i) {
                            ww_c[i] -= (w_c1h * dmu_dt[i] + dr[i]) * dnw_k;
                            wwp[i] = ww_c[i];
                        }
                    }
                    Real* __restrict__ wwt = &ww_v(nz, j, 0);
                    WRF_IVDEP
                    for (int i = 0; i < nx; ++i) wwt[i] = kZero;
                });

                parallel_for_kj("ac_t_h", 0, nz, 0, ny, KOKKOS_LAMBDA(int k, int j) {
                    const int jm1 = (j > 0) ? (j - 1) : 0, jp1 = (j + 1 < ny) ? (j + 1) : (ny - 1);
                    const int km1 = (k > 0) ? (k - 1) : 0, kp1 = (k + 1 < nz) ? (k + 1) : (nz - 1);
                    const Real rdnw_k = rdnw(k), c1h_k = c1h(k), c2h_k = c2h(k);
                    const Real* __restrict__ mcr = &mut_cur(j, 0), * __restrict__ msr = &mut_cur(jm1, 0), * __restrict__ mnr = &mut_cur(jp1, 0);
                    const Real* __restrict__ mut_nr = &mut_next(j, 0);
                    const Real* __restrict__ m2r = &msft2(j, 0), * __restrict__ imfu = &inv_msfu(j, 0);
                    const Real* __restrict__ imfvs = &inv_msfv(j, 0), * __restrict__ imfvn = &inv_msfv(j + 1, 0);
                    const Real* __restrict__ ur = &u_new(k, j, 0), * __restrict__ usr = &u_ref(k, j, 0);
                    const Real* __restrict__ vsr = &v_new(k, j, 0), * __restrict__ vnr = &v_new(k, j + 1, 0);
                    const Real* __restrict__ vssr = &v_ref(k, j, 0), * __restrict__ vnsr = &v_ref(k, j + 1, 0);
                    const Real* __restrict__ wwb = &ww_v(k, j, 0), * __restrict__ wwt = &ww_v(k + 1, j, 0);
                    const Real* __restrict__ wwsb = &ww_ref(k, j, 0), * __restrict__ wwst = &ww_ref(k + 1, j, 0);
                    const Real* __restrict__ tsc = &t_ref(k, j, 0), * __restrict__ tss = &t_ref(k, jm1, 0), * __restrict__ tsn = &t_ref(k, jp1, 0);
                    const Real* __restrict__ tskm = &t_ref(km1, j, 0), * __restrict__ tskp = &t_ref(kp1, j, 0);
                    const Real* __restrict__ baser = &t_rhs_base(k, j, 0), * __restrict__ mtin = &mt_src(k, j, 0);
                    Real* __restrict__ mtout = &mt_save(k, j, 0), * __restrict__ tout = &t_v(k, j, 0);
                    auto do_t = [&](int i, int im1, int ip1) {
                        const Real mc = mut_hyb(mcr[i], c1h_k, c2h_k), mnew = mut_hyb(mut_nr[i], c1h_k, c2h_k);
                        const Real muw = kHalf * (mut_hyb(mcr[im1], c1h_k, c2h_k) + mc);
                        const Real mue = kHalf * (mc + mut_hyb(mcr[ip1], c1h_k, c2h_k));
                        const Real mvs = kHalf * (mut_hyb(msr[i], c1h_k, c2h_k) + mc);
                        const Real mvn = kHalf * (mc + mut_hyb(mnr[i], c1h_k, c2h_k));
                        const Real tc = tsc[i];
                        const Real duw = muw * (ur[i] - usr[i]) * imfu[i], due = mue * (ur[i + 1] - usr[i + 1]) * imfu[i + 1];
                        const Real dvs = mvs * (vsr[i] - vssr[i]) * imfvs[i], dvn = mvn * (vnr[i] - vnsr[i]) * imfvn[i];
                        const Real fh = m2r[i] * ((due * kHalf * (tc + tsc[ip1]) - duw * kHalf * (tsc[im1] + tc)) * inv_dx +
                                                  (dvn * kHalf * (tc + tsn[i]) - dvs * kHalf * (tss[i] + tc)) * inv_dy);
                        const Real fz = ((wwt[i] - wwst[i]) * kHalf * (tc + tskp[i]) - (wwb[i] - wwsb[i]) * kHalf * (tskm[i] + tc)) * rdnw_k;
                        const Real mf = mtin[i] + dt_s * (baser[i] - fh - fz);
                        mtout[i] = mf;
                        tout[i] = mf / mnew;
                    };
                    if (nx > 0) do_t(0, 0, (nx > 1) ? 1 : 0);
                    WRF_IVDEP
                    for (int i = 1; i < nx - 1; ++i) {
                        const Real mc = mut_hyb(mcr[i], c1h_k, c2h_k), mnew = mut_hyb(mut_nr[i], c1h_k, c2h_k);
                        const Real muw = kHalf * (mut_hyb(mcr[i - 1], c1h_k, c2h_k) + mc);
                        const Real mue = kHalf * (mc + mut_hyb(mcr[i + 1], c1h_k, c2h_k));
                        const Real mvs = kHalf * (mut_hyb(msr[i], c1h_k, c2h_k) + mc);
                        const Real mvn = kHalf * (mc + mut_hyb(mnr[i], c1h_k, c2h_k));
                        const Real tc = tsc[i];
                        const Real duw = muw * (ur[i] - usr[i]) * imfu[i], due = mue * (ur[i + 1] - usr[i + 1]) * imfu[i + 1];
                        const Real dvs = mvs * (vsr[i] - vssr[i]) * imfvs[i], dvn = mvn * (vnr[i] - vnsr[i]) * imfvn[i];
                        const Real fh = m2r[i] * ((due * kHalf * (tc + tsc[i + 1]) - duw * kHalf * (tsc[i - 1] + tc)) * inv_dx +
                                                  (dvn * kHalf * (tc + tsn[i]) - dvs * kHalf * (tss[i] + tc)) * inv_dy);
                        const Real fz = ((wwt[i] - wwst[i]) * kHalf * (tc + tskp[i]) - (wwb[i] - wwsb[i]) * kHalf * (tskm[i] + tc)) * rdnw_k;
                        const Real mf = mtin[i] + dt_s * (baser[i] - fh - fz);
                        mtout[i] = mf;
                        tout[i] = mf / mnew;
                    }
                    if (nx > 1) do_t(nx - 1, nx - 2, nx - 1);
                });
            }
        }
#endif
#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP) && !defined(KOKKOS_ENABLE_SYCL)
        if (!ran_mass_host) {
            parallel_for_2d("ac_mass_ww", 0, ny, 0, nx, KOKKOS_LAMBDA(int j, int i) {
                const int jm1 = (j > 0) ? (j - 1) : 0, jp1 = (j + 1 < ny) ? (j + 1) : (ny - 1);
                const int im1 = (i > 0) ? (i - 1) : 0, ip1 = (i + 1 < nx) ? (i + 1) : (nx - 1);
                Real div_col[kMaxNz];
                Real dmu_dt = kZero;
                const Real m2 = msft2(j, i);
                for (int k = 0; k < nz; ++k) {
                    const Real c1h_k = c1h(k), c2h_k = c2h(k), mc = mut_hyb(mut_cur(j, i), c1h_k, c2h_k);
                    const Real muw = kHalf * (mut_hyb(mut_cur(j, im1), c1h_k, c2h_k) + mc);
                    const Real mue = kHalf * (mc + mut_hyb(mut_cur(j, ip1), c1h_k, c2h_k));
                    const Real mvs = kHalf * (mut_hyb(mut_cur(jm1, i), c1h_k, c2h_k) + mc);
                    const Real mvn = kHalf * (mc + mut_hyb(mut_cur(jp1, i), c1h_k, c2h_k));
                    const Real d = m2 * ((mue * u_new(k, j, i + 1) * inv_msfu(j, i + 1) - muw * u_new(k, j, i) * inv_msfu(j, i)) * inv_dx +
                                         (mvn * v_new(k, j + 1, i) * inv_msfv(j + 1, i) - mvs * v_new(k, j, i) * inv_msfv(j, i)) * inv_dy);
                    div_col[k] = d;
                    dmu_dt += d * dnw(k);
                }
                const Real mun = mu_v(j, i) + dt_s * dmu_dt;
                mu_new(j, i) = mun;
                mut_next(j, i) = wrf_max(kOne, mub(j, i) + mun);
                Real ww_k = kZero; ww_v(0, j, i) = kZero;
                for (int k = 0; k < nz; ++k) {
                    ww_k -= (c1h(k) * inv_c1h_int * dmu_dt + div_col[k]) * dnw(k);
                    ww_v(k + 1, j, i) = ww_k;
                }
                ww_v(nz, j, i) = kZero;
            });
            parallel_for_3d("ac_t", 0, nz, 0, ny, 0, nx, KOKKOS_LAMBDA(int k, int j, int i) {
                const int jm1 = (j > 0) ? (j - 1) : 0, jp1 = (j + 1 < ny) ? (j + 1) : (ny - 1);
                const int im1 = (i > 0) ? (i - 1) : 0, ip1 = (i + 1 < nx) ? (i + 1) : (nx - 1);
                const int km1 = (k > 0) ? (k - 1) : 0, kp1 = (k + 1 < nz) ? (k + 1) : (nz - 1);
                const Real c1h_k = c1h(k), c2h_k = c2h(k);
                const Real mc = mut_hyb(mut_cur(j, i), c1h_k, c2h_k), mnew = mut_hyb(mut_next(j, i), c1h_k, c2h_k);
                const Real muw = kHalf * (mut_hyb(mut_cur(j, im1), c1h_k, c2h_k) + mc);
                const Real mue = kHalf * (mc + mut_hyb(mut_cur(j, ip1), c1h_k, c2h_k));
                const Real mvs = kHalf * (mut_hyb(mut_cur(jm1, i), c1h_k, c2h_k) + mc);
                const Real mvn = kHalf * (mc + mut_hyb(mut_cur(jp1, i), c1h_k, c2h_k));
                const Real tc = t_ref(k, j, i);
                const Real duw = muw * (u_new(k, j, i) - u_ref(k, j, i)) * inv_msfu(j, i);
                const Real due = mue * (u_new(k, j, i + 1) - u_ref(k, j, i + 1)) * inv_msfu(j, i + 1);
                const Real dvs = mvs * (v_new(k, j, i) - v_ref(k, j, i)) * inv_msfv(j, i);
                const Real dvn = mvn * (v_new(k, j + 1, i) - v_ref(k, j + 1, i)) * inv_msfv(j + 1, i);
                const Real fh = msft2(j, i) * ((due * kHalf * (tc + t_ref(k, j, ip1)) - duw * kHalf * (t_ref(k, j, im1) + tc)) * inv_dx +
                                               (dvn * kHalf * (tc + t_ref(k, jp1, i)) - dvs * kHalf * (t_ref(k, jm1, i) + tc)) * inv_dy);
                const Real fz = ((ww_v(k + 1, j, i) - ww_ref(k + 1, j, i)) * kHalf * (tc + t_ref(kp1, j, i)) -
                                 (ww_v(k, j, i) - ww_ref(k, j, i)) * kHalf * (t_ref(km1, j, i) + tc)) * rdnw(k);
                const Real mf = mt_src(k, j, i) + dt_s * (t_rhs_base(k, j, i) - fh - fz);
                mt_save(k, j, i) = mf;
                t_v(k, j, i) = mf / mnew;
            });
        }
#else
        (void)ran_mass_host;
#endif

#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP) && !defined(KOKKOS_ENABLE_SYCL)
        // Vertically implicit Thomas solve for (w, ph) + EOS refresh (AVX2 compile-time strip on CPU!)
        const int n_strips = (nx + kThomasVec - 1) / kThomasVec;
        parallel_for_2d("ac_thomas", 0, ny, 0, n_strips, KOKKOS_LAMBDA(int j, int strip) {
            const int i0 = strip * kThomasVec;
            const int nvec = (i0 + kThomasVec <= nx) ? kThomasVec : (nx - i0);
            Real r_ph[kMaxNz + 1][kThomasVec];
            Real p_eos[kMaxNz][kThomasVec];
            Real k_coef[kMaxNz][kThomasVec];
            Real dp_exp[kMaxNz][kThomasVec];
            Real inv_mut_h[kMaxNz][kThomasVec];
            Real inv_mut_w[kMaxNz + 1][kThomasVec];
            Real sub[kMaxNz + 1][kThomasVec];
            Real diag[kMaxNz + 1][kThomasVec];
            Real sup[kMaxNz + 1][kThomasVec];
            Real rhs[kMaxNz + 1][kThomasVec];
            Real w_new[kMaxNz + 1][kThomasVec];
            Real mu_nv[kThomasVec], mut_nv[kThomasVec], w_bot[kThomasVec];

            auto run_thomas_strip = [&](int nv) {
                WRF_IVDEP
                for (int v = 0; v < nv; ++v) {
                    const int i = i0 + v;
                    const Real mun = mu_new(j, i), mutn = mut_next(j, i);
                    mu_v(j, i) = mun; mut_v(j, i) = mutn;
                    mu_nv[v] = mun; mut_nv[v] = mutn;
                    w_bot[v] = kHalf * (u_new(0, j, i) + u_new(0, j, i + 1)) * dhx(j, i) +
                               kHalf * (v_new(0, j, i) + v_new(0, j + 1, i)) * dhy(j, i);
                    r_ph[0][v] = kZero; w_new[0][v] = w_bot[v]; w_new[nz][v] = kZero;
                }

                for (int k = 1; k <= nz; ++k) {
                    const Real c1f_k = c1f(k), c2f_k = c2f(k);
                    const Real* __restrict__ phtr = &ph_tend(k, j, i0);
                    const Real* __restrict__ wr = &w_v(k, j, i0);
                    const Real* __restrict__ wwr = &ww_v(k, j, i0);
                    if (k < nz) {
                        const Real rdn_k = rdn(k);
                        const Real* __restrict__ pbm = &phb(k - 1, j, i0), * __restrict__ psm = &ph_ref(k - 1, j, i0);
                        const Real* __restrict__ pbp = &phb(k + 1, j, i0), * __restrict__ psp = &ph_ref(k + 1, j, i0);
                        WRF_IVDEP
                        for (int v = 0; v < nv; ++v) {
                            const Real inv_mw = kOne / mut_hyb(mut_nv[v], c1f_k, c2f_k);
                            inv_mut_w[k][v] = inv_mw;
                            const Real dphi = kHalf * ((pbp[v] + psp[v]) - (pbm[v] + psm[v])) * rdn_k;
                            r_ph[k][v] = dt_s * (phtr[v] + g_fm * wr[v] - (wwr[v] * inv_mw) * dphi);
                        }
                    } else {
                        const Real rdnw_top = rdnw(nz - 1);
                        const Real* __restrict__ pbm = &phb(nz - 1, j, i0), * __restrict__ psm = &ph_ref(nz - 1, j, i0);
                        const Real* __restrict__ pbt = &phb(nz, j, i0), * __restrict__ pst = &ph_ref(nz, j, i0);
                        WRF_IVDEP
                        for (int v = 0; v < nv; ++v) {
                            const Real inv_mw = kOne / mut_hyb(mut_nv[v], c1f_k, c2f_k);
                            const Real dphi = ((pbt[v] + pst[v]) - (pbm[v] + psm[v])) * rdnw_top;
                            r_ph[nz][v] = dt_s * (phtr[v] + g_fm * wr[v] - (wwr[v] * inv_mw) * dphi);
                        }
                    }
                }

                for (int k = 0; k < nz; ++k) {
                    const Real rdnw_k = rdnw(k), c1h_k = c1h(k), c2h_k = c2h(k);
                    const Real k_scale = -rdnw_k * dt_g_fp;
                    const Real* __restrict__ albr = &alb(k, j, i0), * __restrict__ pbr = &pb(k, j, i0);
                    const Real* __restrict__ phlo = &ph_v(k, j, i0), * __restrict__ phhi = &ph_v(k + 1, j, i0);
                    const Real* __restrict__ tr = &t_v(k, j, i0), * __restrict__ pfs = &p_full_save(k, j, i0);
                    const Real* __restrict__ ats = &alpha_t_save(k, j, i0), * __restrict__ ccr = &c_coef(k, j, i0);
                    Real eps_v[kThomasVec];
                    int any_big = 0;
                    WRF_IVDEP
                    for (int v = 0; v < nv; ++v) {
                        const Real inv_mh = kOne / mut_hyb(mut_nv[v], c1h_k, c2h_k);
                        inv_mut_h[k][v] = inv_mh;
                        const Real alb_k = albr[v];
                        const Real al_k = (-rdnw_k * (phhi[v] - phlo[v]) - (c1h_k * mu_nv[v]) * alb_k) * inv_mh;
                        const Real alt_k = wrf_max(kMinAlt, alb_k + al_k);
                        const Real theta = wrf_max(kMinTheta, tr[v] + kTBase);
                        const Real eps = (theta * ats[v]) / alt_k - kOne;
                        eps_v[v] = eps;
                        any_big |= (Kokkos::abs(eps) > kPowTol) ? 1 : 0;
                        p_eos[k][v] = pfs[v] * pow_gamma_1p_poly(eps) - pbr[v];
                        const Real c_k = ccr[v];
                        k_coef[k][v] = c_k * k_scale;
                        dp_exp[k][v] = c_k * rdnw_k * (r_ph[k + 1][v] - r_ph[k][v]);
                    }
                    if (any_big) {
                        for (int v = 0; v < nv; ++v) {
                            if (Kokkos::abs(eps_v[v]) > kPowTol) {
                                p_eos[k][v] = pfs[v] * wrf_fast_pow_exp_log(kOne + eps_v[v], kGamma) - pbr[v];
                            }
                        }
                    }
                }

                const int n_int = nz - 1;
                if (n_int > 0) {
                    for (int k = 1; k <= n_int; ++k) {
                        const Real rdn_k = rdn(k), c1f_k = c1f(k);
                        const Real* __restrict__ wr = &w_v(k, j, i0), * __restrict__ wtr = &w_tend(k, j, i0);
                        const Real* __restrict__ qtm = &qt_cache(k - 1, j, i0), * __restrict__ qtp = &qt_cache(k, j, i0);
                        WRF_IVDEP
                        for (int v = 0; v < nv; ++v) {
                            const Real inv_mw = inv_mut_w[k][v];
                            const Real qt_k = kHalf * (qtm[v] + qtp[v]);
                            const Real inv_1pqt = kOne / (kOne + qt_k);
                            const Real g_over = (kG * inv_mw) * inv_1pqt;
                            const Real neg_a = (dt_g_fp * rdn_k) * inv_mw * inv_1pqt;
                            const Real pgrad = g_over * ((p_eos[k][v] - p_eos[k - 1][v]) * rdn_k - c1f_k * mu_nv[v]) -
                                               (kG * qt_k) * inv_1pqt;
                            const Real sv = neg_a * k_coef[k - 1][v], spv = neg_a * k_coef[k][v];
                            sub[k][v] = sv; sup[k][v] = spv; diag[k][v] = kOne - sv - spv;
                            rhs[k][v] = wr[v] + dt_s * (wtr[v] + pgrad) + neg_a * (dp_exp[k][v] - dp_exp[k - 1][v]);
                        }
                    }
                    for (int k = 2; k <= n_int; ++k) {
                        WRF_IVDEP
                        for (int v = 0; v < nv; ++v) {
                            const Real fac = sub[k][v] / diag[k - 1][v];
                            diag[k][v] -= fac * sup[k - 1][v];
                            rhs[k][v] -= fac * rhs[k - 1][v];
                        }
                    }
                    WRF_IVDEP
                    for (int v = 0; v < nv; ++v) w_new[n_int][v] = rhs[n_int][v] / diag[n_int][v];
                    for (int k = n_int - 1; k >= 1; --k) {
                        WRF_IVDEP
                        for (int v = 0; v < nv; ++v)
                            w_new[k][v] = (rhs[k][v] - sup[k][v] * w_new[k + 1][v]) / diag[k][v];
                    }
                }

                Real* __restrict__ w0r = &w_v(0, j, i0);
                WRF_IVDEP
                for (int v = 0; v < nv; ++v) w0r[v] = w_bot[v];
                for (int k = 1; k <= nz; ++k) {
                    Real* __restrict__ phr = &ph_v(k, j, i0), * __restrict__ wr = &w_v(k, j, i0);
                    WRF_IVDEP
                    for (int v = 0; v < nv; ++v) {
                        phr[v] += r_ph[k][v] + dt_g_fp * w_new[k][v];
                        wr[v] = w_new[k][v];
                    }
                }
                Real* __restrict__ wtopr = &w_v(nz, j, i0);
                WRF_IVDEP
                for (int v = 0; v < nv; ++v) wtopr[v] = kZero;

                if (need_diag_out) {
                    for (int k = 0; k < nz; ++k) {
                        const Real rdnw_k = rdnw(k), c1h_k = c1h(k);
                        const Real* __restrict__ albr = &alb(k, j, i0);
                        const Real* __restrict__ phlo = &ph_v(k, j, i0), * __restrict__ phhi = &ph_v(k + 1, j, i0);
                        Real* __restrict__ alo = &al_v(k, j, i0), * __restrict__ alto = &alt_v(k, j, i0), * __restrict__ po = &p_v(k, j, i0);
                        WRF_IVDEP
                        for (int v = 0; v < nv; ++v) {
                            const Real alb_k = albr[v];
                            const Real al_k = (-rdnw_k * (phhi[v] - phlo[v]) - (c1h_k * mu_nv[v]) * alb_k) * inv_mut_h[k][v];
                            alo[v] = al_k;
                            alto[v] = wrf_max(kMinAlt, alb_k + al_k);
                            const Real wlo = (k == 0) ? kZero : w_new[k][v];
                            po[v] = p_eos[k][v] + dp_exp[k][v] - k_coef[k][v] * (w_new[k + 1][v] - wlo);
                        }
                    }
                }
            };

            if (nvec == kThomasVec) {
                run_thomas_strip(kThomasVec);
            } else {
                run_thomas_strip(nvec);
            }
        });
#else
        // Opt F2: 5-kernel high-occupancy 3D-split + bank-conflict-free shared-memory lean Thomas.
        // Reuses unused DomainState scratch fields (NEVER scratch_w, which aliases ww_ref_f).
        {
            const bool is_last_sub = (step + 1 == nsub);
            auto rhs_fh_buf = s.scratch_s1.view();
            auto p_eos_buf = s.scratch_s2.view();
            auto r_ph_buf = s.scratch_flux_z.view();

            ConstRestrictView1D<Real> r_c1h = c1h, r_c2h = c2h, r_c1f = c1f, r_c2f = c2f;
            ConstRestrictView1D<Real> r_dnw = dnw, r_rdnw = rdnw, r_rdn = rdn;
            ConstRestrictView2D<Real> r_mut_cur = mut_cur, r_mub = mub, r_msft2 = msft2;
            ConstRestrictView2D<Real> r_inv_msfu = inv_msfu, r_inv_msfv = inv_msfv;
            ConstRestrictView2D<Real> r_dhx = dhx, r_dhy = dhy;
            ConstRestrictView3D<Real> r_un = u_new, r_vn = v_new, r_ur = u_ref, r_vr = v_ref;
            ConstRestrictView3D<Real> r_tr = t_ref, r_wwr = ww_ref, r_trhs = t_rhs_base;
            ConstView3D<Real> r_mts = mt_src;  // may alias mt_save on step > 0
            ConstRestrictView3D<Real> r_pht = ph_tend, r_wt = w_tend;
            ConstRestrictView3D<Real> r_dphir = dphi_ref, r_alb = alb, r_pb = pb;
            ConstRestrictView3D<Real> r_ats = alpha_t_save, r_pfs = p_full_save, r_cc = c_coef, r_qt = qt_cache;

            // Kernel 2a: horizontal dry-mass flux divergence + horizontal theta flux divergence
            parallel_for_3d("ac_div_fh_3d_gpu", 0, nz, 0, ny, 0, nx, KOKKOS_LAMBDA(int k, int j, int i) {
                const int jm1 = (j > 0) ? (j - 1) : 0, jp1 = (j + 1 < ny) ? (j + 1) : (ny - 1);
                const int im1 = (i > 0) ? (i - 1) : 0, ip1 = (i + 1 < nx) ? (i + 1) : (nx - 1);
                const Real c1h_k = r_c1h(k), c2h_k = r_c2h(k);
                const Real mc = mut_hyb(r_mut_cur(j, i), c1h_k, c2h_k);
                const Real muw = kHalf * (mut_hyb(r_mut_cur(j, im1), c1h_k, c2h_k) + mc);
                const Real mue = kHalf * (mc + mut_hyb(r_mut_cur(j, ip1), c1h_k, c2h_k));
                const Real mvs = kHalf * (mut_hyb(r_mut_cur(jm1, i), c1h_k, c2h_k) + mc);
                const Real mvn = kHalf * (mc + mut_hyb(r_mut_cur(jp1, i), c1h_k, c2h_k));

                const Real m2 = r_msft2(j, i);
                const Real imfu_w = r_inv_msfu(j, i), imfu_e = r_inv_msfu(j, i + 1);
                const Real imfv_s = r_inv_msfv(j, i), imfv_n = r_inv_msfv(j + 1, i);
                const Real u_w = r_un(k, j, i), u_e = r_un(k, j, i + 1);
                const Real v_s = r_vn(k, j, i), v_n = r_vn(k, j + 1, i);

                div3d(k, j, i) = m2 * ((mue * u_e * imfu_e - muw * u_w * imfu_w) * inv_dx +
                                       (mvn * v_n * imfv_n - mvs * v_s * imfv_s) * inv_dy);

                const Real tc = r_tr(k, j, i);
                const Real duw = muw * (u_w - r_ur(k, j, i)) * imfu_w;
                const Real due = mue * (u_e - r_ur(k, j, i + 1)) * imfu_e;
                const Real dvs = mvs * (v_s - r_vr(k, j, i)) * imfv_s;
                const Real dvn = mvn * (v_n - r_vr(k, j + 1, i)) * imfv_n;
                const Real fh = m2 * ((due * kHalf * (tc + r_tr(k, j, ip1)) - duw * kHalf * (r_tr(k, j, im1) + tc)) * inv_dx +
                                      (dvn * kHalf * (tc + r_tr(k, jp1, i)) - dvs * kHalf * (r_tr(k, jm1, i) + tc)) * inv_dy);
                rhs_fh_buf(k, j, i) = r_trhs(k, j, i) - fh;
            });

            // Kernel 2b: column dry-mass update + ww vertical integration (zero local arrays)
            ConstRestrictView3D<Real> r_div = div3d;
            parallel_for_2d("ac_ww_2d_gpu", 0, ny, 0, nx, KOKKOS_LAMBDA(int j, int i) {
                Real dmu_dt = kZero;
                for (int k = 0; k < nz; ++k) {
                    dmu_dt += r_div(k, j, i) * r_dnw(k);
                }
                const Real mu_n = mu_v(j, i) + dt_s * dmu_dt;
                const Real mut_n = wrf_max(kOne, r_mub(j, i) + mu_n);
                mu_v(j, i) = mu_n;
                mut_v(j, i) = mut_n;
                mut_next(j, i) = mut_n;
                Real ww_k = kZero;
                ww_v(0, j, i) = kZero;
                for (int k = 0; k < nz; ++k) {
                    ww_k -= (r_c1h(k) * inv_c1h_int * dmu_dt + r_div(k, j, i)) * r_dnw(k);
                    ww_v(k + 1, j, i) = (k + 1 < nz) ? ww_k : kZero;
                }
            });

            // Kernel 2c: fused 3D t update + r_ph + p_eos
            ConstRestrictView2D<Real> r_mu_next = mu_v, r_mut_next = mut_next;
            ConstRestrictView3D<Real> r_ww = ww_v, r_w_ro = w_v, r_ph_ro = ph_v, r_rhs_fh = rhs_fh_buf;
            parallel_for_3d("ac_t_rph_peos_3d_gpu", 0, nz + 1, 0, ny, 0, nx, KOKKOS_LAMBDA(int k, int j, int i) {
                const Real mut_n = r_mut_next(j, i);
                if (k == 0) {
                    r_ph_buf(0, j, i) = kZero;
                } else {
                    const Real inv_mw = kOne / mut_hyb(mut_n, r_c1f(k), r_c2f(k));
                    r_ph_buf(k, j, i) = dt_s * (r_pht(k, j, i) + g_fm * r_w_ro(k, j, i) -
                                                (r_ww(k, j, i) * inv_mw) * r_dphir(k, j, i));
                }
                if (k < nz) {
                    const int km1 = (k > 0) ? (k - 1) : 0;
                    const int kp1 = (k + 1 < nz) ? (k + 1) : (nz - 1);
                    const Real c1h_k = r_c1h(k), c2h_k = r_c2h(k), rdnw_k = r_rdnw(k);
                    const Real tc = r_tr(k, j, i);
                    const Real fz = ((r_ww(k + 1, j, i) - r_wwr(k + 1, j, i)) * kHalf * (tc + r_tr(kp1, j, i)) -
                                     (r_ww(k, j, i) - r_wwr(k, j, i)) * kHalf * (r_tr(km1, j, i) + tc)) * rdnw_k;
                    const Real mf = r_mts(k, j, i) + dt_s * (r_rhs_fh(k, j, i) - fz);
                    if (!is_last_sub) mt_save(k, j, i) = mf;
                    const Real inv_mh = kOne / mut_hyb(mut_n, c1h_k, c2h_k);
                    const Real t_k = mf * inv_mh;
                    t_v(k, j, i) = t_k;

                    const Real alb_k = r_alb(k, j, i);
                    const Real al_k = (-rdnw_k * (r_ph_ro(k + 1, j, i) - r_ph_ro(k, j, i)) -
                                       (c1h_k * r_mu_next(j, i)) * alb_k) * inv_mh;
                    const Real alt_k = wrf_max(kMinAlt, alb_k + al_k);
                    const Real theta = wrf_max(kMinTheta, t_k + kTBase);
                    const Real eps = (theta * r_ats(k, j, i)) / alt_k - kOne;
                    const Real pfac = (Kokkos::abs(eps) > kPowTol)
                                          ? wrf_fast_pow_exp_log(kOne + eps, kGamma)
                                          : pow_gamma_1p_poly(eps);
                    p_eos_buf(k, j, i) = r_pfs(k, j, i) * pfac - r_pb(k, j, i);
                }
            });

            // Kernel 2d: lean bank-conflict-free shared-memory Thomas solve for (w, ph)
            using TeamPolicy = Kokkos::TeamPolicy<ExecSpace>;
            using TeamMember = typename TeamPolicy::member_type;
            using ScratchView2D = Kokkos::View<Real**, Kokkos::LayoutRight,
                                               typename ExecSpace::scratch_memory_space,
                                               Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
            constexpr int kTeamSize = 32;
            const int n_cols = ny * nx;
            const int n_teams = (n_cols + kTeamSize - 1) / kTeamSize;
            const std::size_t shmem_bytes = 2 * ScratchView2D::shmem_size(nz, kTeamSize);
            ConstRestrictView3D<Real> r_peos = p_eos_buf, r_rph = r_ph_buf;
            TeamPolicy policy(n_teams, kTeamSize);
            Kokkos::parallel_for(
                "ac_thomas_smem_gpu",
                policy.set_scratch_size(0, Kokkos::PerTeam(shmem_bytes)),
                KOKKOS_LAMBDA(const TeamMember& team) {
                    ScratchView2D c_prime(team.team_scratch(0), nz, kTeamSize);
                    ScratchView2D d_prime(team.team_scratch(0), nz, kTeamSize);
                    const int tid = team.team_rank();
                    const int col = team.league_rank() * kTeamSize + tid;
                    if (col >= n_cols) return;
                    const int j = col / nx, i = col % nx;
                    const Real mu_n = r_mu_next(j, i);
                    const Real mut_n = r_mut_next(j, i);
                    const Real w_bot = kHalf * (r_un(0, j, i) + r_un(0, j, i + 1)) * r_dhx(j, i) +
                                       kHalf * (r_vn(0, j, i) + r_vn(0, j + 1, i)) * r_dhy(j, i);

                    const int n_int = nz - 1;
                    Real r_ph_lo = kZero;
                    Real p_prev = kZero, k_prev = kZero, dp_prev = kZero;
                    Real inv_mw_lo = kOne, qt_prev = kZero;
                    Real inv_diag_prev = kOne, sup_prev = kZero, rhs_prev = kZero;

                    for (int k = 0; k < nz; ++k) {
                        const Real rdnw_k = r_rdnw(k);
                        const Real r_ph_hi = r_rph(k + 1, j, i);
                        const Real p_cur = r_peos(k, j, i);
                        const Real c_k = r_cc(k, j, i);
                        const Real k_cur = c_k * (-rdnw_k * dt_g_fp);
                        const Real dp_cur = c_k * rdnw_k * (r_ph_hi - r_ph_lo);
                        const Real qt_cur = r_qt(k, j, i);

                        if (k >= 1 && k <= n_int) {
                            const Real rdn_k = r_rdn(k);
                            const Real qt_k = kHalf * (qt_prev + qt_cur);
                            const Real inv_1pqt = kOne / (kOne + qt_k);
                            const Real g_over = (kG * inv_mw_lo) * inv_1pqt;
                            const Real neg_a = (dt_g_fp * rdn_k) * inv_mw_lo * inv_1pqt;
                            const Real pgrad = g_over * ((p_cur - p_prev) * rdn_k - r_c1f(k) * mu_n) -
                                               (kG * qt_k) * inv_1pqt;
                            const Real sv = neg_a * k_prev;
                            const Real spv = neg_a * k_cur;
                            Real dv = kOne - sv - spv;
                            Real rv = w_v(k, j, i) + dt_s * (r_wt(k, j, i) + pgrad) + neg_a * (dp_cur - dp_prev);
                            if (k > 1) {
                                const Real fac = sv * inv_diag_prev;
                                dv -= fac * sup_prev;
                                rv -= fac * rhs_prev;
                            }
                            inv_diag_prev = kOne / dv;
                            c_prime(k, tid) = spv * inv_diag_prev;
                            d_prime(k, tid) = rv * inv_diag_prev;
                            sup_prev = spv;
                            rhs_prev = rv;
                        }

                        r_ph_lo = r_ph_hi;
                        p_prev = p_cur;
                        k_prev = k_cur;
                        dp_prev = dp_cur;
                        inv_mw_lo = kOne / mut_hyb(mut_n, r_c1f(k + 1), r_c2f(k + 1));
                        qt_prev = qt_cur;
                    }

                    Real w_above = kZero;
                    for (int k = n_int; k >= 1; --k) {
                        const Real wk = d_prime(k, tid) - ((k < n_int) ? (c_prime(k, tid) * w_above) : kZero);
                        w_v(k, j, i) = wk;
                        ph_v(k, j, i) += r_rph(k, j, i) + dt_g_fp * wk;
                        w_above = wk;
                    }
                    w_v(0, j, i) = w_bot;
                    w_v(nz, j, i) = kZero;
                    ph_v(nz, j, i) += r_rph(nz, j, i);
                });

            // Kernel 2e: diagnostic refresh for (al, alt, p) when needed
            if (need_diag_out) {
                ConstRestrictView3D<Real> r_ph_new = ph_v, r_w_new = w_v;
                parallel_for_3d("ac_diag_3d_gpu", 0, nz, 0, ny, 0, nx, KOKKOS_LAMBDA(int k, int j, int i) {
                    const Real rdnw_k = r_rdnw(k), c1h_k = r_c1h(k), c2h_k = r_c2h(k);
                    const Real inv_mh = kOne / mut_hyb(r_mut_next(j, i), c1h_k, c2h_k);
                    const Real alb_k = r_alb(k, j, i);
                    const Real al_k = (-rdnw_k * (r_ph_new(k + 1, j, i) - r_ph_new(k, j, i)) -
                                       (c1h_k * r_mu_next(j, i)) * alb_k) * inv_mh;
                    al_v(k, j, i) = al_k;
                    alt_v(k, j, i) = wrf_max(kMinAlt, alb_k + al_k);
                    const Real wlo = (k == 0) ? kZero : r_w_new(k, j, i);
                    const Real whi = r_w_new(k + 1, j, i);
                    p_v(k, j, i) = r_peos(k, j, i) +
                                   r_cc(k, j, i) * rdnw_k * ((r_rph(k + 1, j, i) - r_rph(k, j, i)) + dt_g_fp * (whi - wlo));
                });
            }
        }
#endif

        std::swap(mut_cur, mut_next);
    }

    if (do_fused_w_damp && dt_rk > kZero) apply_w_damping(s, dt_rk, cfg);
}

}  // namespace

void compute_hydrostatic_diagnostics(DomainState& s) {
    const Real inv_dx = kOne / s.dx, inv_dy = kOne / s.dy;
    const Real inv_c1h_int = compute_inv_c1h_integral(s);
    update_mut_kernel(s);
    update_z_kernel(s);
    compute_ww_kernel(s, inv_dx, inv_dy, inv_c1h_int);
}

void compute_pressure_and_density(DomainState& s) {
    update_mut_kernel(s);
    p_and_rho_kernel(s, false);
}

void advect_scalar_rk3_step(
    const DomainState& s, const Field3D<Real>& phi_old,
    const Field3D<Real>& phi_adv, Field3D<Real>& phi_out,
    Real dt_rk, bool positive_definite) {
    advect_scalar_rk3_impl(s, phi_old, phi_adv, phi_out, dt_rk, positive_definite, false);
}

void advect_momentum_tendencies(DomainState& s) { advect_momentum_impl(s); }
void apply_coriolis(DomainState& s) { apply_coriolis_impl(s); }
void apply_smagorinsky_diffusion(DomainState& s, const DomainConfig& cfg) { apply_smagorinsky_impl(s, cfg); }

void apply_rayleigh_damping(DomainState& s, Real dt, const DomainConfig& cfg) {
    const Real zdamp = cfg.zdamp, dampcoef = cfg.dampcoef;
    if (zdamp <= kZero || dampcoef <= kZero || dt <= kZero) return;
    const int nz = s.nz, ny = s.ny, nx = s.nx;
    constexpr Real kInvG = kOne / kG;
    const Real inv_zdamp = kOne / zdamp;
    auto phb = s.phb.const_view(), ph = s.ph.const_view();
    auto w = s.w.view();
    parallel_for_3d("rayleigh_damp", 1, nz, 0, ny, 0, nx, KOKKOS_LAMBDA(int k, int j, int i) {
        const Real dist = (phb(nz, j, i) + ph(nz, j, i)) * kInvG - (phb(k, j, i) + ph(k, j, i)) * kInvG;
        if (dist < zdamp) {
            const Real sn = Kokkos::sin(kHalf * kPi * wrf_clamp(kOne - dist * inv_zdamp, kZero, kOne));
            w(k, j, i) /= (kOne + dampcoef * sn * sn * dt);
        }
    });
    parallel_for_2d("rayleigh_top", 0, ny, 0, nx, KOKKOS_LAMBDA(int j, int i) { w(nz, j, i) = kZero; });
}

void apply_w_damping(DomainState& s, Real dt, const DomainConfig& cfg) {
    if (!cfg.w_damping || dt <= kZero) return;
    const int nz = s.nz, ny = s.ny, nx = s.nx;
    constexpr Real cfl_crit = static_cast<Real>(0.85), k03 = static_cast<Real>(0.3), kHalfInvG = kHalf / kG;
    auto phb = s.phb.const_view(), ph = s.ph.const_view();
    auto w = s.w.view();
    parallel_for_3d("w_damp", 1, nz, 0, ny, 0, nx, KOKKOS_LAMBDA(int k, int j, int i) {
        const Real dz = ((phb(k + 1, j, i) + ph(k + 1, j, i)) - (phb(k - 1, j, i) + ph(k - 1, j, i))) * kHalfInvG;
        if (dz <= kOne) return;
        const Real w_val = w(k, j, i), abs_w = Kokkos::abs(w_val);
        const Real cfl_w = abs_w * dt / dz;
        if (cfl_w > cfl_crit) {
            const Real w_max = cfl_crit * dz / dt, ex = cfl_w - cfl_crit;
            const Real w_new = w_max + (abs_w - w_max) / (kOne + k03 * ex + kHalf * ex * ex);
            w(k, j, i) = (w_val >= kZero) ? w_new : -w_new;
        }
    });
}

void acoustic_substep_klemp_wilhelmson(DomainState& s, Real dt_rk, int ns, const DomainConfig& cfg) {
    compute_hydro_and_eos_fused(s, false);
    Kokkos::deep_copy(s.u_save.view(), s.u.view());
    Kokkos::deep_copy(s.v_save.view(), s.v.view());
    Kokkos::deep_copy(s.w_save.view(), s.w.view());
    Kokkos::deep_copy(s.ph_save.view(), s.ph.view());
    Kokkos::deep_copy(s.t_save.view(), s.t.view());
    Kokkos::deep_copy(s.mu_save.view(), s.mu.view());
    Kokkos::deep_copy(s.scratch_w.view(), s.ww.view());
    acoustic_substep_impl(s, s.u_save, s.v_save, s.ph_save, s.t_save, s.scratch_w,
                          dt_rk, ns, cfg, true, false, false, true);
}

void rk3_dynamics_step(
    DomainState& s, Real dt, int ns, const DomainConfig& cfg, double sim_time_s,
    const BoundaryData* bdy_d01, const DomainState* parent_d01, StepProfile* prof) {
    using Clock = std::chrono::steady_clock;
    auto prof_t0 = [&]() noexcept { return prof ? Clock::now() : Clock::time_point{}; };
    auto prof_add = [&](double& acc, Clock::time_point t0) noexcept {
        if (prof) { Kokkos::fence(); acc += std::chrono::duration<double>(Clock::now() - t0).count(); }
    };

    auto tp = prof_t0();
    compute_hydro_and_eos_fused(s, true);
    if (prof) prof_add(prof->dyn_init_s, tp);

    const int ns_base = std::max(1, ns);
    const Real rk_dt[3] = { dt / static_cast<Real>(3.0), dt / static_cast<Real>(2.0), dt };
    const int rk_ns[3] = {
        compute_safe_acoustic_substeps(s, rk_dt[0], std::max(1, (ns_base + 1) / 3)),
        compute_safe_acoustic_substeps(s, rk_dt[1], std::max(1, (ns_base + 1) / 2)),
        compute_safe_acoustic_substeps(s, rk_dt[2], ns_base)
    };
    const Real inv_dx = kOne / s.dx, inv_dy = kOne / s.dy;
    const Real inv_c1h_int = compute_inv_c1h_integral(s);

    for (int rk = 0; rk < 3; ++rk) {
        tp = prof_t0();
        if (rk > 0) compute_ww_kernel(s, inv_dx, inv_dy, inv_c1h_int);
        advect_momentum_impl(s);
        apply_coriolis_impl(s);
        if (prof) prof_add(prof->dyn_mom_cor_s, tp);

        tp = prof_t0();
        apply_smagorinsky_impl(s, cfg);
        if (prof) prof_add(prof->dyn_smag_s, tp);

        tp = prof_t0();
        acoustic_substep_impl(s, s.u_old, s.v_old, s.ph_old, s.t_old, s.scratch_w,
                              rk_dt[rk], rk_ns[rk], cfg,
                              /*init_ref_cache=*/(rk == 0),
                              /*restore_from_ref=*/(rk > 0),
                              /*do_fused_w_damp=*/cfg.w_damping,
                              /*update_diag_on_last=*/false);
        if (prof) prof_add(prof->dyn_acoustic_s, tp);

        if (rk == 2) {
            tp = prof_t0();
            compute_ww_kernel(s, inv_dx, inv_dy, inv_c1h_int);
            auto advect_moist = [&](Field3D<Real>& q, bool always_act = false) {
                if (advect_scalar_rk3_impl(s, q, q, s.scratch_s1, rk_dt[rk], true, true, always_act)) {
                    q.swap(s.scratch_s1);
                }
            };
            advect_moist(s.qv, true); advect_moist(s.qc); advect_moist(s.qr);
            advect_moist(s.qi); advect_moist(s.qs); advect_moist(s.qg);
            advect_moist(s.nr); advect_moist(s.ni); advect_moist(s.ns); advect_moist(s.ng);
            if (prof) prof_add(prof->dyn_scalar_adv_s, tp);
        }
    }

    tp = prof_t0();
    apply_rayleigh_damping(s, dt, cfg);
    const double next_time_s = sim_time_s + static_cast<double>(dt);
    if (bdy_d01 != nullptr && bdy_d01->loaded) {
        apply_lateral_boundary_d01(s, *bdy_d01, next_time_s, cfg.spec_bdy_width, dt);
    } else if (parent_d01 != nullptr) {
        apply_nested_boundary_d02(s, *parent_d01, cfg, cfg.spec_bdy_width);
    }
    compute_hydro_and_eos_fused(s, false);
    if (prof) prof_add(prof->dyn_ray_bdy_eos_s, tp);
}

}  // namespace wrf
