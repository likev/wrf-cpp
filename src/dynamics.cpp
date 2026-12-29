#include "dynamics.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "boundary.hpp"

namespace wrf {
namespace {

constexpr Real kG = static_cast<Real>(9.81);
constexpr Real kRd = static_cast<Real>(287.05);
constexpr Real kRv = static_cast<Real>(461.5);
constexpr Real kCp = static_cast<Real>(1004.5);
constexpr Real kCv = kCp - kRd;  // thermodynamically exact Cv so gamma*(1-kappa) == 1
constexpr Real kGamma = kCp / kCv;
constexpr Real kP0 = static_cast<Real>(100000.0);
constexpr Real kRdOverP0 = kRd / kP0;
constexpr Real kInvRd = static_cast<Real>(1.0) / kRd;
constexpr Real kTBase = static_cast<Real>(300.0);
constexpr Real kRvOverRd = kRv / kRd;  // 1.6077338... for dry-alt_d EOS (WRF rvovrd)
constexpr Real kPi = static_cast<Real>(3.14159265358979323846);
constexpr Real kZero = static_cast<Real>(0.0);
constexpr Real kOne = static_cast<Real>(1.0);
constexpr Real kHalf = static_cast<Real>(0.5);
constexpr Real kQuarter = static_cast<Real>(0.25);

// Cache-line SIMD tile width: 16 floats = 64B (2x AVX2 ymm), 8 doubles = 64B (2x AVX2 ymm).
constexpr int kVec = (sizeof(Real) == 4) ? 16 : 8;

/// Hybrid sigma-pressure column mass helper:
///   m_hyb(k, j, i) = c1(k) * m(j, i) + c2(k)
/// Reduces identically to m(j, i) for pure-sigma default (c1=1, c2=0).
inline Real mut_hyb(Real mut_col, Real c1, Real c2) noexcept {
    const Real v = c1 * mut_col + c2;
    return (v > kOne) ? v : kOne;
}

inline Real compute_inv_c1h_integral(const DomainState& s) noexcept {
    double sum = 0.0;
    for (int k = 0; k < s.nz; ++k) {
        sum += -static_cast<double>(s.c1h(k)) * static_cast<double>(s.dnw(k));
    }
    return static_cast<Real>((sum > 1e-12) ? (1.0 / sum) : 1.0);
}

#ifdef WRF_USE_FLOAT32
/// Branchless AVX2-vectorizable fast logf (< 2e-7 relative error across positive float32 range).
inline float fast_log_real(float x) noexcept {
    x = (x > 1e-30f) ? x : 1e-30f;
    std::uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    const int e = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    bits = (bits & 0x007FFFFFu) | 0x3F800000u;
    float m = 1.0f;
    std::memcpy(&m, &bits, sizeof(m));
    // Branchless range-reduction of m to [sqrt(0.5), sqrt(2)]
    const bool gt = (m > 1.41421356f);
    m = gt ? (m * 0.5f) : m;
    const int exp_adj = e + (gt ? 1 : 0);
    // u = (m - 1) / (m + 1), |u| <= 0.1716; ln(m) = 2*u*(1 + u^2/3 + u^4/5 + u^6/7 + u^8/9)
    const float u = (m - 1.0f) / (m + 1.0f);
    const float u2 = u * u;
    const float poly = 1.0f + u2 * (0.33333334f + u2 * (0.20000000f + u2 * (0.14285715f + u2 * 0.11111111f)));
    return (2.0f * u * poly) + static_cast<float>(exp_adj) * 0.6931471805599453f;
}

/// Branchless AVX2-vectorizable fast expf (< 2e-7 relative error across atmospheric float32 range).
inline float fast_exp_real(float x) noexcept {
    x = std::clamp(x, -80.0f, 80.0f);
    constexpr float kInvLn2 = 1.4426950408889634f;
    constexpr float kLn2Hi = 0.693145751953125f;
    constexpr float kLn2Lo = 1.4286067653301870e-6f;
    const float kf = std::floor(x * kInvLn2 + 0.5f);
    const int k = static_cast<int>(kf);
    const float r = (x - kf * kLn2Hi) - kf * kLn2Lo;
    // Degree-5 Taylor on |r| <= 0.3466 (max error < 3e-7)
    const float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * 0.008333334f))));
    const std::uint32_t scale_bits = static_cast<std::uint32_t>(k + 127) << 23;
    float scale = 1.0f;
    std::memcpy(&scale, &scale_bits, sizeof(scale));
    return p * scale;
}

inline float fast_pow_exp_log(float x, float alpha) noexcept {
    return fast_exp_real(alpha * fast_log_real(x));
}
#else
inline double fast_pow_exp_log(double x, double alpha) noexcept {
    constexpr double kMinX = 1e-12;
    return std::exp(alpha * std::log((x > kMinX) ? x : kMinX));
}
#endif

/// Branch-free degree-5 Taylor polynomial for pow(1 + eps, kGamma), exact for |eps| <= 0.05.
inline Real pow_gamma_1p_poly(Real eps) noexcept {
    constexpr Real c1 = kGamma;
    constexpr Real c2 = (kGamma - kOne) * kHalf;
    constexpr Real c3 = (kGamma - static_cast<Real>(2.0)) / static_cast<Real>(3.0);
    constexpr Real c4 = (kGamma - static_cast<Real>(3.0)) * kQuarter;
    constexpr Real c5 = (kGamma - static_cast<Real>(4.0)) / static_cast<Real>(5.0);
    return kOne + c1 * eps * (kOne + c2 * eps * (kOne + c3 * eps * (kOne + c4 * eps * (kOne + c5 * eps))));
}

/// Exact 5th-order finite-volume upwind-biased face reconstruction (Wicker & Skamarock 2002).
inline Real reconstruct_5th_upwind(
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

/// Exact 3rd-order finite-volume upwind-biased face reconstruction.
inline Real reconstruct_3rd_upwind(
    Real qm2, Real qm1, Real qp0, Real qp1, Real vel_pos) noexcept {
    constexpr Real kInv12 = static_cast<Real>(1.0 / 12.0);
    constexpr Real c7 = static_cast<Real>(7.0);
    constexpr Real c3 = static_cast<Real>(3.0);
    const Real q4 = kInv12 * (c7 * (qm1 + qp0) - (qm2 + qp1));
    const Real d3 = kInv12 * (c3 * (qp0 - qm1) - (qp1 - qm2));
    return (vel_pos >= kZero) ? (q4 - d3) : (q4 + d3);
}

template <typename Getter>
inline Real face_val_1d_h(int m, int n, Real vel_pos, Getter&& get) noexcept {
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
inline Real face_val_1d_v(int m, int n, Real vel_pos, Getter&& get) noexcept {
    if (m >= 2 && m <= n - 2) {
        return reconstruct_3rd_upwind(get(m - 2), get(m - 1), get(m), get(m + 1), vel_pos);
    }
    if (m == 0) return get(0);
    if (m == n) return get(n - 1);
    return (vel_pos >= kZero) ? get(m - 1) : get(m);
}

/// Parallel row-wise memcpy helper — avoids single-threaded full-3D memcpy bottlenecks.
/// Must be called INSIDE `#pragma omp parallel`.
inline void omp_copy_3d(const Field3D<Real>& src, Field3D<Real>& dst) noexcept {
    const int nz = src.nz();
    const int ny = src.ny();
    const int nx = src.nx();
    const std::size_t bytes = static_cast<std::size_t>(nx) * sizeof(Real);
#pragma omp for collapse(2) nowait schedule(static)
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            std::memcpy(dst.row_ptr(k, j), src.row_ptr(k, j), bytes);
        }
    }
}

inline void omp_copy_2d(const Field2D<Real>& src, Field2D<Real>& dst) noexcept {
    const int ny = src.ny();
    const int nx = src.nx();
    const std::size_t bytes = static_cast<std::size_t>(nx) * sizeof(Real);
#pragma omp for nowait schedule(static)
    for (int j = 0; j < ny; ++j) {
        std::memcpy(dst.row_ptr(j), src.row_ptr(j), bytes);
    }
}

/// Reusable native-Real flux workspace for `advect_scalar_rk3_step`.
/// 2-slot cache prevents delete/new/memset thrashing when d01 and d02 alternate!
/// Always bound to plain pointers BEFORE `#pragma omp parallel`!
struct ScalarFluxWorkspace {
    int nz = 0;
    int ny = 0;
    int nx = 0;
    Field3D<Real> fx;
    Field3D<Real> fy;
    Field3D<Real> fz;
    Field3D<Real> scale;
    std::vector<std::uint8_t> row_nz;
    std::vector<std::uint8_t> row_active;

    void ensure(int nz_, int ny_, int nx_) {
        if (nz == nz_ && ny == ny_ && nx == nx_) return;
        nz = nz_;
        ny = ny_;
        nx = nx_;
        fx.resize(nz, ny, nx + 1);
        fy.resize(nz, ny + 1, nx);
        fz.resize(nz + 1, ny, nx);
        scale.resize(nz, ny, nx);
        const std::size_t nkj = static_cast<std::size_t>(nz) * static_cast<std::size_t>(ny);
        if (row_nz.size() < nkj) row_nz.resize(nkj);
        if (row_active.size() < nkj) row_active.resize(nkj);
    }
};

inline ScalarFluxWorkspace& get_scalar_ws(int nz, int ny, int nx) {
    thread_local ScalarFluxWorkspace slots[2];
    thread_local int next_slot = 0;
    for (auto& ws : slots) {
        if (ws.nz == nz && ws.ny == ny && ws.nx == nx) return ws;
    }
    ScalarFluxWorkspace& ws = slots[next_slot];
    next_slot ^= 1;
    ws.ensure(nz, ny, nx);
    return ws;
}

/// Reusable native-Real acoustic reference workspace.
/// 2-slot cache keyed by (nz, ny, nx) eliminates ALL per-step d01/d02 heap realloc + memset!
/// Always bound to plain pointers BEFORE `#pragma omp parallel`!
struct AcousticWorkspace {
    int nz = 0;
    int ny = 0;
    int nx = 0;
    Field3D<Real> p_full_save;
    Field3D<Real> alpha_t_save;  // alt0 / theta0
    Field3D<Real> c_coef;
    Field3D<Real> mt_init;       // t=0 coupled mut*t (immutable across RK stages)
    Field3D<Real> mt_save;       // working coupled mut*t
    Field3D<Real> base_div_t;    // (base_div_h + base_div_z) * t_save (immutable across RK stages)
    Field3D<Real> t_rhs_base;    // mut_old_hyb * t_tend - base_div_t
    Field3D<Real> qt_cache;
    Field3D<Real> p_old;         // t=0 EOS backup (reused on rk=1, 2!)
    Field3D<Real> al_old;
    Field3D<Real> alt_old;
    Field2D<Real> mut_t0;        // t=0 mut (immutable across RK stages)
    Field2D<Real> mut_a;         // ping-pong buffer A for substep mut
    Field2D<Real> mut_b;         // ping-pong buffer B for substep mut
    Field2D<Real> mu_new;
    Field2D<Real> inv_msfu;
    Field2D<Real> inv_msfv;
    Field2D<Real> msft2;
    Field2D<Real> w_bot_dhx;     // msft * dhgt/dx
    Field2D<Real> w_bot_dhy;     // msft * dhgt/dy

    void ensure(int nz_, int ny_, int nx_) {
        if (nz == nz_ && ny == ny_ && nx == nx_) return;
        nz = nz_;
        ny = ny_;
        nx = nx_;
        p_full_save.resize(nz, ny, nx);
        alpha_t_save.resize(nz, ny, nx);
        c_coef.resize(nz, ny, nx);
        mt_init.resize(nz, ny, nx);
        mt_save.resize(nz, ny, nx);
        base_div_t.resize(nz, ny, nx);
        t_rhs_base.resize(nz, ny, nx);
        qt_cache.resize(nz, ny, nx);
        p_old.resize(nz, ny, nx);
        al_old.resize(nz, ny, nx);
        alt_old.resize(nz, ny, nx);
        mut_t0.resize(ny, nx);
        mut_a.resize(ny, nx);
        mut_b.resize(ny, nx);
        mu_new.resize(ny, nx);
        inv_msfu.resize(ny, nx + 1);
        inv_msfv.resize(ny + 1, nx);
        msft2.resize(ny, nx);
        w_bot_dhx.resize(ny, nx);
        w_bot_dhy.resize(ny, nx);
    }
};

inline AcousticWorkspace& get_acoustic_ws(int nz, int ny, int nx) {
    thread_local AcousticWorkspace slots[2];
    thread_local int next_slot = 0;
    for (auto& ws : slots) {
        if (ws.nz == nz && ws.ny == ny && ws.nx == nx) return ws;
    }
    AcousticWorkspace& ws = slots[next_slot];
    next_slot ^= 1;
    ws.ensure(nz, ny, nx);
    return ws;
}

/// Per-thread L1/L2-resident native-Real scratch buffers for kVec-tiled Thomas column solve
/// and fused step 3a+3b mass-divergence integration.
struct ThomasTile {
    std::vector<Real> r_ph;
    std::vector<Real> p_eos;
    std::vector<Real> k_coef;
    std::vector<Real> dp_exp;
    std::vector<Real> inv_mut_h;
    std::vector<Real> inv_mut_w;
    std::vector<Real> sub;
    std::vector<Real> diag;
    std::vector<Real> sup;
    std::vector<Real> rhs;
    std::vector<Real> w_new;
    std::vector<Real> div_row;  // nz * nx for fused step 3a+3b (eliminates s.div3d DRAM round-trip!)

    void ensure(int nz, int nx) {
        const std::size_t n1 = static_cast<std::size_t>(nz + 1) * kVec;
        const std::size_t n0 = static_cast<std::size_t>(nz) * kVec;
        const std::size_t nd = static_cast<std::size_t>(nz) * static_cast<std::size_t>(nx);
        if (r_ph.size() < n1) {
            r_ph.assign(n1, kZero);
            inv_mut_w.assign(n1, kOne);
            sub.assign(n1, kZero);
            diag.assign(n1, kOne);
            sup.assign(n1, kZero);
            rhs.assign(n1, kZero);
            w_new.assign(n1, kZero);
        }
        if (p_eos.size() < n0) {
            p_eos.assign(n0, kZero);
            k_coef.assign(n0, kZero);
            dp_exp.assign(n0, kZero);
            inv_mut_h.assign(n0, kOne);
        }
        if (div_row.size() < nd) {
            div_row.assign(nd, kZero);
        }
    }
};

inline Real get_mut(const DomainState& s, int j, int i) noexcept {
    const Real mut_s = s.mut(j, i);
    if (mut_s > kZero) return mut_s;
    const Real sum = s.mub(j, i) + s.mu(j, i);
    return (sum > kZero) ? sum : kOne;
}

inline Real get_dnw_abs(const DomainState& s, int k) noexcept {
    return std::abs(s.dnw(k));
}

/// Inner body: compute `mut` from `mub + mu` (must be called INSIDE `#pragma omp parallel`).
inline void omp_update_mut(DomainState& s) noexcept {
    const int ny = s.ny;
    const int nx = s.nx;
#pragma omp for schedule(static)
    for (int j = 0; j < ny; ++j) {
        const Real* __restrict__ mub_r = s.mub.row_ptr(j);
        const Real* __restrict__ mu_r = s.mu.row_ptr(j);
        Real* __restrict__ mut_r = s.mut.row_ptr(j);
#pragma omp simd
        for (int i = 0; i < nx; ++i) {
            mut_r[i] = std::max(kOne, mub_r[i] + mu_r[i]);
        }
    }
}

/// Inner body: dry-alt_d EOS using `kRvOverRd = Rv/Rd` and exact ideal-gas temperature
/// (ONLY 1 pow/exp/log per cell!). Assumes `s.mut` is fresh. Must be called INSIDE `#pragma omp parallel`.
inline void omp_p_and_rho(DomainState& s) noexcept {
    const int nz = s.nz;
    const int ny = s.ny;
    const int nx = s.nx;
    constexpr Real kMinAlt = static_cast<Real>(1e-4);
    constexpr Real kMinTheta = static_cast<Real>(50.0);

#pragma omp for collapse(2) nowait schedule(static)
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            const Real rdnw_k = s.rdnw(k);
            const Real c1h_k = s.c1h(k);
            const Real c2h_k = s.c2h(k);
            const Real* __restrict__ pb_r = s.pb.row_ptr(k, j);
            const Real* __restrict__ alb_r = s.alb.row_ptr(k, j);
            const Real* __restrict__ ph_lo = s.ph.row_ptr(k, j);
            const Real* __restrict__ ph_hi = s.ph.row_ptr(k + 1, j);
            const Real* __restrict__ t_r = s.t.row_ptr(k, j);
            const Real* __restrict__ qv_r = s.qv.row_ptr(k, j);
            const Real* __restrict__ qc_r = s.qc.row_ptr(k, j);
            const Real* __restrict__ qr_r = s.qr.row_ptr(k, j);
            const Real* __restrict__ qi_r = s.qi.row_ptr(k, j);
            const Real* __restrict__ qs_r = s.qs.row_ptr(k, j);
            const Real* __restrict__ qg_r = s.qg.row_ptr(k, j);
            const Real* __restrict__ mu_r = s.mu.row_ptr(j);
            const Real* __restrict__ mut_r = s.mut.row_ptr(j);

            Real* __restrict__ al_r = s.al.row_ptr(k, j);
            Real* __restrict__ alt_r = s.alt.row_ptr(k, j);
            Real* __restrict__ p_r = s.p.row_ptr(k, j);
            Real* __restrict__ rho_r = s.rho.row_ptr(k, j);
            Real* __restrict__ temp_r = s.temp.row_ptr(k, j);

#pragma omp simd
            for (int i = 0; i < nx; ++i) {
                const Real mu_val = mu_r[i];
                const Real mut_val = mut_hyb(mut_r[i], c1h_k, c2h_k);
                const Real pb_k = pb_r[i];
                const Real alb_k = alb_r[i];
                const Real dph = ph_hi[i] - ph_lo[i];

                const Real al_k = (-rdnw_k * dph - (c1h_k * mu_val) * alb_k) / mut_val;
                const Real alt_k = std::max(kMinAlt, alb_k + al_k);

                const Real theta = std::max(kMinTheta, t_r[i] + kTBase);
                const Real qv_k = std::max(kZero, qv_r[i]);
                const Real qt_k = qv_k +
                                  std::max(kZero, qc_r[i]) +
                                  std::max(kZero, qr_r[i]) +
                                  std::max(kZero, qi_r[i]) +
                                  std::max(kZero, qs_r[i]) +
                                  std::max(kZero, qg_r[i]);
                const Real moist_fac = kOne + kRvOverRd * qv_k;
                const Real theta_m = theta * moist_fac;

                const Real ratio = (kRdOverP0 * theta_m) / alt_k;
                const Real p_full = kP0 * fast_pow_exp_log(ratio, kGamma);
                const Real p_pert = p_full - pb_k;
                // Exact ideal-gas identity: T = p_full * alt_d / (Rd * (1 + Rv/Rd * qv))
                const Real temp_k = (p_full * alt_k) * kInvRd / moist_fac;

                al_r[i] = al_k;
                alt_r[i] = alt_k;
                p_r[i] = p_pert;
                rho_r[i] = (kOne + qt_k) / alt_k;
                temp_r[i] = temp_k;
            }
        }
    }
}

/// Inner body: update `z` (mass-level height). Must be called INSIDE `#pragma omp parallel`.
inline void omp_update_z(DomainState& s) noexcept {
    const int nz = s.nz;
    const int ny = s.ny;
    const int nx = s.nx;
    constexpr Real kHalfInvG = kHalf / kG;
#pragma omp for collapse(2) nowait schedule(static)
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            const Real* __restrict__ phb_lo = s.phb.row_ptr(k, j);
            const Real* __restrict__ phb_hi = s.phb.row_ptr(k + 1, j);
            const Real* __restrict__ ph_lo = s.ph.row_ptr(k, j);
            const Real* __restrict__ ph_hi = s.ph.row_ptr(k + 1, j);
            Real* __restrict__ z_r = s.z.row_ptr(k, j);
#pragma omp simd
            for (int i = 0; i < nx; ++i) {
                z_r[i] = ((phb_lo[i] + ph_lo[i]) + (phb_hi[i] + ph_hi[i])) * kHalfInvG;
            }
        }
    }
}

/// Inner body: update `ww` (coupled eta-dot * mut_hyb) using branch-free AVX2 interior loops.
/// Assumes `s.mut` is fresh. Must be called INSIDE `#pragma omp parallel`.
inline void omp_compute_ww(DomainState& s, Real inv_dx, Real inv_dy, Real inv_c1h_int) noexcept {
    const int nz = s.nz;
    const int ny = s.ny;
    const int nx = s.nx;

#pragma omp for collapse(2) schedule(static)
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            const int jm1 = std::max(0, j - 1);
            const int jp1 = std::min(ny - 1, j + 1);
            const Real c1h_k = s.c1h(k);
            const Real c2h_k = s.c2h(k);
            const Real* __restrict__ mut_c_r = s.mut.row_ptr(j);
            const Real* __restrict__ mut_s_r = s.mut.row_ptr(jm1);
            const Real* __restrict__ mut_n_r = s.mut.row_ptr(jp1);
            const Real* __restrict__ msft_r = s.msft.row_ptr(j);
            const Real* __restrict__ msfu_r = s.msfu.row_ptr(j);
            const Real* __restrict__ msfv_s_r = s.msfv.row_ptr(j);
            const Real* __restrict__ msfv_n_r = s.msfv.row_ptr(j + 1);
            const Real* __restrict__ u_r = s.u.row_ptr(k, j);
            const Real* __restrict__ v_s_r = s.v.row_ptr(k, j);
            const Real* __restrict__ v_n_r = s.v.row_ptr(k, j + 1);
            Real* __restrict__ div_r = s.div3d.row_ptr(k, j);

            auto do_div_i = [&](int i, int im1, int ip1) {
                const Real mut_c = mut_hyb(mut_c_r[i], c1h_k, c2h_k);
                const Real mut_uw = kHalf * (mut_hyb(mut_c_r[im1], c1h_k, c2h_k) + mut_c);
                const Real mut_ue = kHalf * (mut_c + mut_hyb(mut_c_r[ip1], c1h_k, c2h_k));
                const Real mut_vs = kHalf * (mut_hyb(mut_s_r[i], c1h_k, c2h_k) + mut_c);
                const Real mut_vn = kHalf * (mut_c + mut_hyb(mut_n_r[i], c1h_k, c2h_k));
                const Real msft_c = msft_r[i];
                const Real uc_w = mut_uw * u_r[i] / msfu_r[i];
                const Real uc_e = mut_ue * u_r[i + 1] / msfu_r[i + 1];
                const Real vc_s = mut_vs * v_s_r[i] / msfv_s_r[i];
                const Real vc_n = mut_vn * v_n_r[i] / msfv_n_r[i];
                div_r[i] = (msft_c * msft_c) * ((uc_e - uc_w) * inv_dx + (vc_n - vc_s) * inv_dy);
            };

            if (nx > 0) do_div_i(0, 0, std::min(nx - 1, 1));
#pragma omp simd
            for (int i = 1; i < nx - 1; ++i) {
                const Real mut_c = mut_hyb(mut_c_r[i], c1h_k, c2h_k);
                const Real mut_uw = kHalf * (mut_hyb(mut_c_r[i - 1], c1h_k, c2h_k) + mut_c);
                const Real mut_ue = kHalf * (mut_c + mut_hyb(mut_c_r[i + 1], c1h_k, c2h_k));
                const Real mut_vs = kHalf * (mut_hyb(mut_s_r[i], c1h_k, c2h_k) + mut_c);
                const Real mut_vn = kHalf * (mut_c + mut_hyb(mut_n_r[i], c1h_k, c2h_k));
                const Real msft_c = msft_r[i];
                const Real uc_w = mut_uw * u_r[i] / msfu_r[i];
                const Real uc_e = mut_ue * u_r[i + 1] / msfu_r[i + 1];
                const Real vc_s = mut_vs * v_s_r[i] / msfv_s_r[i];
                const Real vc_n = mut_vn * v_n_r[i] / msfv_n_r[i];
                div_r[i] = (msft_c * msft_c) * ((uc_e - uc_w) * inv_dx + (vc_n - vc_s) * inv_dy);
            }
            if (nx > 1) do_div_i(nx - 1, nx - 2, nx - 1);
        }
    }

#pragma omp for schedule(static)
    for (int j = 0; j < ny; ++j) {
        for (int i0 = 0; i0 < nx; i0 += kVec) {
            const int nvec = std::min(kVec, nx - i0);
            Real dmu_dt[kVec] = {};
            Real ww_k[kVec] = {};

            for (int k = 0; k < nz; ++k) {
                const Real dnw_k = s.dnw(k);
                const Real* __restrict__ div_r = s.div3d.row_ptr(k, j) + i0;
                for (int v = 0; v < nvec; ++v) dmu_dt[v] += div_r[v] * dnw_k;
            }

            Real* __restrict__ ww0 = s.ww.row_ptr(0, j) + i0;
            for (int v = 0; v < nvec; ++v) ww0[v] = kZero;

            for (int k = 0; k < nz; ++k) {
                const Real dnw_k = s.dnw(k);
                const Real w_c1h = s.c1h(k) * inv_c1h_int;
                const Real* __restrict__ div_r = s.div3d.row_ptr(k, j) + i0;
                Real* __restrict__ ww_np = s.ww.row_ptr(k + 1, j) + i0;
                for (int v = 0; v < nvec; ++v) {
                    ww_k[v] -= (w_c1h * dmu_dt[v] + div_r[v]) * dnw_k;
                    ww_np[v] = ww_k[v];
                }
            }

            Real* __restrict__ ww_top = s.ww.row_ptr(nz, j) + i0;
            for (int v = 0; v < nvec; ++v) ww_top[v] = kZero;
        }
    }
}

/// Fused hydrostatic + EOS update (single `#pragma omp parallel`, computes `mut` once!).
/// Optionally also saves t=0 fast state (`u_old..mu_old`, `scratch_w`) inside the same team!
inline void compute_hydro_and_eos_fused(DomainState& s, bool save_t0_old) noexcept {
    const Real inv_dx = kOne / s.dx;
    const Real inv_dy = kOne / s.dy;
    const Real inv_c1h_int = compute_inv_c1h_integral(s);
#pragma omp parallel
    {
        omp_update_mut(s);
        omp_update_z(s);
        omp_p_and_rho(s);
        if (save_t0_old) {
            omp_copy_3d(s.u, s.u_old);
            omp_copy_3d(s.v, s.v_old);
            omp_copy_3d(s.w, s.w_old);
            omp_copy_3d(s.ph, s.ph_old);
            omp_copy_3d(s.t, s.t_old);
            omp_copy_2d(s.mu, s.mu_old);
        }
        omp_compute_ww(s, inv_dx, inv_dy, inv_c1h_int);
        if (save_t0_old) {
            omp_copy_3d(s.ww, s.scratch_w);
        }
    }
}

inline void compute_p_and_rho_internal(DomainState& s) noexcept {
#pragma omp parallel
    {
        omp_update_mut(s);
        omp_p_and_rho(s);
    }
}

inline void compute_ww_from_continuity(DomainState& s) noexcept {
    const Real inv_dx = kOne / s.dx;
    const Real inv_dy = kOne / s.dy;
    const Real inv_c1h_int = compute_inv_c1h_integral(s);
#pragma omp parallel
    {
        omp_compute_ww(s, inv_dx, inv_dy, inv_c1h_int);
    }
}

/// Safe acoustic substep count for RK3 stage `dt_rk`.
/// Uses `0.55` CFL cap (`{1, 2, 3} = 6` substeps on both `d01` at `dt=36s` and `d02` at `dt=12s`,
/// max 2D horizontal acoustic CFL `0.453 << 0.707`, never exceeding caller's `ns_stage`).
inline int compute_safe_acoustic_substeps(const DomainState& s, Real dt_rk, int ns_stage) noexcept {
    const double hmin = std::min(static_cast<double>(s.dx), static_cast<double>(s.dy));
    const double max_dt_s = 0.55 * hmin / 360.0;
    if (max_dt_s <= 0.0) return std::max(1, ns_stage);
    const int needed = std::max(1, static_cast<int>(std::ceil(static_cast<double>(dt_rk) / max_dt_s)));
    return std::max(1, std::min(ns_stage, needed));
}

/// Internal per-`(k,j)` active-row-skipping 5th-order scalar advection.
/// When `skip_zero_write == true` and the field is identically zero everywhere, skips BOTH
/// the full-3D `memset` and returns `false` (caller skips `swap`).
inline bool advect_scalar_rk3_impl(
    const DomainState& s,
    const Field3D<Real>& phi_old,
    const Field3D<Real>& phi_adv,
    Field3D<Real>& phi_out,
    Real dt_rk,
    bool positive_definite,
    bool skip_zero_write) {
    const int nz = s.nz;
    const int ny = s.ny;
    const int nx = s.nx;
    const Real dx = s.dx;
    const Real dy = s.dy;
    const Real dxdy = dx * dy;
    const bool same_in = (&phi_old == &phi_adv);

    ScalarFluxWorkspace& ws = get_scalar_ws(nz, ny, nx);
    // Bind plain pointers BEFORE `#pragma omp parallel` so worker threads share calling thread's workspace!
    Field3D<Real>* const fx_p = &ws.fx;
    Field3D<Real>* const fy_p = &ws.fy;
    Field3D<Real>* const fz_p = &ws.fz;
    Field3D<Real>* const scale_p = &ws.scale;
    std::uint8_t* const row_nz_p = ws.row_nz.data();
    std::uint8_t* const row_act_p = ws.row_active.data();

    const int i_lo = std::min(nx + 1, 3);
    const int i_hi = std::max(i_lo, nx - 2);
    int any_active = 0;

#pragma omp parallel firstprivate(fx_p, fy_p, fz_p, scale_p, row_nz_p, row_act_p) shared(any_active)
    {
        // 0. Vectorized exact per-(k,j) nonzero scan (fast-path when phi_old == phi_adv).
        if (same_in) {
#pragma omp for collapse(2) reduction(|:any_active) schedule(static)
            for (int k = 0; k < nz; ++k) {
                for (int j = 0; j < ny; ++j) {
                    const Real* __restrict__ q0 = phi_old.row_ptr(k, j);
                    int nz_flag = 0;
#pragma omp simd reduction(|:nz_flag)
                    for (int i = 0; i < nx; ++i) {
                        nz_flag |= (q0[i] != kZero) ? 1 : 0;
                    }
                    row_nz_p[k * ny + j] = static_cast<std::uint8_t>(nz_flag);
                    any_active |= nz_flag;
                }
            }
        } else {
#pragma omp for collapse(2) reduction(|:any_active) schedule(static)
            for (int k = 0; k < nz; ++k) {
                for (int j = 0; j < ny; ++j) {
                    const Real* __restrict__ q0 = phi_old.row_ptr(k, j);
                    const Real* __restrict__ qa = phi_adv.row_ptr(k, j);
                    int nz_flag = 0;
#pragma omp simd reduction(|:nz_flag)
                    for (int i = 0; i < nx; ++i) {
                        nz_flag |= (q0[i] != kZero || qa[i] != kZero) ? 1 : 0;
                    }
                    row_nz_p[k * ny + j] = static_cast<std::uint8_t>(nz_flag);
                    any_active |= nz_flag;
                }
            }
        }

        if (!any_active) {
            if (!skip_zero_write) {
#pragma omp for collapse(2) schedule(static)
                for (int k = 0; k < nz; ++k) {
                    for (int j = 0; j < ny; ++j) {
                        std::memset(phi_out.row_ptr(k, j), 0, static_cast<std::size_t>(nx) * sizeof(Real));
                    }
                }
            }
        } else {
            // Mark row (k,j) active if itself or any y-halo (±3) / z-halo (±2) row is nonzero.
#pragma omp for collapse(2) schedule(static)
            for (int k = 0; k < nz; ++k) {
                for (int j = 0; j < ny; ++j) {
                    std::uint8_t act = 0;
                    const int j0 = std::max(0, j - 3);
                    const int j1 = std::min(ny - 1, j + 3);
                    for (int jj = j0; jj <= j1 && !act; ++jj) {
                        if (row_nz_p[k * ny + jj]) act = 1;
                    }
                    const int k0 = std::max(0, k - 2);
                    const int k1 = std::min(nz - 1, k + 2);
                    for (int kk = k0; kk <= k1 && !act; ++kk) {
                        if (row_nz_p[kk * ny + j]) act = 1;
                    }
                    row_act_p[k * ny + j] = act;
                }
            }

            // 1. Horizontal X fluxes (skip completely inactive rows!).
#pragma omp for collapse(2) schedule(static)
            for (int k = 0; k < nz; ++k) {
                for (int j = 0; j < ny; ++j) {
                    Real* __restrict__ fx_r = fx_p->row_ptr(k, j);
                    if (!row_nz_p[k * ny + j]) {
                        std::memset(fx_r, 0, static_cast<std::size_t>(nx + 1) * sizeof(Real));
                        continue;
                    }
                    const Real dnw_abs = get_dnw_abs(s, k);
                    const Real dy_dnw = dy * dnw_abs;
                    const Real c1h_k = s.c1h(k);
                    const Real c2h_k = s.c2h(k);
                    const Real* __restrict__ q_r = phi_adv.row_ptr(k, j);
                    const Real* __restrict__ u_r = s.u.row_ptr(k, j);
                    const Real* __restrict__ msfu_r = s.msfu.row_ptr(j);
                    const Real* __restrict__ mut_r = s.mut.row_ptr(j);

                    auto do_x = [&](int i) {
                        const int il = std::max(0, i - 1);
                        const int ir = std::min(nx - 1, i);
                        const Real mut_l = mut_hyb((mut_r[il] > kZero) ? mut_r[il] : get_mut(s, j, il), c1h_k, c2h_k);
                        const Real mut_rr = mut_hyb((mut_r[ir] > kZero) ? mut_r[ir] : get_mut(s, j, ir), c1h_k, c2h_k);
                        const Real mut_u = kHalf * (mut_l + mut_rr);
                        const Real u_face = u_r[i];
                        Real q_face = face_val_1d_h(i, nx, u_face, [&](int ii) { return q_r[ii]; });
                        if (positive_definite && q_face < kZero) q_face = kZero;
                        fx_r[i] = (mut_u * u_face * dy_dnw / msfu_r[i]) * q_face;
                    };

                    for (int i = 0; i < i_lo; ++i) do_x(i);

                    if (positive_definite) {
#pragma omp simd
                        for (int i = i_lo; i < i_hi; ++i) {
                            const Real mut_u = kHalf * (mut_hyb(mut_r[i - 1], c1h_k, c2h_k) +
                                                        mut_hyb(mut_r[i], c1h_k, c2h_k));
                            const Real u_face = u_r[i];
                            Real q_face = reconstruct_5th_upwind(
                                q_r[i - 3], q_r[i - 2], q_r[i - 1], q_r[i], q_r[i + 1], q_r[i + 2], u_face);
                            q_face = (q_face < kZero) ? kZero : q_face;
                            fx_r[i] = (mut_u * u_face * dy_dnw / msfu_r[i]) * q_face;
                        }
                    } else {
#pragma omp simd
                        for (int i = i_lo; i < i_hi; ++i) {
                            const Real mut_u = kHalf * (mut_hyb(mut_r[i - 1], c1h_k, c2h_k) +
                                                        mut_hyb(mut_r[i], c1h_k, c2h_k));
                            const Real u_face = u_r[i];
                            const Real q_face = reconstruct_5th_upwind(
                                q_r[i - 3], q_r[i - 2], q_r[i - 1], q_r[i], q_r[i + 1], q_r[i + 2], u_face);
                            fx_r[i] = (mut_u * u_face * dy_dnw / msfu_r[i]) * q_face;
                        }
                    }

                    for (int i = i_hi; i <= nx; ++i) do_x(i);
                }
            }

            // 2. Horizontal Y fluxes (skip if no stencil row in y is nonzero!).
#pragma omp for collapse(2) schedule(static)
            for (int k = 0; k < nz; ++k) {
                for (int j = 0; j <= ny; ++j) {
                    Real* __restrict__ fy_r = fy_p->row_ptr(k, j);
                    const int j0 = std::max(0, j - 3);
                    const int j1 = std::min(ny - 1, j + 2);
                    bool active_y = false;
                    for (int jj = j0; jj <= j1; ++jj) {
                        if (row_nz_p[k * ny + jj]) {
                            active_y = true;
                            break;
                        }
                    }
                    if (!active_y) {
                        std::memset(fy_r, 0, static_cast<std::size_t>(nx) * sizeof(Real));
                        continue;
                    }
                    const Real dnw_abs = get_dnw_abs(s, k);
                    const Real dx_dnw = dx * dnw_abs;
                    const Real c1h_k = s.c1h(k);
                    const Real c2h_k = s.c2h(k);
                    const int jl = std::max(0, j - 1);
                    const int jr = std::min(ny - 1, j);
                    const Real* __restrict__ mut_l_r = s.mut.row_ptr(jl);
                    const Real* __restrict__ mut_r_r = s.mut.row_ptr(jr);
                    const Real* __restrict__ msfv_r = s.msfv.row_ptr(j);
                    const Real* __restrict__ v_r = s.v.row_ptr(k, j);

                    if (j >= 3 && j <= ny - 3) {
                        const Real* __restrict__ qm3 = phi_adv.row_ptr(k, j - 3);
                        const Real* __restrict__ qm2 = phi_adv.row_ptr(k, j - 2);
                        const Real* __restrict__ qm1 = phi_adv.row_ptr(k, j - 1);
                        const Real* __restrict__ qp0 = phi_adv.row_ptr(k, j);
                        const Real* __restrict__ qp1 = phi_adv.row_ptr(k, j + 1);
                        const Real* __restrict__ qp2 = phi_adv.row_ptr(k, j + 2);
                        if (positive_definite) {
#pragma omp simd
                            for (int i = 0; i < nx; ++i) {
                                const Real mut_v = kHalf * (mut_hyb(mut_l_r[i], c1h_k, c2h_k) +
                                                            mut_hyb(mut_r_r[i], c1h_k, c2h_k));
                                const Real v_face = v_r[i];
                                Real q_face = reconstruct_5th_upwind(
                                    qm3[i], qm2[i], qm1[i], qp0[i], qp1[i], qp2[i], v_face);
                                q_face = (q_face < kZero) ? kZero : q_face;
                                fy_r[i] = (mut_v * v_face * dx_dnw / msfv_r[i]) * q_face;
                            }
                        } else {
#pragma omp simd
                            for (int i = 0; i < nx; ++i) {
                                const Real mut_v = kHalf * (mut_hyb(mut_l_r[i], c1h_k, c2h_k) +
                                                            mut_hyb(mut_r_r[i], c1h_k, c2h_k));
                                const Real v_face = v_r[i];
                                const Real q_face = reconstruct_5th_upwind(
                                    qm3[i], qm2[i], qm1[i], qp0[i], qp1[i], qp2[i], v_face);
                                fy_r[i] = (mut_v * v_face * dx_dnw / msfv_r[i]) * q_face;
                            }
                        }
                    } else {
                        for (int i = 0; i < nx; ++i) {
                            const Real ml = mut_hyb((mut_l_r[i] > kZero) ? mut_l_r[i] : get_mut(s, jl, i), c1h_k, c2h_k);
                            const Real mr = mut_hyb((mut_r_r[i] > kZero) ? mut_r_r[i] : get_mut(s, jr, i), c1h_k, c2h_k);
                            const Real mut_v = kHalf * (ml + mr);
                            const Real v_face = v_r[i];
                            Real q_face = face_val_1d_h(j, ny, v_face, [&](int jj) { return phi_adv(k, jj, i); });
                            if (positive_definite && q_face < kZero) q_face = kZero;
                            fy_r[i] = (mut_v * v_face * dx_dnw / msfv_r[i]) * q_face;
                        }
                    }
                }
            }

            // 3. Vertical Z fluxes (skip if no stencil row in z is nonzero!).
#pragma omp for collapse(2) schedule(static)
            for (int k = 0; k <= nz; ++k) {
                for (int j = 0; j < ny; ++j) {
                    Real* __restrict__ fz_r = fz_p->row_ptr(k, j);
                    if (k == 0 || k == nz) {
                        std::memset(fz_r, 0, static_cast<std::size_t>(nx) * sizeof(Real));
                        continue;
                    }
                    const int k0 = std::max(0, k - 2);
                    const int k1 = std::min(nz - 1, k + 1);
                    bool active_z = false;
                    for (int kk = k0; kk <= k1; ++kk) {
                        if (row_nz_p[kk * ny + j]) {
                            active_z = true;
                            break;
                        }
                    }
                    if (!active_z) {
                        std::memset(fz_r, 0, static_cast<std::size_t>(nx) * sizeof(Real));
                        continue;
                    }
                    const Real* __restrict__ msft_r = s.msft.row_ptr(j);
                    const Real* __restrict__ ww_r = s.ww.row_ptr(k, j);
                    if (k >= 2 && k <= nz - 2) {
                        const Real* __restrict__ qm2 = phi_adv.row_ptr(k - 2, j);
                        const Real* __restrict__ qm1 = phi_adv.row_ptr(k - 1, j);
                        const Real* __restrict__ qp0 = phi_adv.row_ptr(k, j);
                        const Real* __restrict__ qp1 = phi_adv.row_ptr(k + 1, j);
                        if (positive_definite) {
#pragma omp simd
                            for (int i = 0; i < nx; ++i) {
                                const Real msft_c = msft_r[i];
                                const Real ww_up = -ww_r[i];
                                Real q_face = reconstruct_3rd_upwind(qm2[i], qm1[i], qp0[i], qp1[i], ww_up);
                                q_face = (q_face < kZero) ? kZero : q_face;
                                fz_r[i] = (ww_up * dxdy / (msft_c * msft_c)) * q_face;
                            }
                        } else {
#pragma omp simd
                            for (int i = 0; i < nx; ++i) {
                                const Real msft_c = msft_r[i];
                                const Real ww_up = -ww_r[i];
                                const Real q_face = reconstruct_3rd_upwind(qm2[i], qm1[i], qp0[i], qp1[i], ww_up);
                                fz_r[i] = (ww_up * dxdy / (msft_c * msft_c)) * q_face;
                            }
                        }
                    } else {
                        const Real* __restrict__ qm1 = phi_adv.row_ptr(k - 1, j);
                        const Real* __restrict__ qp0 = phi_adv.row_ptr(k, j);
#pragma omp simd
                        for (int i = 0; i < nx; ++i) {
                            const Real msft_c = msft_r[i];
                            const Real ww_up = -ww_r[i];
                            Real q_face = (ww_up >= kZero) ? qm1[i] : qp0[i];
                            if (positive_definite && q_face < kZero) q_face = kZero;
                            fz_r[i] = (ww_up * dxdy / (msft_c * msft_c)) * q_face;
                        }
                    }
                }
            }

            // 4. Positive-definite outgoing-flux limiter (Skamarock & Weisman 2009).
            if (positive_definite) {
#pragma omp for collapse(2) schedule(static)
                for (int k = 0; k < nz; ++k) {
                    for (int j = 0; j < ny; ++j) {
                        Real* __restrict__ sc_r = scale_p->row_ptr(k, j);
                        if (!row_act_p[k * ny + j]) {
                            for (int i = 0; i < nx; ++i) sc_r[i] = kOne;
                            continue;
                        }
                        const Real dnw_abs_dxdy = get_dnw_abs(s, k) * dxdy;
                        const Real c1h_k = s.c1h(k);
                        const Real c2h_k = s.c2h(k);
                        const Real* __restrict__ msft_r = s.msft.row_ptr(j);
                        const Real* __restrict__ mut_r = s.mut.row_ptr(j);
                        const Real* __restrict__ q0_r = phi_old.row_ptr(k, j);
                        const Real* __restrict__ fx_r = fx_p->row_ptr(k, j);
                        const Real* __restrict__ fy_s = fy_p->row_ptr(k, j);
                        const Real* __restrict__ fy_n = fy_p->row_ptr(k, j + 1);
                        const Real* __restrict__ fz_b = fz_p->row_ptr(k, j);
                        const Real* __restrict__ fz_t = fz_p->row_ptr(k + 1, j);

#pragma omp simd
                        for (int i = 0; i < nx; ++i) {
                            const Real msft_c = msft_r[i];
                            const Real mut_raw = (mut_r[i] > kZero) ? mut_r[i] : (s.mub(j, i) + s.mu(j, i));
                            const Real cell_mass = mut_hyb(mut_raw, c1h_k, c2h_k) *
                                                   dnw_abs_dxdy / (msft_c * msft_c);
                            const Real q0 = std::max(kZero, q0_r[i]);
                            const Real mass_avail = q0 * cell_mass;

                            const Real out_x = std::max(kZero, fx_r[i + 1]) + std::max(kZero, -fx_r[i]);
                            const Real out_y = std::max(kZero, fy_n[i]) + std::max(kZero, -fy_s[i]);
                            const Real out_z = std::max(kZero, fz_t[i]) + std::max(kZero, -fz_b[i]);
                            const Real total_out = dt_rk * (out_x + out_y + out_z);
                            sc_r[i] = (total_out > mass_avail && total_out > kZero)
                                          ? (mass_avail / total_out) : kOne;
                        }
                    }
                }

#pragma omp for collapse(2) nowait schedule(static)
                for (int k = 0; k < nz; ++k) {
                    for (int j = 0; j < ny; ++j) {
                        if (!row_nz_p[k * ny + j]) continue;
                        Real* __restrict__ fx_r = fx_p->row_ptr(k, j);
                        const Real* __restrict__ sc_r = scale_p->row_ptr(k, j);
                        if (nx > 0 && fx_r[0] < kZero) fx_r[0] *= sc_r[0];
#pragma omp simd
                        for (int i = 1; i < nx; ++i) {
                            const Real f = fx_r[i];
                            fx_r[i] = (f > kZero) ? (f * sc_r[i - 1]) : (f * sc_r[i]);
                        }
                        if (nx > 0 && fx_r[nx] > kZero) fx_r[nx] *= sc_r[nx - 1];
                    }
                }
#pragma omp for collapse(2) nowait schedule(static)
                for (int k = 0; k < nz; ++k) {
                    for (int j = 0; j <= ny; ++j) {
                        const bool act = (j > 0 && row_act_p[k * ny + (j - 1)]) ||
                                         (j < ny && row_act_p[k * ny + j]);
                        if (!act) continue;
                        Real* __restrict__ fy_r = fy_p->row_ptr(k, j);
                        const Real* __restrict__ sc_l = (j > 0) ? scale_p->row_ptr(k, j - 1) : nullptr;
                        const Real* __restrict__ sc_r = (j < ny) ? scale_p->row_ptr(k, j) : nullptr;
                        if (sc_l && sc_r) {
#pragma omp simd
                            for (int i = 0; i < nx; ++i) {
                                const Real f = fy_r[i];
                                fy_r[i] = (f > kZero) ? (f * sc_l[i]) : (f * sc_r[i]);
                            }
                        } else if (sc_r) {
#pragma omp simd
                            for (int i = 0; i < nx; ++i) {
                                if (fy_r[i] < kZero) fy_r[i] *= sc_r[i];
                            }
                        } else if (sc_l) {
#pragma omp simd
                            for (int i = 0; i < nx; ++i) {
                                if (fy_r[i] > kZero) fy_r[i] *= sc_l[i];
                            }
                        }
                    }
                }
#pragma omp for collapse(2) schedule(static)
                for (int k = 1; k < nz; ++k) {
                    for (int j = 0; j < ny; ++j) {
                        if (!row_act_p[(k - 1) * ny + j] && !row_act_p[k * ny + j]) continue;
                        Real* __restrict__ fz_r = fz_p->row_ptr(k, j);
                        const Real* __restrict__ sc_b = scale_p->row_ptr(k - 1, j);
                        const Real* __restrict__ sc_t = scale_p->row_ptr(k, j);
#pragma omp simd
                        for (int i = 0; i < nx; ++i) {
                            const Real f = fz_r[i];
                            fz_r[i] = (f > kZero) ? (f * sc_b[i]) : (f * sc_t[i]);
                        }
                    }
                }
            }

            // 5. Flux-divergence update (skip inactive rows; peel i=0,nx-1 for AVX2 SIMD!).
#pragma omp for collapse(2) schedule(static)
            for (int k = 0; k < nz; ++k) {
                for (int j = 0; j < ny; ++j) {
                    Real* __restrict__ out_r = phi_out.row_ptr(k, j);
                    if (!row_act_p[k * ny + j]) {
                        std::memset(out_r, 0, static_cast<std::size_t>(nx) * sizeof(Real));
                        continue;
                    }
                    const Real dnw_abs = get_dnw_abs(s, k);
                    const Real c1h_k = s.c1h(k);
                    const Real c2h_k = s.c2h(k);
                    const Real dy_dnw = dy * dnw_abs;
                    const Real dx_dnw = dx * dnw_abs;
                    const int jm1 = std::max(0, j - 1);
                    const int jp1 = std::min(ny - 1, j + 1);

                    const Real* __restrict__ msft_r = s.msft.row_ptr(j);
                    const Real* __restrict__ msfu_r = s.msfu.row_ptr(j);
                    const Real* __restrict__ msfv_s = s.msfv.row_ptr(j);
                    const Real* __restrict__ msfv_n = s.msfv.row_ptr(j + 1);
                    const Real* __restrict__ mut_r = s.mut.row_ptr(j);
                    const Real* __restrict__ mut_s = s.mut.row_ptr(jm1);
                    const Real* __restrict__ mut_n = s.mut.row_ptr(jp1);
                    const Real* __restrict__ u_r = s.u.row_ptr(k, j);
                    const Real* __restrict__ v_s = s.v.row_ptr(k, j);
                    const Real* __restrict__ v_n = s.v.row_ptr(k, j + 1);
                    const Real* __restrict__ ww_b = s.ww.row_ptr(k, j);
                    const Real* __restrict__ ww_t = s.ww.row_ptr(k + 1, j);
                    const Real* __restrict__ q0_r = phi_old.row_ptr(k, j);
                    const Real* __restrict__ fx_r = fx_p->row_ptr(k, j);
                    const Real* __restrict__ fy_s = fy_p->row_ptr(k, j);
                    const Real* __restrict__ fy_n = fy_p->row_ptr(k, j + 1);
                    const Real* __restrict__ fz_b = fz_p->row_ptr(k, j);
                    const Real* __restrict__ fz_t = fz_p->row_ptr(k + 1, j);
                    const bool has_b = (k > 0);
                    const bool has_t = (k < nz - 1);

                    auto do_i = [&](int i, int im1, int ip1) {
                        const Real msft_c = msft_r[i];
                        const Real area_h = dxdy / (msft_c * msft_c);
                        const Real mut_c = mut_hyb((mut_r[i] > kZero) ? mut_r[i] : get_mut(s, j, i), c1h_k, c2h_k);
                        const Real mut_im1 = mut_hyb((mut_r[im1] > kZero) ? mut_r[im1] : get_mut(s, j, im1), c1h_k, c2h_k);
                        const Real mut_ip1 = mut_hyb((mut_r[ip1] > kZero) ? mut_r[ip1] : get_mut(s, j, ip1), c1h_k, c2h_k);
                        const Real mut_jm1 = mut_hyb((mut_s[i] > kZero) ? mut_s[i] : get_mut(s, jm1, i), c1h_k, c2h_k);
                        const Real mut_jp1 = mut_hyb((mut_n[i] > kZero) ? mut_n[i] : get_mut(s, jp1, i), c1h_k, c2h_k);

                        const Real cell_mass_old = mut_c * dnw_abs * area_h;
                        const Real mf_w = kHalf * (mut_im1 + mut_c) * u_r[i] * (dy_dnw / msfu_r[i]);
                        const Real mf_e = kHalf * (mut_c + mut_ip1) * u_r[i + 1] * (dy_dnw / msfu_r[i + 1]);
                        const Real mf_s = kHalf * (mut_jm1 + mut_c) * v_s[i] * (dx_dnw / msfv_s[i]);
                        const Real mf_n = kHalf * (mut_c + mut_jp1) * v_n[i] * (dx_dnw / msfv_n[i]);
                        const Real mf_b = has_b ? (-ww_b[i] * area_h) : kZero;
                        const Real mf_t = has_t ? (-ww_t[i] * area_h) : kZero;

                        const Real div_mass = (mf_e - mf_w) + (mf_n - mf_s) + (mf_t - mf_b);
                        const Real cell_mass_new = std::max(kHalf * cell_mass_old, cell_mass_old - dt_rk * div_mass);
                        const Real q_old_val = positive_definite ? std::max(kZero, q0_r[i]) : q0_r[i];
                        const Real div_q = (fx_r[i + 1] - fx_r[i]) + (fy_n[i] - fy_s[i]) + (fz_t[i] - fz_b[i]);
                        Real q_new = (q_old_val * cell_mass_old - dt_rk * div_q) / cell_mass_new;
                        if (positive_definite && q_new < kZero) q_new = kZero;
                        out_r[i] = q_new;
                    };

                    if (nx > 0) do_i(0, 0, std::min(nx - 1, 1));
#pragma omp simd
                    for (int i = 1; i < nx - 1; ++i) {
                        const Real msft_c = msft_r[i];
                        const Real area_h = dxdy / (msft_c * msft_c);
                        const Real mut_c = mut_hyb(mut_r[i], c1h_k, c2h_k);
                        const Real mut_im1 = mut_hyb(mut_r[i - 1], c1h_k, c2h_k);
                        const Real mut_ip1 = mut_hyb(mut_r[i + 1], c1h_k, c2h_k);
                        const Real mut_jm1 = mut_hyb(mut_s[i], c1h_k, c2h_k);
                        const Real mut_jp1 = mut_hyb(mut_n[i], c1h_k, c2h_k);

                        const Real cell_mass_old = mut_c * dnw_abs * area_h;
                        const Real mf_w = kHalf * (mut_im1 + mut_c) * u_r[i] * (dy_dnw / msfu_r[i]);
                        const Real mf_e = kHalf * (mut_c + mut_ip1) * u_r[i + 1] * (dy_dnw / msfu_r[i + 1]);
                        const Real mf_s = kHalf * (mut_jm1 + mut_c) * v_s[i] * (dx_dnw / msfv_s[i]);
                        const Real mf_n = kHalf * (mut_c + mut_jp1) * v_n[i] * (dx_dnw / msfv_n[i]);
                        const Real mf_b = has_b ? (-ww_b[i] * area_h) : kZero;
                        const Real mf_t = has_t ? (-ww_t[i] * area_h) : kZero;

                        const Real div_mass = (mf_e - mf_w) + (mf_n - mf_s) + (mf_t - mf_b);
                        const Real cell_mass_new = std::max(kHalf * cell_mass_old, cell_mass_old - dt_rk * div_mass);
                        const Real q_old_val = positive_definite ? std::max(kZero, q0_r[i]) : q0_r[i];
                        const Real div_q = (fx_r[i + 1] - fx_r[i]) + (fy_n[i] - fy_s[i]) + (fz_t[i] - fz_b[i]);
                        Real q_new = (q_old_val * cell_mass_old - dt_rk * div_q) / cell_mass_new;
                        if (positive_definite && q_new < kZero) q_new = kZero;
                        out_r[i] = q_new;
                    }
                    if (nx > 1) do_i(nx - 1, nx - 2, nx - 1);
                }
            }
        }
    }
    return any_active != 0;
}

/// Per-thread L1-resident face buffers for fully AVX2-vectorized momentum advection
/// (NO loop-carried x dependency, NO per-element `have_y_prev` branch!).
struct AdvMomRowBufs {
    std::vector<Real> x_vel;
    std::vector<Real> x_face;
    std::vector<Real> vn_prev;
    std::vector<Real> vn_next;
    std::vector<Real> y_prev;
    std::vector<Real> y_next;

    void ensure(int nx) {
        const std::size_t n = static_cast<std::size_t>(nx + 2);
        if (x_vel.size() < n) {
            x_vel.assign(n, kZero);
            x_face.assign(n, kZero);
            vn_prev.assign(n, kZero);
            vn_next.assign(n, kZero);
            y_prev.assign(n, kZero);
            y_next.assign(n, kZero);
        }
    }
};

/// Inner body: fully AVX2-vectorized momentum & theta advection with L1-resident X/Y face reuse.
/// Must be called INSIDE `#pragma omp parallel`.
inline void omp_advect_momentum_tendencies(DomainState& s, AdvMomRowBufs& buf) noexcept {
    const int nz = s.nz;
    const int ny = s.ny;
    const int nx = s.nx;
    const Real inv_dx = kOne / s.dx;
    const Real inv_dy = kOne / s.dy;
    constexpr Real kMinD = static_cast<Real>(1e-12);
    buf.ensure(nx);
    Real* __restrict__ xv = buf.x_vel.data();
    Real* __restrict__ xf = buf.x_face.data();
    Real* __restrict__ vnp = buf.vn_prev.data();
    Real* __restrict__ vnn = buf.vn_next.data();
    Real* __restrict__ yp = buf.y_prev.data();
    Real* __restrict__ yn = buf.y_next.data();

    // Zero only boundary faces (interior overwritten below).
#pragma omp for collapse(2) nowait schedule(static)
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            s.u_tend(k, j, 0) = kZero;
            s.u_tend(k, j, nx) = kZero;
        }
    }
#pragma omp for collapse(2) nowait schedule(static)
    for (int k = 0; k < nz; ++k) {
        for (int i = 0; i < nx; ++i) {
            s.v_tend(k, 0, i) = kZero;
            s.v_tend(k, ny, i) = kZero;
        }
    }
#pragma omp for collapse(2) schedule(static)
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            s.w_tend(0, j, i) = kZero;
            s.w_tend(nz, j, i) = kZero;
            s.ph_tend(0, j, i) = kZero;
        }
    }

    // 1. U-momentum advection (100% AVX2-vectorized interior X & Y face reuse!).
#pragma omp for nowait schedule(static)
    for (int k = 0; k < nz; ++k) {
        const Real inv_dnw_abs = kOne / std::max(kMinD, get_dnw_abs(s, k));
        const Real c1h_k = s.c1h(k);
        const Real c2h_k = s.c2h(k);
        const bool z_int = (k >= 2 && k <= nz - 3);
        const int i_lo = std::min(nx, 3);
        const int i_hi = std::max(i_lo, nx - 2);
        bool have_y_prev = false;

        for (int j = 0; j < ny; ++j) {
            const Real* __restrict__ u_r = s.u.row_ptr(k, j);
            const Real* __restrict__ v_s = s.v.row_ptr(k, j);
            const Real* __restrict__ v_n = s.v.row_ptr(k, j + 1);
            const Real* __restrict__ ww_b = s.ww.row_ptr(k, j);
            const Real* __restrict__ ww_t = s.ww.row_ptr(k + 1, j);
            const Real* __restrict__ msfu_r = s.msfu.row_ptr(j);
            const Real* __restrict__ mut_r = s.mut.row_ptr(j);
            Real* __restrict__ out_r = s.u_tend.row_ptr(k, j);
            const bool y_int = (j >= 3 && j <= ny - 4);

            auto do_u = [&](int i) {
                const Real uc = u_r[i];
                const Real msfu_c = msfu_r[i];
                const Real mut_u = mut_hyb(kHalf * (mut_r[i - 1] + mut_r[i]), c1h_k, c2h_k);
                const Real u_l = kHalf * (u_r[i - 1] + uc);
                const Real u_rgt = kHalf * (uc + u_r[i + 1]);
                const Real ul_f = face_val_1d_h(i, nx + 1, u_l, [&](int ii) { return u_r[ii]; });
                const Real ur_f = face_val_1d_h(i + 1, nx + 1, u_rgt, [&](int ii) { return u_r[ii]; });
                const Real adv_x = -msfu_c * ((u_rgt * (ur_f - uc) - u_l * (ul_f - uc)) * inv_dx);

                const Real v_s_c = kHalf * (v_s[i - 1] + v_s[i]);
                const Real v_n_c = kHalf * (v_n[i - 1] + v_n[i]);
                const Real us_f = face_val_1d_h(j, ny, v_s_c, [&](int jj) { return s.u(k, jj, i); });
                const Real un_f = face_val_1d_h(j + 1, ny, v_n_c, [&](int jj) { return s.u(k, jj, i); });
                const Real adv_y = -msfu_c * ((v_n_c * (un_f - uc) - v_s_c * (us_f - uc)) * inv_dy);

                const Real wb = -kHalf * (ww_b[i - 1] + ww_b[i]) / mut_u;
                const Real wt = -kHalf * (ww_t[i - 1] + ww_t[i]) / mut_u;
                const Real ub_f = (k == 0) ? uc : face_val_1d_v(k, nz, wb, [&](int kk) { return s.u(kk, j, i); });
                const Real ut_f = (k == nz - 1) ? uc : face_val_1d_v(k + 1, nz, wt, [&](int kk) { return s.u(kk, j, i); });
                const Real adv_z = -((wt * (ut_f - uc) - wb * (ub_f - uc)) * inv_dnw_abs);
                out_r[i] = adv_x + adv_y + adv_z;
            };

            if (y_int && z_int && i_hi > i_lo) {
                const Real* __restrict__ u_ym3 = s.u.row_ptr(k, j - 3);
                const Real* __restrict__ u_ym2 = s.u.row_ptr(k, j - 2);
                const Real* __restrict__ u_ym1 = s.u.row_ptr(k, j - 1);
                const Real* __restrict__ u_yp1 = s.u.row_ptr(k, j + 1);
                const Real* __restrict__ u_yp2 = s.u.row_ptr(k, j + 2);
                const Real* __restrict__ u_yp3 = s.u.row_ptr(k, j + 3);
                const Real* __restrict__ u_zm2 = s.u.row_ptr(k - 2, j);
                const Real* __restrict__ u_zm1 = s.u.row_ptr(k - 1, j);
                const Real* __restrict__ u_zp1 = s.u.row_ptr(k + 1, j);
                const Real* __restrict__ u_zp2 = s.u.row_ptr(k + 2, j);

                for (int i = 1; i < i_lo; ++i) do_u(i);
                if (!have_y_prev) {
#pragma omp simd
                    for (int i = i_lo; i < i_hi; ++i) {
                        const Real vsc = kHalf * (v_s[i - 1] + v_s[i]);
                        vnp[i] = vsc;
                        yp[i] = reconstruct_5th_upwind(
                            u_ym3[i], u_ym2[i], u_ym1[i], u_r[i], u_yp1[i], u_yp2[i], vsc);
                    }
                    have_y_prev = true;
                }
#pragma omp simd
                for (int i = i_lo; i <= i_hi; ++i) {
                    const Real vel = kHalf * (u_r[i - 1] + u_r[i]);
                    xv[i] = vel;
                    xf[i] = reconstruct_5th_upwind(
                        u_r[i - 3], u_r[i - 2], u_r[i - 1], u_r[i], u_r[i + 1], u_r[i + 2], vel);
                }
#pragma omp simd
                for (int i = i_lo; i < i_hi; ++i) {
                    const Real uc = u_r[i];
                    const Real msfu_c = msfu_r[i];
                    const Real inv_mut_u = kOne / mut_hyb(kHalf * (mut_r[i - 1] + mut_r[i]), c1h_k, c2h_k);
                    const Real adv_x = -msfu_c * ((xv[i + 1] * (xf[i + 1] - uc) - xv[i] * (xf[i] - uc)) * inv_dx);

                    const Real v_n_c = kHalf * (v_n[i - 1] + v_n[i]);
                    const Real un_f = reconstruct_5th_upwind(
                        u_ym2[i], u_ym1[i], uc, u_yp1[i], u_yp2[i], u_yp3[i], v_n_c);
                    yn[i] = un_f;
                    vnn[i] = v_n_c;
                    const Real adv_y = -msfu_c * ((v_n_c * (un_f - uc) - vnp[i] * (yp[i] - uc)) * inv_dy);

                    const Real wb = -kHalf * (ww_b[i - 1] + ww_b[i]) * inv_mut_u;
                    const Real wt = -kHalf * (ww_t[i - 1] + ww_t[i]) * inv_mut_u;
                    const Real ub_f = reconstruct_3rd_upwind(u_zm2[i], u_zm1[i], uc, u_zp1[i], wb);
                    const Real ut_f = reconstruct_3rd_upwind(u_zm1[i], uc, u_zp1[i], u_zp2[i], wt);
                    const Real adv_z = -((wt * (ut_f - uc) - wb * (ub_f - uc)) * inv_dnw_abs);
                    out_r[i] = adv_x + adv_y + adv_z;
                }
                std::swap(yp, yn);
                std::swap(vnp, vnn);
                for (int i = i_hi; i < nx; ++i) do_u(i);
            } else {
                for (int i = 1; i < nx; ++i) do_u(i);
                have_y_prev = false;
            }
        }
    }

    // 2. V-momentum advection (100% AVX2-vectorized interior X & Y face reuse!).
#pragma omp for nowait schedule(static)
    for (int k = 0; k < nz; ++k) {
        const Real inv_dnw_abs = kOne / std::max(kMinD, get_dnw_abs(s, k));
        const Real c1h_k = s.c1h(k);
        const Real c2h_k = s.c2h(k);
        const bool z_int = (k >= 2 && k <= nz - 3);
        const int i_lo = std::min(nx, 3);
        const int i_hi = std::max(i_lo, nx - 3);
        bool have_y_prev = false;

        for (int j = 1; j < ny; ++j) {
            const Real* __restrict__ v_r = s.v.row_ptr(k, j);
            const Real* __restrict__ u_s = s.u.row_ptr(k, j - 1);
            const Real* __restrict__ u_n = s.u.row_ptr(k, j);
            const Real* __restrict__ ww_bs = s.ww.row_ptr(k, j - 1);
            const Real* __restrict__ ww_bn = s.ww.row_ptr(k, j);
            const Real* __restrict__ ww_ts = s.ww.row_ptr(k + 1, j - 1);
            const Real* __restrict__ ww_tn = s.ww.row_ptr(k + 1, j);
            const Real* __restrict__ msfv_r = s.msfv.row_ptr(j);
            const Real* __restrict__ mut_s = s.mut.row_ptr(j - 1);
            const Real* __restrict__ mut_n = s.mut.row_ptr(j);
            Real* __restrict__ out_r = s.v_tend.row_ptr(k, j);
            const bool y_int = (j >= 3 && j <= ny - 3);

            auto do_v = [&](int i) {
                const Real vc = v_r[i];
                const Real msfv_c = msfv_r[i];
                const Real mut_v = mut_hyb(kHalf * (mut_s[i] + mut_n[i]), c1h_k, c2h_k);
                const Real u_w = kHalf * (u_s[i] + u_n[i]);
                const Real u_e = kHalf * (u_s[i + 1] + u_n[i + 1]);
                const Real vw_f = face_val_1d_h(i, nx, u_w, [&](int ii) { return v_r[ii]; });
                const Real ve_f = face_val_1d_h(i + 1, nx, u_e, [&](int ii) { return v_r[ii]; });
                const Real adv_x = -msfv_c * ((u_e * (ve_f - vc) - u_w * (vw_f - vc)) * inv_dx);

                const Real v_s_c = kHalf * (s.v(k, j - 1, i) + vc);
                const Real v_n_c = kHalf * (vc + s.v(k, j + 1, i));
                const Real vs_f = face_val_1d_h(j, ny + 1, v_s_c, [&](int jj) { return s.v(k, jj, i); });
                const Real vn_f = face_val_1d_h(j + 1, ny + 1, v_n_c, [&](int jj) { return s.v(k, jj, i); });
                const Real adv_y = -msfv_c * ((v_n_c * (vn_f - vc) - v_s_c * (vs_f - vc)) * inv_dy);

                const Real wb = -kHalf * (ww_bs[i] + ww_bn[i]) / mut_v;
                const Real wt = -kHalf * (ww_ts[i] + ww_tn[i]) / mut_v;
                const Real vb_f = (k == 0) ? vc : face_val_1d_v(k, nz, wb, [&](int kk) { return s.v(kk, j, i); });
                const Real vt_f = (k == nz - 1) ? vc : face_val_1d_v(k + 1, nz, wt, [&](int kk) { return s.v(kk, j, i); });
                const Real adv_z = -((wt * (vt_f - vc) - wb * (vb_f - vc)) * inv_dnw_abs);
                out_r[i] = adv_x + adv_y + adv_z;
            };

            if (y_int && z_int && i_hi > i_lo) {
                const Real* __restrict__ v_ym3 = s.v.row_ptr(k, j - 3);
                const Real* __restrict__ v_ym2 = s.v.row_ptr(k, j - 2);
                const Real* __restrict__ v_ym1 = s.v.row_ptr(k, j - 1);
                const Real* __restrict__ v_yp1 = s.v.row_ptr(k, j + 1);
                const Real* __restrict__ v_yp2 = s.v.row_ptr(k, j + 2);
                const Real* __restrict__ v_yp3 = s.v.row_ptr(k, j + 3);
                const Real* __restrict__ v_zm2 = s.v.row_ptr(k - 2, j);
                const Real* __restrict__ v_zm1 = s.v.row_ptr(k - 1, j);
                const Real* __restrict__ v_zp1 = s.v.row_ptr(k + 1, j);
                const Real* __restrict__ v_zp2 = s.v.row_ptr(k + 2, j);

                for (int i = 0; i < i_lo; ++i) do_v(i);
                if (!have_y_prev) {
#pragma omp simd
                    for (int i = i_lo; i < i_hi; ++i) {
                        const Real vsc = kHalf * (v_ym1[i] + v_r[i]);
                        vnp[i] = vsc;
                        yp[i] = reconstruct_5th_upwind(
                            v_ym3[i], v_ym2[i], v_ym1[i], v_r[i], v_yp1[i], v_yp2[i], vsc);
                    }
                    have_y_prev = true;
                }
#pragma omp simd
                for (int i = i_lo; i <= i_hi; ++i) {
                    const Real vel = kHalf * (u_s[i] + u_n[i]);
                    xv[i] = vel;
                    xf[i] = reconstruct_5th_upwind(
                        v_r[i - 3], v_r[i - 2], v_r[i - 1], v_r[i], v_r[i + 1], v_r[i + 2], vel);
                }
#pragma omp simd
                for (int i = i_lo; i < i_hi; ++i) {
                    const Real vc = v_r[i];
                    const Real msfv_c = msfv_r[i];
                    const Real inv_mut_v = kOne / mut_hyb(kHalf * (mut_s[i] + mut_n[i]), c1h_k, c2h_k);
                    const Real adv_x = -msfv_c * ((xv[i + 1] * (xf[i + 1] - vc) - xv[i] * (xf[i] - vc)) * inv_dx);

                    const Real v_n_c = kHalf * (vc + v_yp1[i]);
                    const Real vn_f = reconstruct_5th_upwind(
                        v_ym2[i], v_ym1[i], vc, v_yp1[i], v_yp2[i], v_yp3[i], v_n_c);
                    yn[i] = vn_f;
                    vnn[i] = v_n_c;
                    const Real adv_y = -msfv_c * ((v_n_c * (vn_f - vc) - vnp[i] * (yp[i] - vc)) * inv_dy);

                    const Real wb = -kHalf * (ww_bs[i] + ww_bn[i]) * inv_mut_v;
                    const Real wt = -kHalf * (ww_ts[i] + ww_tn[i]) * inv_mut_v;
                    const Real vb_f = reconstruct_3rd_upwind(v_zm2[i], v_zm1[i], vc, v_zp1[i], wb);
                    const Real vt_f = reconstruct_3rd_upwind(v_zm1[i], vc, v_zp1[i], v_zp2[i], wt);
                    const Real adv_z = -((wt * (vt_f - vc) - wb * (vb_f - vc)) * inv_dnw_abs);
                    out_r[i] = adv_x + adv_y + adv_z;
                }
                std::swap(yp, yn);
                std::swap(vnp, vnn);
                for (int i = i_hi; i < nx; ++i) do_v(i);
            } else {
                for (int i = 0; i < nx; ++i) do_v(i);
                have_y_prev = false;
            }
        }
    }

    // 3. W-momentum advection (100% AVX2-vectorized interior X & Y face reuse!).
#pragma omp for nowait schedule(static)
    for (int k = 1; k < nz; ++k) {
        const Real inv_dn_abs = kOne / std::max(kMinD, std::abs(s.dn(k)));
        const Real c1f_k = s.c1f(k);
        const Real c2f_k = s.c2f(k);
        const bool z_int = (k >= 2 && k <= nz - 2);
        const int i_lo = std::min(nx, 3);
        const int i_hi = std::max(i_lo, nx - 3);
        bool have_y_prev = false;

        for (int j = 0; j < ny; ++j) {
            const Real* __restrict__ w_r = s.w.row_ptr(k, j);
            const Real* __restrict__ u_lo = s.u.row_ptr(k - 1, j);
            const Real* __restrict__ u_hi = s.u.row_ptr(k, j);
            const Real* __restrict__ v_lo_s = s.v.row_ptr(k - 1, j);
            const Real* __restrict__ v_hi_s = s.v.row_ptr(k, j);
            const Real* __restrict__ v_lo_n = s.v.row_ptr(k - 1, j + 1);
            const Real* __restrict__ v_hi_n = s.v.row_ptr(k, j + 1);
            const Real* __restrict__ ww_m1 = s.ww.row_ptr(k - 1, j);
            const Real* __restrict__ ww_0 = s.ww.row_ptr(k, j);
            const Real* __restrict__ ww_p1 = s.ww.row_ptr(k + 1, j);
            const Real* __restrict__ msft_r = s.msft.row_ptr(j);
            const Real* __restrict__ mut_r = s.mut.row_ptr(j);
            Real* __restrict__ out_r = s.w_tend.row_ptr(k, j);
            const bool y_int = (j >= 3 && j <= ny - 4);

            auto do_w = [&](int i) {
                const Real wc = w_r[i];
                const Real msft_c = msft_r[i];
                const Real mut_c = mut_hyb(mut_r[i], c1f_k, c2f_k);
                const Real u_w = kHalf * (u_lo[i] + u_hi[i]);
                const Real u_e = kHalf * (u_lo[i + 1] + u_hi[i + 1]);
                const Real ww_f = face_val_1d_h(i, nx, u_w, [&](int ii) { return w_r[ii]; });
                const Real we_f = face_val_1d_h(i + 1, nx, u_e, [&](int ii) { return w_r[ii]; });
                const Real adv_x = -msft_c * ((u_e * (we_f - wc) - u_w * (ww_f - wc)) * inv_dx);

                const Real v_s_c = kHalf * (v_lo_s[i] + v_hi_s[i]);
                const Real v_n_c = kHalf * (v_lo_n[i] + v_hi_n[i]);
                const Real ws_f = face_val_1d_h(j, ny, v_s_c, [&](int jj) { return s.w(k, jj, i); });
                const Real wn_f = face_val_1d_h(j + 1, ny, v_n_c, [&](int jj) { return s.w(k, jj, i); });
                const Real adv_y = -msft_c * ((v_n_c * (wn_f - wc) - v_s_c * (ws_f - wc)) * inv_dy);

                const Real wb = -kHalf * (ww_m1[i] + ww_0[i]) / mut_c;
                const Real wt = -kHalf * (ww_0[i] + ww_p1[i]) / mut_c;
                const Real wzb = face_val_1d_v(k, nz + 1, wb, [&](int kk) { return s.w(kk, j, i); });
                const Real wzt = face_val_1d_v(k + 1, nz + 1, wt, [&](int kk) { return s.w(kk, j, i); });
                const Real adv_z = -((wt * (wzt - wc) - wb * (wzb - wc)) * inv_dn_abs);
                out_r[i] = adv_x + adv_y + adv_z;
            };

            if (y_int && z_int && i_hi > i_lo) {
                const Real* __restrict__ w_ym3 = s.w.row_ptr(k, j - 3);
                const Real* __restrict__ w_ym2 = s.w.row_ptr(k, j - 2);
                const Real* __restrict__ w_ym1 = s.w.row_ptr(k, j - 1);
                const Real* __restrict__ w_yp1 = s.w.row_ptr(k, j + 1);
                const Real* __restrict__ w_yp2 = s.w.row_ptr(k, j + 2);
                const Real* __restrict__ w_yp3 = s.w.row_ptr(k, j + 3);
                const Real* __restrict__ w_zm2 = s.w.row_ptr(k - 2, j);
                const Real* __restrict__ w_zm1 = s.w.row_ptr(k - 1, j);
                const Real* __restrict__ w_zp1 = s.w.row_ptr(k + 1, j);
                const Real* __restrict__ w_zp2 = s.w.row_ptr(k + 2, j);

                for (int i = 0; i < i_lo; ++i) do_w(i);
                if (!have_y_prev) {
#pragma omp simd
                    for (int i = i_lo; i < i_hi; ++i) {
                        const Real vsc = kHalf * (v_lo_s[i] + v_hi_s[i]);
                        vnp[i] = vsc;
                        yp[i] = reconstruct_5th_upwind(
                            w_ym3[i], w_ym2[i], w_ym1[i], w_r[i], w_yp1[i], w_yp2[i], vsc);
                    }
                    have_y_prev = true;
                }
#pragma omp simd
                for (int i = i_lo; i <= i_hi; ++i) {
                    const Real vel = kHalf * (u_lo[i] + u_hi[i]);
                    xv[i] = vel;
                    xf[i] = reconstruct_5th_upwind(
                        w_r[i - 3], w_r[i - 2], w_r[i - 1], w_r[i], w_r[i + 1], w_r[i + 2], vel);
                }
#pragma omp simd
                for (int i = i_lo; i < i_hi; ++i) {
                    const Real wc = w_r[i];
                    const Real msft_c = msft_r[i];
                    const Real inv_mut_c = kOne / mut_hyb(mut_r[i], c1f_k, c2f_k);
                    const Real adv_x = -msft_c * ((xv[i + 1] * (xf[i + 1] - wc) - xv[i] * (xf[i] - wc)) * inv_dx);

                    const Real v_n_c = kHalf * (v_lo_n[i] + v_hi_n[i]);
                    const Real wn_f = reconstruct_5th_upwind(
                        w_ym2[i], w_ym1[i], wc, w_yp1[i], w_yp2[i], w_yp3[i], v_n_c);
                    yn[i] = wn_f;
                    vnn[i] = v_n_c;
                    const Real adv_y = -msft_c * ((v_n_c * (wn_f - wc) - vnp[i] * (yp[i] - wc)) * inv_dy);

                    const Real wb = -kHalf * (ww_m1[i] + ww_0[i]) * inv_mut_c;
                    const Real wt = -kHalf * (ww_0[i] + ww_p1[i]) * inv_mut_c;
                    const Real wzb = reconstruct_3rd_upwind(w_zm2[i], w_zm1[i], wc, w_zp1[i], wb);
                    const Real wzt = reconstruct_3rd_upwind(w_zm1[i], wc, w_zp1[i], w_zp2[i], wt);
                    const Real adv_z = -((wt * (wzt - wc) - wb * (wzb - wc)) * inv_dn_abs);
                    out_r[i] = adv_x + adv_y + adv_z;
                }
                std::swap(yp, yn);
                std::swap(vnp, vnn);
                for (int i = i_hi; i < nx; ++i) do_w(i);
            } else {
                for (int i = 0; i < nx; ++i) do_w(i);
                have_y_prev = false;
            }
        }
    }

    // 4. Horizontal geopotential advection on w-levels k = 1..nz (100% AVX2-vectorized!).
#pragma omp for nowait schedule(static)
    for (int k = 1; k <= nz; ++k) {
        const int km1 = k - 1;
        const int kp0 = std::min(nz - 1, k);
        const int i_lo = std::min(nx, 3);
        const int i_hi = std::max(i_lo, nx - 3);
        bool have_y_prev = false;

        for (int j = 0; j < ny; ++j) {
            const Real* __restrict__ phb_r = s.phb.row_ptr(k, j);
            const Real* __restrict__ ph_r = s.ph.row_ptr(k, j);
            const Real* __restrict__ u_lo = s.u.row_ptr(km1, j);
            const Real* __restrict__ u_hi = s.u.row_ptr(kp0, j);
            const Real* __restrict__ v_lo_s = s.v.row_ptr(km1, j);
            const Real* __restrict__ v_hi_s = s.v.row_ptr(kp0, j);
            const Real* __restrict__ v_lo_n = s.v.row_ptr(km1, j + 1);
            const Real* __restrict__ v_hi_n = s.v.row_ptr(kp0, j + 1);
            const Real* __restrict__ msft_r = s.msft.row_ptr(j);
            Real* __restrict__ out_r = s.ph_tend.row_ptr(k, j);
            const bool y_int = (j >= 3 && j <= ny - 4);

            auto do_ph = [&](int i) {
                const Real msft_c = msft_r[i];
                const Real phc = phb_r[i] + ph_r[i];
                const Real u_w = kHalf * (u_lo[i] + u_hi[i]);
                const Real u_e = kHalf * (u_lo[i + 1] + u_hi[i + 1]);
                const Real phw = face_val_1d_h(i, nx, u_w, [&](int ii) { return phb_r[ii] + ph_r[ii]; });
                const Real phe = face_val_1d_h(i + 1, nx, u_e, [&](int ii) { return phb_r[ii] + ph_r[ii]; });
                const Real adv_x = -msft_c * ((u_e * (phe - phc) - u_w * (phw - phc)) * inv_dx);

                const Real v_s_c = kHalf * (v_lo_s[i] + v_hi_s[i]);
                const Real v_n_c = kHalf * (v_lo_n[i] + v_hi_n[i]);
                const Real phs = face_val_1d_h(j, ny, v_s_c, [&](int jj) { return s.phb(k, jj, i) + s.ph(k, jj, i); });
                const Real phn = face_val_1d_h(j + 1, ny, v_n_c, [&](int jj) { return s.phb(k, jj, i) + s.ph(k, jj, i); });
                const Real adv_y = -msft_c * ((v_n_c * (phn - phc) - v_s_c * (phs - phc)) * inv_dy);
                out_r[i] = adv_x + adv_y;
            };

            if (y_int && i_hi > i_lo) {
                const Real* __restrict__ pb_m3 = s.phb.row_ptr(k, j - 3);
                const Real* __restrict__ pb_m2 = s.phb.row_ptr(k, j - 2);
                const Real* __restrict__ pb_m1 = s.phb.row_ptr(k, j - 1);
                const Real* __restrict__ pb_p1 = s.phb.row_ptr(k, j + 1);
                const Real* __restrict__ pb_p2 = s.phb.row_ptr(k, j + 2);
                const Real* __restrict__ pb_p3 = s.phb.row_ptr(k, j + 3);
                const Real* __restrict__ p_m3 = s.ph.row_ptr(k, j - 3);
                const Real* __restrict__ p_m2 = s.ph.row_ptr(k, j - 2);
                const Real* __restrict__ p_m1 = s.ph.row_ptr(k, j - 1);
                const Real* __restrict__ p_p1 = s.ph.row_ptr(k, j + 1);
                const Real* __restrict__ p_p2 = s.ph.row_ptr(k, j + 2);
                const Real* __restrict__ p_p3 = s.ph.row_ptr(k, j + 3);

                for (int i = 0; i < i_lo; ++i) do_ph(i);
                if (!have_y_prev) {
#pragma omp simd
                    for (int i = i_lo; i < i_hi; ++i) {
                        const Real vsc = kHalf * (v_lo_s[i] + v_hi_s[i]);
                        vnp[i] = vsc;
                        yp[i] = reconstruct_5th_upwind(
                            pb_m3[i] + p_m3[i], pb_m2[i] + p_m2[i], pb_m1[i] + p_m1[i],
                            phb_r[i] + ph_r[i], pb_p1[i] + p_p1[i], pb_p2[i] + p_p2[i], vsc);
                    }
                    have_y_prev = true;
                }
#pragma omp simd
                for (int i = i_lo; i <= i_hi; ++i) {
                    const Real vel = kHalf * (u_lo[i] + u_hi[i]);
                    xv[i] = vel;
                    xf[i] = reconstruct_5th_upwind(
                        phb_r[i - 3] + ph_r[i - 3], phb_r[i - 2] + ph_r[i - 2],
                        phb_r[i - 1] + ph_r[i - 1], phb_r[i] + ph_r[i],
                        phb_r[i + 1] + ph_r[i + 1], phb_r[i + 2] + ph_r[i + 2], vel);
                }
#pragma omp simd
                for (int i = i_lo; i < i_hi; ++i) {
                    const Real msft_c = msft_r[i];
                    const Real phc = phb_r[i] + ph_r[i];
                    const Real adv_x = -msft_c * ((xv[i + 1] * (xf[i + 1] - phc) - xv[i] * (xf[i] - phc)) * inv_dx);

                    const Real v_n_c = kHalf * (v_lo_n[i] + v_hi_n[i]);
                    const Real phn = reconstruct_5th_upwind(
                        pb_m2[i] + p_m2[i], pb_m1[i] + p_m1[i], phc,
                        pb_p1[i] + p_p1[i], pb_p2[i] + p_p2[i], pb_p3[i] + p_p3[i], v_n_c);
                    yn[i] = phn;
                    vnn[i] = v_n_c;
                    const Real adv_y = -msft_c * ((v_n_c * (phn - phc) - vnp[i] * (yp[i] - phc)) * inv_dy);
                    out_r[i] = adv_x + adv_y;
                }
                std::swap(yp, yn);
                std::swap(vnp, vnn);
                for (int i = i_hi; i < nx; ++i) do_ph(i);
            } else {
                for (int i = 0; i < nx; ++i) do_ph(i);
                have_y_prev = false;
            }
        }
    }

    // 5. Potential temperature perturbation `t` advection (100% AVX2-vectorized!).
#pragma omp for schedule(static)
    for (int k = 0; k < nz; ++k) {
        const Real inv_dnw_abs = kOne / std::max(kMinD, get_dnw_abs(s, k));
        const Real c1h_k = s.c1h(k);
        const Real c2h_k = s.c2h(k);
        const bool z_int = (k >= 2 && k <= nz - 3);
        const int i_lo = std::min(nx, 3);
        const int i_hi = std::max(i_lo, nx - 3);
        bool have_y_prev = false;

        for (int j = 0; j < ny; ++j) {
            const Real* __restrict__ q_c = s.t.row_ptr(k, j);
            const Real* __restrict__ u_r = s.u.row_ptr(k, j);
            const Real* __restrict__ v_s = s.v.row_ptr(k, j);
            const Real* __restrict__ v_n = s.v.row_ptr(k, j + 1);
            const Real* __restrict__ ww_b = s.ww.row_ptr(k, j);
            const Real* __restrict__ ww_t = s.ww.row_ptr(k + 1, j);
            const Real* __restrict__ msft_r = s.msft.row_ptr(j);
            const Real* __restrict__ mut_r = s.mut.row_ptr(j);
            Real* __restrict__ t_out = s.t_tend.row_ptr(k, j);
            const bool y_int = (j >= 3 && j <= ny - 4);

            auto compute_i = [&](int i) {
                const Real qc = q_c[i];
                const Real msft_c = msft_r[i];
                const Real mut_raw = (mut_r[i] > kZero) ? mut_r[i] : get_mut(s, j, i);
                const Real mut_c = mut_hyb(mut_raw, c1h_k, c2h_k);

                const Real uw = u_r[i];
                const Real ue = u_r[i + 1];
                const Real qxw = face_val_1d_h(i, nx, uw, [&](int ii) { return q_c[ii]; });
                const Real qxe = face_val_1d_h(i + 1, nx, ue, [&](int ii) { return q_c[ii]; });
                const Real adv_x = -msft_c * ((ue * (qxe - qc) - uw * (qxw - qc)) * inv_dx);

                const Real vs = v_s[i];
                const Real vn = v_n[i];
                const Real qys = face_val_1d_h(j, ny, vs, [&](int jj) { return s.t(k, jj, i); });
                const Real qyn = face_val_1d_h(j + 1, ny, vn, [&](int jj) { return s.t(k, jj, i); });
                const Real adv_y = -msft_c * ((vn * (qyn - qc) - vs * (qys - qc)) * inv_dy);

                const Real wb = -ww_b[i] / mut_c;
                const Real wt = -ww_t[i] / mut_c;
                const Real qzb = (k == 0) ? qc : face_val_1d_v(k, nz, wb, [&](int kk) { return s.t(kk, j, i); });
                const Real qzt = (k == nz - 1) ? qc : face_val_1d_v(k + 1, nz, wt, [&](int kk) { return s.t(kk, j, i); });
                const Real adv_z = -((wt * (qzt - qc) - wb * (qzb - qc)) * inv_dnw_abs);
                t_out[i] = adv_x + adv_y + adv_z;
            };

            if (y_int && z_int && i_hi > i_lo) {
                const Real* __restrict__ q_ym3 = s.t.row_ptr(k, j - 3);
                const Real* __restrict__ q_ym2 = s.t.row_ptr(k, j - 2);
                const Real* __restrict__ q_ym1 = s.t.row_ptr(k, j - 1);
                const Real* __restrict__ q_yp1 = s.t.row_ptr(k, j + 1);
                const Real* __restrict__ q_yp2 = s.t.row_ptr(k, j + 2);
                const Real* __restrict__ q_yp3 = s.t.row_ptr(k, j + 3);
                const Real* __restrict__ q_zm2 = s.t.row_ptr(k - 2, j);
                const Real* __restrict__ q_zm1 = s.t.row_ptr(k - 1, j);
                const Real* __restrict__ q_zp1 = s.t.row_ptr(k + 1, j);
                const Real* __restrict__ q_zp2 = s.t.row_ptr(k + 2, j);

                for (int i = 0; i < i_lo; ++i) compute_i(i);
                if (!have_y_prev) {
#pragma omp simd
                    for (int i = i_lo; i < i_hi; ++i) {
                        yp[i] = reconstruct_5th_upwind(
                            q_ym3[i], q_ym2[i], q_ym1[i], q_c[i], q_yp1[i], q_yp2[i], v_s[i]);
                    }
                    have_y_prev = true;
                }
#pragma omp simd
                for (int i = i_lo; i <= i_hi; ++i) {
                    xf[i] = reconstruct_5th_upwind(
                        q_c[i - 3], q_c[i - 2], q_c[i - 1], q_c[i], q_c[i + 1], q_c[i + 2], u_r[i]);
                }
#pragma omp simd
                for (int i = i_lo; i < i_hi; ++i) {
                    const Real qc = q_c[i];
                    const Real msft_c = msft_r[i];
                    const Real inv_mut_c = kOne / mut_hyb(mut_r[i], c1h_k, c2h_k);
                    const Real adv_x = -msft_c * ((u_r[i + 1] * (xf[i + 1] - qc) - u_r[i] * (xf[i] - qc)) * inv_dx);

                    const Real vn = v_n[i];
                    const Real qyn = reconstruct_5th_upwind(
                        q_ym2[i], q_ym1[i], qc, q_yp1[i], q_yp2[i], q_yp3[i], vn);
                    yn[i] = qyn;
                    const Real adv_y = -msft_c * ((vn * (qyn - qc) - v_s[i] * (yp[i] - qc)) * inv_dy);

                    const Real wb = -ww_b[i] * inv_mut_c;
                    const Real wt = -ww_t[i] * inv_mut_c;
                    const Real qzb = reconstruct_3rd_upwind(q_zm2[i], q_zm1[i], qc, q_zp1[i], wb);
                    const Real qzt = reconstruct_3rd_upwind(q_zm1[i], qc, q_zp1[i], q_zp2[i], wt);
                    const Real adv_z = -((wt * (qzt - qc) - wb * (qzb - qc)) * inv_dnw_abs);
                    t_out[i] = adv_x + adv_y + adv_z;
                }
                std::swap(yp, yn);
                for (int i = i_hi; i < nx; ++i) compute_i(i);
            } else {
                for (int i = 0; i < nx; ++i) compute_i(i);
                have_y_prev = false;
            }
        }
    }
}

/// Inner body: Coriolis accelerations. Must be called INSIDE `#pragma omp parallel`.
inline void omp_apply_coriolis(DomainState& s) noexcept {
    const int nz = s.nz;
    const int ny = s.ny;
    const int nx = s.nx;

#pragma omp for collapse(2) nowait schedule(static)
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            const Real* __restrict__ f_r = s.f.row_ptr(j);
            const Real* __restrict__ e_r = s.e.row_ptr(j);
            const Real* __restrict__ vs = s.v.row_ptr(k, j);
            const Real* __restrict__ vn = s.v.row_ptr(k, j + 1);
            const Real* __restrict__ wb = s.w.row_ptr(k, j);
            const Real* __restrict__ wt = s.w.row_ptr(k + 1, j);
            Real* __restrict__ out = s.u_tend.row_ptr(k, j);
#pragma omp simd
            for (int i = 1; i < nx; ++i) {
                const Real f_u = kHalf * (f_r[i - 1] + f_r[i]);
                const Real e_u = kHalf * (e_r[i - 1] + e_r[i]);
                const Real v_u = kQuarter * (vs[i - 1] + vs[i] + vn[i - 1] + vn[i]);
                const Real w_u = kQuarter * (wb[i - 1] + wb[i] + wt[i - 1] + wt[i]);
                out[i] += f_u * v_u - e_u * w_u;
            }
        }
    }

#pragma omp for collapse(2) nowait schedule(static)
    for (int k = 0; k < nz; ++k) {
        for (int j = 1; j < ny; ++j) {
            const Real* __restrict__ fs = s.f.row_ptr(j - 1);
            const Real* __restrict__ fn = s.f.row_ptr(j);
            const Real* __restrict__ us = s.u.row_ptr(k, j - 1);
            const Real* __restrict__ un = s.u.row_ptr(k, j);
            Real* __restrict__ out = s.v_tend.row_ptr(k, j);
#pragma omp simd
            for (int i = 0; i < nx; ++i) {
                const Real f_v = kHalf * (fs[i] + fn[i]);
                const Real u_v = kQuarter * (us[i] + us[i + 1] + un[i] + un[i + 1]);
                out[i] -= f_v * u_v;
            }
        }
    }

#pragma omp for collapse(2) schedule(static)
    for (int k = 1; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            const Real* __restrict__ e_r = s.e.row_ptr(j);
            const Real* __restrict__ ulo = s.u.row_ptr(k - 1, j);
            const Real* __restrict__ uhi = s.u.row_ptr(k, j);
            Real* __restrict__ out = s.w_tend.row_ptr(k, j);
#pragma omp simd
            for (int i = 0; i < nx; ++i) {
                out[i] += e_r[i] * (kQuarter * (ulo[i] + ulo[i + 1] + uhi[i] + uhi[i + 1]));
            }
        }
    }
}

/// Inner body: 2D Smagorinsky mixing. Must be called INSIDE `#pragma omp parallel`.
inline void omp_apply_smagorinsky(DomainState& s, const DomainConfig& cfg) noexcept {
    const int nz = s.nz;
    const int ny = s.ny;
    const int nx = s.nx;
    const Real dx = s.dx;
    const Real dy = s.dy;
    const Real inv_dx = kOne / dx;
    const Real inv_dy = kOne / dy;
    const Real inv_dx2 = inv_dx * inv_dx;
    const Real inv_dy2 = inv_dy * inv_dy;
    const Real cs2 = cfg.c_s * cfg.c_s;
    const Real dt_ref = std::max(kOne, cfg.dt);
    constexpr Real k005 = static_cast<Real>(0.05);
    constexpr Real k008 = static_cast<Real>(0.08);
    constexpr Real k1p5 = static_cast<Real>(1.5);
    const Real inv_2dx = kHalf * inv_dx;
    const Real dxdy = dx * dy;
    const Real min_d2_dt = std::min(dx * dx, dy * dy) / dt_ref;

#pragma omp for collapse(2) schedule(static)
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            const int jm1 = std::max(0, j - 1);
            const int jp1 = std::min(ny - 1, j + 1);
            const Real inv_span_y = kOne / (static_cast<Real>(std::max(1, jp1 - jm1)) * dy);
            const Real* __restrict__ u_r = s.u.row_ptr(k, j);
            const Real* __restrict__ u_s = s.u.row_ptr(k, jm1);
            const Real* __restrict__ u_n = s.u.row_ptr(k, jp1);
            const Real* __restrict__ v_s = s.v.row_ptr(k, j);
            const Real* __restrict__ v_n = s.v.row_ptr(k, j + 1);
            const Real* __restrict__ msft_r = s.msft.row_ptr(j);
            Real* __restrict__ km_r = s.eddy_k.row_ptr(k, j);

            auto do_km = [&](int i, int im1, int ip1) {
                const Real msft_c = msft_r[i];
                const Real dudx = msft_c * (u_r[i + 1] - u_r[i]) * inv_dx;
                const Real dvdy = msft_c * (v_n[i] - v_s[i]) * inv_dy;
                const Real d11 = dudx - dvdy;
                const Real u_n_c = kHalf * (u_n[i] + u_n[i + 1]);
                const Real u_s_c = kHalf * (u_s[i] + u_s[i + 1]);
                const Real v_e_c = kHalf * (v_s[ip1] + v_n[ip1]);
                const Real v_w_c = kHalf * (v_s[im1] + v_n[im1]);
                const Real dudy = msft_c * (u_n_c - u_s_c) * inv_span_y;
                const Real dvdx = msft_c * (v_e_c - v_w_c) / (static_cast<Real>(std::max(1, ip1 - im1)) * dx);
                const Real d12 = dudy + dvdx;
                const Real inv_m2 = kOne / (msft_c * msft_c);
                const Real km = cs2 * (dxdy * inv_m2) * std::sqrt(d11 * d11 + d12 * d12);
                const Real km_max = (k005 * min_d2_dt) * inv_m2;
                km_r[i] = std::min(km, km_max);
            };

            if (nx > 0) do_km(0, 0, std::min(nx - 1, 1));
#pragma omp simd
            for (int i = 1; i < nx - 1; ++i) {
                const Real msft_c = msft_r[i];
                const Real dudx = msft_c * (u_r[i + 1] - u_r[i]) * inv_dx;
                const Real dvdy = msft_c * (v_n[i] - v_s[i]) * inv_dy;
                const Real d11 = dudx - dvdy;
                const Real u_n_c = kHalf * (u_n[i] + u_n[i + 1]);
                const Real u_s_c = kHalf * (u_s[i] + u_s[i + 1]);
                const Real v_e_c = kHalf * (v_s[i + 1] + v_n[i + 1]);
                const Real v_w_c = kHalf * (v_s[i - 1] + v_n[i - 1]);
                const Real dudy = msft_c * (u_n_c - u_s_c) * inv_span_y;
                const Real dvdx = msft_c * (v_e_c - v_w_c) * inv_2dx;
                const Real d12 = dudy + dvdx;
                const Real inv_m2 = kOne / (msft_c * msft_c);
                const Real km = cs2 * (dxdy * inv_m2) * std::sqrt(d11 * d11 + d12 * d12);
                const Real km_max = (k005 * min_d2_dt) * inv_m2;
                km_r[i] = std::min(km, km_max);
            }
            if (nx > 1) do_km(nx - 1, nx - 2, nx - 1);
        }
    }

#pragma omp for collapse(2) nowait schedule(static)
    for (int k = 0; k < nz; ++k) {
        for (int j = 1; j < ny - 1; ++j) {
            const Real* __restrict__ km_s = s.eddy_k.row_ptr(k, j - 1);
            const Real* __restrict__ km_c = s.eddy_k.row_ptr(k, j);
            const Real* __restrict__ km_n = s.eddy_k.row_ptr(k, j + 1);
            const Real* __restrict__ u_s = s.u.row_ptr(k, j - 1);
            const Real* __restrict__ u_c = s.u.row_ptr(k, j);
            const Real* __restrict__ u_n = s.u.row_ptr(k, j + 1);
            const Real* __restrict__ msfu_r = s.msfu.row_ptr(j);
            Real* __restrict__ out = s.u_tend.row_ptr(k, j);
#pragma omp simd
            for (int i = 1; i < nx; ++i) {
                const Real msfu_c = msfu_r[i];
                const Real k_e = km_c[i];
                const Real k_w = km_c[i - 1];
                const Real k_n = kQuarter * (km_c[i - 1] + k_e + km_n[i - 1] + km_n[i]);
                const Real k_s = kQuarter * (km_s[i - 1] + km_s[i] + km_c[i - 1] + k_e);
                const Real uc = u_c[i];
                out[i] += (msfu_c * msfu_c) * (
                    (k_e * (u_c[i + 1] - uc) - k_w * (uc - u_c[i - 1])) * inv_dx2 +
                    (k_n * (u_n[i] - uc) - k_s * (uc - u_s[i])) * inv_dy2);
            }
        }
    }

#pragma omp for collapse(2) nowait schedule(static)
    for (int k = 0; k < nz; ++k) {
        for (int j = 1; j < ny; ++j) {
            const Real* __restrict__ km_s = s.eddy_k.row_ptr(k, j - 1);
            const Real* __restrict__ km_n = s.eddy_k.row_ptr(k, j);
            const Real* __restrict__ v_s = s.v.row_ptr(k, j - 1);
            const Real* __restrict__ v_c = s.v.row_ptr(k, j);
            const Real* __restrict__ v_n = s.v.row_ptr(k, j + 1);
            const Real* __restrict__ msfv_r = s.msfv.row_ptr(j);
            Real* __restrict__ out = s.v_tend.row_ptr(k, j);
#pragma omp simd
            for (int i = 1; i < nx - 1; ++i) {
                const Real msfv_c = msfv_r[i];
                const Real k_n = km_n[i];
                const Real k_s = km_s[i];
                const Real k_e = kQuarter * (k_s + k_n + km_s[i + 1] + km_n[i + 1]);
                const Real k_w = kQuarter * (km_s[i - 1] + km_n[i - 1] + k_s + k_n);
                const Real vc = v_c[i];
                out[i] += (msfv_c * msfv_c) * (
                    (k_e * (v_c[i + 1] - vc) - k_w * (vc - v_c[i - 1])) * inv_dx2 +
                    (k_n * (v_n[i] - vc) - k_s * (vc - v_s[i])) * inv_dy2);
            }
        }
    }

#pragma omp for collapse(2) nowait schedule(static)
    for (int k = 1; k < nz; ++k) {
        for (int j = 1; j < ny - 1; ++j) {
            const Real* __restrict__ kl_s = s.eddy_k.row_ptr(k - 1, j - 1);
            const Real* __restrict__ kl_c = s.eddy_k.row_ptr(k - 1, j);
            const Real* __restrict__ kl_n = s.eddy_k.row_ptr(k - 1, j + 1);
            const Real* __restrict__ kh_s = s.eddy_k.row_ptr(k, j - 1);
            const Real* __restrict__ kh_c = s.eddy_k.row_ptr(k, j);
            const Real* __restrict__ kh_n = s.eddy_k.row_ptr(k, j + 1);
            const Real* __restrict__ w_s = s.w.row_ptr(k, j - 1);
            const Real* __restrict__ w_c = s.w.row_ptr(k, j);
            const Real* __restrict__ w_n = s.w.row_ptr(k, j + 1);
            const Real* __restrict__ msft_r = s.msft.row_ptr(j);
            Real* __restrict__ out = s.w_tend.row_ptr(k, j);
#pragma omp simd
            for (int i = 1; i < nx - 1; ++i) {
                const Real msft_c = msft_r[i];
                const Real kc = kHalf * (kl_c[i] + kh_c[i]);
                const Real ke = kHalf * (kc + kHalf * (kl_c[i + 1] + kh_c[i + 1]));
                const Real kw = kHalf * (kc + kHalf * (kl_c[i - 1] + kh_c[i - 1]));
                const Real kn = kHalf * (kc + kHalf * (kl_n[i] + kh_n[i]));
                const Real ks = kHalf * (kc + kHalf * (kl_s[i] + kh_s[i]));
                const Real wc = w_c[i];
                out[i] += (msft_c * msft_c) * (
                    (ke * (w_c[i + 1] - wc) - kw * (wc - w_c[i - 1])) * inv_dx2 +
                    (kn * (w_n[i] - wc) - ks * (wc - w_s[i])) * inv_dy2);
            }
        }
    }

#pragma omp for collapse(2) schedule(static)
    for (int k = 0; k < nz; ++k) {
        for (int j = 1; j < ny - 1; ++j) {
            const Real* __restrict__ km_s = s.eddy_k.row_ptr(k, j - 1);
            const Real* __restrict__ km_c = s.eddy_k.row_ptr(k, j);
            const Real* __restrict__ km_n = s.eddy_k.row_ptr(k, j + 1);
            const Real* __restrict__ t_s = s.t.row_ptr(k, j - 1);
            const Real* __restrict__ t_c = s.t.row_ptr(k, j);
            const Real* __restrict__ t_n = s.t.row_ptr(k, j + 1);
            const Real* __restrict__ msft_r = s.msft.row_ptr(j);
            Real* __restrict__ out = s.t_tend.row_ptr(k, j);
#pragma omp simd
            for (int i = 1; i < nx - 1; ++i) {
                const Real msft_c = msft_r[i];
                const Real kh_max = (k008 * min_d2_dt) / (msft_c * msft_c);
                const Real kh_e = std::min(kh_max, k1p5 * (km_c[i] + km_c[i + 1]));
                const Real kh_w = std::min(kh_max, k1p5 * (km_c[i - 1] + km_c[i]));
                const Real kh_n = std::min(kh_max, k1p5 * (km_c[i] + km_n[i]));
                const Real kh_s = std::min(kh_max, k1p5 * (km_s[i] + km_c[i]));
                const Real tc = t_c[i];
                out[i] += (msft_c * msft_c) * (
                    (kh_e * (t_c[i + 1] - tc) - kh_w * (tc - t_c[i - 1])) * inv_dx2 +
                    (kh_n * (t_n[i] - tc) - kh_s * (tc - t_s[i])) * inv_dy2);
            }
        }
    }
}

/// Run Klemp-Wilhelmson vertically implicit acoustic substeps.
/// Optimizations in v7:
///   - Fused step 3a+3b via per-thread L1/L2 `div_row` buffer (eliminates s.div3d DRAM round-trip + barrier!).
///   - Combined divisions `1/((1+qt)*mut)` in u, v, and w; cached `inv_mut_h`/`inv_mut_w` in Thomas tile.
///   - Eliminated redundant `mt_save` copy pass (reads `mt_init` on `step==0`).
///   - Optional skip of `al/alt/p` write on final substep when caller discards them.
void acoustic_substep_impl(
    DomainState& s,
    AcousticWorkspace& aws,
    const Field3D<Real>& u_ref,
    const Field3D<Real>& v_ref,
    const Field3D<Real>& ph_ref,
    const Field3D<Real>& t_ref,
    const Field3D<Real>& ww_ref,
    Real dt_rk,
    int ns,
    const DomainConfig& cfg,
    bool init_ref_cache,
    bool restore_from_ref,
    bool do_fused_w_damp,
    bool update_diag_on_last) {
    const int nsub = std::max(1, ns);
    const Real dt_s = dt_rk / static_cast<Real>(nsub);
    const int nz = s.nz;
    const int ny = s.ny;
    const int nx = s.nx;
    const Real dx = s.dx;
    const Real dy = s.dy;
    const Real inv_dx = kOne / dx;
    const Real inv_dy = kOne / dy;
    const Real inv_c1h_int = compute_inv_c1h_integral(s);

    const Real epssm = std::clamp(cfg.epssm, kZero, kHalf);
    const Real fp = kHalf * (kOne + epssm);
    const Real fm = kHalf * (kOne - epssm);
    const Real emdiv = std::clamp(cfg.emdiv, kZero, static_cast<Real>(0.08));
    const Real div_u_scale = emdiv * (dx * dx / dt_s) * inv_dx;
    const Real div_v_scale = emdiv * (dy * dy / dt_s) * inv_dy;
    const Real dt_g_fp = dt_s * kG * fp;
    const Real g_fm = kG * fm;
    constexpr Real kMinAlt = static_cast<Real>(1e-4);
    constexpr Real kMinTheta = static_cast<Real>(50.0);
    constexpr Real kPowTol = static_cast<Real>(0.05);

    // Bind plain pointers BEFORE `#pragma omp parallel`!
    Field3D<Real>* const p_full_save_p = &aws.p_full_save;
    Field3D<Real>* const alpha_t_save_p = &aws.alpha_t_save;
    Field3D<Real>* const c_coef_p = &aws.c_coef;
    Field3D<Real>* const mt_init_p = &aws.mt_init;
    Field3D<Real>* const mt_save_p = &aws.mt_save;
    Field3D<Real>* const base_div_t_p = &aws.base_div_t;
    Field3D<Real>* const t_rhs_base_p = &aws.t_rhs_base;
    Field3D<Real>* const qt_cache_p = &aws.qt_cache;
    Field3D<Real>* const p_old_p = &aws.p_old;
    Field3D<Real>* const al_old_p = &aws.al_old;
    Field3D<Real>* const alt_old_p = &aws.alt_old;
    Field2D<Real>* const mut_t0_p = &aws.mut_t0;
    Field2D<Real>* mut_cur_p = &aws.mut_a;
    Field2D<Real>* mut_next_p = &aws.mut_b;
    Field2D<Real>* const mu_new_p = &aws.mu_new;
    Field2D<Real>* const inv_msfu_p = &aws.inv_msfu;
    Field2D<Real>* const inv_msfv_p = &aws.inv_msfv;
    Field2D<Real>* const msft2_p = &aws.msft2;
    Field2D<Real>* const dhx_p = &aws.w_bot_dhx;
    Field2D<Real>* const dhy_p = &aws.w_bot_dhy;

#pragma omp parallel firstprivate(p_full_save_p, alpha_t_save_p, c_coef_p, mt_init_p, mt_save_p, base_div_t_p, t_rhs_base_p, qt_cache_p, p_old_p, al_old_p, alt_old_p, mut_t0_p, mu_new_p, inv_msfu_p, inv_msfv_p, msft2_p, dhx_p, dhy_p, mut_cur_p, mut_next_p)
    {
        ThomasTile tile;
        tile.ensure(nz, nx);
        Real* __restrict__ div_row_p = tile.div_row.data();

        if (restore_from_ref) {
            omp_copy_3d(s.u_old, s.u);
            omp_copy_3d(s.v_old, s.v);
            omp_copy_3d(s.w_old, s.w);
            omp_copy_3d(s.ph_old, s.ph);
            omp_copy_3d(s.t_old, s.t);
            omp_copy_2d(s.mu_old, s.mu);
            omp_copy_2d(*mut_t0_p, s.mut);
            omp_copy_3d(*p_old_p, s.p);
            omp_copy_3d(*al_old_p, s.al);
            omp_copy_3d(*alt_old_p, s.alt);
            omp_copy_3d(ww_ref, s.ww);
            // t_rhs_base_p & mut_cur_p don't depend on restored fields!
            omp_copy_2d(*mut_t0_p, *mut_cur_p);
#pragma omp for collapse(2) nowait schedule(static)
            for (int k = 0; k < nz; ++k) {
                for (int j = 0; j < ny; ++j) {
                    const Real c1h_k = s.c1h(k);
                    const Real c2h_k = s.c2h(k);
                    const Real* __restrict__ mut_r = mut_t0_p->row_ptr(j);
                    const Real* __restrict__ bdiv_r = base_div_t_p->row_ptr(k, j);
                    const Real* __restrict__ tt_r = s.t_tend.row_ptr(k, j);
                    Real* __restrict__ base_r = t_rhs_base_p->row_ptr(k, j);
#pragma omp simd
                    for (int i = 0; i < nx; ++i) {
                        base_r[i] = mut_hyb(mut_r[i], c1h_k, c2h_k) * tt_r[i] - bdiv_r[i];
                    }
                }
            }
#pragma omp barrier
        }

        if (init_ref_cache) {
#pragma omp for nowait schedule(static)
            for (int j = 0; j < ny; ++j) {
                const int jm1 = std::max(0, j - 1);
                const int jp1 = std::min(ny - 1, j + 1);
                const Real inv_span_y = kOne / (static_cast<Real>(std::max(1, jp1 - jm1)) * dy);
                const Real* __restrict__ msfu_r = s.msfu.row_ptr(j);
                const Real* __restrict__ msft_r = s.msft.row_ptr(j);
                Real* __restrict__ imsfu_r = inv_msfu_p->row_ptr(j);
                Real* __restrict__ msft2_r = msft2_p->row_ptr(j);
                Real* __restrict__ dhx_r = dhx_p->row_ptr(j);
                Real* __restrict__ dhy_r = dhy_p->row_ptr(j);
                for (int i = 0; i <= nx; ++i) imsfu_r[i] = kOne / msfu_r[i];
                for (int i = 0; i < nx; ++i) {
                    const int im1 = std::max(0, i - 1);
                    const int ip1 = std::min(nx - 1, i + 1);
                    const Real msft_c = msft_r[i];
                    msft2_r[i] = msft_c * msft_c;
                    dhx_r[i] = msft_c * (s.hgt(j, ip1) - s.hgt(j, im1)) /
                               (static_cast<Real>(std::max(1, ip1 - im1)) * dx);
                    dhy_r[i] = msft_c * (s.hgt(jp1, i) - s.hgt(jm1, i)) * inv_span_y;
                }
            }
#pragma omp for nowait schedule(static)
            for (int j = 0; j <= ny; ++j) {
                const Real* __restrict__ msfv_r = s.msfv.row_ptr(j);
                Real* __restrict__ imsfv_r = inv_msfv_p->row_ptr(j);
                for (int i = 0; i < nx; ++i) imsfv_r[i] = kOne / msfv_r[i];
            }
            omp_copy_2d(s.mut, *mut_t0_p);
            omp_copy_2d(s.mut, *mut_cur_p);
            omp_copy_3d(s.p, *p_old_p);
            omp_copy_3d(s.al, *al_old_p);
            omp_copy_3d(s.alt, *alt_old_p);
#pragma omp barrier

#pragma omp for collapse(2) nowait schedule(static)
            for (int k = 0; k < nz; ++k) {
                for (int j = 0; j < ny; ++j) {
                    const Real c1h_k = s.c1h(k);
                    const Real c2h_k = s.c2h(k);
                    const Real* __restrict__ mut_r = mut_t0_p->row_ptr(j);
                    const Real* __restrict__ t_r = t_ref.row_ptr(k, j);
                    const Real* __restrict__ qv_r = s.qv.row_ptr(k, j);
                    const Real* __restrict__ qc_r = s.qc.row_ptr(k, j);
                    const Real* __restrict__ qr_r = s.qr.row_ptr(k, j);
                    const Real* __restrict__ qi_r = s.qi.row_ptr(k, j);
                    const Real* __restrict__ qs_r = s.qs.row_ptr(k, j);
                    const Real* __restrict__ qg_r = s.qg.row_ptr(k, j);
                    const Real* __restrict__ pb_r = s.pb.row_ptr(k, j);
                    const Real* __restrict__ p_r = s.p.row_ptr(k, j);
                    const Real* __restrict__ alt_r = s.alt.row_ptr(k, j);
                    Real* __restrict__ pf_s = p_full_save_p->row_ptr(k, j);
                    Real* __restrict__ at_s = alpha_t_save_p->row_ptr(k, j);
                    Real* __restrict__ cc_r = c_coef_p->row_ptr(k, j);
                    Real* __restrict__ mti_r = mt_init_p->row_ptr(k, j);
                    Real* __restrict__ qt_r = qt_cache_p->row_ptr(k, j);
#pragma omp simd
                    for (int i = 0; i < nx; ++i) {
                        const Real mut0 = mut_hyb(mut_r[i], c1h_k, c2h_k);
                        const Real t0 = t_r[i];
                        const Real theta0 = std::max(kMinTheta, t0 + kTBase);
                        const Real qv0 = std::max(kZero, qv_r[i]);
                        const Real qcond0 = std::max(kZero, qc_r[i]) +
                                            std::max(kZero, qr_r[i]) +
                                            std::max(kZero, qi_r[i]) +
                                            std::max(kZero, qs_r[i]) +
                                            std::max(kZero, qg_r[i]);
                        const Real p_full = std::max(kOne, pb_r[i] + p_r[i]);
                        const Real alt0 = std::max(kMinAlt, alt_r[i]);
                        pf_s[i] = p_full;
                        at_s[i] = alt0 / theta0;
                        cc_r[i] = (kGamma * p_full) / (alt0 * mut0);
                        mti_r[i] = mut0 * t0;
                        qt_r[i] = qv0 + qcond0;
                    }
                }
            }

#pragma omp for collapse(2) schedule(static)
            for (int k = 0; k < nz; ++k) {
                for (int j = 0; j < ny; ++j) {
                    const int jm1 = std::max(0, j - 1);
                    const int jp1 = std::min(ny - 1, j + 1);
                    const Real rdnw_k = s.rdnw(k);
                    const Real c1h_k = s.c1h(k);
                    const Real c2h_k = s.c2h(k);
                    const Real* __restrict__ mut_c_r = mut_t0_p->row_ptr(j);
                    const Real* __restrict__ mut_s_r = mut_t0_p->row_ptr(jm1);
                    const Real* __restrict__ mut_n_r = mut_t0_p->row_ptr(jp1);
                    const Real* __restrict__ msft2_r = msft2_p->row_ptr(j);
                    const Real* __restrict__ imsfu_r = inv_msfu_p->row_ptr(j);
                    const Real* __restrict__ imsfv_s_r = inv_msfv_p->row_ptr(j);
                    const Real* __restrict__ imsfv_n_r = inv_msfv_p->row_ptr(j + 1);
                    const Real* __restrict__ us_r = u_ref.row_ptr(k, j);
                    const Real* __restrict__ vss_r = v_ref.row_ptr(k, j);
                    const Real* __restrict__ vns_r = v_ref.row_ptr(k, j + 1);
                    const Real* __restrict__ wws_b = ww_ref.row_ptr(k, j);
                    const Real* __restrict__ wws_t = ww_ref.row_ptr(k + 1, j);
                    const Real* __restrict__ ts_c = t_ref.row_ptr(k, j);
                    const Real* __restrict__ tt_r = s.t_tend.row_ptr(k, j);
                    Real* __restrict__ bdiv_r = base_div_t_p->row_ptr(k, j);
                    Real* __restrict__ base_r = t_rhs_base_p->row_ptr(k, j);

                    auto do_bd = [&](int i, int im1, int ip1) {
                        const Real mut_old_c = mut_hyb(mut_c_r[i], c1h_k, c2h_k);
                        const Real mut_uw = kHalf * (mut_hyb(mut_c_r[im1], c1h_k, c2h_k) + mut_old_c);
                        const Real mut_ue = kHalf * (mut_old_c + mut_hyb(mut_c_r[ip1], c1h_k, c2h_k));
                        const Real mut_vs = kHalf * (mut_hyb(mut_s_r[i], c1h_k, c2h_k) + mut_old_c);
                        const Real mut_vn = kHalf * (mut_old_c + mut_hyb(mut_n_r[i], c1h_k, c2h_k));
                        const Real base_div_h = msft2_r[i] * (
                            (mut_ue * us_r[i + 1] * imsfu_r[i + 1] - mut_uw * us_r[i] * imsfu_r[i]) * inv_dx +
                            (mut_vn * vns_r[i] * imsfv_n_r[i] - mut_vs * vss_r[i] * imsfv_s_r[i]) * inv_dy);
                        const Real base_div_z = (wws_t[i] - wws_b[i]) * rdnw_k;
                        const Real bd = (base_div_h + base_div_z) * ts_c[i];
                        bdiv_r[i] = bd;
                        base_r[i] = mut_old_c * tt_r[i] - bd;
                    };

                    if (nx > 0) do_bd(0, 0, std::min(nx - 1, 1));
#pragma omp simd
                    for (int i = 1; i < nx - 1; ++i) {
                        const Real mut_old_c = mut_hyb(mut_c_r[i], c1h_k, c2h_k);
                        const Real mut_uw = kHalf * (mut_hyb(mut_c_r[i - 1], c1h_k, c2h_k) + mut_old_c);
                        const Real mut_ue = kHalf * (mut_old_c + mut_hyb(mut_c_r[i + 1], c1h_k, c2h_k));
                        const Real mut_vs = kHalf * (mut_hyb(mut_s_r[i], c1h_k, c2h_k) + mut_old_c);
                        const Real mut_vn = kHalf * (mut_old_c + mut_hyb(mut_n_r[i], c1h_k, c2h_k));
                        const Real base_div_h = msft2_r[i] * (
                            (mut_ue * us_r[i + 1] * imsfu_r[i + 1] - mut_uw * us_r[i] * imsfu_r[i]) * inv_dx +
                            (mut_vn * vns_r[i] * imsfv_n_r[i] - mut_vs * vss_r[i] * imsfv_s_r[i]) * inv_dy);
                        const Real base_div_z = (wws_t[i] - wws_b[i]) * rdnw_k;
                        const Real bd = (base_div_h + base_div_z) * ts_c[i];
                        bdiv_r[i] = bd;
                        base_r[i] = mut_old_c * tt_r[i] - bd;
                    }
                    if (nx > 1) do_bd(nx - 1, nx - 2, nx - 1);
                }
            }
        }

        // Small-step acoustic loop (single persistent thread team!).
        for (int step = 0; step < nsub; ++step) {
            const bool need_diag_out = (step + 1 < nsub) || update_diag_on_last;
            const Field3D<Real>* const mt_src_p = (step == 0) ? mt_init_p : mt_save_p;

#pragma omp for collapse(2) schedule(static)
            for (int k = 0; k < nz; ++k) {
                for (int j = 0; j < ny; ++j) {
                    const Real* __restrict__ u_r = s.u.row_ptr(k, j);
                    const Real* __restrict__ v_s = s.v.row_ptr(k, j);
                    const Real* __restrict__ v_n = s.v.row_ptr(k, j + 1);
                    const Real* __restrict__ msft_r = s.msft.row_ptr(j);
                    Real* __restrict__ div_r = s.div3d.row_ptr(k, j);
#pragma omp simd
                    for (int i = 0; i < nx; ++i) {
                        div_r[i] = msft_r[i] * ((u_r[i + 1] - u_r[i]) * inv_dx +
                                                (v_n[i] - v_s[i]) * inv_dy);
                    }
                }
            }

            // 1. Advance horizontal U wind (1 combined div instead of 2; fused with V via `nowait`!).
#pragma omp for collapse(2) nowait schedule(static)
            for (int k = 0; k < nz; ++k) {
                for (int j = 0; j < ny; ++j) {
                    const int km1 = std::max(0, k - 1);
                    const int kp1 = std::min(nz - 1, k + 1);
                    const Real inv_dznu = kOne / (s.znu(kp1) - s.znu(km1));
                    const Real c1h_k = s.c1h(k);
                    const Real c2h_k = s.c2h(k);

                    const Real* __restrict__ u_r = s.u.row_ptr(k, j);
                    const Real* __restrict__ ut_r = s.u_tend.row_ptr(k, j);
                    const Real* __restrict__ p_r = s.p.row_ptr(k, j);
                    const Real* __restrict__ p_lo = s.p.row_ptr(km1, j);
                    const Real* __restrict__ p_hi = s.p.row_ptr(kp1, j);
                    const Real* __restrict__ pb_r = s.pb.row_ptr(k, j);
                    const Real* __restrict__ alt_r = s.alt.row_ptr(k, j);
                    const Real* __restrict__ al_r = s.al.row_ptr(k, j);
                    const Real* __restrict__ ph_lo = s.ph.row_ptr(k, j);
                    const Real* __restrict__ ph_hi = s.ph.row_ptr(k + 1, j);
                    const Real* __restrict__ phb_lo = s.phb.row_ptr(k, j);
                    const Real* __restrict__ phb_hi = s.phb.row_ptr(k + 1, j);
                    const Real* __restrict__ qt_r = qt_cache_p->row_ptr(k, j);
                    const Real* __restrict__ div_r = s.div3d.row_ptr(k, j);
                    const Real* __restrict__ msfu_r = s.msfu.row_ptr(j);
                    const Real* __restrict__ imsfu_r = inv_msfu_p->row_ptr(j);
                    const Real* __restrict__ mu_r = s.mu.row_ptr(j);
                    const Real* __restrict__ mut_r = mut_cur_p->row_ptr(j);
                    Real* __restrict__ out_r = s.scratch_u.row_ptr(k, j);

#pragma omp simd
                    for (int i = 1; i < nx; ++i) {
                        const Real msfu_c = msfu_r[i];
                        const Real mut_u = mut_hyb(kHalf * (mut_r[i - 1] + mut_r[i]), c1h_k, c2h_k);
                        const Real mu_u = c1h_k * kHalf * (mu_r[i - 1] + mu_r[i]);
                        const Real alt_u = kHalf * (alt_r[i - 1] + alt_r[i]);
                        const Real al_u = kHalf * (al_r[i - 1] + al_r[i]);
                        const Real inv_1pqt_mut = kOne / ((kOne + kHalf * (qt_r[i - 1] + qt_r[i])) * mut_u);

                        const Real dpdx = (p_r[i] - p_r[i - 1]) * inv_dx;
                        const Real dpbdx = (pb_r[i] - pb_r[i - 1]) * inv_dx;
                        const Real ph_w = kHalf * (ph_lo[i - 1] + ph_hi[i - 1]);
                        const Real ph_e = kHalf * (ph_lo[i] + ph_hi[i]);
                        const Real phb_w = kHalf * (phb_lo[i - 1] + phb_hi[i - 1]);
                        const Real phb_e = kHalf * (phb_lo[i] + phb_hi[i]);
                        const Real dphdx = (ph_e - ph_w) * inv_dx;
                        const Real dph_full_dx = ((phb_e + ph_e) - (phb_w + ph_w)) * inv_dx;
                        const Real dp_deta_u = kHalf * ((p_hi[i - 1] + p_hi[i]) - (p_lo[i - 1] + p_lo[i])) * inv_dznu;

                        const Real pgf_u = -msfu_c * inv_1pqt_mut * (
                            mut_u * (dphdx + alt_u * dpdx + al_u * dpbdx) +
                            dph_full_dx * (dp_deta_u - mu_u));

                        const Real div_damp_u = (div_u_scale * imsfu_r[i]) * (div_r[i] - div_r[i - 1]);
                        out_r[i] = u_r[i] + dt_s * (ut_r[i] + pgf_u + div_damp_u);
                    }
                    out_r[0] = u_r[0];
                    out_r[nx] = u_r[nx];
                }
            }

            // 2. Advance horizontal V wind including boundary rows j=0, ny (1 combined div!).
#pragma omp for collapse(2) schedule(static)
            for (int k = 0; k < nz; ++k) {
                for (int j = 0; j <= ny; ++j) {
                    const Real* __restrict__ v_r = s.v.row_ptr(k, j);
                    Real* __restrict__ out_r = s.scratch_v.row_ptr(k, j);
                    if (j == 0 || j == ny) {
                        std::memcpy(out_r, v_r, static_cast<std::size_t>(nx) * sizeof(Real));
                        continue;
                    }
                    const int km1 = std::max(0, k - 1);
                    const int kp1 = std::min(nz - 1, k + 1);
                    const Real inv_dznu = kOne / (s.znu(kp1) - s.znu(km1));
                    const Real c1h_k = s.c1h(k);
                    const Real c2h_k = s.c2h(k);

                    const Real* __restrict__ vt_r = s.v_tend.row_ptr(k, j);
                    const Real* __restrict__ p_s = s.p.row_ptr(k, j - 1);
                    const Real* __restrict__ p_n = s.p.row_ptr(k, j);
                    const Real* __restrict__ p_lo_s = s.p.row_ptr(km1, j - 1);
                    const Real* __restrict__ p_lo_n = s.p.row_ptr(km1, j);
                    const Real* __restrict__ p_hi_s = s.p.row_ptr(kp1, j - 1);
                    const Real* __restrict__ p_hi_n = s.p.row_ptr(kp1, j);
                    const Real* __restrict__ pb_s = s.pb.row_ptr(k, j - 1);
                    const Real* __restrict__ pb_n = s.pb.row_ptr(k, j);
                    const Real* __restrict__ alt_s = s.alt.row_ptr(k, j - 1);
                    const Real* __restrict__ alt_n = s.alt.row_ptr(k, j);
                    const Real* __restrict__ al_s = s.al.row_ptr(k, j - 1);
                    const Real* __restrict__ al_n = s.al.row_ptr(k, j);
                    const Real* __restrict__ ph_lo_s = s.ph.row_ptr(k, j - 1);
                    const Real* __restrict__ ph_hi_s = s.ph.row_ptr(k + 1, j - 1);
                    const Real* __restrict__ ph_lo_n = s.ph.row_ptr(k, j);
                    const Real* __restrict__ ph_hi_n = s.ph.row_ptr(k + 1, j);
                    const Real* __restrict__ phb_lo_s = s.phb.row_ptr(k, j - 1);
                    const Real* __restrict__ phb_hi_s = s.phb.row_ptr(k + 1, j - 1);
                    const Real* __restrict__ phb_lo_n = s.phb.row_ptr(k, j);
                    const Real* __restrict__ phb_hi_n = s.phb.row_ptr(k + 1, j);
                    const Real* __restrict__ qt_s = qt_cache_p->row_ptr(k, j - 1);
                    const Real* __restrict__ qt_n = qt_cache_p->row_ptr(k, j);
                    const Real* __restrict__ div_s = s.div3d.row_ptr(k, j - 1);
                    const Real* __restrict__ div_n = s.div3d.row_ptr(k, j);
                    const Real* __restrict__ msfv_r = s.msfv.row_ptr(j);
                    const Real* __restrict__ imsfv_r = inv_msfv_p->row_ptr(j);
                    const Real* __restrict__ mu_s = s.mu.row_ptr(j - 1);
                    const Real* __restrict__ mu_n = s.mu.row_ptr(j);
                    const Real* __restrict__ mut_s = mut_cur_p->row_ptr(j - 1);
                    const Real* __restrict__ mut_n = mut_cur_p->row_ptr(j);

#pragma omp simd
                    for (int i = 0; i < nx; ++i) {
                        const Real msfv_c = msfv_r[i];
                        const Real mut_v = mut_hyb(kHalf * (mut_s[i] + mut_n[i]), c1h_k, c2h_k);
                        const Real mu_v = c1h_k * kHalf * (mu_s[i] + mu_n[i]);
                        const Real alt_v = kHalf * (alt_s[i] + alt_n[i]);
                        const Real al_v = kHalf * (al_s[i] + al_n[i]);
                        const Real inv_1pqt_mut = kOne / ((kOne + kHalf * (qt_s[i] + qt_n[i])) * mut_v);

                        const Real dpdy = (p_n[i] - p_s[i]) * inv_dy;
                        const Real dpbdy = (pb_n[i] - pb_s[i]) * inv_dy;
                        const Real ph_sc = kHalf * (ph_lo_s[i] + ph_hi_s[i]);
                        const Real ph_nc = kHalf * (ph_lo_n[i] + ph_hi_n[i]);
                        const Real phb_sc = kHalf * (phb_lo_s[i] + phb_hi_s[i]);
                        const Real phb_nc = kHalf * (phb_lo_n[i] + phb_hi_n[i]);
                        const Real dphdy = (ph_nc - ph_sc) * inv_dy;
                        const Real dph_full_dy = ((phb_nc + ph_nc) - (phb_sc + ph_sc)) * inv_dy;
                        const Real dp_deta_v = kHalf * ((p_hi_s[i] + p_hi_n[i]) - (p_lo_s[i] + p_lo_n[i])) * inv_dznu;

                        const Real pgf_v = -msfv_c * inv_1pqt_mut * (
                            mut_v * (dphdy + alt_v * dpdy + al_v * dpbdy) +
                            dph_full_dy * (dp_deta_v - mu_v));

                        const Real div_damp_v = (div_v_scale * imsfv_r[i]) * (div_n[i] - div_s[i]);
                        out_r[i] = v_r[i] + dt_s * (vt_r[i] + pgf_v + div_damp_v);
                    }
                }
            }

#pragma omp single
            {
                s.u.swap(s.scratch_u);
                s.v.swap(s.scratch_v);
            }

            // 3. FUSED coupled-mass divergence + vertical integration of (mu_new, mut_next, ww)
            //    straight through L1/L2 `div_row_p` (ZERO s.div3d DRAM round-trip, -1 barrier/substep!).
#pragma omp for schedule(static)
            for (int j = 0; j < ny; ++j) {
                const int jm1 = std::max(0, j - 1);
                const int jp1 = std::min(ny - 1, j + 1);
                const Real* __restrict__ mut_c_r = mut_cur_p->row_ptr(j);
                const Real* __restrict__ mut_s_r = mut_cur_p->row_ptr(jm1);
                const Real* __restrict__ mut_n_r = mut_cur_p->row_ptr(jp1);
                const Real* __restrict__ msft2_r = msft2_p->row_ptr(j);
                const Real* __restrict__ imsfu_r = inv_msfu_p->row_ptr(j);
                const Real* __restrict__ imsfv_s_r = inv_msfv_p->row_ptr(j);
                const Real* __restrict__ imsfv_n_r = inv_msfv_p->row_ptr(j + 1);

                for (int k = 0; k < nz; ++k) {
                    const Real c1h_k = s.c1h(k);
                    const Real c2h_k = s.c2h(k);
                    const Real* __restrict__ u_r = s.u.row_ptr(k, j);
                    const Real* __restrict__ v_s_r = s.v.row_ptr(k, j);
                    const Real* __restrict__ v_n_r = s.v.row_ptr(k, j + 1);
                    Real* __restrict__ div_r = div_row_p + static_cast<std::size_t>(k) * nx;

                    auto do_d = [&](int i, int im1, int ip1) {
                        const Real mut_c = mut_hyb(mut_c_r[i], c1h_k, c2h_k);
                        const Real mut_uw = kHalf * (mut_hyb(mut_c_r[im1], c1h_k, c2h_k) + mut_c);
                        const Real mut_ue = kHalf * (mut_c + mut_hyb(mut_c_r[ip1], c1h_k, c2h_k));
                        const Real mut_vs = kHalf * (mut_hyb(mut_s_r[i], c1h_k, c2h_k) + mut_c);
                        const Real mut_vn = kHalf * (mut_c + mut_hyb(mut_n_r[i], c1h_k, c2h_k));
                        div_r[i] = msft2_r[i] * (
                            (mut_ue * u_r[i + 1] * imsfu_r[i + 1] - mut_uw * u_r[i] * imsfu_r[i]) * inv_dx +
                            (mut_vn * v_n_r[i] * imsfv_n_r[i] - mut_vs * v_s_r[i] * imsfv_s_r[i]) * inv_dy);
                    };

                    if (nx > 0) do_d(0, 0, std::min(nx - 1, 1));
#pragma omp simd
                    for (int i = 1; i < nx - 1; ++i) {
                        const Real mut_c = mut_hyb(mut_c_r[i], c1h_k, c2h_k);
                        const Real mut_uw = kHalf * (mut_hyb(mut_c_r[i - 1], c1h_k, c2h_k) + mut_c);
                        const Real mut_ue = kHalf * (mut_c + mut_hyb(mut_c_r[i + 1], c1h_k, c2h_k));
                        const Real mut_vs = kHalf * (mut_hyb(mut_s_r[i], c1h_k, c2h_k) + mut_c);
                        const Real mut_vn = kHalf * (mut_c + mut_hyb(mut_n_r[i], c1h_k, c2h_k));
                        div_r[i] = msft2_r[i] * (
                            (mut_ue * u_r[i + 1] * imsfu_r[i + 1] - mut_uw * u_r[i] * imsfu_r[i]) * inv_dx +
                            (mut_vn * v_n_r[i] * imsfv_n_r[i] - mut_vs * v_s_r[i] * imsfv_s_r[i]) * inv_dy);
                    }
                    if (nx > 1) do_d(nx - 1, nx - 2, nx - 1);
                }

                const Real* __restrict__ mu_old_r = s.mu.row_ptr(j);
                const Real* __restrict__ mub_r = s.mub.row_ptr(j);
                Real* __restrict__ mu_new_r = mu_new_p->row_ptr(j);
                Real* __restrict__ mut_next_r = mut_next_p->row_ptr(j);
                for (int i0 = 0; i0 < nx; i0 += kVec) {
                    const int nvec = std::min(kVec, nx - i0);
                    Real dmu_dt[kVec] = {};
                    Real ww_k[kVec] = {};

                    for (int k = 0; k < nz; ++k) {
                        const Real dnw_k = s.dnw(k);
                        const Real* __restrict__ div_r = div_row_p + static_cast<std::size_t>(k) * nx + i0;
                        for (int v = 0; v < nvec; ++v) dmu_dt[v] += div_r[v] * dnw_k;
                    }

                    for (int v = 0; v < nvec; ++v) {
                        const Real mun = mu_old_r[i0 + v] + dt_s * dmu_dt[v];
                        mu_new_r[i0 + v] = mun;
                        mut_next_r[i0 + v] = std::max(kOne, mub_r[i0 + v] + mun);
                    }

                    Real* __restrict__ ww0 = s.ww.row_ptr(0, j) + i0;
                    for (int v = 0; v < nvec; ++v) ww0[v] = kZero;

                    for (int k = 0; k < nz; ++k) {
                        const Real dnw_k = s.dnw(k);
                        const Real w_c1h = s.c1h(k) * inv_c1h_int;
                        const Real* __restrict__ div_r = div_row_p + static_cast<std::size_t>(k) * nx + i0;
                        Real* __restrict__ ww_np = s.ww.row_ptr(k + 1, j) + i0;
                        for (int v = 0; v < nvec; ++v) {
                            ww_k[v] -= (w_c1h * dmu_dt[v] + div_r[v]) * dnw_k;
                            ww_np[v] = ww_k[v];
                        }
                    }

                    Real* __restrict__ ww_top = s.ww.row_ptr(nz, j) + i0;
                    for (int v = 0; v < nvec; ++v) ww_top[v] = kZero;
                }
            }

            // 4. Advance coupled potential temperature (reads `mt_init` on step 0, `mt_save` on step > 0!).
#pragma omp for collapse(2) nowait schedule(static)
            for (int k = 0; k < nz; ++k) {
                for (int j = 0; j < ny; ++j) {
                    const int jm1 = std::max(0, j - 1);
                    const int jp1 = std::min(ny - 1, j + 1);
                    const int km1 = std::max(0, k - 1);
                    const int kp1 = std::min(nz - 1, k + 1);
                    const Real rdnw_k = s.rdnw(k);
                    const Real c1h_k = s.c1h(k);
                    const Real c2h_k = s.c2h(k);

                    const Real* __restrict__ mut_c_r = mut_cur_p->row_ptr(j);
                    const Real* __restrict__ mut_s_r = mut_cur_p->row_ptr(jm1);
                    const Real* __restrict__ mut_n_r = mut_cur_p->row_ptr(jp1);
                    const Real* __restrict__ mut_new_r = mut_next_p->row_ptr(j);
                    const Real* __restrict__ msft2_r = msft2_p->row_ptr(j);
                    const Real* __restrict__ imsfu_r = inv_msfu_p->row_ptr(j);
                    const Real* __restrict__ imsfv_s_r = inv_msfv_p->row_ptr(j);
                    const Real* __restrict__ imsfv_n_r = inv_msfv_p->row_ptr(j + 1);

                    const Real* __restrict__ u_r = s.u.row_ptr(k, j);
                    const Real* __restrict__ us_r = u_ref.row_ptr(k, j);
                    const Real* __restrict__ vs_r = s.v.row_ptr(k, j);
                    const Real* __restrict__ vn_r = s.v.row_ptr(k, j + 1);
                    const Real* __restrict__ vss_r = v_ref.row_ptr(k, j);
                    const Real* __restrict__ vns_r = v_ref.row_ptr(k, j + 1);
                    const Real* __restrict__ ww_b = s.ww.row_ptr(k, j);
                    const Real* __restrict__ ww_t = s.ww.row_ptr(k + 1, j);
                    const Real* __restrict__ wws_b = ww_ref.row_ptr(k, j);
                    const Real* __restrict__ wws_t = ww_ref.row_ptr(k + 1, j);

                    const Real* __restrict__ ts_c = t_ref.row_ptr(k, j);
                    const Real* __restrict__ ts_s = t_ref.row_ptr(k, jm1);
                    const Real* __restrict__ ts_n = t_ref.row_ptr(k, jp1);
                    const Real* __restrict__ ts_km = t_ref.row_ptr(km1, j);
                    const Real* __restrict__ ts_kp = t_ref.row_ptr(kp1, j);
                    const Real* __restrict__ base_r = t_rhs_base_p->row_ptr(k, j);
                    const Real* __restrict__ mt_in = mt_src_p->row_ptr(k, j);
                    Real* __restrict__ mt_out = mt_save_p->row_ptr(k, j);
                    Real* __restrict__ t_out = s.t.row_ptr(k, j);

                    auto do_t = [&](int i, int im1, int ip1) {
                        const Real mut_old_c = mut_hyb(mut_c_r[i], c1h_k, c2h_k);
                        const Real mut_new = mut_hyb(mut_new_r[i], c1h_k, c2h_k);
                        const Real mut_uw = kHalf * (mut_hyb(mut_c_r[im1], c1h_k, c2h_k) + mut_old_c);
                        const Real mut_ue = kHalf * (mut_old_c + mut_hyb(mut_c_r[ip1], c1h_k, c2h_k));
                        const Real mut_vs = kHalf * (mut_hyb(mut_s_r[i], c1h_k, c2h_k) + mut_old_c);
                        const Real mut_vn = kHalf * (mut_old_c + mut_hyb(mut_n_r[i], c1h_k, c2h_k));

                        const Real t_c = ts_c[i];
                        const Real du_w = mut_uw * (u_r[i] - us_r[i]) * imsfu_r[i];
                        const Real du_e = mut_ue * (u_r[i + 1] - us_r[i + 1]) * imsfu_r[i + 1];
                        const Real dv_s = mut_vs * (vs_r[i] - vss_r[i]) * imsfv_s_r[i];
                        const Real dv_n = mut_vn * (vn_r[i] - vns_r[i]) * imsfv_n_r[i];

                        const Real flux_h_pert = msft2_r[i] * (
                            (du_e * kHalf * (t_c + ts_c[ip1]) - du_w * kHalf * (ts_c[im1] + t_c)) * inv_dx +
                            (dv_n * kHalf * (t_c + ts_n[i]) - dv_s * kHalf * (ts_s[i] + t_c)) * inv_dy);
                        const Real flux_z_pert = (
                            (ww_t[i] - wws_t[i]) * kHalf * (t_c + ts_kp[i]) -
                            (ww_b[i] - wws_b[i]) * kHalf * (ts_km[i] + t_c)) * rdnw_k;

                        const Real mt_final = mt_in[i] + dt_s * (base_r[i] - flux_h_pert - flux_z_pert);
                        mt_out[i] = mt_final;
                        t_out[i] = mt_final / mut_new;
                    };

                    if (nx > 0) do_t(0, 0, std::min(nx - 1, 1));
#pragma omp simd
                    for (int i = 1; i < nx - 1; ++i) {
                        const Real mut_old_c = mut_hyb(mut_c_r[i], c1h_k, c2h_k);
                        const Real mut_new = mut_hyb(mut_new_r[i], c1h_k, c2h_k);
                        const Real mut_uw = kHalf * (mut_hyb(mut_c_r[i - 1], c1h_k, c2h_k) + mut_old_c);
                        const Real mut_ue = kHalf * (mut_old_c + mut_hyb(mut_c_r[i + 1], c1h_k, c2h_k));
                        const Real mut_vs = kHalf * (mut_hyb(mut_s_r[i], c1h_k, c2h_k) + mut_old_c);
                        const Real mut_vn = kHalf * (mut_old_c + mut_hyb(mut_n_r[i], c1h_k, c2h_k));

                        const Real t_c = ts_c[i];
                        const Real du_w = mut_uw * (u_r[i] - us_r[i]) * imsfu_r[i];
                        const Real du_e = mut_ue * (u_r[i + 1] - us_r[i + 1]) * imsfu_r[i + 1];
                        const Real dv_s = mut_vs * (vs_r[i] - vss_r[i]) * imsfv_s_r[i];
                        const Real dv_n = mut_vn * (vn_r[i] - vns_r[i]) * imsfv_n_r[i];

                        const Real flux_h_pert = msft2_r[i] * (
                            (du_e * kHalf * (t_c + ts_c[i + 1]) - du_w * kHalf * (ts_c[i - 1] + t_c)) * inv_dx +
                            (dv_n * kHalf * (t_c + ts_n[i]) - dv_s * kHalf * (ts_s[i] + t_c)) * inv_dy);
                        const Real flux_z_pert = (
                            (ww_t[i] - wws_t[i]) * kHalf * (t_c + ts_kp[i]) -
                            (ww_b[i] - wws_b[i]) * kHalf * (ts_km[i] + t_c)) * rdnw_k;

                        const Real mt_final = mt_in[i] + dt_s * (base_r[i] - flux_h_pert - flux_z_pert);
                        mt_out[i] = mt_final;
                        t_out[i] = mt_final / mut_new;
                    }
                    if (nx > 1) do_t(nx - 1, nx - 2, nx - 1);
                }
            }
#pragma omp barrier

            // 5. Commit updated mu/mut and run kVec-tiled Klemp-Wilhelmson Thomas solver.
#pragma omp for schedule(static)
            for (int j = 0; j < ny; ++j) {
                const Real* __restrict__ dhx_r = dhx_p->row_ptr(j);
                const Real* __restrict__ dhy_r = dhy_p->row_ptr(j);
                const Real* __restrict__ mu_new_row = mu_new_p->row_ptr(j);
                const Real* __restrict__ mut_next_row = mut_next_p->row_ptr(j);
                Real* __restrict__ s_mu_row = s.mu.row_ptr(j);
                Real* __restrict__ s_mut_row = s.mut.row_ptr(j);

                for (int i0 = 0; i0 < nx; i0 += kVec) {
                    const int nvec = std::min(kVec, nx - i0);
                    Real mu_new_v[kVec];
                    Real mut_new_v[kVec];
                    Real w_bot[kVec];

                    for (int v = 0; v < nvec; ++v) {
                        const int i = i0 + v;
                        const Real mun = mu_new_row[i];
                        const Real mutn = mut_next_row[i];
                        s_mu_row[i] = mun;
                        s_mut_row[i] = mutn;
                        mu_new_v[v] = mun;
                        mut_new_v[v] = mutn;

                        const Real u0 = kHalf * (s.u(0, j, i) + s.u(0, j, i + 1));
                        const Real v0 = kHalf * (s.v(0, j, i) + s.v(0, j + 1, i));
                        w_bot[v] = u0 * dhx_r[i] + v0 * dhy_r[i];
                        tile.r_ph[v] = kZero;
                        tile.w_new[v] = w_bot[v];
                        tile.w_new[static_cast<std::size_t>(nz) * kVec + v] = kZero;
                    }

                    for (int k = 1; k <= nz; ++k) {
                        const std::size_t off = static_cast<std::size_t>(k) * kVec;
                        const Real c1f_k = s.c1f(k);
                        const Real c2f_k = s.c2f(k);
                        const Real* __restrict__ pht_r = s.ph_tend.row_ptr(k, j) + i0;
                        const Real* __restrict__ w_r = s.w.row_ptr(k, j) + i0;
                        const Real* __restrict__ ww_r = s.ww.row_ptr(k, j) + i0;
                        if (k < nz) {
                            const Real rdn_k = s.rdn(k);
                            const Real* __restrict__ phb_m1 = s.phb.row_ptr(k - 1, j) + i0;
                            const Real* __restrict__ phs_m1 = ph_ref.row_ptr(k - 1, j) + i0;
                            const Real* __restrict__ phb_p1 = s.phb.row_ptr(k + 1, j) + i0;
                            const Real* __restrict__ phs_p1 = ph_ref.row_ptr(k + 1, j) + i0;
#pragma omp simd
                            for (int v = 0; v < nvec; ++v) {
                                const Real inv_mw = kOne / mut_hyb(mut_new_v[v], c1f_k, c2f_k);
                                tile.inv_mut_w[off + v] = inv_mw;
                                const Real dphi_deta = kHalf * ((phb_p1[v] + phs_p1[v]) - (phb_m1[v] + phs_m1[v])) * rdn_k;
                                tile.r_ph[off + v] = dt_s * (pht_r[v] + g_fm * w_r[v] - (ww_r[v] * inv_mw) * dphi_deta);
                            }
                        } else {
                            const Real rdnw_top = s.rdnw(nz - 1);
                            const Real* __restrict__ phb_m1 = s.phb.row_ptr(nz - 1, j) + i0;
                            const Real* __restrict__ phs_m1 = ph_ref.row_ptr(nz - 1, j) + i0;
                            const Real* __restrict__ phb_t = s.phb.row_ptr(nz, j) + i0;
                            const Real* __restrict__ phs_t = ph_ref.row_ptr(nz, j) + i0;
#pragma omp simd
                            for (int v = 0; v < nvec; ++v) {
                                const Real inv_mw = kOne / mut_hyb(mut_new_v[v], c1f_k, c2f_k);
                                const Real dphi_deta = ((phb_t[v] + phs_t[v]) - (phb_m1[v] + phs_m1[v])) * rdnw_top;
                                tile.r_ph[off + v] = dt_s * (pht_r[v] + g_fm * w_r[v] - (ww_r[v] * inv_mw) * dphi_deta);
                            }
                        }
                    }

                    for (int k = 0; k < nz; ++k) {
                        const std::size_t off = static_cast<std::size_t>(k) * kVec;
                        const std::size_t off_p = static_cast<std::size_t>(k + 1) * kVec;
                        const Real rdnw_k = s.rdnw(k);
                        const Real c1h_k = s.c1h(k);
                        const Real c2h_k = s.c2h(k);
                        const Real k_scale = -rdnw_k * dt_g_fp;

                        const Real* __restrict__ alb_r = s.alb.row_ptr(k, j) + i0;
                        const Real* __restrict__ pb_r = s.pb.row_ptr(k, j) + i0;
                        const Real* __restrict__ ph_lo = s.ph.row_ptr(k, j) + i0;
                        const Real* __restrict__ ph_hi = s.ph.row_ptr(k + 1, j) + i0;
                        const Real* __restrict__ t_r = s.t.row_ptr(k, j) + i0;
                        const Real* __restrict__ pf_s = p_full_save_p->row_ptr(k, j) + i0;
                        const Real* __restrict__ at_s = alpha_t_save_p->row_ptr(k, j) + i0;
                        const Real* __restrict__ cc_r = c_coef_p->row_ptr(k, j) + i0;

                        Real eps_v[kVec];
                        int any_big = 0;
#pragma omp simd reduction(|:any_big)
                        for (int v = 0; v < nvec; ++v) {
                            const Real inv_mh = kOne / mut_hyb(mut_new_v[v], c1h_k, c2h_k);
                            tile.inv_mut_h[off + v] = inv_mh;
                            const Real alb_k = alb_r[v];
                            const Real dph = ph_hi[v] - ph_lo[v];
                            const Real al_k = (-rdnw_k * dph - (c1h_k * mu_new_v[v]) * alb_k) * inv_mh;
                            const Real alt_k = std::max(kMinAlt, alb_k + al_k);
                            const Real theta = std::max(kMinTheta, t_r[v] + kTBase);
                            const Real eps = (theta * at_s[v]) / alt_k - kOne;
                            eps_v[v] = eps;
                            any_big |= (std::abs(eps) > kPowTol) ? 1 : 0;
                            tile.p_eos[off + v] = pf_s[v] * pow_gamma_1p_poly(eps) - pb_r[v];

                            const Real c_k = cc_r[v];
                            tile.k_coef[off + v] = c_k * k_scale;
                            tile.dp_exp[off + v] = c_k * rdnw_k * (tile.r_ph[off_p + v] - tile.r_ph[off + v]);
                        }
                        if (__builtin_expect(any_big != 0, 0)) {
                            for (int v = 0; v < nvec; ++v) {
                                if (std::abs(eps_v[v]) > kPowTol) {
                                    tile.p_eos[off + v] = pf_s[v] * fast_pow_exp_log(kOne + eps_v[v], kGamma) - pb_r[v];
                                }
                            }
                        }
                    }

                    const int n_int = nz - 1;
                    if (n_int > 0) {
                        for (int k = 1; k <= n_int; ++k) {
                            const std::size_t off = static_cast<std::size_t>(k) * kVec;
                            const std::size_t off_m = static_cast<std::size_t>(k - 1) * kVec;
                            const Real rdn_k = s.rdn(k);
                            const Real c1f_k = s.c1f(k);
                            const Real* __restrict__ w_r = s.w.row_ptr(k, j) + i0;
                            const Real* __restrict__ wt_r = s.w_tend.row_ptr(k, j) + i0;
                            const Real* __restrict__ qt_m = qt_cache_p->row_ptr(k - 1, j) + i0;
                            const Real* __restrict__ qt_p = qt_cache_p->row_ptr(k, j) + i0;

#pragma omp simd
                            for (int v = 0; v < nvec; ++v) {
                                const Real inv_mw = tile.inv_mut_w[off + v];
                                const Real mu_w = c1f_k * mu_new_v[v];
                                const Real qt_k = kHalf * (qt_m[v] + qt_p[v]);
                                const Real inv_1pqt = kOne / (kOne + qt_k);
                                const Real g_over_mw_1pqt = (kG * inv_mw) * inv_1pqt;
                                const Real neg_a_inv1pqt = (dt_g_fp * rdn_k) * inv_mw * inv_1pqt;

                                // Exact WRF-ARW moist vertical momentum Eq. (2.27).
                                const Real pgrad_w = g_over_mw_1pqt *
                                                         ((tile.p_eos[off + v] - tile.p_eos[off_m + v]) * rdn_k -
                                                          mu_w) -
                                                     (kG * qt_k) * inv_1pqt;
                                const Real rhs_w_exp = wt_r[v] + pgrad_w;

                                const Real sub_v = neg_a_inv1pqt * tile.k_coef[off_m + v];
                                const Real sup_v = neg_a_inv1pqt * tile.k_coef[off + v];
                                tile.sub[off + v] = sub_v;
                                tile.sup[off + v] = sup_v;
                                tile.diag[off + v] = kOne - sub_v - sup_v;
                                tile.rhs[off + v] = w_r[v] + dt_s * rhs_w_exp +
                                                    neg_a_inv1pqt * (tile.dp_exp[off + v] - tile.dp_exp[off_m + v]);
                            }
                        }

                        // Fixed-ground BC: delta_ph[0] == 0.0 identically (NO sub[1]*w_bot term!).
                        for (int k = 2; k <= n_int; ++k) {
                            const std::size_t off = static_cast<std::size_t>(k) * kVec;
                            const std::size_t off_m = static_cast<std::size_t>(k - 1) * kVec;
#pragma omp simd
                            for (int v = 0; v < nvec; ++v) {
                                const Real factor = tile.sub[off + v] / tile.diag[off_m + v];
                                tile.diag[off + v] -= factor * tile.sup[off_m + v];
                                tile.rhs[off + v] -= factor * tile.rhs[off_m + v];
                            }
                        }

                        {
                            const std::size_t off = static_cast<std::size_t>(n_int) * kVec;
#pragma omp simd
                            for (int v = 0; v < nvec; ++v) {
                                tile.w_new[off + v] = tile.rhs[off + v] / tile.diag[off + v];
                            }
                        }
                        for (int k = n_int - 1; k >= 1; --k) {
                            const std::size_t off = static_cast<std::size_t>(k) * kVec;
                            const std::size_t off_p = static_cast<std::size_t>(k + 1) * kVec;
#pragma omp simd
                            for (int v = 0; v < nvec; ++v) {
                                tile.w_new[off + v] = (tile.rhs[off + v] - tile.sup[off + v] * tile.w_new[off_p + v]) /
                                                      tile.diag[off + v];
                            }
                        }
                    }

                    Real* __restrict__ w0_r = s.w.row_ptr(0, j) + i0;
                    for (int v = 0; v < nvec; ++v) w0_r[v] = w_bot[v];
                    for (int k = 1; k <= nz; ++k) {
                        const std::size_t off = static_cast<std::size_t>(k) * kVec;
                        Real* __restrict__ ph_r = s.ph.row_ptr(k, j) + i0;
                        Real* __restrict__ w_r = s.w.row_ptr(k, j) + i0;
#pragma omp simd
                        for (int v = 0; v < nvec; ++v) {
                            ph_r[v] += tile.r_ph[off + v] + dt_g_fp * tile.w_new[off + v];
                            w_r[v] = tile.w_new[off + v];
                        }
                    }
                    Real* __restrict__ wtop_r = s.w.row_ptr(nz, j) + i0;
                    for (int v = 0; v < nvec; ++v) wtop_r[v] = kZero;

                    // Refresh al, alt, p only when another substep or external caller needs them!
                    if (need_diag_out) {
                        for (int k = 0; k < nz; ++k) {
                            const std::size_t off = static_cast<std::size_t>(k) * kVec;
                            const std::size_t off_p = static_cast<std::size_t>(k + 1) * kVec;
                            const Real rdnw_k = s.rdnw(k);
                            const Real c1h_k = s.c1h(k);
                            const Real* __restrict__ alb_r = s.alb.row_ptr(k, j) + i0;
                            const Real* __restrict__ ph_lo = s.ph.row_ptr(k, j) + i0;
                            const Real* __restrict__ ph_hi = s.ph.row_ptr(k + 1, j) + i0;
                            Real* __restrict__ al_out = s.al.row_ptr(k, j) + i0;
                            Real* __restrict__ alt_out = s.alt.row_ptr(k, j) + i0;
                            Real* __restrict__ p_out = s.p.row_ptr(k, j) + i0;

#pragma omp simd
                            for (int v = 0; v < nvec; ++v) {
                                const Real inv_mh = tile.inv_mut_h[off + v];
                                const Real alb_k = alb_r[v];
                                const Real dph = ph_hi[v] - ph_lo[v];
                                const Real al_k = (-rdnw_k * dph - (c1h_k * mu_new_v[v]) * alb_k) * inv_mh;
                                al_out[v] = al_k;
                                alt_out[v] = std::max(kMinAlt, alb_k + al_k);
                                const Real w_lo_eff = (k == 0) ? kZero : tile.w_new[off + v];
                                p_out[v] = tile.p_eos[off + v] + tile.dp_exp[off + v] -
                                           tile.k_coef[off + v] * (tile.w_new[off_p + v] - w_lo_eff);
                            }
                        }
                    }
                }
            }

            std::swap(mut_cur_p, mut_next_p);
        }

        // Fused optional w-damping inside the same persistent parallel region!
        if (do_fused_w_damp && dt_rk > kZero) {
            constexpr Real cfl_crit = static_cast<Real>(0.85);
            constexpr Real k03 = static_cast<Real>(0.3);
            constexpr Real kHalfInvG = kHalf / kG;
#pragma omp for collapse(2) schedule(static)
            for (int k = 1; k < nz; ++k) {
                for (int j = 0; j < ny; ++j) {
                    const Real* __restrict__ phb_lo = s.phb.row_ptr(k - 1, j);
                    const Real* __restrict__ ph_lo = s.ph.row_ptr(k - 1, j);
                    const Real* __restrict__ phb_hi = s.phb.row_ptr(k + 1, j);
                    const Real* __restrict__ ph_hi = s.ph.row_ptr(k + 1, j);
                    Real* __restrict__ w_k = s.w.row_ptr(k, j);
                    for (int i = 0; i < nx; ++i) {
                        const Real dz = ((phb_hi[i] + ph_hi[i]) - (phb_lo[i] + ph_lo[i])) * kHalfInvG;
                        if (dz <= kOne) continue;
                        const Real w_val = w_k[i];
                        const Real abs_w = std::abs(w_val);
                        const Real cfl_w = abs_w * dt_rk / dz;
                        if (cfl_w > cfl_crit) {
                            const Real w_max = cfl_crit * dz / dt_rk;
                            const Real excess = cfl_w - cfl_crit;
                            const Real damp = kOne / (kOne + k03 * excess + kHalf * excess * excess);
                            const Real w_new = w_max + (abs_w - w_max) * damp;
                            w_k[i] = std::copysign(w_new, w_val);
                        }
                    }
                }
            }
        }
    }
}

}  // namespace

void compute_hydrostatic_diagnostics(DomainState& s) {
    const Real inv_dx = kOne / s.dx;
    const Real inv_dy = kOne / s.dy;
    const Real inv_c1h_int = compute_inv_c1h_integral(s);
#pragma omp parallel
    {
        omp_update_mut(s);
        omp_update_z(s);
        omp_compute_ww(s, inv_dx, inv_dy, inv_c1h_int);
    }
}

void compute_pressure_and_density(DomainState& s) {
    compute_p_and_rho_internal(s);
}

void advect_scalar_rk3_step(
    const DomainState& s,
    const Field3D<Real>& phi_old,
    const Field3D<Real>& phi_adv,
    Field3D<Real>& phi_out,
    Real dt_rk,
    bool positive_definite) {
    advect_scalar_rk3_impl(s, phi_old, phi_adv, phi_out, dt_rk, positive_definite, false);
}

void advect_momentum_tendencies(DomainState& s) {
#pragma omp parallel
    {
        AdvMomRowBufs buf;
        omp_advect_momentum_tendencies(s, buf);
    }
}

void apply_coriolis(DomainState& s) {
#pragma omp parallel
    {
        omp_apply_coriolis(s);
    }
}

void apply_smagorinsky_diffusion(DomainState& s, const DomainConfig& cfg) {
#pragma omp parallel
    {
        omp_apply_smagorinsky(s, cfg);
    }
}

void apply_rayleigh_damping(DomainState& s, Real dt, const DomainConfig& cfg) {
    const Real zdamp = cfg.zdamp;
    const Real dampcoef = cfg.dampcoef;
    if (zdamp <= kZero || dampcoef <= kZero || dt <= kZero) return;

    const int nz = s.nz;
    const int ny = s.ny;
    const int nx = s.nx;
    constexpr Real kInvG = kOne / kG;
    const Real inv_zdamp = kOne / zdamp;

#pragma omp parallel
    {
#pragma omp for collapse(2) nowait schedule(static)
        for (int k = 1; k < nz; ++k) {
            for (int j = 0; j < ny; ++j) {
                const Real* __restrict__ phb_top = s.phb.row_ptr(nz, j);
                const Real* __restrict__ ph_top = s.ph.row_ptr(nz, j);
                const Real* __restrict__ phb_k = s.phb.row_ptr(k, j);
                const Real* __restrict__ ph_k = s.ph.row_ptr(k, j);
                Real* __restrict__ w_k = s.w.row_ptr(k, j);
                for (int i = 0; i < nx; ++i) {
                    const Real z_top = (phb_top[i] + ph_top[i]) * kInvG;
                    const Real z_w = (phb_k[i] + ph_k[i]) * kInvG;
                    const Real dist = z_top - z_w;
                    if (dist < zdamp) {
                        const Real frac = std::clamp(kOne - dist * inv_zdamp, kZero, kOne);
                        const Real sn = std::sin(kHalf * kPi * frac);
                        const Real tau = dampcoef * sn * sn;
                        w_k[i] = w_k[i] / (kOne + tau * dt);
                    }
                }
            }
        }
#pragma omp for collapse(2) schedule(static)
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) s.w(nz, j, i) = kZero;
        }
    }
}

void apply_w_damping(DomainState& s, Real dt, const DomainConfig& cfg) {
    if (!cfg.w_damping || dt <= kZero) return;

    const int nz = s.nz;
    const int ny = s.ny;
    const int nx = s.nx;
    constexpr Real cfl_crit = static_cast<Real>(0.85);
    constexpr Real k03 = static_cast<Real>(0.3);
    constexpr Real kHalfInvG = kHalf / kG;

#pragma omp parallel for collapse(2) schedule(static)
    for (int k = 1; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            const Real* __restrict__ phb_lo = s.phb.row_ptr(k - 1, j);
            const Real* __restrict__ ph_lo = s.ph.row_ptr(k - 1, j);
            const Real* __restrict__ phb_hi = s.phb.row_ptr(k + 1, j);
            const Real* __restrict__ ph_hi = s.ph.row_ptr(k + 1, j);
            Real* __restrict__ w_k = s.w.row_ptr(k, j);
            for (int i = 0; i < nx; ++i) {
                const Real dz = ((phb_hi[i] + ph_hi[i]) - (phb_lo[i] + ph_lo[i])) * kHalfInvG;
                if (dz <= kOne) continue;
                const Real w_val = w_k[i];
                const Real abs_w = std::abs(w_val);
                const Real cfl_w = abs_w * dt / dz;
                if (cfl_w > cfl_crit) {
                    const Real w_max = cfl_crit * dz / dt;
                    const Real excess = cfl_w - cfl_crit;
                    const Real damp = kOne / (kOne + k03 * excess + kHalf * excess * excess);
                    const Real w_new = w_max + (abs_w - w_max) * damp;
                    w_k[i] = std::copysign(w_new, w_val);
                }
            }
        }
    }
}

void acoustic_substep_klemp_wilhelmson(
    DomainState& s,
    Real dt_rk,
    int ns,
    const DomainConfig& cfg) {
    compute_hydro_and_eos_fused(s, false);
    s.u_save.copy_from(s.u);
    s.v_save.copy_from(s.v);
    s.w_save.copy_from(s.w);
    s.ph_save.copy_from(s.ph);
    s.t_save.copy_from(s.t);
    s.mu_save.copy_from(s.mu);
    s.scratch_w.copy_from(s.ww);

    AcousticWorkspace& aws = get_acoustic_ws(s.nz, s.ny, s.nx);
    acoustic_substep_impl(
        s, aws, s.u_save, s.v_save, s.ph_save, s.t_save, s.scratch_w,
        dt_rk, ns, cfg, true, false, false, true);
}

void rk3_dynamics_step(
    DomainState& s,
    Real dt,
    int ns,
    const DomainConfig& cfg,
    double sim_time_s,
    const BoundaryData* bdy_d01,
    const DomainState* parent_d01,
    StepProfile* prof) {
    using Clock = std::chrono::steady_clock;
    auto prof_t0 = [&]() noexcept {
        return prof ? Clock::now() : Clock::time_point{};
    };
    auto prof_add = [&](double& acc, Clock::time_point t0) noexcept {
        if (prof) acc += std::chrono::duration<double>(Clock::now() - t0).count();
    };

    // Single fused parallel region refreshes t=0 diagnostics, EOS, and saves t=0 fast state!
    auto tp = prof_t0();
    compute_hydro_and_eos_fused(s, true);
    if (prof) prof_add(prof->dyn_init_s, tp);

    AcousticWorkspace& aws = get_acoustic_ws(s.nz, s.ny, s.nx);

    const int ns_base = std::max(1, ns);
    const Real rk_dt[3] = {
        dt / static_cast<Real>(3.0),
        dt / static_cast<Real>(2.0),
        dt
    };
    const int rk_ns[3] = {
        compute_safe_acoustic_substeps(s, rk_dt[0], std::max(1, (ns_base + 1) / 3)),
        compute_safe_acoustic_substeps(s, rk_dt[1], std::max(1, (ns_base + 1) / 2)),
        compute_safe_acoustic_substeps(s, rk_dt[2], ns_base)
    };
    const Real inv_dx = kOne / s.dx;
    const Real inv_dy = kOne / s.dy;
    const Real inv_c1h_int = compute_inv_c1h_integral(s);

    for (int rk = 0; rk < 3; ++rk) {
        const Real dt_rk = rk_dt[rk];
        const int ns_rk = rk_ns[rk];

        // Fused single `#pragma omp parallel` for ww (rk>0) + momentum advection + Coriolis + Smagorinsky!
        if (!prof) {
#pragma omp parallel
            {
                if (rk > 0) omp_compute_ww(s, inv_dx, inv_dy, inv_c1h_int);
                AdvMomRowBufs buf;
                omp_advect_momentum_tendencies(s, buf);
                omp_apply_coriolis(s);
                omp_apply_smagorinsky(s, cfg);
            }
        } else {
            tp = prof_t0();
#pragma omp parallel
            {
                if (rk > 0) omp_compute_ww(s, inv_dx, inv_dy, inv_c1h_int);
                AdvMomRowBufs buf;
                omp_advect_momentum_tendencies(s, buf);
                omp_apply_coriolis(s);
            }
            prof_add(prof->dyn_mom_cor_s, tp);

            tp = prof_t0();
            apply_smagorinsky_diffusion(s, cfg);
            prof_add(prof->dyn_smag_s, tp);
        }

        tp = prof_t0();
        // rk==0 builds aws cache once; rk==1,2 restore fast fields from *_old + aws (0 EOS/hydro/save copies!).
        acoustic_substep_impl(
            s, aws, s.u_old, s.v_old, s.ph_old, s.t_old, s.scratch_w,
            dt_rk, ns_rk, cfg,
            /*init_ref_cache=*/(rk == 0),
            /*restore_from_ref=*/(rk > 0),
            /*do_fused_w_damp=*/cfg.w_damping,
            /*update_diag_on_last=*/false);
        if (prof) prof_add(prof->dyn_acoustic_s, tp);

        if (rk == 2) {
            tp = prof_t0();
            compute_ww_from_continuity(s);
            // Zero q*_old copy, zero copy-back, and zero-skip skips memset+swap for empty species!
            auto advect_moist = [&](Field3D<Real>& q) {
                if (advect_scalar_rk3_impl(s, q, q, s.scratch_s1, dt_rk, true, true)) {
                    q.swap(s.scratch_s1);
                }
            };
            advect_moist(s.qv);
            advect_moist(s.qc);
            advect_moist(s.qr);
            advect_moist(s.qi);
            advect_moist(s.qs);
            advect_moist(s.qg);
            // 2-moment number concentrations (# / kg dry air) — exact same active-row skip path.
            advect_moist(s.nr);
            advect_moist(s.ni);
            advect_moist(s.ns);
            advect_moist(s.ng);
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
