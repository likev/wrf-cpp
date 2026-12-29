#include "physics.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include "dynamics.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace wrf {
namespace {

constexpr int kStackNz = 64;
#ifdef WRF_USE_FLOAT32
constexpr int kVec = 16;  // 16 * 4 B == 64 B (one cache line)
#else
constexpr int kVec = 8;   //  8 * 8 B == 64 B (one cache line)
#endif

constexpr Real kR0 = static_cast<Real>(0.0);
constexpr Real kR1 = static_cast<Real>(1.0);
constexpr Real kPi = static_cast<Real>(3.14159265358979323846);
constexpr Real kDeg2Rad = kPi / static_cast<Real>(180.0);
constexpr Real kSigmaSB = static_cast<Real>(5.670374419e-8);  // W / m^2 / K^4
constexpr Real kSolarConst = static_cast<Real>(1361.0);       // W / m^2
constexpr Real kVonKarman = static_cast<Real>(0.4);
constexpr Real kTFreeze = static_cast<Real>(273.15);
constexpr Real kTHomFrz = static_cast<Real>(233.15);
constexpr Real kInvMixRange = kR1 / (kTFreeze - kTHomFrz);

constexpr Real kG = phys_const::g;
constexpr Real kInvG = kR1 / kG;
constexpr Real kRd = phys_const::Rd;
constexpr Real kRv = phys_const::Rv;
constexpr Real kCp = phys_const::Cp;
constexpr Real kKappa = kRd / kCp;
constexpr Real kP0 = phys_const::p0;
constexpr Real kInvP0 = kR1 / kP0;
constexpr Real kInvCp = kR1 / kCp;
constexpr Real kLv = phys_const::Lv;
constexpr Real kLf = phys_const::Lf;
constexpr Real kLs = kLv + kLf;  // 2.834e6 J/kg, matching phys_const::Ls
constexpr Real kRhoW = phys_const::rho_w;
constexpr Real kTBase = phys_const::t_base_offset;
constexpr Real kEp1 = kRv / kRd - kR1;
constexpr Real kEp2 = kRd / kRv;

inline Real clamp_r(Real x, Real lo, Real hi) noexcept {
    return x < lo ? lo : (x > hi ? hi : x);
}

#ifdef WRF_USE_FLOAT32
// Branch-free IEEE-safe fast expf/logf (~<2e-7 relative error) using C++20 bit_cast.
// Vectorizes cleanly under AVX2 without -ffast-math.
inline float fast_expf(float x) noexcept {
    const float xc = x < -87.0f ? -87.0f : (x > 88.0f ? 88.0f : x);
    constexpr float kInvLn2 = 1.4426950408889634f;
    constexpr float kLn2Hi = 0.693359375f;
    constexpr float kLn2Lo = 2.12194440e-4f;
    const float n_f = std::floor(xc * kInvLn2 + 0.5f);
    const int n = static_cast<int>(n_f);
    const float r = (xc - n_f * kLn2Hi) + n_f * kLn2Lo;
    const float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f +
                    r * (0.041666668f + r * 0.008333334f))));
    const float scale = std::bit_cast<float>(static_cast<std::uint32_t>((n + 127) << 23));
    return p * scale;
}

inline float fast_logf(float x) noexcept {
    const float xc = x > 1.17549435e-38f ? x : 1.17549435e-38f;
    std::uint32_t bits = std::bit_cast<std::uint32_t>(xc);
    int e = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    bits = (bits & 0x007FFFFFu) | 0x3F800000u;
    float m = std::bit_cast<float>(bits);
    const bool gt = m > 1.41421356f;
    m = gt ? (m * 0.5f) : m;
    e += gt ? 1 : 0;
    const float s = (m - 1.0f) / (m + 1.0f);
    const float s2 = s * s;
    const float poly = s * (2.0f + s2 * (0.66666667f + s2 * (0.4f + s2 * 0.28571429f)));
    return poly + static_cast<float>(e) * 0.6931471805599453f;
}

inline Real exp_r(Real x) noexcept { return fast_expf(x); }
inline Real log_r(Real x) noexcept { return fast_logf(x); }
inline Real pow_r(Real x, Real y) noexcept { return x > 0.0f ? fast_expf(y * fast_logf(x)) : 0.0f; }
#else
inline Real exp_r(Real x) noexcept { return std::exp(x); }
inline Real log_r(Real x) noexcept { return std::log(x); }
inline Real pow_r(Real x, Real y) noexcept { return std::pow(x, y); }
#endif

inline Real sqrt_r(Real x) noexcept { return std::sqrt(x); }

inline Real fast_exner(Real p) noexcept {
    return exp_r(kKappa * log_r(p * kInvP0));
}

inline Real es_water(Real T) noexcept {
    const Real Tc = clamp_r(T, static_cast<Real>(150.0), static_cast<Real>(380.0));
    return static_cast<Real>(611.2) *
           exp_r(static_cast<Real>(17.67) * (Tc - kTFreeze) / (Tc - static_cast<Real>(29.65)));
}

inline Real es_ice(Real T) noexcept {
    const Real Tc = clamp_r(T, static_cast<Real>(130.0), static_cast<Real>(300.0));
    return static_cast<Real>(611.2) *
           exp_r(static_cast<Real>(21.8745584) * (Tc - kTFreeze) / (Tc - static_cast<Real>(7.66)));
}

inline Real liquid_fraction(Real T) noexcept {
    if (T >= kTFreeze) return kR1;
    if (T <= kTHomFrz) return kR0;
    return (T - kTHomFrz) * kInvMixRange;
}

inline Real es_mix_fast(Real T) noexcept {
    if (T >= kTFreeze) return es_water(T);
    if (T <= kTHomFrz) return es_ice(T);
    const Real f_liq = (T - kTHomFrz) * kInvMixRange;
    return f_liq * es_water(T) + (kR1 - f_liq) * es_ice(T);
}

inline Real qsat_from_es(Real p, Real es) noexcept {
    const Real denom = std::max(p - es, static_cast<Real>(0.1) * p);
    return clamp_r(kEp2 * es / denom, kR0, static_cast<Real>(0.25));
}

inline Real column_mut(const DomainState& s, int j, int i) noexcept {
    Real mut = s.mut(j, i);
    if (mut <= kR0) {
        mut = s.mub(j, i) + s.mu(j, i);
    }
    return mut > kR0 ? mut : kR1;
}

inline Real cell_pressure(const DomainState& s, int k, int j, int i) noexcept {
    const Real pt = s.pb(k, j, i) + s.p(k, j, i);
    return std::max(static_cast<Real>(100.0), pt);
}

inline Real cell_dm(const DomainState& s, int k, Real mut_ij) noexcept {
    const Real mu_d = s.c1h(k) * mut_ij + s.c2h(k);
    return std::max(static_cast<Real>(1e-6), mu_d * std::abs(s.dnw(k)) * kInvG);
}

inline Real cell_rho(const DomainState& s, int k, int j, int i, Real p, Real T, Real qv) noexcept {
    const Real r = s.rho(k, j, i);
    if (r > static_cast<Real>(1e-4) && std::isfinite(r)) return r;
    const Real tv = std::max(static_cast<Real>(100.0), T * (kR1 + kEp1 * std::max(kR0, qv)));
    return std::max(static_cast<Real>(1e-4), p / (kRd * tv));
}

inline Real cell_dz(const DomainState& s, int k, int j, int i, Real dm_k, Real rho_k) noexcept {
    const Real dph = (s.phb(k + 1, j, i) + s.ph(k + 1, j, i)) - (s.phb(k, j, i) + s.ph(k, j, i));
    if (dph > kR0 && std::isfinite(dph)) return dph * kInvG;
    return std::max(kR1, dm_k / std::max(static_cast<Real>(1e-5), rho_k));
}

/// Cache-line-aligned strip workspace holding `kVec` contiguous `i` columns per `k`.
/// Zero heap allocations for standard WRF vertical levels (`nz <= 64`).
struct alignas(64) ColStrip {
    int nz = 0;
    Real s_p[kStackNz * kVec];
    Real s_pi[kStackNz * kVec];
    Real s_dm[kStackNz * kVec];
    Real s_rho[kStackNz * kVec];
    Real s_z[kStackNz * kVec];
    Real s_th[kStackNz * kVec];
    Real s_T[kStackNz * kVec];
    Real s_qv[kStackNz * kVec];
    Real s_gh[kStackNz * kVec];
    Real s_gm[kStackNz * kVec];
    Real s_a[kStackNz * kVec];
    Real s_b[kStackNz * kVec];
    Real s_c[kStackNz * kVec];
    Real s_rhs[kStackNz * kVec];
    Real s_th_new[kStackNz * kVec];
    Real s_qv_new[kStackNz * kVec];

    // Single-column scratch used only for active cumulus/microphysics columns
    Real s_dz[kStackNz];
    Real s_qr[kStackNz], s_qi[kStackNz], s_qs[kStackNz], s_qg[kStackNz];
    Real s_w_heat[kStackNz];
    double s_mass[kStackNz], s_flux[kStackNz];

    std::vector<Real> h_buf;
    std::vector<double> h_dbuf;

    Real *p, *pi, *dm, *rho, *z, *th, *T, *qv, *gh, *gm, *a, *b, *c, *rhs, *th_new, *qv_new;
    Real *dz, *qr, *qi, *qs, *qg, *w_heat;
    double *mass, *flux;

    explicit ColStrip(int nz_in) : nz(nz_in) {
        if (nz <= kStackNz) {
            p = s_p; pi = s_pi; dm = s_dm; rho = s_rho;
            z = s_z; th = s_th; T = s_T; qv = s_qv;
            gh = s_gh; gm = s_gm; a = s_a; b = s_b; c = s_c; rhs = s_rhs;
            th_new = s_th_new; qv_new = s_qv_new;
            dz = s_dz; qr = s_qr; qi = s_qi; qs = s_qs; qg = s_qg; w_heat = s_w_heat;
            mass = s_mass; flux = s_flux;
        } else {
            const std::size_t n = static_cast<std::size_t>(nz);
            const std::size_t nv = n * kVec;
            h_buf.resize(16 * nv + 6 * n);
            h_dbuf.resize(2 * n);
            Real* ptr = h_buf.data();
            p = ptr; ptr += nv;
            pi = ptr; ptr += nv;
            dm = ptr; ptr += nv;
            rho = ptr; ptr += nv;
            z = ptr; ptr += nv;
            th = ptr; ptr += nv;
            T = ptr; ptr += nv;
            qv = ptr; ptr += nv;
            gh = ptr; ptr += nv;
            gm = ptr; ptr += nv;
            a = ptr; ptr += nv;
            b = ptr; ptr += nv;
            c = ptr; ptr += nv;
            rhs = ptr; ptr += nv;
            th_new = ptr; ptr += nv;
            qv_new = ptr; ptr += nv;
            dz = ptr; ptr += n;
            qr = ptr; ptr += n;
            qi = ptr; ptr += n;
            qs = ptr; ptr += n;
            qg = ptr; ptr += n;
            w_heat = ptr;
            mass = h_dbuf.data();
            flux = h_dbuf.data() + n;
        }
    }
};

struct alignas(64) RadWork {
    Real s_T[kStackNz], s_dm[kStackNz], s_eps[kStackNz], s_fup[kStackNz + 1], s_fdn[kStackNz + 1];
    std::vector<Real> h_buf;
    Real *T, *dm, *eps, *fup, *fdn;
    explicit RadWork(int nz) {
        if (nz <= kStackNz) {
            T = s_T; dm = s_dm; eps = s_eps; fup = s_fup; fdn = s_fdn;
        } else {
            const std::size_t n = static_cast<std::size_t>(nz);
            h_buf.resize(5 * n + 2);
            Real* ptr = h_buf.data();
            T = ptr; ptr += n;
            dm = ptr; ptr += n;
            eps = ptr; ptr += n;
            fup = ptr; ptr += (n + 1);
            fdn = ptr;
        }
    }
};

/// Batched AVX2-friendly Thomas tridiagonal solve for `nv` independent columns (`nv <= kVec`).
inline void solve_tridiag_strip(int nz, int nv, Real* __restrict__ a, Real* __restrict__ b,
                                Real* __restrict__ c, Real* __restrict__ rhs,
                                Real* __restrict__ x) noexcept {
    constexpr Real kTiny = static_cast<Real>(1e-30);
    if (nz <= 0) return;
    if (nz == 1) {
#pragma omp simd
        for (int v = 0; v < nv; ++v) {
            const Real piv = std::abs(b[v]) > kTiny ? b[v] : kTiny;
            x[v] = rhs[v] / piv;
        }
        return;
    }
    for (int k = 1; k < nz; ++k) {
        const Real* __restrict__ ak = a + k * kVec;
        Real* __restrict__ bk = b + k * kVec;
        const Real* __restrict__ bkm1 = b + (k - 1) * kVec;
        const Real* __restrict__ ckm1 = c + (k - 1) * kVec;
        Real* __restrict__ rk = rhs + k * kVec;
        const Real* __restrict__ rkm1 = rhs + (k - 1) * kVec;
#pragma omp simd
        for (int v = 0; v < nv; ++v) {
            const Real piv = std::abs(bkm1[v]) > kTiny ? bkm1[v] : kTiny;
            const Real m = ak[v] / piv;
            bk[v] -= m * ckm1[v];
            rk[v] -= m * rkm1[v];
        }
    }
    {
        const int km = nz - 1;
        const Real* __restrict__ bk = b + km * kVec;
        const Real* __restrict__ rk = rhs + km * kVec;
        Real* __restrict__ xk = x + km * kVec;
#pragma omp simd
        for (int v = 0; v < nv; ++v) {
            const Real piv = std::abs(bk[v]) > kTiny ? bk[v] : kTiny;
            xk[v] = rk[v] / piv;
        }
    }
    for (int k = nz - 2; k >= 0; --k) {
        const Real* __restrict__ bk = b + k * kVec;
        const Real* __restrict__ ck = c + k * kVec;
        const Real* __restrict__ rk = rhs + k * kVec;
        Real* __restrict__ xk = x + k * kVec;
        const Real* __restrict__ xkp1 = x + (k + 1) * kVec;
#pragma omp simd
        for (int v = 0; v < nv; ++v) {
            const Real piv = std::abs(bk[v]) > kTiny ? bk[v] : kTiny;
            xk[v] = (rk[v] - ck[v] * xkp1[v]) / piv;
        }
    }
}

inline void diffuse_scalar_strip_implicit(int nz, int nv, Real dt,
                                          const Real* __restrict__ dm,
                                          const Real* __restrict__ g_half,
                                          const Real* __restrict__ f_sfc,
                                          const Real* __restrict__ phi_in,
                                          Real* __restrict__ phi_out,
                                          Real* __restrict__ a, Real* __restrict__ b,
                                          Real* __restrict__ c,
                                          Real* __restrict__ rhs) noexcept {
    const Real inv_dt = kR1 / dt;
    for (int k = 0; k < nz; ++k) {
        const int off = k * kVec;
        const Real* __restrict__ dmk = dm + off;
        const Real* __restrict__ pk = phi_in + off;
        const Real* __restrict__ gdn_p = (k > 0) ? (g_half + (k - 1) * kVec) : nullptr;
        const Real* __restrict__ gup_p = (k + 1 < nz) ? (g_half + off) : nullptr;
        Real* __restrict__ ak = a + off;
        Real* __restrict__ bk = b + off;
        Real* __restrict__ ck = c + off;
        Real* __restrict__ rk = rhs + off;
#pragma omp simd
        for (int v = 0; v < nv; ++v) {
            const Real cap = dmk[v] * inv_dt;
            const Real g_dn = gdn_p ? gdn_p[v] : kR0;
            const Real g_up = gup_p ? gup_p[v] : kR0;
            ak[v] = -g_dn;
            ck[v] = -g_up;
            bk[v] = cap + g_dn + g_up;
            rk[v] = cap * pk[v] + ((k == 0) ? f_sfc[v] : kR0);
        }
    }
    solve_tridiag_strip(nz, nv, a, b, c, rhs, phi_out);
}

inline void diffuse_wind_strip_implicit(int nz, int nv, Real dt,
                                        const Real* __restrict__ dm,
                                        const Real* __restrict__ g_half,
                                        const Real* __restrict__ g_sfc,
                                        const Real* __restrict__ u_in,
                                        Real* __restrict__ u_out,
                                        Real* __restrict__ a, Real* __restrict__ b,
                                        Real* __restrict__ c,
                                        Real* __restrict__ rhs) noexcept {
    const Real inv_dt = kR1 / dt;
    for (int k = 0; k < nz; ++k) {
        const int off = k * kVec;
        const Real* __restrict__ dmk = dm + off;
        const Real* __restrict__ uk = u_in + off;
        const Real* __restrict__ gdn_p = (k > 0) ? (g_half + (k - 1) * kVec) : nullptr;
        const Real* __restrict__ gup_p = (k + 1 < nz) ? (g_half + off) : nullptr;
        Real* __restrict__ ak = a + off;
        Real* __restrict__ bk = b + off;
        Real* __restrict__ ck = c + off;
        Real* __restrict__ rk = rhs + off;
#pragma omp simd
        for (int v = 0; v < nv; ++v) {
            const Real cap = dmk[v] * inv_dt;
            const Real g_dn = gdn_p ? gdn_p[v] : g_sfc[v];
            const Real g_up = gup_p ? gup_p[v] : kR0;
            ak[v] = gdn_p ? -g_dn : kR0;
            ck[v] = -g_up;
            bk[v] = cap + g_dn + g_up;
            rk[v] = cap * uk[v];
        }
    }
    solve_tridiag_strip(nz, nv, a, b, c, rhs, u_out);
}

/// Sub-stepped, strictly mass-conserving vertical sedimentation for one hydrometeor species.
template <typename FallSpeedFn>
double sediment_species(int nz, Real dt, const Real* __restrict__ dm_strided,
                        const Real* __restrict__ rho_strided, int v_off,
                        Real* __restrict__ q, double* __restrict__ mass,
                        double* __restrict__ flux, FallSpeedFn&& fall_speed_fn) noexcept {
    constexpr Real kMinQ = static_cast<Real>(1e-12);
    double max_cfl = 0.0;
    bool any_active = false;
    for (int k = 0; k < nz; ++k) {
        const Real qk = q[k];
        const Real dmk = dm_strided[k * kVec + v_off];
        const Real rk = rho_strided[k * kVec + v_off];
        if (qk > kMinQ) {
            any_active = true;
            const Real vk = fall_speed_fn(rk, qk);
            const Real dz_eff = std::max(kR1, dmk / std::max(static_cast<Real>(1e-5), rk));
            const double cfl = static_cast<double>(vk * dt / dz_eff);
            if (cfl > max_cfl) max_cfl = cfl;
        }
        mass[k] = static_cast<double>(dmk) * static_cast<double>(qk);
    }
    if (!any_active || max_cfl <= 0.0) return 0.0;

    const int n_sub = std::max(1, std::min(32, static_cast<int>(std::ceil(max_cfl / 0.5))));
    const Real dts = dt / static_cast<Real>(n_sub);

    double precip_mm = 0.0;
    for (int sub = 0; sub < n_sub; ++sub) {
        for (int k = 0; k < nz; ++k) {
            const double mk = mass[k];
            if (mk <= 0.0) {
                flux[k] = 0.0;
                continue;
            }
            const Real dmk = dm_strided[k * kVec + v_off];
            const Real rk = rho_strided[k * kVec + v_off];
            const Real qk = static_cast<Real>(mk / static_cast<double>(dmk));
            const Real vk = (qk > kMinQ) ? fall_speed_fn(rk, qk) : kR0;
            const Real dz_eff = std::max(kR1, dmk / std::max(static_cast<Real>(1e-5), rk));
            const double frac =
                std::min(1.0, std::max(0.0, static_cast<double>(vk * dts / dz_eff)));
            flux[k] = mk * frac;
        }
        precip_mm += flux[0];
        for (int k = 0; k < nz; ++k) {
            const double inflow = (k + 1 < nz) ? flux[k + 1] : 0.0;
            const double m_new = mass[k] - flux[k] + inflow;
            mass[k] = m_new > 0.0 ? m_new : 0.0;
        }
    }

    for (int k = 0; k < nz; ++k) {
        q[k] = static_cast<Real>(mass[k] / static_cast<double>(dm_strided[k * kVec + v_off]));
    }
    return precip_mm;
}

inline Real vt_rain(Real rho, Real qr) noexcept {
    constexpr Real rho0 = static_cast<Real>(1.2);
    const Real rq = std::max(kR0, rho * qr);
    if (rq <= kR0) return kR0;
    return clamp_r(static_cast<Real>(36.34) * pow_r(rq, static_cast<Real>(0.1364)) *
                       sqrt_r(rho0 / std::max(static_cast<Real>(1e-4), rho)),
                   kR0, static_cast<Real>(12.0));
}

inline Real vt_ice(Real rho, Real qi) noexcept {
    constexpr Real rho0 = static_cast<Real>(1.2);
    const Real rq = std::max(kR0, rho * qi);
    if (rq <= kR0) return kR0;
    return clamp_r(static_cast<Real>(0.7) * pow_r(rq, static_cast<Real>(0.16)) *
                       sqrt_r(rho0 / std::max(static_cast<Real>(1e-4), rho)),
                   kR0, static_cast<Real>(1.5));
}

inline Real vt_snow(Real rho, Real qs) noexcept {
    constexpr Real rho0 = static_cast<Real>(1.2);
    const Real rq = std::max(kR0, rho * qs);
    if (rq <= kR0) return kR0;
    return clamp_r(static_cast<Real>(4.8) * pow_r(rq, static_cast<Real>(0.25)) *
                       sqrt_r(rho0 / std::max(static_cast<Real>(1e-4), rho)),
                   kR0, static_cast<Real>(3.0));
}

inline Real vt_graupel(Real rho, Real qg) noexcept {
    constexpr Real rho0 = static_cast<Real>(1.2);
    const Real rq = std::max(kR0, rho * qg);
    if (rq <= kR0) return kR0;
    return clamp_r(static_cast<Real>(19.3) * pow_r(rq, static_cast<Real>(0.37)) *
                       sqrt_r(rho0 / std::max(static_cast<Real>(1e-4), rho)),
                   kR0, static_cast<Real>(14.0));
}

inline void solve_soil_diffusion_4layer(Real dt, const Real dz[4], const Real cap_vol[4],
                                        const Real cond[4], Real top_flux, Real top_lin_coeff,
                                        Real vals[4]) noexcept {
    constexpr Real kTiny = static_cast<Real>(1e-30);
    Real a[4], b[4], c[4], rhs[4];
    const Real inv_dt = kR1 / dt;
    for (int k = 0; k < 4; ++k) {
        const Real cap = cap_vol[k] * dz[k] * inv_dt;
        const Real g_dn = (k + 1 < 4) ? (cond[k] + cond[k + 1]) / (dz[k] + dz[k + 1]) : kR0;
        const Real g_up = (k > 0) ? (cond[k - 1] + cond[k]) / (dz[k - 1] + dz[k]) : top_lin_coeff;
        a[k] = (k > 0) ? -g_up : kR0;
        c[k] = -g_dn;
        b[k] = cap + g_up + g_dn;
        rhs[k] = cap * vals[k] + ((k == 0) ? top_flux : kR0);
    }
    for (int k = 1; k < 4; ++k) {
        const Real piv = std::abs(b[k - 1]) > kTiny ? b[k - 1] : kTiny;
        const Real m = a[k] / piv;
        b[k] -= m * c[k - 1];
        rhs[k] -= m * rhs[k - 1];
    }
    vals[3] = rhs[3] / (std::abs(b[3]) > kTiny ? b[3] : kTiny);
    for (int k = 2; k >= 0; --k) {
        const Real piv = std::abs(b[k]) > kTiny ? b[k] : kTiny;
        vals[k] = (rhs[k] - c[k] * vals[k + 1]) / piv;
    }
}

/// Unit-stride load of `nv` contiguous columns' thermodynamics into `ColStrip`.
inline void load_strip_thermo(DomainState& s, int j, int i0, int nv, Real dt_rad_apply,
                              ColStrip& cs) noexcept {
    const int nz = s.nz;
    const Real* __restrict__ mut_r = s.mut.row_ptr(j) + i0;
    const Real* __restrict__ mub_r = s.mub.row_ptr(j) + i0;
    const Real* __restrict__ mu_r = s.mu.row_ptr(j) + i0;
    const Real* __restrict__ hgt_r = s.hgt.row_ptr(j) + i0;
    Real mut_v[kVec];
#pragma omp simd
    for (int v = 0; v < nv; ++v) {
        Real m = mut_r[v];
        if (m <= kR0) m = mub_r[v] + mu_r[v];
        mut_v[v] = m > kR0 ? m : kR1;
    }

    for (int k = 0; k < nz; ++k) {
        const int off = k * kVec;
        const Real c1 = s.c1h(k);
        const Real c2 = s.c2h(k);
        const Real dnw_g = std::abs(s.dnw(k)) * kInvG;
        const Real* __restrict__ pb_r = s.pb.row_ptr(k, j) + i0;
        const Real* __restrict__ p_r = s.p.row_ptr(k, j) + i0;
        Real* __restrict__ t_r = s.t.row_ptr(k, j) + i0;
        Real* __restrict__ temp_r = s.temp.row_ptr(k, j) + i0;
        const Real* __restrict__ qv_r = s.qv.row_ptr(k, j) + i0;
        const Real* __restrict__ rho_r = s.rho.row_ptr(k, j) + i0;
        const Real* __restrict__ z_r = s.z.row_ptr(k, j) + i0;
        const Real* __restrict__ sw_r = (dt_rad_apply > kR0) ? (s.sw_tend.row_ptr(k, j) + i0) : nullptr;
        const Real* __restrict__ lw_r = (dt_rad_apply > kR0) ? (s.lw_tend.row_ptr(k, j) + i0) : nullptr;

        Real* __restrict__ po = cs.p + off;
        Real* __restrict__ pio = cs.pi + off;
        Real* __restrict__ tho = cs.th + off;
        Real* __restrict__ To = cs.T + off;
        Real* __restrict__ qvo = cs.qv + off;
        Real* __restrict__ dmo = cs.dm + off;
        Real* __restrict__ rhoo = cs.rho + off;
        Real* __restrict__ zo = cs.z + off;

#pragma omp simd
        for (int v = 0; v < nv; ++v) {
            const Real pt = pb_r[v] + p_r[v];
            const Real pk = pt > static_cast<Real>(100.0) ? pt : static_cast<Real>(100.0);
            const Real pik = fast_exner(pk);
            Real thk = t_r[v] + kTBase;
            if (sw_r) {
                const Real dT_rad = (sw_r[v] + lw_r[v]) * dt_rad_apply;
                thk += dT_rad / pik;
                t_r[v] = thk - kTBase;
                temp_r[v] = thk * pik;
            }
            const Real Tk = thk * pik;
            const Real qvk = qv_r[v] > kR0 ? qv_r[v] : kR0;
            const Real dmk = std::max(static_cast<Real>(1e-6), (c1 * mut_v[v] + c2) * dnw_g);
            Real rk = rho_r[v];
            if (!(rk > static_cast<Real>(1e-4) && std::isfinite(rk))) {
                const Real tv = std::max(static_cast<Real>(100.0), Tk * (kR1 + kEp1 * qvk));
                rk = std::max(static_cast<Real>(1e-4), pk / (kRd * tv));
            }
            const Real zk = z_r[v] - hgt_r[v];
            po[v] = pk;
            pio[v] = pik;
            tho[v] = thk;
            To[v] = Tk;
            qvo[v] = qvk;
            dmo[v] = dmk;
            rhoo[v] = rk;
            zo[v] = zk > kR0 ? zk : kR0;
        }
    }
}

inline void surface_and_soil_col(DomainState& s, Real dt, int j, int i, const Real dz_soil[4],
                                 Real p_0, Real pi_0, Real theta_a, Real qv_a, Real rho_0,
                                 Real z_1_raw, Real u_0, Real v_0) noexcept {
    const bool is_water = s.xland(j, i) >= static_cast<Real>(1.5);
    const Real T_a = clamp_r(theta_a * pi_0, static_cast<Real>(180.0), static_cast<Real>(350.0));
    const Real ws = std::max(kR1, sqrt_r(u_0 * u_0 + v_0 * v_0));
    const Real z_1 = std::max(static_cast<Real>(5.0), z_1_raw);
    const Real z0 = is_water ? static_cast<Real>(1.0e-4)
                             : clamp_r(s.z0(j, i), static_cast<Real>(1e-4), static_cast<Real>(2.0));
    const Real log_z = log_r(z_1 / z0 + kR1);
    const Real vk_log = kVonKarman / log_z;
    const Real c_dn = clamp_r(vk_log * vk_log, static_cast<Real>(5e-4), static_cast<Real>(0.03));

    const Real tsk = clamp_r(s.tsk(j, i), static_cast<Real>(200.0), static_cast<Real>(350.0));
    const Real theta_s = tsk / pi_0;
    const Real rib = (kG / std::max(static_cast<Real>(200.0), theta_a)) * (theta_a - theta_s) *
                     z_1 / (ws * ws);
    Real f_stab = kR1;
    if (rib < kR0) {
        const Real mrib = -rib;
        f_stab = kR1 + static_cast<Real>(9.4) * mrib /
                           (kR1 + static_cast<Real>(7.5) * c_dn * sqrt_r(mrib * z_1 / z0));
        f_stab = std::min(f_stab, static_cast<Real>(3.0));
    } else {
        const Real d = kR1 + static_cast<Real>(4.7) * rib;
        f_stab = std::max(static_cast<Real>(0.1), kR1 / (d * d));
    }
    const Real c_m = c_dn * f_stab;
    const Real c_h = c_m;
    const Real ust = clamp_r(sqrt_r(c_m) * ws, static_cast<Real>(0.02), static_cast<Real>(5.0));
    s.ust(j, i) = ust;

    const Real qs_s = qsat_from_es(p_0, es_water(tsk));
    const Real d_h = rho_0 * kCp * c_h * ws;

    if (is_water) {
        s.hfx(j, i) =
            clamp_r(d_h * (tsk - T_a), static_cast<Real>(-500.0), static_cast<Real>(1200.0));
        s.qfx(j, i) = clamp_r(rho_0 * c_h * ws * (qs_s - qv_a), static_cast<Real>(-5e-4),
                              static_cast<Real>(1e-3));
        return;
    }

    Real tslb[4], smois[4], cond_t[4], cap_t[4], cond_w[4], cap_w[4];
    for (int k = 0; k < 4; ++k) {
        tslb[k] = clamp_r(s.tslb(k, j, i), static_cast<Real>(200.0), static_cast<Real>(350.0));
        smois[k] = clamp_r(s.smois(k, j, i), static_cast<Real>(0.05), static_cast<Real>(0.45));
        cond_t[k] = static_cast<Real>(0.5) + static_cast<Real>(2.0) * smois[k];
        cap_t[k] = static_cast<Real>(1.5e6) + static_cast<Real>(4.18e6) * smois[k];
        cond_w[k] = static_cast<Real>(5.0e-7);
        cap_w[k] = kR1;
    }

    const Real beta = clamp_r((smois[0] - static_cast<Real>(0.08)) / static_cast<Real>(0.32),
                              static_cast<Real>(0.05), kR1);
    const Real albedo = clamp_r(s.albedo(j, i), static_cast<Real>(0.05), static_cast<Real>(0.85));
    const Real emiss = clamp_r(s.emiss(j, i), static_cast<Real>(0.8), kR1);
    const Real swdn = std::max(kR0, s.swdown(j, i));
    const Real glw = std::max(kR0, s.glw(j, i));

    const Real tsk2 = tsk * tsk;
    const Real lw_up = emiss * kSigmaSB * tsk2 * tsk2;
    const Real r_net = (kR1 - albedo) * swdn + emiss * glw - lw_up;
    const Real hfx_0 = d_h * (tsk - T_a);
    const Real qfx_0 = rho_0 * c_h * ws * beta * (qs_s - qv_a);
    const Real d_g = cond_t[0] / (static_cast<Real>(0.5) * dz_soil[0]);
    const Real g_flux = d_g * (tsk - tslb[0]);
    constexpr Real c_sfc = static_cast<Real>(2.0e4);
    const Real d_lw = static_cast<Real>(4.0) * emiss * kSigmaSB * tsk2 * tsk;
    const Real d_tsk =
        (r_net - hfx_0 - kLv * qfx_0 - g_flux) / (c_sfc / dt + d_lw + d_h + d_g);
    const Real tsk_new = clamp_r(tsk + d_tsk, static_cast<Real>(200.0), static_cast<Real>(350.0));

    const Real qs_s_new = qsat_from_es(p_0, es_water(tsk_new));
    const Real hfx =
        clamp_r(d_h * (tsk_new - T_a), static_cast<Real>(-500.0), static_cast<Real>(1200.0));
    const Real qfx = clamp_r(rho_0 * c_h * ws * beta * (qs_s_new - qv_a),
                             static_cast<Real>(-5e-4), static_cast<Real>(1e-3));
    s.tsk(j, i) = tsk_new;
    s.hfx(j, i) = hfx;
    s.qfx(j, i) = qfx;

    solve_soil_diffusion_4layer(dt, dz_soil, cap_t, cond_t, d_g * tsk_new, d_g, tslb);
    const Real et_flux =
        clamp_r(-qfx / kRhoW, static_cast<Real>(-1.0e-6), static_cast<Real>(1.0e-6));
    solve_soil_diffusion_4layer(dt, dz_soil, cap_w, cond_w, et_flux, kR0, smois);

    for (int k = 0; k < 4; ++k) {
        s.tslb(k, j, i) = clamp_r(tslb[k], static_cast<Real>(200.0), static_cast<Real>(350.0));
        s.smois(k, j, i) = clamp_r(smois[k], static_cast<Real>(0.05), static_cast<Real>(0.45));
    }
}

/// Batched `kVec` PBL mass column mixing: unit-stride reads/writes + vectorized Thomas solver.
inline void pbl_mass_strip(DomainState& s, Real dt, int j, int i0, int nv, ColStrip& cs,
                           Real* __restrict__ km_buf, const Real* __restrict__ u0_row,
                           const Real* __restrict__ v0_s,
                           const Real* __restrict__ v0_n) noexcept {
    const int nz = s.nz;
    const int ny = s.ny;
    const int nx = s.nx;
    constexpr Real ri_crit = static_cast<Real>(0.25);
    constexpr Real k_bg = static_cast<Real>(0.5);

    const Real* __restrict__ hfx_r = s.hfx.row_ptr(j) + i0;
    const Real* __restrict__ qfx_r = s.qfx.row_ptr(j) + i0;
    const Real* __restrict__ ust_r = s.ust.row_ptr(j) + i0;
    Real* __restrict__ pblh_r = s.pblh.row_ptr(j) + i0;

    Real pblh[kVec], inv_pblh[kVec], ws_pbl[kVec], f_sfc_th[kVec], f_sfc_qv[kVec];
    Real thv0[kVec], g_over_thv0[kVec], u0[kVec], v0[kVec], prev_rib[kVec];
    int done[kVec];

#pragma omp simd
    for (int v = 0; v < nv; ++v) {
        const Real hfx = hfx_r[v];
        const Real thv = cs.th[v] * (kR1 + static_cast<Real>(0.61) * cs.qv[v]);
        thv0[v] = thv;
        g_over_thv0[v] = kG / std::max(static_cast<Real>(200.0), thv);
        u0[v] = static_cast<Real>(0.5) * (u0_row[i0 + v] + u0_row[i0 + v + 1]);
        v0[v] = static_cast<Real>(0.5) * (v0_s[i0 + v] + v0_n[i0 + v]);
        pblh[v] = (hfx > kR0) ? static_cast<Real>(150.0) : static_cast<Real>(50.0);
        prev_rib[v] = kR0;
        done[v] = 0;
    }

    int n_done = 0;
    for (int k = 1; k < nz && n_done < nv; ++k) {
        const int off = k * kVec;
        const int offm1 = (k - 1) * kVec;
        const Real* __restrict__ ur = s.u.row_ptr(k, j) + i0;
        const Real* __restrict__ vs = s.v.row_ptr(k, j) + i0;
        const Real* __restrict__ vn = s.v.row_ptr(k, j + 1) + i0;
        for (int v = 0; v < nv; ++v) {
            if (done[v]) continue;
            const Real thvk = cs.th[off + v] * (kR1 + static_cast<Real>(0.61) * cs.qv[off + v]);
            const Real uk = static_cast<Real>(0.5) * (ur[v] + ur[v + 1]);
            const Real vk = static_cast<Real>(0.5) * (vs[v] + vn[v]);
            const Real du = uk - u0[v];
            const Real dv = vk - v0[v];
            const Real ws2 = std::max(kR1, du * du + dv * dv);
            const Real dz_sfc = std::max(kR1, cs.z[off + v] - cs.z[v]);
            const Real rib = g_over_thv0[v] * (thvk - thv0[v]) * dz_sfc / ws2;
            if (rib >= ri_crit) {
                const Real frac =
                    (ri_crit - prev_rib[v]) / std::max(static_cast<Real>(1e-6), rib - prev_rib[v]);
                pblh[v] = cs.z[offm1 + v] +
                          clamp_r(frac, kR0, kR1) * (cs.z[off + v] - cs.z[offm1 + v]);
                done[v] = 1;
                ++n_done;
            } else {
                prev_rib[v] = rib;
                pblh[v] = cs.z[off + v];
            }
        }
    }

#pragma omp simd
    for (int v = 0; v < nv; ++v) {
        const Real hfx = hfx_r[v];
        const Real qfx = qfx_r[v];
        const Real ust = clamp_r(ust_r[v], static_cast<Real>(0.02), static_cast<Real>(5.0));
        const Real pmin = (hfx > kR0) ? static_cast<Real>(150.0) : static_cast<Real>(50.0);
        const Real h = clamp_r(pblh[v], pmin, static_cast<Real>(4500.0));
        pblh[v] = h;
        inv_pblh[v] = kR1 / h;
        pblh_r[v] = h;
        ws_pbl[v] = clamp_r(ust * (kR1 + static_cast<Real>(0.003) * std::max(kR0, hfx)),
                            static_cast<Real>(0.1), static_cast<Real>(4.0));
        f_sfc_th[v] = hfx / (kCp * cs.pi[v]);
        f_sfc_qv[v] = (qfx < kR0)
                          ? std::max(qfx, static_cast<Real>(-0.5) * cs.dm[v] * cs.qv[v] / dt)
                          : qfx;
    }

    for (int k = 0; k < nz - 1; ++k) {
        const int off = k * kVec;
        const int off1 = (k + 1) * kVec;
        const Real* __restrict__ uk0 = s.u.row_ptr(k, j) + i0;
        const Real* __restrict__ uk1 = s.u.row_ptr(k + 1, j) + i0;
        const Real* __restrict__ vs0 = s.v.row_ptr(k, j) + i0;
        const Real* __restrict__ vn0 = s.v.row_ptr(k, j + 1) + i0;
        const Real* __restrict__ vs1 = s.v.row_ptr(k + 1, j) + i0;
        const Real* __restrict__ vn1 = s.v.row_ptr(k + 1, j + 1) + i0;
        Real* __restrict__ km_out = km_buf + idx3(k, j, i0, ny, nx);
        Real* __restrict__ gmo = cs.gm + off;
        Real* __restrict__ gho = cs.gh + off;
#pragma omp simd
        for (int v = 0; v < nv; ++v) {
            const Real z_half = static_cast<Real>(0.5) * (cs.z[off + v] + cs.z[off1 + v]);
            const Real dz_half = std::max(kR1, cs.z[off1 + v] - cs.z[off + v]);
            const Real inv_dz = kR1 / dz_half;
            const Real rho_half = static_cast<Real>(0.5) * (cs.rho[off + v] + cs.rho[off1 + v]);
            Real km = k_bg;
            Real kh = k_bg;
            if (z_half < pblh[v]) {
                const Real zeta = clamp_r(z_half * inv_pblh[v], kR0, kR1);
                const Real omz = kR1 - zeta;
                const Real k_pbl = kVonKarman * ws_pbl[v] * z_half * omz * omz;
                km = clamp_r(k_pbl, k_bg, static_cast<Real>(300.0));
                kh = clamp_r(k_pbl * static_cast<Real>(1.15), k_bg, static_cast<Real>(300.0));
            } else {
                const Real duk = static_cast<Real>(0.5) * ((uk1[v] + uk1[v + 1]) - (uk0[v] + uk0[v + 1]));
                const Real dvk = static_cast<Real>(0.5) * ((vs1[v] + vn1[v]) - (vs0[v] + vn0[v]));
                const Real s2 = std::max(static_cast<Real>(1e-8),
                                         (duk * duk + dvk * dvk) * inv_dz * inv_dz);
                const Real n2 = (kG / std::max(static_cast<Real>(200.0),
                                               static_cast<Real>(0.5) * (cs.th[off + v] + cs.th[off1 + v]))) *
                                (cs.th[off1 + v] - cs.th[off + v]) * inv_dz;
                const Real ri = n2 / s2;
                const Real f_ri = (ri > kR0) ? (kR1 / (kR1 + static_cast<Real>(5.0) * ri)) : kR1;
                km = clamp_r(static_cast<Real>(900.0) * sqrt_r(s2) * f_ri, k_bg,
                             static_cast<Real>(20.0));
                kh = km;
            }
            gmo[v] = rho_half * km * inv_dz;
            gho[v] = rho_half * kh * inv_dz;
            km_out[v] = km;
        }
    }
    if (nz > 0) {
        Real* __restrict__ km_top = km_buf + idx3(nz - 1, j, i0, ny, nx);
#pragma omp simd
        for (int v = 0; v < nv; ++v) km_top[v] = k_bg;
    }

    diffuse_scalar_strip_implicit(nz, nv, dt, cs.dm, cs.gh, f_sfc_th, cs.th, cs.th_new, cs.a, cs.b,
                                  cs.c, cs.rhs);
    diffuse_scalar_strip_implicit(nz, nv, dt, cs.dm, cs.gh, f_sfc_qv, cs.qv, cs.qv_new, cs.a, cs.b,
                                  cs.c, cs.rhs);

    const Real inv_dt = kR1 / dt;
    for (int k = 0; k < nz; ++k) {
        const int off = k * kVec;
        Real* __restrict__ pt_t = s.pbl_t_tend.row_ptr(k, j) + i0;
        Real* __restrict__ pq_t = s.pbl_qv_tend.row_ptr(k, j) + i0;
        Real* __restrict__ t_r = s.t.row_ptr(k, j) + i0;
        Real* __restrict__ temp_r = s.temp.row_ptr(k, j) + i0;
        Real* __restrict__ qv_r = s.qv.row_ptr(k, j) + i0;
#pragma omp simd
        for (int v = 0; v < nv; ++v) {
            const Real thn = cs.th_new[off + v];
            const Real qvn = cs.qv_new[off + v] > kR0 ? cs.qv_new[off + v] : kR0;
            pt_t[v] = (thn - cs.th[off + v]) * inv_dt;
            pq_t[v] = (qvn - cs.qv[off + v]) * inv_dt;
            const Real Tk = thn * cs.pi[off + v];
            cs.th[off + v] = thn;
            cs.T[off + v] = Tk;
            cs.qv[off + v] = qvn;
            t_r[v] = thn - kTBase;
            temp_r[v] = Tk;
            qv_r[v] = qvn;
        }
    }
}

inline void cumulus_col(DomainState& s, Real dt, int j, int i, int v_off, Real scale_fac,
                        ColStrip& cs) noexcept {
    const int nz = s.nz;
    int k_src = 0;
    Real max_mse = static_cast<Real>(-1.0);
    for (int k = 0; k < nz; ++k) {
        const int idx = k * kVec + v_off;
        const Real zk = cs.z[idx];
        if (zk > static_cast<Real>(1500.0)) break;
        const Real mse = kCp * cs.T[idx] + kG * zk + kLv * cs.qv[idx];
        if (mse > max_mse) {
            max_mse = mse;
            k_src = k;
        }
    }

    const int src_idx = k_src * kVec + v_off;
    Real T_p = cs.T[src_idx];
    Real qv_p = cs.qv[src_idx];
    int k_lcl = -1;
    int k_top = -1;
    Real cape = kR0;
    constexpr Real g_over_cp = kG / kCp;
    constexpr Real lv2_over_cprv = (kLv * kLv) / (kCp * kRv);

    for (int k = k_src + 1; k < nz; ++k) {
        const int idx = k * kVec + v_off;
        const int idxm1 = (k - 1) * kVec + v_off;
        const Real dz_step = std::max(kR1, cs.z[idx] - cs.z[idxm1]);
        T_p -= g_over_cp * dz_step;
        if (T_p < static_cast<Real>(150.0)) break;
        const Real qvs_p = qsat_from_es(cs.p[idx], es_water(T_p));
        if (qv_p > qvs_p) {
            if (k_lcl < 0) k_lcl = k;
            const Real denom = kR1 + lv2_over_cprv * qvs_p / (T_p * T_p);
            const Real cond = (qv_p - qvs_p) / denom;
            qv_p = std::max(kR0, qv_p - cond);
            T_p += (kLv * kInvCp) * cond;
        }
        const Real Te = cs.T[idx];
        const Real buoy = T_p - Te;
        if (k_lcl >= 0 && buoy > kR0) {
            const Real dzk = cell_dz(s, k, j, i, cs.dm[idx], cs.rho[idx]);
            cape += kG * (buoy / Te) * dzk;
            k_top = k;
        } else if (k_lcl >= 0 && k_top >= 0 && buoy < static_cast<Real>(-2.0)) {
            break;
        }
    }

    if (cape < static_cast<Real>(150.0) || k_lcl < 0 || k_top <= k_lcl + 1) return;

    constexpr Real inv_tau_cu = kR1 / static_cast<Real>(1800.0);
    const Real adjust_frac =
        clamp_r((dt * inv_tau_cu) * scale_fac * sqrt_r(cape * static_cast<Real>(0.001)),
                kR0, static_cast<Real>(0.25));

    double total_cond_mass = 0.0;
    double heat_w_sum = 0.0;
    const Real inv_depth_k = kR1 / static_cast<Real>(k_top - k_lcl);
    const Real inv_dt = kR1 / dt;

    for (int k = k_src; k <= k_top; ++k) {
        const int idx = k * kVec + v_off;
        const Real qvs_e = qsat_from_es(cs.p[idx], es_water(cs.T[idx]));
        const Real excess = std::max(kR0, cs.qv[idx] - static_cast<Real>(0.65) * qvs_e);
        const Real dqv = -std::min(static_cast<Real>(0.5) * cs.qv[idx], adjust_frac * excess);
        if (dqv < kR0) {
            const Real qvn = std::max(kR0, cs.qv[idx] + dqv);
            cs.qv[idx] = qvn;
            s.qv(k, j, i) = qvn;
            s.cu_qv_tend(k, j, i) = dqv * inv_dt;
            total_cond_mass += static_cast<double>(-dqv) * static_cast<double>(cs.dm[idx]);
        }
        if (k >= k_lcl) {
            const Real frac = static_cast<Real>(k - k_lcl) * inv_depth_k;
            const Real wh = std::sin(kPi * frac) * cs.dm[idx];
            cs.w_heat[k] = wh;
            heat_w_sum += static_cast<double>(wh);
        } else {
            cs.w_heat[k] = kR0;
        }
    }

    if (total_cond_mass <= 0.0 || heat_w_sum <= 0.0) return;

    constexpr double f_prec = 0.75;
    const double rainc_inc = f_prec * total_cond_mass;
    const double detr_mass = total_cond_mass - rainc_inc;
    const Real dqc_top =
        static_cast<Real>(detr_mass / static_cast<double>(cs.dm[k_top * kVec + v_off]));

    s.qc(k_top, j, i) = s.qc(k_top, j, i) + dqc_top;
    s.cu_qc_tend(k_top, j, i) = dqc_top * inv_dt;
    s.rainc(j, i) = static_cast<Real>(static_cast<double>(s.rainc(j, i)) + rainc_inc);

    const double total_heat = static_cast<double>(kLv) * total_cond_mass;
    const double inv_heat_w_sum = 1.0 / heat_w_sum;
    for (int k = k_lcl; k <= k_top; ++k) {
        const int idx = k * kVec + v_off;
        const Real dT_k = static_cast<Real>(
            (total_heat * (static_cast<double>(cs.w_heat[k]) * inv_heat_w_sum)) /
            (static_cast<double>(kCp) * static_cast<double>(cs.dm[idx])));
        const Real dth_k = dT_k / cs.pi[idx];
        cs.th[idx] += dth_k;
        cs.T[idx] += dT_k;
        s.t(k, j, i) = cs.th[idx] - kTBase;
        s.temp(k, j, i) = cs.T[idx];
        s.cu_t_tend(k, j, i) = dth_k * inv_dt;
    }
}

inline void microphysics_col_active(DomainState& s, Real dt, int j, int i, int v_off,
                                    ColStrip& cs) noexcept {
    const int nz = s.nz;
    constexpr double kLv_d = static_cast<double>(kLv);
    constexpr double kLs_d = static_cast<double>(kLs);
    constexpr double kCp_d = static_cast<double>(kCp);
    constexpr Real lv2_cprv = (kLv * kLv) / (kCp * kRv);
    constexpr Real ls2_cprv = (kLs * kLs) / (kCp * kRv);

    for (int k = 0; k < nz; ++k) {
        const int idx = k * kVec + v_off;
        Real qv = std::max(kR0, s.qv(k, j, i));
        Real qc = std::max(kR0, s.qc(k, j, i));
        Real qr_k = std::max(kR0, s.qr(k, j, i));
        Real qi_k = std::max(kR0, s.qi(k, j, i));
        Real qs_k = std::max(kR0, s.qs(k, j, i));
        Real qg_k = std::max(kR0, s.qg(k, j, i));

        const double qc0 = static_cast<double>(qc);
        const double qr0 = static_cast<double>(qr_k);
        const double qi0 = static_cast<double>(qi_k);
        const double qs0 = static_cast<double>(qs_k);
        const double qg0 = static_cast<double>(qg_k);

        const Real p_k = cs.p[idx];
        const Real pi_k = cs.pi[idx];
        const Real T_init = cs.T[idx];
        Real T_cur = T_init;

        // 1. Warm-rain autoconversion & Kessler accretion
        if (qc > kR0) {
            constexpr Real kAuto = static_cast<Real>(1.0e-3);
            constexpr Real qcThresh = static_cast<Real>(5.0e-4);
            if (qc > qcThresh) {
                const Real dq_auto = clamp_r(kAuto * (qc - qcThresh) * dt, kR0, qc);
                qc -= dq_auto;
                qr_k += dq_auto;
            }
            if (qr_k > kR0 && qc > kR0) {
                const Real dq_accr =
                    clamp_r(static_cast<Real>(2.2) * qc *
                                pow_r(qr_k, static_cast<Real>(0.875)) * dt,
                            kR0, qc);
                qc -= dq_accr;
                qr_k += dq_accr;
            }
        }

        // 2. Cold-phase / mixed-phase conversions
        if (T_cur <= kTHomFrz) {
            qi_k += qc;
            qc = kR0;
            qg_k += qr_k;
            qr_k = kR0;
        } else if (T_cur < kTFreeze) {
            const Real dT_sup = kTFreeze - T_cur;
            if (qc > kR0) {
                const Real frac = kR1 - exp_r(static_cast<Real>(-5.0e-5) * dT_sup * dt);
                const Real dq_frz_c = clamp_r(qc * frac, kR0, qc);
                qc -= dq_frz_c;
                qi_k += dq_frz_c;
            }
            if (qr_k > kR0) {
                const Real rate_frz_r =
                    static_cast<Real>(1.0e-4) *
                    (exp_r(static_cast<Real>(0.35) * std::min(dT_sup, static_cast<Real>(40.0))) -
                     kR1);
                const Real frac = kR1 - exp_r(-rate_frz_r * dt);
                const Real dq_frz_r = clamp_r(qr_k * frac, kR0, qr_k);
                qr_k -= dq_frz_r;
                qg_k += dq_frz_r;
            }
            if (qs_k > kR0 && qc > kR0) {
                const Real dq_rim_s =
                    clamp_r(static_cast<Real>(1.5) * qc *
                                pow_r(qs_k, static_cast<Real>(0.875)) * dt,
                            kR0, qc);
                qc -= dq_rim_s;
                if (qc > static_cast<Real>(5.0e-4)) {
                    qs_k += static_cast<Real>(0.5) * dq_rim_s;
                    qg_k += static_cast<Real>(0.5) * dq_rim_s;
                } else {
                    qs_k += dq_rim_s;
                }
            }
            if (qg_k > kR0 && qc > kR0) {
                const Real dq_rim_g =
                    clamp_r(static_cast<Real>(2.0) * qc *
                                pow_r(qg_k, static_cast<Real>(0.875)) * dt,
                            kR0, qc);
                qc -= dq_rim_g;
                qg_k += dq_rim_g;
            }
            if (qs_k > kR0 && qr_k > kR0) {
                const Real dq_rcol_s =
                    clamp_r(static_cast<Real>(2.0) * qr_k *
                                pow_r(qs_k, static_cast<Real>(0.8)) * dt,
                            kR0, qr_k);
                qr_k -= dq_rcol_s;
                qg_k += dq_rcol_s;
            }
            if (qg_k > kR0 && qr_k > kR0) {
                const Real dq_rcol_g =
                    clamp_r(static_cast<Real>(1.5) * qr_k *
                                pow_r(qg_k, static_cast<Real>(0.8)) * dt,
                            kR0, qr_k);
                qr_k -= dq_rcol_g;
                qg_k += dq_rcol_g;
            }
            constexpr Real qiThresh = static_cast<Real>(1.0e-4);
            if (qi_k > qiThresh) {
                const Real dq_iauto =
                    clamp_r(static_cast<Real>(1.0e-3) * (qi_k - qiThresh) * dt, kR0, qi_k);
                qi_k -= dq_iauto;
                qs_k += dq_iauto;
            }
            if (qs_k > kR0 && qi_k > kR0) {
                const Real dq_icol_s =
                    clamp_r(qi_k * pow_r(qs_k, static_cast<Real>(0.8)) * dt, kR0, qi_k);
                qi_k -= dq_icol_s;
                qs_k += dq_icol_s;
            }
            const double d_liq_m = (static_cast<double>(qc) + static_cast<double>(qr_k)) - (qc0 + qr0);
            const double d_ice_m =
                (static_cast<double>(qi_k) + static_cast<double>(qs_k) + static_cast<double>(qg_k)) -
                (qi0 + qs0 + qg0);
            T_cur = T_init + static_cast<Real>((kLv_d * d_liq_m + kLs_d * d_ice_m) / kCp_d);
        } else {
            Real rem_mlt = kCp * (T_cur - kTFreeze) / kLf;
            const Real dT_warm = T_cur - kTFreeze;
            if (qi_k > kR0 && rem_mlt > kR0) {
                const Real dq_mlt_i =
                    std::min({qi_k, qi_k * std::min(kR1, static_cast<Real>(0.05) * dT_warm * dt),
                              rem_mlt});
                qi_k -= dq_mlt_i;
                qc += dq_mlt_i;
                rem_mlt -= dq_mlt_i;
            }
            if (qs_k > kR0 && rem_mlt > kR0) {
                const Real dq_mlt_s =
                    std::min({qs_k, qs_k * std::min(kR1, static_cast<Real>(0.002) * dT_warm * dt),
                              rem_mlt});
                qs_k -= dq_mlt_s;
                qr_k += dq_mlt_s;
                rem_mlt -= dq_mlt_s;
            }
            if (qg_k > kR0 && rem_mlt > kR0) {
                const Real dq_mlt_g =
                    std::min({qg_k, qg_k * std::min(kR1, static_cast<Real>(0.0015) * dT_warm * dt),
                              rem_mlt});
                qg_k -= dq_mlt_g;
                qr_k += dq_mlt_g;
                rem_mlt -= dq_mlt_g;
            }
            const double d_liq_m = (static_cast<double>(qc) + static_cast<double>(qr_k)) - (qc0 + qr0);
            const double d_ice_m =
                (static_cast<double>(qi_k) + static_cast<double>(qs_k) + static_cast<double>(qg_k)) -
                (qi0 + qs0 + qg0);
            T_cur = T_init + static_cast<Real>((kLv_d * d_liq_m + kLs_d * d_ice_m) / kCp_d);
        }

        // 3. Rain evaporation & snow/graupel sublimation in subsaturated air
        if (qr_k > kR0) {
            const Real qvs_w = qsat_from_es(p_k, es_water(T_cur));
            if (qv < qvs_w) {
                const Real s_def = qvs_w - qv;
                const Real denom_w = kR1 + lv2_cprv * qvs_w / (T_cur * T_cur);
                const Real dq_evap_r = std::min(
                    {qr_k,
                     static_cast<Real>(1.0e-3) * s_def *
                         pow_r(qr_k, static_cast<Real>(0.525)) * dt,
                     static_cast<Real>(0.5) * s_def / denom_w});
                if (dq_evap_r > kR0) {
                    qr_k -= dq_evap_r;
                    qv += dq_evap_r;
                    T_cur -= (kLv * kInvCp) * dq_evap_r;
                }
            }
        }
        if (T_cur < kTFreeze && (qs_k > kR0 || qg_k > kR0)) {
            const Real qvs_i = qsat_from_es(p_k, es_ice(T_cur));
            if (qv < qvs_i) {
                const Real denom_i = kR1 + ls2_cprv * qvs_i / (T_cur * T_cur);
                if (qs_k > kR0) {
                    const Real s_def_i = qvs_i - qv;
                    const Real dq_sub_s = std::min(
                        {qs_k,
                         static_cast<Real>(5.0e-4) * s_def_i *
                             pow_r(qs_k, static_cast<Real>(0.525)) * dt,
                         static_cast<Real>(0.5) * s_def_i / denom_i});
                    if (dq_sub_s > kR0) {
                        qs_k -= dq_sub_s;
                        qv += dq_sub_s;
                        T_cur -= (kLs * kInvCp) * dq_sub_s;
                    }
                }
                if (qg_k > kR0 && qv < qvs_i) {
                    const Real s_def_i = qvs_i - qv;
                    const Real dq_sub_g = std::min(
                        {qg_k,
                         static_cast<Real>(3.0e-4) * s_def_i *
                             pow_r(qg_k, static_cast<Real>(0.525)) * dt,
                         static_cast<Real>(0.5) * s_def_i / denom_i});
                    if (dq_sub_g > kR0) {
                        qg_k -= dq_sub_g;
                        qv += dq_sub_g;
                        T_cur -= (kLs * kInvCp) * dq_sub_g;
                    }
                }
            }
        }

        // 4. Mixed-phase saturation adjustment
        for (int iter = 0; iter < 2; ++iter) {
            const Real f_liq = liquid_fraction(T_cur);
            const Real L_eff = f_liq * kLv + (kR1 - f_liq) * kLs;
            const Real es_mix = (f_liq >= kR1)
                                    ? es_water(T_cur)
                                    : ((f_liq <= kR0) ? es_ice(T_cur)
                                                      : (f_liq * es_water(T_cur) +
                                                         (kR1 - f_liq) * es_ice(T_cur)));
            const Real qvs = qsat_from_es(p_k, es_mix);
            const Real dqvs_dT = L_eff * qvs / (kRv * T_cur * T_cur);
            const Real denom = kR1 + (L_eff * kInvCp) * dqvs_dT;
            const Real delta = (qv - qvs) / denom;
            if (delta > kR0) {
                const Real cond = std::min(delta, qv);
                const Real d_qc = f_liq * cond;
                const Real d_qi = cond - d_qc;
                qv -= cond;
                qc += d_qc;
                qi_k += d_qi;
                T_cur += (kLv * d_qc + kLs * d_qi) * kInvCp;
            } else if (delta < kR0 && (qc > kR0 || qi_k > kR0)) {
                const Real evap = std::min(-delta, qc + qi_k);
                const Real d_qc = std::min(evap, qc);
                const Real d_qi = std::min(evap - d_qc, qi_k);
                qc -= d_qc;
                qi_k -= d_qi;
                qv += (d_qc + d_qi);
                T_cur -= (kLv * d_qc + kLs * d_qi) * kInvCp;
            }
        }

        // Exact thermodynamic consistency in double for zero enthalpy drift.
        const double d_liq = (static_cast<double>(qc) + static_cast<double>(qr_k)) - (qc0 + qr0);
        const double d_ice =
            (static_cast<double>(qi_k) + static_cast<double>(qs_k) + static_cast<double>(qg_k)) -
            (qi0 + qs0 + qg0);
        const double dT_exact = (kLv_d * d_liq + kLs_d * d_ice) / kCp_d;
        const Real T_final = clamp_r(static_cast<Real>(static_cast<double>(T_init) + dT_exact),
                                     static_cast<Real>(100.0), static_cast<Real>(420.0));

        const Real qv_out = qv > kR0 ? qv : kR0;
        s.qv(k, j, i) = qv_out;
        s.qc(k, j, i) = qc > kR0 ? qc : kR0;
        s.t(k, j, i) = (T_final / pi_k) - kTBase;
        s.temp(k, j, i) = T_final;
        cs.qv[idx] = qv_out;
        cs.T[idx] = T_final;

        cs.qr[k] = qr_k > kR0 ? qr_k : kR0;
        cs.qi[k] = qi_k > kR0 ? qi_k : kR0;
        cs.qs[k] = qs_k > kR0 ? qs_k : kR0;
        cs.qg[k] = qg_k > kR0 ? qg_k : kR0;
    }

    // 5. Sub-stepped vertical sedimentation into rainnc (mm)
    double precip_inc = 0.0;
    precip_inc += sediment_species(nz, dt, cs.dm, cs.rho, v_off, cs.qr, cs.mass, cs.flux, vt_rain);
    precip_inc += sediment_species(nz, dt, cs.dm, cs.rho, v_off, cs.qi, cs.mass, cs.flux, vt_ice);
    precip_inc += sediment_species(nz, dt, cs.dm, cs.rho, v_off, cs.qs, cs.mass, cs.flux, vt_snow);
    precip_inc += sediment_species(nz, dt, cs.dm, cs.rho, v_off, cs.qg, cs.mass, cs.flux, vt_graupel);

    for (int k = 0; k < nz; ++k) {
        s.qr(k, j, i) = cs.qr[k];
        s.qi(k, j, i) = cs.qi[k];
        s.qs(k, j, i) = cs.qs[k];
        s.qg(k, j, i) = cs.qg[k];
    }
    s.rainnc(j, i) = static_cast<Real>(static_cast<double>(s.rainnc(j, i)) + precip_inc);
}

/// Unit-stride cloud-free/subsaturated fast-skip mask across `nv` contiguous columns.
inline void microphysics_strip(DomainState& s, Real dt, int j, int i0, int nv,
                               ColStrip& cs) noexcept {
    const int nz = s.nz;
    int active[kVec] = {};
    int n_active = 0;

    for (int k = 0; k < nz && n_active < nv; ++k) {
        const int off = k * kVec;
        const Real* __restrict__ qc_r = s.qc.row_ptr(k, j) + i0;
        const Real* __restrict__ qr_r = s.qr.row_ptr(k, j) + i0;
        const Real* __restrict__ qi_r = s.qi.row_ptr(k, j) + i0;
        const Real* __restrict__ qs_r = s.qs.row_ptr(k, j) + i0;
        const Real* __restrict__ qg_r = s.qg.row_ptr(k, j) + i0;
        const Real* __restrict__ qv_r = s.qv.row_ptr(k, j) + i0;

        for (int v = 0; v < nv; ++v) {
            if (active[v]) continue;
            const Real qv_raw = qv_r[v];
            if (qc_r[v] != kR0 || qr_r[v] != kR0 || qi_r[v] != kR0 || qs_r[v] != kR0 ||
                qg_r[v] != kR0 || qv_raw < kR0) {
                active[v] = 1;
                ++n_active;
                continue;
            }
            const Real Tk = cs.T[off + v];
            if (qv_raw >= static_cast<Real>(0.98) * qsat_from_es(cs.p[off + v], es_mix_fast(Tk))) {
                active[v] = 1;
                ++n_active;
            }
        }
    }

    if (n_active == 0) return;
    for (int v = 0; v < nv; ++v) {
        if (active[v]) {
            microphysics_col_active(s, dt, j, i0 + v, v, cs);
        }
    }
}

/// Batched `kVec` PBL staggered u-wind diffusion (unit-stride reads/writes + vectorized Thomas).
inline void pbl_u_strip(DomainState& s, Real dt, int j, int i0, int nv,
                        const Real* __restrict__ km_buf,
                        const Real* __restrict__ v0_s,
                        const Real* __restrict__ v0_n,
                        ColStrip& cs) noexcept {
    const int nz = s.nz;
    const int ny = s.ny;
    const int nx = s.nx;
    const Real* __restrict__ mub_r = s.mub.row_ptr(j);
    const Real* __restrict__ mu_r = s.mu.row_ptr(j);
    const Real* __restrict__ mut_r = s.mut.row_ptr(j);
    const Real* __restrict__ ust_r = s.ust.row_ptr(j);

    Real mut_u[kVec], ust_u[kVec], v_at_u[kVec], g_sfc[kVec];
    int il_a[kVec], ir_a[kVec];
    for (int v = 0; v < nv; ++v) {
        const int i = i0 + v;
        const int il = (i > 0) ? (i - 1) : 0;
        const int ir = (i < nx) ? i : (nx - 1);
        il_a[v] = il;
        ir_a[v] = ir;
        Real ml = mut_r[il]; if (ml <= kR0) ml = mub_r[il] + mu_r[il]; if (ml <= kR0) ml = kR1;
        Real mr = mut_r[ir]; if (mr <= kR0) mr = mub_r[ir] + mu_r[ir]; if (mr <= kR0) mr = kR1;
        mut_u[v] = static_cast<Real>(0.5) * (ml + mr);
        ust_u[v] = static_cast<Real>(0.5) * (ust_r[il] + ust_r[ir]);
        v_at_u[v] = static_cast<Real>(0.25) * (v0_s[il] + v0_n[il] + v0_s[ir] + v0_n[ir]);
    }

    for (int k = 0; k < nz; ++k) {
        const int off = k * kVec;
        const Real c1 = s.c1h(k);
        const Real c2 = s.c2h(k);
        const Real dnw_g = std::abs(s.dnw(k)) * kInvG;
        const Real* __restrict__ ur = s.u.row_ptr(k, j) + i0;
        const Real* __restrict__ rr = s.rho.row_ptr(k, j);
        const Real* __restrict__ zr = s.z.row_ptr(k, j);
        for (int v = 0; v < nv; ++v) {
            const int il = il_a[v];
            const int ir = ir_a[v];
            cs.th[off + v] = ur[v];
            cs.dm[off + v] = std::max(static_cast<Real>(1e-6), (c1 * mut_u[v] + c2) * dnw_g);
            Real rk = static_cast<Real>(0.5) * (rr[il] + rr[ir]);
            if (rk <= static_cast<Real>(1e-4)) rk = kR1;
            cs.rho[off + v] = rk;
            cs.z[off + v] = static_cast<Real>(0.5) * (zr[il] + zr[ir]);
        }
    }

#pragma omp simd
    for (int v = 0; v < nv; ++v) {
        const Real ws = std::max(kR1, sqrt_r(cs.th[v] * cs.th[v] + v_at_u[v] * v_at_u[v]));
        g_sfc[v] = cs.rho[v] * ust_u[v] * ust_u[v] / ws;
    }

    for (int k = 0; k < nz - 1; ++k) {
        const int off = k * kVec;
        const int off1 = (k + 1) * kVec;
        const Real* __restrict__ km_r = km_buf + static_cast<std::size_t>(k) * ny * nx +
                                        static_cast<std::size_t>(j) * nx;
        for (int v = 0; v < nv; ++v) {
            const Real dz_half = std::max(kR1, cs.z[off1 + v] - cs.z[off + v]);
            const Real rho_half = static_cast<Real>(0.5) * (cs.rho[off + v] + cs.rho[off1 + v]);
            const Real km = static_cast<Real>(0.5) * (km_r[il_a[v]] + km_r[ir_a[v]]);
            cs.gm[off + v] = rho_half * km / dz_half;
        }
    }

    diffuse_wind_strip_implicit(nz, nv, dt, cs.dm, cs.gm, g_sfc, cs.th, cs.th_new, cs.a, cs.b,
                                cs.c, cs.rhs);
    const Real inv_dt = kR1 / dt;
    for (int k = 0; k < nz; ++k) {
        const int off = k * kVec;
        Real* __restrict__ ut_r = s.pbl_u_tend.row_ptr(k, j) + i0;
        Real* __restrict__ u_r = s.u.row_ptr(k, j) + i0;
#pragma omp simd
        for (int v = 0; v < nv; ++v) {
            const Real un = cs.th_new[off + v];
            ut_r[v] = (un - cs.th[off + v]) * inv_dt;
            u_r[v] = un;
        }
    }
}

/// Batched `kVec` PBL staggered v-wind diffusion (unit-stride reads/writes + vectorized Thomas).
inline void pbl_v_strip(DomainState& s, Real dt, int j, int i0, int nv,
                        const Real* __restrict__ km_buf,
                        const Real* __restrict__ u0_s,
                        const Real* __restrict__ u0_n,
                        ColStrip& cs) noexcept {
    const int nz = s.nz;
    const int ny = s.ny;
    const int nx = s.nx;
    const int js = (j > 0) ? (j - 1) : 0;
    const int jn = (j < ny) ? j : (ny - 1);

    const Real* __restrict__ mub_s = s.mub.row_ptr(js) + i0;
    const Real* __restrict__ mub_n = s.mub.row_ptr(jn) + i0;
    const Real* __restrict__ mu_s = s.mu.row_ptr(js) + i0;
    const Real* __restrict__ mu_n = s.mu.row_ptr(jn) + i0;
    const Real* __restrict__ mut_s = s.mut.row_ptr(js) + i0;
    const Real* __restrict__ mut_n = s.mut.row_ptr(jn) + i0;
    const Real* __restrict__ ust_s = s.ust.row_ptr(js) + i0;
    const Real* __restrict__ ust_n = s.ust.row_ptr(jn) + i0;

    Real mut_v[kVec], ust_v[kVec], u_at_v[kVec], g_sfc[kVec];
#pragma omp simd
    for (int v = 0; v < nv; ++v) {
        Real ms = mut_s[v]; if (ms <= kR0) ms = mub_s[v] + mu_s[v]; if (ms <= kR0) ms = kR1;
        Real mn = mut_n[v]; if (mn <= kR0) mn = mub_n[v] + mu_n[v]; if (mn <= kR0) mn = kR1;
        mut_v[v] = static_cast<Real>(0.5) * (ms + mn);
        ust_v[v] = static_cast<Real>(0.5) * (ust_s[v] + ust_n[v]);
        u_at_v[v] = static_cast<Real>(0.25) *
                    (u0_s[i0 + v] + u0_s[i0 + v + 1] + u0_n[i0 + v] + u0_n[i0 + v + 1]);
    }

    for (int k = 0; k < nz; ++k) {
        const int off = k * kVec;
        const Real c1 = s.c1h(k);
        const Real c2 = s.c2h(k);
        const Real dnw_g = std::abs(s.dnw(k)) * kInvG;
        const Real* __restrict__ vr = s.v.row_ptr(k, j) + i0;
        const Real* __restrict__ rs = s.rho.row_ptr(k, js) + i0;
        const Real* __restrict__ rn = s.rho.row_ptr(k, jn) + i0;
        const Real* __restrict__ zs = s.z.row_ptr(k, js) + i0;
        const Real* __restrict__ zn = s.z.row_ptr(k, jn) + i0;
#pragma omp simd
        for (int v = 0; v < nv; ++v) {
            cs.th[off + v] = vr[v];
            cs.dm[off + v] = std::max(static_cast<Real>(1e-6), (c1 * mut_v[v] + c2) * dnw_g);
            Real rk = static_cast<Real>(0.5) * (rs[v] + rn[v]);
            if (rk <= static_cast<Real>(1e-4)) rk = kR1;
            cs.rho[off + v] = rk;
            cs.z[off + v] = static_cast<Real>(0.5) * (zs[v] + zn[v]);
        }
    }

#pragma omp simd
    for (int v = 0; v < nv; ++v) {
        const Real ws = std::max(kR1, sqrt_r(u_at_v[v] * u_at_v[v] + cs.th[v] * cs.th[v]));
        g_sfc[v] = cs.rho[v] * ust_v[v] * ust_v[v] / ws;
    }

    for (int k = 0; k < nz - 1; ++k) {
        const int off = k * kVec;
        const int off1 = (k + 1) * kVec;
        const Real* __restrict__ kms = km_buf + static_cast<std::size_t>(k) * ny * nx +
                                       static_cast<std::size_t>(js) * nx + i0;
        const Real* __restrict__ kmn = km_buf + static_cast<std::size_t>(k) * ny * nx +
                                       static_cast<std::size_t>(jn) * nx + i0;
#pragma omp simd
        for (int v = 0; v < nv; ++v) {
            const Real dz_half = std::max(kR1, cs.z[off1 + v] - cs.z[off + v]);
            const Real rho_half = static_cast<Real>(0.5) * (cs.rho[off + v] + cs.rho[off1 + v]);
            const Real km = static_cast<Real>(0.5) * (kms[v] + kmn[v]);
            cs.gm[off + v] = rho_half * km / dz_half;
        }
    }

    diffuse_wind_strip_implicit(nz, nv, dt, cs.dm, cs.gm, g_sfc, cs.th, cs.th_new, cs.a, cs.b,
                                cs.c, cs.rhs);
    const Real inv_dt = kR1 / dt;
    for (int k = 0; k < nz; ++k) {
        const int off = k * kVec;
        Real* __restrict__ vt_r = s.pbl_v_tend.row_ptr(k, j) + i0;
        Real* __restrict__ v_r = s.v.row_ptr(k, j) + i0;
#pragma omp simd
        for (int v = 0; v < nv; ++v) {
            const Real vn = cs.th_new[off + v];
            vt_r[v] = (vn - cs.th[off + v]) * inv_dt;
            v_r[v] = vn;
        }
    }
}

inline void surface_diag_strip(DomainState& s, int j, int i0, int nv) noexcept {
    const Real* __restrict__ xl = s.xland.row_ptr(j) + i0;
    const Real* __restrict__ pb0 = s.pb.row_ptr(0, j) + i0;
    const Real* __restrict__ p0 = s.p.row_ptr(0, j) + i0;
    const Real* __restrict__ t0 = s.t.row_ptr(0, j) + i0;
    const Real* __restrict__ qv0 = s.qv.row_ptr(0, j) + i0;
    const Real* __restrict__ z0_lev = s.z.row_ptr(0, j) + i0;
    const Real* __restrict__ hgt = s.hgt.row_ptr(j) + i0;
    const Real* __restrict__ z0_r = s.z0.row_ptr(j) + i0;
    const Real* __restrict__ tsk_r = s.tsk.row_ptr(j) + i0;
    const Real* __restrict__ u0 = s.u.row_ptr(0, j) + i0;
    const Real* __restrict__ v0s = s.v.row_ptr(0, j) + i0;
    const Real* __restrict__ v0n = s.v.row_ptr(0, j + 1) + i0;
    Real* __restrict__ psfc = s.psfc.row_ptr(j) + i0;
    Real* __restrict__ t2 = s.t2.row_ptr(j) + i0;
    Real* __restrict__ u10 = s.u10.row_ptr(j) + i0;
    Real* __restrict__ v10 = s.v10.row_ptr(j) + i0;

#pragma omp simd
    for (int v = 0; v < nv; ++v) {
        const bool is_water = xl[v] >= static_cast<Real>(1.5);
        const Real pt = pb0[v] + p0[v];
        const Real p_0 = pt > static_cast<Real>(100.0) ? pt : static_cast<Real>(100.0);
        const Real pi_0 = fast_exner(p_0);
        const Real T_0 = clamp_r((t0[v] + kTBase) * pi_0,
                                 static_cast<Real>(180.0), static_cast<Real>(350.0));
        const Real qv_0 = qv0[v] > kR0 ? qv0[v] : kR0;
        const Real Tv_0 = clamp_r(T_0 * (kR1 + kEp1 * qv_0),
                                  static_cast<Real>(180.0), static_cast<Real>(360.0));
        const Real z_1_raw = z0_lev[v] - hgt[v];
        const Real z_1_p = z_1_raw > kR0 ? z_1_raw : kR0;
        const Real z_1 = z_1_raw > static_cast<Real>(2.5) ? z_1_raw : static_cast<Real>(2.5);
        const Real z0 = is_water ? static_cast<Real>(1.0e-4)
                                 : clamp_r(z0_r[v], static_cast<Real>(1e-4), static_cast<Real>(2.0));
        const Real tsk = clamp_r(tsk_r[v], static_cast<Real>(180.0), static_cast<Real>(350.0));

        psfc[v] = clamp_r(p_0 * exp_r(kG * z_1_p / (kRd * Tv_0)),
                          static_cast<Real>(30000.0), static_cast<Real>(115000.0));
        const Real w_2m =
            clamp_r(log_r(static_cast<Real>(2.0) / z0 + kR1) / log_r(z_1 / z0 + kR1),
                    static_cast<Real>(0.1), static_cast<Real>(0.9));
        t2[v] = tsk + w_2m * (T_0 - tsk);
        const Real f_10m =
            clamp_r(log_r(static_cast<Real>(10.0) / z0 + kR1) /
                        log_r(std::max(static_cast<Real>(10.5), z_1) / z0 + kR1),
                    static_cast<Real>(0.3), kR1);
        u10[v] = static_cast<Real>(0.5) * (u0[v] + u0[v + 1]) * f_10m;
        v10[v] = static_cast<Real>(0.5) * (v0s[v] + v0n[v]) * f_10m;
    }
}

}  // namespace

void step_microphysics(DomainState& s, Real dt) {
    if (dt <= kR0) return;
    const int nz = s.nz;
    const int ny = s.ny;
    const int nx = s.nx;

#pragma omp parallel
    {
        ColStrip cs(nz);
#pragma omp for schedule(static)
        for (int j = 0; j < ny; ++j) {
            for (int i0 = 0; i0 < nx; i0 += kVec) {
                const int nv = std::min(kVec, nx - i0);
                load_strip_thermo(s, j, i0, nv, kR0, cs);
                microphysics_strip(s, dt, j, i0, nv, cs);
            }
        }
    }
}

void step_radiation(DomainState& s, Real /*dt_rad*/, double sim_time_s, int julian_day) {
    const int nz = s.nz;
    const int ny = s.ny;
    const int nx = s.nx;

    const double doy = static_cast<double>(julian_day);
    constexpr double kPi_d = 3.14159265358979323846;
    constexpr double kDeg2Rad_d = kPi_d / 180.0;
    const double decl_d = 23.44 * kDeg2Rad_d * std::sin(2.0 * kPi_d * (284.0 + doy) / 365.0);
    const Real sin_decl = static_cast<Real>(std::sin(decl_d));
    const Real cos_decl = static_cast<Real>(std::cos(decl_d));
    const Real ecc_fac = static_cast<Real>(1.0 + 0.033 * std::cos(2.0 * kPi_d * doy / 365.0));
    const Real s0_ecc = kSolarConst * ecc_fac;
    const double utc_hour = std::fmod(12.0 + sim_time_s / 3600.0, 24.0);
    constexpr Real sw_cap = static_cast<Real>(20.0 / 86400.0);
    constexpr Real lw_cool_cap = static_cast<Real>(-30.0 / 86400.0);
    constexpr Real lw_heat_cap = static_cast<Real>(15.0 / 86400.0);

#pragma omp parallel
    {
        RadWork w(nz);
#pragma omp for collapse(2) schedule(static)
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const Real mut_ij = column_mut(s, j, i);
                const Real lat_rad = s.xlat(j, i) * kDeg2Rad;
                const double lon_deg = static_cast<double>(s.xlong(j, i));

                double solar_hour = std::fmod(utc_hour + lon_deg / 15.0, 24.0);
                if (solar_hour < 0.0) solar_hour += 24.0;
                const Real hour_angle = static_cast<Real>((solar_hour - 12.0) * 15.0 * kDeg2Rad_d);
                const Real cos_z = std::sin(lat_rad) * sin_decl +
                                   std::cos(lat_rad) * cos_decl * std::cos(hour_angle);

                for (int k = 0; k < nz; ++k) {
                    const Real p_k = cell_pressure(s, k, j, i);
                    const Real pi_k = fast_exner(p_k);
                    w.T[k] = clamp_r((s.t(k, j, i) + kTBase) * pi_k,
                                     static_cast<Real>(150.0), static_cast<Real>(360.0));
                    const Real dm_k = cell_dm(s, k, mut_ij);
                    w.dm[k] = dm_k;
                    const Real qv_k = std::max(kR0, s.qv(k, j, i));
                    const Real qc_k = std::max(kR0, s.qc(k, j, i));
                    const Real qi_k = std::max(kR0, s.qi(k, j, i));
                    const Real qs_k = std::max(kR0, s.qs(k, j, i));
                    const Real qcld_k = qc_k + qi_k + qs_k;
                    const Real dp_k = dm_k * kG;
                    const Real tau_lw = static_cast<Real>(0.08) * dm_k * qv_k +
                                        static_cast<Real>(0.03) * (dp_k * kInvP0) +
                                        ((qcld_k > kR0) ? (static_cast<Real>(80.0) * dm_k * qcld_k) : kR0);
                    w.eps[k] = kR1 - exp_r(-std::min(tau_lw, static_cast<Real>(20.0)));
                }

                Real f_sw = kR0;
                if (cos_z > kR0) {
                    const Real mu0 = std::max(static_cast<Real>(0.08), cos_z);
                    const Real inv_mu0 = kR1 / mu0;
                    Real f_sw_clear = s0_ecc * cos_z;
                    Real tau_cld_cum = kR0;
                    for (int k = nz - 1; k >= 0; --k) {
                        const Real dm_k = w.dm[k];
                        const Real dp_k = dm_k * kG;
                        const Real qv_k = std::max(kR0, s.qv(k, j, i));
                        const Real qc_k = std::max(kR0, s.qc(k, j, i));
                        const Real qice_k = std::max(kR0, s.qi(k, j, i)) +
                                            std::max(kR0, s.qs(k, j, i));
                        const Real tau_cld =
                            (qc_k > kR0 || qice_k > kR0)
                                ? (static_cast<Real>(150.0) * dm_k * qc_k +
                                   static_cast<Real>(60.0) * dm_k * qice_k)
                                : kR0;
                        const Real tau_abs = static_cast<Real>(0.03) * (dp_k * kInvP0) +
                                             static_cast<Real>(0.008) * dm_k * qv_k;
                        const Real trans_abs =
                            exp_r(-std::min(tau_abs * inv_mu0, static_cast<Real>(10.0)));
                        const Real t_cld_above =
                            (tau_cld_cum > kR0)
                                ? (kR1 / (kR1 + static_cast<Real>(0.075) * tau_cld_cum * inv_mu0))
                                : kR1;
                        const Real f_abs = f_sw_clear * t_cld_above * (kR1 - trans_abs);
                        s.sw_tend(k, j, i) = clamp_r(f_abs / (kCp * dm_k), kR0, sw_cap);
                        f_sw_clear *= trans_abs;
                        tau_cld_cum += tau_cld;
                    }
                    f_sw = (tau_cld_cum > kR0)
                               ? (f_sw_clear / (kR1 + static_cast<Real>(0.075) * tau_cld_cum * inv_mu0))
                               : f_sw_clear;
                } else {
                    for (int k = 0; k < nz; ++k) s.sw_tend(k, j, i) = kR0;
                }
                s.swdown(j, i) = std::max(kR0, f_sw);

                const Real tsk =
                    clamp_r(s.tsk(j, i), static_cast<Real>(180.0), static_cast<Real>(350.0));
                const Real emiss_sfc = clamp_r(s.emiss(j, i), static_cast<Real>(0.8), kR1);
                const Real tsk2 = tsk * tsk;
                w.fup[0] = emiss_sfc * kSigmaSB * tsk2 * tsk2;
                for (int k = 0; k < nz; ++k) {
                    const Real t2 = w.T[k] * w.T[k];
                    const Real bb = kSigmaSB * t2 * t2;
                    w.fup[k + 1] = (kR1 - w.eps[k]) * w.fup[k] + w.eps[k] * bb;
                }
                w.fdn[nz] = kR0;
                for (int k = nz - 1; k >= 0; --k) {
                    const Real t2 = w.T[k] * w.T[k];
                    const Real bb = kSigmaSB * t2 * t2;
                    w.fdn[k] = (kR1 - w.eps[k]) * w.fdn[k + 1] + w.eps[k] * bb;
                }
                s.glw(j, i) = std::max(kR0, w.fdn[0]);
                for (int k = 0; k < nz; ++k) {
                    const Real d_net = (w.fup[k] - w.fup[k + 1]) + (w.fdn[k + 1] - w.fdn[k]);
                    s.lw_tend(k, j, i) = clamp_r(d_net / (kCp * w.dm[k]), lw_cool_cap, lw_heat_cap);
                }
            }
        }
    }
}

void step_surface_and_soil(DomainState& s, Real dt) {
    if (dt <= kR0) return;
    const int ny = s.ny;
    const int nx = s.nx;

    Real dz_soil[4] = {static_cast<Real>(0.1), static_cast<Real>(0.3),
                       static_cast<Real>(0.6), static_cast<Real>(1.0)};
    for (int k = 0; k < 4 && k < s.dzs.size(); ++k) {
        if (s.dzs(k) > static_cast<Real>(0.01)) dz_soil[k] = s.dzs(k);
    }

#pragma omp parallel for collapse(2) schedule(static)
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const Real p_0 = cell_pressure(s, 0, j, i);
            const Real pi_0 = fast_exner(p_0);
            const Real theta_a = s.t(0, j, i) + kTBase;
            const Real T_a = theta_a * pi_0;
            const Real qv_a = std::max(kR0, s.qv(0, j, i));
            const Real rho_0 = cell_rho(s, 0, j, i, p_0, T_a, qv_a);
            const Real z_1_raw = s.z(0, j, i) - s.hgt(j, i);
            const Real u_0 = static_cast<Real>(0.5) * (s.u(0, j, i) + s.u(0, j, i + 1));
            const Real v_0 = static_cast<Real>(0.5) * (s.v(0, j, i) + s.v(0, j + 1, i));
            surface_and_soil_col(s, dt, j, i, dz_soil, p_0, pi_0, theta_a, qv_a, rho_0, z_1_raw,
                                 u_0, v_0);
        }
    }
}

void step_pbl(DomainState& s, Real dt) {
    if (dt <= kR0) return;
    const int nz = s.nz;
    const int ny = s.ny;
    const int nx = s.nx;

    const std::size_t km_n = static_cast<std::size_t>(nz) * static_cast<std::size_t>(ny) *
                             static_cast<std::size_t>(nx);
    const std::size_t u0_n = static_cast<std::size_t>(ny) * static_cast<std::size_t>(nx + 1);
    const std::size_t v0_n = static_cast<std::size_t>(ny + 1) * static_cast<std::size_t>(nx);
    auto km_buf = std::make_unique_for_overwrite<Real[]>(km_n);
    auto u0_buf = std::make_unique_for_overwrite<Real[]>(u0_n);
    auto v0_buf = std::make_unique_for_overwrite<Real[]>(v0_n);
    std::memcpy(u0_buf.get(), s.u.plane_ptr(0), u0_n * sizeof(Real));
    std::memcpy(v0_buf.get(), s.v.plane_ptr(0), v0_n * sizeof(Real));

    const int u_stride = nx + 1;
    const int v_stride = nx;
    const Real* __restrict__ u0_p = u0_buf.get();
    const Real* __restrict__ v0_p = v0_buf.get();
    Real* __restrict__ km_p = km_buf.get();

#pragma omp parallel
    {
        ColStrip cs(nz);
#pragma omp for schedule(static)
        for (int j = 0; j < ny; ++j) {
            const Real* __restrict__ u0_row = u0_p + static_cast<std::size_t>(j) * u_stride;
            const Real* __restrict__ v0_s = v0_p + static_cast<std::size_t>(j) * v_stride;
            const Real* __restrict__ v0_n = v0_p + static_cast<std::size_t>(j + 1) * v_stride;
            for (int i0 = 0; i0 < nx; i0 += kVec) {
                const int nv = std::min(kVec, nx - i0);
                load_strip_thermo(s, j, i0, nv, kR0, cs);
                pbl_mass_strip(s, dt, j, i0, nv, cs, km_p, u0_row, v0_s, v0_n);
            }
        }
#pragma omp for schedule(static) nowait
        for (int j = 0; j < ny; ++j) {
            const Real* __restrict__ v0_s = v0_p + static_cast<std::size_t>(j) * v_stride;
            const Real* __restrict__ v0_n = v0_p + static_cast<std::size_t>(j + 1) * v_stride;
            for (int i0 = 0; i0 <= nx; i0 += kVec) {
                const int nv = std::min(kVec, (nx + 1) - i0);
                pbl_u_strip(s, dt, j, i0, nv, km_p, v0_s, v0_n, cs);
            }
        }
#pragma omp for schedule(static)
        for (int j = 0; j <= ny; ++j) {
            const int js = (j > 0) ? (j - 1) : 0;
            const int jn = (j < ny) ? j : (ny - 1);
            const Real* __restrict__ u0_s = u0_p + static_cast<std::size_t>(js) * u_stride;
            const Real* __restrict__ u0_n = u0_p + static_cast<std::size_t>(jn) * u_stride;
            for (int i0 = 0; i0 < nx; i0 += kVec) {
                const int nv = std::min(kVec, nx - i0);
                pbl_v_strip(s, dt, j, i0, nv, km_p, u0_s, u0_n, cs);
            }
        }
    }
}

void step_cumulus(DomainState& s, Real dt) {
    const int nz = s.nz;
    const int ny = s.ny;
    const int nx = s.nx;

    s.cu_t_tend.zero();
    s.cu_qv_tend.zero();
    s.cu_qc_tend.zero();
    if (dt <= kR0) return;

    const Real scale_fac =
        clamp_r((s.dx - static_cast<Real>(2000.0)) / static_cast<Real>(7000.0), kR0, kR1);
    if (scale_fac <= kR0) return;

#pragma omp parallel
    {
        ColStrip cs(nz);
#pragma omp for schedule(static)
        for (int j = 0; j < ny; ++j) {
            for (int i0 = 0; i0 < nx; i0 += kVec) {
                const int nv = std::min(kVec, nx - i0);
                load_strip_thermo(s, j, i0, nv, kR0, cs);
                for (int v = 0; v < nv; ++v) {
                    cumulus_col(s, dt, j, i0 + v, v, scale_fac, cs);
                }
            }
        }
    }
}

void update_surface_diagnostics(DomainState& s) {
    const int ny = s.ny;
    const int nx = s.nx;

#pragma omp parallel for schedule(static)
    for (int j = 0; j < ny; ++j) {
        for (int i0 = 0; i0 < nx; i0 += kVec) {
            const int nv = std::min(kVec, nx - i0);
            surface_diag_strip(s, j, i0, nv);
        }
    }
}

void step_physics(DomainState& s, Real dt, double sim_time_s, bool do_radiation,
                  const DomainConfig& cfg) {
    if (do_radiation) {
        const Real dt_rad = cfg.radt_min * static_cast<Real>(60.0);
        step_radiation(s, dt_rad, sim_time_s, cfg.julian_day);
    }

    if (dt <= kR0) {
        if (cfg.cu_physics == 0) {
            s.cu_t_tend.zero();
            s.cu_qv_tend.zero();
            s.cu_qc_tend.zero();
        }
        update_surface_diagnostics(s);
        return;
    }

    const int nz = s.nz;
    const int ny = s.ny;
    const int nx = s.nx;

    Real dz_soil[4] = {static_cast<Real>(0.1), static_cast<Real>(0.3),
                       static_cast<Real>(0.6), static_cast<Real>(1.0)};
    for (int k = 0; k < 4 && k < s.dzs.size(); ++k) {
        if (s.dzs(k) > static_cast<Real>(0.01)) dz_soil[k] = s.dzs(k);
    }

    const bool do_cu = (cfg.cu_physics != 0);
    const Real cu_scale =
        do_cu ? clamp_r((s.dx - static_cast<Real>(2000.0)) / static_cast<Real>(7000.0), kR0, kR1)
              : kR0;
    const bool run_cu_col = do_cu && (cu_scale > kR0);
    // Fast contiguous memset zero (avoids 40 KB strided per-k writes inside cumulus_col).
    s.cu_t_tend.zero();
    s.cu_qv_tend.zero();
    s.cu_qc_tend.zero();

    const std::size_t km_n = static_cast<std::size_t>(nz) * static_cast<std::size_t>(ny) *
                             static_cast<std::size_t>(nx);
    const std::size_t u0_n = static_cast<std::size_t>(ny) * static_cast<std::size_t>(nx + 1);
    const std::size_t v0_n = static_cast<std::size_t>(ny + 1) * static_cast<std::size_t>(nx);
    auto km_buf = std::make_unique_for_overwrite<Real[]>(km_n);
    auto u0_buf = std::make_unique_for_overwrite<Real[]>(u0_n);
    auto v0_buf = std::make_unique_for_overwrite<Real[]>(v0_n);
    std::memcpy(u0_buf.get(), s.u.plane_ptr(0), u0_n * sizeof(Real));
    std::memcpy(v0_buf.get(), s.v.plane_ptr(0), v0_n * sizeof(Real));

    const int u_stride = nx + 1;
    const int v_stride = nx;
    const Real* __restrict__ u0_p = u0_buf.get();
    const Real* __restrict__ v0_p = v0_buf.get();
    Real* __restrict__ km_p = km_buf.get();

    // Single persistent OpenMP parallel region with cache-line-aligned `kVec` strips:
    // radiation tend -> surface/soil -> PBL mass -> cumulus -> microphysics (fast-skip)
    // -> staggered PBL u/v (immutable wind snapshots, nowait) -> surface diagnostics.
#pragma omp parallel
    {
        ColStrip cs(nz);

#pragma omp for schedule(static)
        for (int j = 0; j < ny; ++j) {
            const Real* __restrict__ u0_row = u0_p + static_cast<std::size_t>(j) * u_stride;
            const Real* __restrict__ v0_s = v0_p + static_cast<std::size_t>(j) * v_stride;
            const Real* __restrict__ v0_n = v0_p + static_cast<std::size_t>(j + 1) * v_stride;
            for (int i0 = 0; i0 < nx; i0 += kVec) {
                const int nv = std::min(kVec, nx - i0);
                load_strip_thermo(s, j, i0, nv, dt, cs);

                for (int v = 0; v < nv; ++v) {
                    const int i = i0 + v;
                    const Real u_0 = static_cast<Real>(0.5) * (u0_row[i] + u0_row[i + 1]);
                    const Real v_0 = static_cast<Real>(0.5) * (v0_s[i] + v0_n[i]);
                    surface_and_soil_col(s, dt, j, i, dz_soil, cs.p[v], cs.pi[v], cs.th[v],
                                         cs.qv[v], cs.rho[v], cs.z[v], u_0, v_0);
                }

                pbl_mass_strip(s, dt, j, i0, nv, cs, km_p, u0_row, v0_s, v0_n);

                if (run_cu_col) {
                    for (int v = 0; v < nv; ++v) {
                        cumulus_col(s, dt, j, i0 + v, v, cu_scale, cs);
                    }
                }

                microphysics_strip(s, dt, j, i0, nv, cs);
            }
        }

#pragma omp for schedule(static) nowait
        for (int j = 0; j < ny; ++j) {
            const Real* __restrict__ v0_s = v0_p + static_cast<std::size_t>(j) * v_stride;
            const Real* __restrict__ v0_n = v0_p + static_cast<std::size_t>(j + 1) * v_stride;
            for (int i0 = 0; i0 <= nx; i0 += kVec) {
                const int nv = std::min(kVec, (nx + 1) - i0);
                pbl_u_strip(s, dt, j, i0, nv, km_p, v0_s, v0_n, cs);
            }
        }
#pragma omp for schedule(static)
        for (int j = 0; j <= ny; ++j) {
            const int js = (j > 0) ? (j - 1) : 0;
            const int jn = (j < ny) ? j : (ny - 1);
            const Real* __restrict__ u0_s = u0_p + static_cast<std::size_t>(js) * u_stride;
            const Real* __restrict__ u0_n = u0_p + static_cast<std::size_t>(jn) * u_stride;
            for (int i0 = 0; i0 < nx; i0 += kVec) {
                const int nv = std::min(kVec, nx - i0);
                pbl_v_strip(s, dt, j, i0, nv, km_p, u0_s, u0_n, cs);
            }
        }

#pragma omp for schedule(static)
        for (int j = 0; j < ny; ++j) {
            for (int i0 = 0; i0 < nx; i0 += kVec) {
                const int nv = std::min(kVec, nx - i0);
                surface_diag_strip(s, j, i0, nv);
            }
        }
    }
}

}  // namespace wrf
