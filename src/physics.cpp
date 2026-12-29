#include "physics.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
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

// Double constants for exact conservation & 2-moment PSD moment arithmetic.
constexpr double kPi_d = 3.14159265358979323846;
constexpr double kG_d = static_cast<double>(phys_const::g);
constexpr double kRd_d = static_cast<double>(phys_const::Rd);
constexpr double kRv_d = static_cast<double>(phys_const::Rv);
constexpr double kCp_d = static_cast<double>(phys_const::Cp);
constexpr double kLv_d = static_cast<double>(phys_const::Lv);
constexpr double kLf_d = static_cast<double>(phys_const::Lf);
constexpr double kLs_d = kLv_d + kLf_d;
constexpr double kEp2_d = kRd_d / kRv_d;
constexpr double kTFreeze_d = 273.15;
constexpr double kTHomFrz_d = 233.15;

// STATSGO soil lookup table (isltyp 1..12).
struct SoilProps {
    Real smcmax;
    Real smcref;
    Real smcwlt;
    Real k_dry;
    Real k_sat;
};

constexpr SoilProps kSoilTable[12] = {
    {0.395f, 0.236f, 0.010f, 0.27f, 1.90f},  // 1: Sand
    {0.421f, 0.283f, 0.028f, 0.26f, 1.80f},  // 2: Loamy Sand
    {0.434f, 0.312f, 0.047f, 0.25f, 1.75f},  // 3: Sandy Loam
    {0.476f, 0.360f, 0.084f, 0.22f, 1.50f},  // 4: Silt Loam
    {0.476f, 0.360f, 0.084f, 0.22f, 1.50f},  // 5: Silt
    {0.439f, 0.329f, 0.066f, 0.25f, 1.70f},  // 6: Loam
    {0.404f, 0.314f, 0.067f, 0.26f, 1.65f},  // 7: Sandy Clay Loam
    {0.464f, 0.387f, 0.120f, 0.22f, 1.40f},  // 8: Silty Clay Loam
    {0.465f, 0.382f, 0.103f, 0.22f, 1.45f},  // 9: Clay Loam
    {0.406f, 0.338f, 0.100f, 0.24f, 1.50f},  // 10: Sandy Clay
    {0.468f, 0.404f, 0.126f, 0.20f, 1.35f},  // 11: Silty Clay
    {0.468f, 0.412f, 0.138f, 0.20f, 1.30f},  // 12: Clay
};

// MODIS/USGS vegetation lookup table (ivgtyp 1..20).
struct VegProps {
    Real r_cmin;
    Real z0_veg;
    Real lai_ref;
    Real albedo_ref;
};

constexpr VegProps kVegTable[20] = {
    {125.0f, 0.50f, 4.0f, 0.12f},  // 1: Evergreen Needleleaf Forest
    {150.0f, 0.55f, 4.5f, 0.13f},  // 2: Evergreen Broadleaf Forest
    {125.0f, 0.50f, 3.0f, 0.15f},  // 3: Deciduous Needleleaf Forest
    {100.0f, 0.50f, 3.5f, 0.16f},  // 4: Deciduous Broadleaf Forest
    {125.0f, 0.50f, 3.5f, 0.14f},  // 5: Mixed Forest
    {150.0f, 0.20f, 2.0f, 0.18f},  // 6: Closed Shrublands
    {170.0f, 0.10f, 1.2f, 0.22f},  // 7: Open Shrublands
    {100.0f, 0.30f, 2.5f, 0.17f},  // 8: Woody Savannas
    {70.0f,  0.15f, 2.0f, 0.20f},  // 9: Savannas
    {45.0f,  0.08f, 2.2f, 0.19f},  // 10: Grasslands
    {60.0f,  0.15f, 2.5f, 0.14f},  // 11: Permanent Wetlands
    {40.0f,  0.10f, 2.8f, 0.18f},  // 12: Croplands
    {200.0f, 0.60f, 1.0f, 0.15f},  // 13: Urban & Built-Up
    {50.0f,  0.14f, 2.5f, 0.18f},  // 14: Cropland/Natural Mosaic
    {999.0f, 0.01f, 0.1f, 0.70f},  // 15: Snow & Ice
    {999.0f, 0.01f, 0.1f, 0.30f},  // 16: Barren / Sparsely Vegetated
    {999.0f, 0.0001f, 0.1f, 0.08f}, // 17: Water
    {120.0f, 0.08f, 1.5f, 0.17f},  // 18: Wooded Tundra
    {150.0f, 0.05f, 1.0f, 0.19f},  // 19: Mixed Tundra
    {250.0f, 0.02f, 0.5f, 0.22f},  // 20: Barren Tundra
};

inline Real clamp_r(Real x, Real lo, Real hi) noexcept {
    return x < lo ? lo : (x > hi ? hi : x);
}

inline double clamp_d(double x, double lo, double hi) noexcept {
    return x < lo ? lo : (x > hi ? hi : x);
}

inline const SoilProps& get_soil_props(int isltyp) noexcept {
    const int idx = (isltyp < 1) ? 5 : (isltyp > 12 ? 11 : (isltyp - 1));
    return kSoilTable[idx];
}

inline const VegProps& get_veg_props(int ivgtyp) noexcept {
    const int idx = (ivgtyp < 1) ? 9 : (ivgtyp > 20 ? 19 : (ivgtyp - 1));
    return kVegTable[idx];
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

inline double es_water_d(double T) noexcept {
    const double Tc = clamp_d(T, 150.0, 380.0);
    return 611.2 * std::exp(17.67 * (Tc - kTFreeze_d) / (Tc - 29.65));
}

inline double es_ice_d(double T) noexcept {
    const double Tc = clamp_d(T, 130.0, 300.0);
    return 611.2 * std::exp(21.8745584 * (Tc - kTFreeze_d) / (Tc - 7.66));
}

inline double liquid_fraction_d(double T) noexcept {
    if (T >= kTFreeze_d) return 1.0;
    if (T <= kTHomFrz_d) return 0.0;
    return (T - kTHomFrz_d) / (kTFreeze_d - kTHomFrz_d);
}

inline double qsat_from_es_d(double p, double es) noexcept {
    const double denom = std::max(p - es, 0.1 * p);
    return clamp_d(kEp2_d * es / denom, 0.0, 0.25);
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
    if (mut <= kR0) mut = s.mub(j, i) + s.mu(j, i);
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

/// Parse UTC start hour and day-of-year from WRF timestamp `YYYY-MM-DD_HH:MM:SS`.
/// Falls back cleanly to `start_utc_hour = 12.0` and `fallback_doy` only if unparseable.
inline void parse_start_time_utc(const std::string& start_str, int fallback_doy,
                                 double& start_utc_hour, int& doy_out) noexcept {
    int year = 0, mon = 0, day = 0, hh = 0, mm = 0, ss = 0;
    if (std::sscanf(start_str.c_str(), "%d-%d-%d_%d:%d:%d",
                    &year, &mon, &day, &hh, &mm, &ss) == 6 &&
        year >= 1900 && year <= 2200 && mon >= 1 && mon <= 12 && day >= 1 && day <= 31 &&
        hh >= 0 && hh <= 23 && mm >= 0 && mm <= 59 && ss >= 0 && ss <= 59) {
        start_utc_hour = static_cast<double>(hh) + static_cast<double>(mm) / 60.0 +
                         static_cast<double>(ss) / 3600.0;
        const bool leap = ((year % 4 == 0) && (year % 100 != 0)) || (year % 400 == 0);
        constexpr int kDaysBefore[12] = {0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334};
        doy_out = kDaysBefore[mon - 1] + day + ((leap && mon > 2) ? 1 : 0);
    } else {
        start_utc_hour = 12.0;
        doy_out = fallback_doy;
    }
}

struct PhysicsWorkspace {
    int nz = 0, ny = 0, nx = 0;
    std::vector<Real> km_buf;
    std::vector<Real> u0_buf;
    std::vector<Real> v0_buf;
    const Real* last_cu_ptr = nullptr;
    bool cu_zeroed = false;

    void ensure(int nz_in, int ny_in, int nx_in) {
        if (nz == nz_in && ny == ny_in && nx == nx_in) return;
        nz = nz_in;
        ny = ny_in;
        nx = nx_in;
        km_buf.resize(static_cast<std::size_t>(nz) * static_cast<std::size_t>(ny) *
                      static_cast<std::size_t>(nx));
        u0_buf.resize(static_cast<std::size_t>(ny) * static_cast<std::size_t>(nx + 1));
        v0_buf.resize(static_cast<std::size_t>(ny + 1) * static_cast<std::size_t>(nx));
        last_cu_ptr = nullptr;
        cu_zeroed = false;
    }
};

struct PhysicsWorkspaceCache {
    PhysicsWorkspace slots[2];
    int next_evict = 0;

    PhysicsWorkspace& get(int nz, int ny, int nx) {
        for (int i = 0; i < 2; ++i) {
            if (slots[i].nz == nz && slots[i].ny == ny && slots[i].nx == nx) return slots[i];
        }
        PhysicsWorkspace& s = slots[next_evict];
        next_evict ^= 1;
        s.ensure(nz, ny, nx);
        return s;
    }
};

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

    // Single-column double scratch for active 2-moment microphysics & cumulus columns.
    double s_qr[kStackNz], s_qi[kStackNz], s_qs[kStackNz], s_qg[kStackNz];
    double s_nr[kStackNz], s_ni[kStackNz], s_ns[kStackNz], s_ng[kStackNz];
    double s_mass[kStackNz], s_flux[kStackNz], s_nmass[kStackNz], s_nflux[kStackNz];
    double s_w_heat[kStackNz], s_dq_cu[kStackNz], s_dT_cu[kStackNz];

    std::vector<Real> h_buf;
    std::vector<double> h_dbuf;

    Real *p, *pi, *dm, *rho, *z, *th, *T, *qv, *gh, *gm, *a, *b, *c, *rhs, *th_new, *qv_new;
    double *qr, *qi, *qs, *qg, *nr, *ni, *ns, *ng;
    double *mass, *flux, *nmass, *nflux, *w_heat, *dq_cu, *dT_cu;

    explicit ColStrip(int nz_in) : nz(nz_in) {
        if (nz <= kStackNz) {
            p = s_p; pi = s_pi; dm = s_dm; rho = s_rho;
            z = s_z; th = s_th; T = s_T; qv = s_qv;
            gh = s_gh; gm = s_gm; a = s_a; b = s_b; c = s_c; rhs = s_rhs;
            th_new = s_th_new; qv_new = s_qv_new;
            qr = s_qr; qi = s_qi; qs = s_qs; qg = s_qg;
            nr = s_nr; ni = s_ni; ns = s_ns; ng = s_ng;
            mass = s_mass; flux = s_flux; nmass = s_nmass; nflux = s_nflux;
            w_heat = s_w_heat; dq_cu = s_dq_cu; dT_cu = s_dT_cu;
        } else {
            const std::size_t n = static_cast<std::size_t>(nz);
            const std::size_t nv = n * kVec;
            h_buf.resize(16 * nv);
            h_dbuf.resize(15 * n);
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
            qv_new = ptr;
            double* dptr = h_dbuf.data();
            qr = dptr; dptr += n;
            qi = dptr; dptr += n;
            qs = dptr; dptr += n;
            qg = dptr; dptr += n;
            nr = dptr; dptr += n;
            ni = dptr; dptr += n;
            ns = dptr; dptr += n;
            ng = dptr; dptr += n;
            mass = dptr; dptr += n;
            flux = dptr; dptr += n;
            nmass = dptr; dptr += n;
            nflux = dptr; dptr += n;
            w_heat = dptr; dptr += n;
            dq_cu = dptr; dptr += n;
            dT_cu = dptr;
        }
    }
};

struct alignas(64) RadWork {
    Real s_T[kStackNz], s_p[kStackNz], s_dm[kStackNz], s_qv[kStackNz];
    Real s_dp_p0[kStackNz], s_wvp[kStackNz], s_tau_cld_lw[kStackNz], s_tau_cld_sw[kStackNz];
    Real s_o3_dp[kStackNz], s_bb[kStackNz], s_eps[kStackNz];
    Real s_sw_abs[kStackNz], s_lw_net[kStackNz];
    Real s_tau_abs_sw[kStackNz];
    Real s_fup[kStackNz + 1], s_fdn[kStackNz + 1];
    std::vector<Real> h_buf;
    Real *T, *p, *dm, *qv, *dp_p0, *wvp, *tau_cld_lw, *tau_cld_sw, *o3_dp, *bb, *eps;
    Real *sw_abs, *lw_net, *tau_abs_sw, *fup, *fdn;
    explicit RadWork(int nz) {
        if (nz <= kStackNz) {
            T = s_T; p = s_p; dm = s_dm; qv = s_qv;
            dp_p0 = s_dp_p0; wvp = s_wvp; tau_cld_lw = s_tau_cld_lw; tau_cld_sw = s_tau_cld_sw;
            o3_dp = s_o3_dp; bb = s_bb; eps = s_eps;
            sw_abs = s_sw_abs; lw_net = s_lw_net; tau_abs_sw = s_tau_abs_sw;
            fup = s_fup; fdn = s_fdn;
        } else {
            const std::size_t n = static_cast<std::size_t>(nz);
            h_buf.resize(16 * n + 2);
            Real* ptr = h_buf.data();
            T = ptr; ptr += n;
            p = ptr; ptr += n;
            dm = ptr; ptr += n;
            qv = ptr; ptr += n;
            dp_p0 = ptr; ptr += n;
            wvp = ptr; ptr += n;
            tau_cld_lw = ptr; ptr += n;
            tau_cld_sw = ptr; ptr += n;
            o3_dp = ptr; ptr += n;
            bb = ptr; ptr += n;
            eps = ptr; ptr += n;
            sw_abs = ptr; ptr += n;
            lw_net = ptr; ptr += n;
            tau_abs_sw = ptr; ptr += n;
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

/// Enforce exponential PSD mean-diameter bounds for species `x`:
///   q_x = pi * rho_x * n_x * D^3  (since N_0 = rho * n_x * lam, m_bar = pi * rho_x * D^3).
inline void enforce_psd_bounds(double qx, double& nx, double rho_x,
                               double d_min, double d_max, double d_def) noexcept {
    if (qx <= 1.0e-12) {
        nx = 0.0;
        return;
    }
    const double n_min = qx / (kPi_d * rho_x * d_max * d_max * d_max);
    const double n_max = qx / (kPi_d * rho_x * d_min * d_min * d_min);
    if (!(nx > 0.0) || !std::isfinite(nx)) {
        nx = qx / (kPi_d * rho_x * d_def * d_def * d_def);
    }
    nx = clamp_d(nx, n_min, n_max);
}

inline double compute_lambda_exp(double qx, double nx, double rho_x,
                                 double d_min, double d_max) noexcept {
    const double lam_min = 1.0 / d_max;
    const double lam_max = 1.0 / d_min;
    if (qx <= 1.0e-12 || nx <= 0.0) return 1.0 / (0.5 * (d_min + d_max));
    const double lam = std::cbrt(kPi_d * rho_x * nx / qx);
    return clamp_d(lam, lam_min, lam_max);
}

// 2-moment mass-weighted terminal velocities (m/s), computed in double.
// Ratio v_num = r_mn * v_mass (< 1.0) guarantees physically consistent size sorting.
inline double vm_rain(double rho, double qr, double nr) noexcept {
    if (qr <= 1.0e-12) return 0.0;
    const double lam = compute_lambda_exp(qr, nr, 1000.0, 50.0e-6, 3.5e-3);
    const double rho_fac = std::sqrt(1.2 / std::max(0.05, rho));
    // a_r = 841.99667, b_r = 0.8, Gamma(4+b)/Gamma(4) = 1.9386
    return clamp_d(841.99667 * 1.9386 * std::pow(lam, -0.8) * rho_fac, 0.0, 9.5);
}

inline double vm_ice(double rho, double qi, double ni) noexcept {
    if (qi <= 1.0e-12) return 0.0;
    const double lam = compute_lambda_exp(qi, ni, 500.0, 10.0e-6, 300.0e-6);
    const double rho_fac = std::sqrt(1.2 / std::max(0.05, rho));
    const double d_m = clamp_d(1.0 / lam, 10.0e-6, 300.0e-6);
    return clamp_d(700.0 * d_m * rho_fac, 0.0, 1.2);
}

inline double vm_snow(double rho, double qs, double ns) noexcept {
    if (qs <= 1.0e-12) return 0.0;
    const double lam = compute_lambda_exp(qs, ns, 100.0, 100.0e-6, 6.0e-3);
    const double rho_fac = std::sqrt(1.2 / std::max(0.05, rho));
    // a_s = 11.72, b_s = 0.41, Gamma(4.41)/6 = 1.67
    return clamp_d(11.72 * 1.67 * std::pow(lam, -0.41) * rho_fac, 0.0, 2.0);
}

inline double vm_graupel(double rho, double qg, double ng) noexcept {
    if (qg <= 1.0e-12) return 0.0;
    const double lam = compute_lambda_exp(qg, ng, 400.0, 150.0e-6, 8.0e-3);
    const double rho_fac = std::sqrt(1.2 / std::max(0.05, rho));
    // a_g = 19.3, b_g = 0.37, Gamma(4.37)/6 = 1.60
    return clamp_d(19.3 * 1.60 * std::pow(lam, -0.37) * rho_fac, 0.0, 10.0);
}

/// Sub-stepped, strictly mass- & number-conserving 2-moment size-sorting sedimentation.
/// Mass falls at `v_mass`, number falls at `v_num = num_speed_ratio * v_mass` (`< v_mass`).
template <typename MassSpeedFn>
double sediment_species_2m(int nz, double dt, const Real* __restrict__ dm_strided,
                           const Real* __restrict__ rho_strided, int v_off,
                           double* __restrict__ q, double* __restrict__ n,
                           double* __restrict__ mass, double* __restrict__ flux,
                           double* __restrict__ nmass, double* __restrict__ nflux,
                           double rho_x, double d_min, double d_max, double d_def,
                           double num_speed_ratio, MassSpeedFn&& vm_fn) noexcept {
    double max_cfl = 0.0;
    bool any_active = false;
    for (int k = 0; k < nz; ++k) {
        const double qk = q[k];
        const double dmk = static_cast<double>(dm_strided[k * kVec + v_off]);
        const double rk = static_cast<double>(rho_strided[k * kVec + v_off]);
        if (qk > 1.0e-12) {
            any_active = true;
            enforce_psd_bounds(qk, n[k], rho_x, d_min, d_max, d_def);
            const double vk = vm_fn(rk, qk, n[k]);
            const double dz_eff = std::max(1.0, dmk / std::max(1.0e-5, rk));
            const double cfl = vk * dt / dz_eff;
            if (cfl > max_cfl) max_cfl = cfl;
        } else {
            n[k] = 0.0;
        }
        mass[k] = dmk * qk;
        nmass[k] = dmk * n[k];
    }
    if (!any_active || max_cfl <= 0.0) return 0.0;

    const int n_sub = std::max(1, std::min(32, static_cast<int>(std::ceil(max_cfl / 0.5))));
    const double dts = dt / static_cast<double>(n_sub);

    double precip_mm = 0.0;
    for (int sub = 0; sub < n_sub; ++sub) {
        for (int k = 0; k < nz; ++k) {
            const double mk = mass[k];
            if (mk <= 0.0) {
                flux[k] = 0.0;
                nflux[k] = 0.0;
                continue;
            }
            const double dmk = static_cast<double>(dm_strided[k * kVec + v_off]);
            const double rk = static_cast<double>(rho_strided[k * kVec + v_off]);
            const double qk = mk / dmk;
            const double nk = nmass[k] / dmk;
            const double vm = (qk > 1.0e-12) ? vm_fn(rk, qk, nk) : 0.0;
            const double vn = vm * num_speed_ratio;
            const double dz_eff = std::max(1.0, dmk / std::max(1.0e-5, rk));
            flux[k] = mk * clamp_d(vm * dts / dz_eff, 0.0, 1.0);
            nflux[k] = nmass[k] * clamp_d(vn * dts / dz_eff, 0.0, 1.0);
        }
        precip_mm += flux[0];
        for (int k = 0; k < nz; ++k) {
            const double in_m = (k + 1 < nz) ? flux[k + 1] : 0.0;
            const double in_n = (k + 1 < nz) ? nflux[k + 1] : 0.0;
            const double m_new = mass[k] - flux[k] + in_m;
            const double n_new = nmass[k] - nflux[k] + in_n;
            mass[k] = m_new > 0.0 ? m_new : 0.0;
            nmass[k] = n_new > 0.0 ? n_new : 0.0;
        }
    }

    for (int k = 0; k < nz; ++k) {
        const double dmk = static_cast<double>(dm_strided[k * kVec + v_off]);
        q[k] = mass[k] / dmk;
        n[k] = nmass[k] / dmk;
        enforce_psd_bounds(q[k], n[k], rho_x, d_min, d_max, d_def);
    }
    return precip_mm;
}

/// 4-layer implicit soil diffusion with deep-soil temperature relaxation BC at bottom of layer 3.
inline void solve_soil_temp_4layer(Real dt, const Real dz[4], const Real cap_vol[4],
                                   const Real cond[4], Real top_flux, Real top_lin_coeff,
                                   Real tmn_bc, Real vals[4]) noexcept {
    constexpr Real kTiny = static_cast<Real>(1e-30);
    constexpr Real dz_deep = static_cast<Real>(2.0);
    Real a[4], b[4], c[4], rhs[4];
    const Real inv_dt = kR1 / dt;
    const Real g_deep = cond[3] / dz_deep;
    for (int k = 0; k < 4; ++k) {
        const Real cap = cap_vol[k] * dz[k] * inv_dt;
        const Real g_dn = (k + 1 < 4) ? (cond[k] + cond[k + 1]) / (dz[k] + dz[k + 1]) : g_deep;
        const Real g_up = (k > 0) ? (cond[k - 1] + cond[k]) / (dz[k - 1] + dz[k]) : top_lin_coeff;
        a[k] = (k > 0) ? -g_up : kR0;
        c[k] = (k + 1 < 4) ? -g_dn : kR0;
        b[k] = cap + g_up + g_dn;
        Real rk = cap * vals[k];
        if (k == 0) rk += top_flux;
        if (k == 3) rk += g_deep * tmn_bc;
        rhs[k] = rk;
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

/// 4-layer implicit soil moisture diffusion (zero-flux bottom; explicit root/soil extraction).
inline void solve_soil_moist_4layer(Real dt, const Real dz[4], const Real cond[4],
                                    Real vals[4]) noexcept {
    constexpr Real kTiny = static_cast<Real>(1e-30);
    Real a[4], b[4], c[4], rhs[4];
    const Real inv_dt = kR1 / dt;
    for (int k = 0; k < 4; ++k) {
        const Real cap = dz[k] * inv_dt;
        const Real g_dn = (k + 1 < 4) ? (cond[k] + cond[k + 1]) / (dz[k] + dz[k + 1]) : kR0;
        const Real g_up = (k > 0) ? (cond[k - 1] + cond[k]) / (dz[k - 1] + dz[k]) : kR0;
        a[k] = (k > 0) ? -g_up : kR0;
        c[k] = (k + 1 < 4) ? -g_dn : kR0;
        b[k] = cap + g_up + g_dn;
        rhs[k] = cap * vals[k];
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
        const Real* __restrict__ sw_r =
            (dt_rad_apply > kR0) ? (s.sw_tend.row_ptr(k, j) + i0) : nullptr;
        const Real* __restrict__ lw_r =
            (dt_rad_apply > kR0) ? (s.lw_tend.row_ptr(k, j) + i0) : nullptr;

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
            if (!(rk > static_cast<Real>(1e-4))) {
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

/// Noah / Noah-MP-inspired land surface & 4-layer soil model with 3-pathway ET
/// (bare-soil E_dir, Jarvis stomatal transpiration E_t, canopy interception E_c),
/// Zilitinkevich thermal roughness z0h, linearized implicit skin energy balance,
/// and deep-soil relaxation toward `s.tmn`.
inline void surface_and_soil_col(DomainState& s, Real dt, int j, int i, const Real dz_soil[4],
                                 Real p_0, Real pi_0, Real theta_a, Real qv_a, Real rho_0,
                                 Real z_1_raw, Real u_0, Real v_0,
                                 const PhysicsTuning& tune) noexcept {
    const bool is_water = s.xland(j, i) >= static_cast<Real>(1.5);
    const Real T_a = clamp_r(theta_a * pi_0, static_cast<Real>(180.0), static_cast<Real>(350.0));
    const Real ws = std::max(kR1, sqrt_r(u_0 * u_0 + v_0 * v_0));
    const Real z_1 = std::max(static_cast<Real>(5.0), z_1_raw);

    const VegProps& veg = get_veg_props(s.ivgtyp(j, i));
    const SoilProps& soil = get_soil_props(s.isltyp(j, i));

    const Real f_veg = is_water
                           ? kR0
                           : clamp_r(s.vegfra(j, i) * static_cast<Real>(0.01),
                                     kR0, static_cast<Real>(0.95));
    const Real z0_raw = is_water
                            ? static_cast<Real>(1.0e-4)
                            : (f_veg * veg.z0_veg + (kR1 - f_veg) * static_cast<Real>(0.02)) *
                                  tune.z0_scale;
    const Real z0 = clamp_r(z0_raw, static_cast<Real>(1.0e-4), static_cast<Real>(2.0));
    const Real log_zm = log_r(z_1 / z0 + kR1);
    const Real vk_zm = kVonKarman / log_zm;
    const Real c_dmn = clamp_r(vk_zm * vk_zm, static_cast<Real>(5.0e-4), static_cast<Real>(0.03));

    const Real tsk = clamp_r(s.tsk(j, i), static_cast<Real>(200.0), static_cast<Real>(350.0));
    const Real theta_s = tsk / pi_0;
    const Real rib = (kG / std::max(static_cast<Real>(200.0), theta_a)) * (theta_a - theta_s) *
                     z_1 / (ws * ws);
    Real f_stab_m = kR1;
    Real f_stab_h = kR1;
    if (rib < kR0) {
        const Real mrib = -rib;
        f_stab_m = std::min(tune.fm_max,
                            kR1 + static_cast<Real>(9.4) * mrib /
                                      (kR1 + static_cast<Real>(7.5) * c_dmn *
                                                 sqrt_r(mrib * z_1 / z0)));
    } else {
        const Real d = kR1 + static_cast<Real>(4.7) * rib;
        f_stab_m = std::max(static_cast<Real>(0.1), kR1 / (d * d));
        f_stab_h = f_stab_m;
    }
    const Real c_m = c_dmn * f_stab_m;
    const Real ust = clamp_r(sqrt_r(c_m) * ws, static_cast<Real>(0.02), static_cast<Real>(5.0));
    s.ust(j, i) = ust;

    // WRF Zilitinkevich thermal roughness z0h with von Karman factor (C_zil * k = 0.04).
    constexpr Real nu_air = static_cast<Real>(1.5e-5);
    const Real k_B = is_water
                         ? kR0
                         : clamp_r(static_cast<Real>(0.1) * kVonKarman * sqrt_r(ust * z0 / nu_air),
                                   static_cast<Real>(0.2), static_cast<Real>(2.0));
    const Real z0h = std::max(static_cast<Real>(1.0e-5), z0 * exp_r(-k_B));
    const Real log_zh = log_r(z_1 / z0h + kR1);
    const Real c_dhn =
        clamp_r((kVonKarman * kVonKarman) / (log_zm * log_zh), static_cast<Real>(3.0e-4),
                static_cast<Real>(0.03));
    if (rib < kR0) {
        const Real mrib = -rib;
        f_stab_h = std::min(static_cast<Real>(3.5),
                            kR1 + static_cast<Real>(15.0) * mrib /
                                      (kR1 + static_cast<Real>(7.5) * c_dhn *
                                                 sqrt_r(mrib * z_1 / z0)));
    }
    const Real c_h = c_dhn * f_stab_h;

    // Beljaars (1995) free-convection gustiness w* for scalar transfer under calm unstable heating.
    Real w_star = kR0;
    if (tsk > T_a) {
        const Real hfx_prev = s.hfx(j, i);
        const Real wt_sfc =
            std::max(hfx_prev / (rho_0 * kCp), static_cast<Real>(0.002) * (tsk - T_a));
        const Real pblh_eff =
            clamp_r(s.pblh(j, i), static_cast<Real>(300.0), static_cast<Real>(2500.0));
        const Real buo_term = (kG / T_a) * wt_sfc * pblh_eff;
        w_star = (buo_term > kR0)
                     ? clamp_r(pow_r(buo_term, static_cast<Real>(1.0 / 3.0)),
                               kR0, static_cast<Real>(2.8))
                     : kR0;
    }
    const Real wg = static_cast<Real>(1.2) * w_star;
    const Real u_eff = std::max(kR1, sqrt_r(u_0 * u_0 + v_0 * v_0 + wg * wg));
    const Real r_a = kR1 / std::max(c_h * u_eff, static_cast<Real>(1.0e-4));

    const Real qs_s = qsat_from_es(p_0, es_water(tsk));
    const Real d_h = rho_0 * kCp * c_h * u_eff;

    if (is_water) {
        s.hfx(j, i) =
            clamp_r(d_h * (tsk - T_a), static_cast<Real>(-500.0), static_cast<Real>(1200.0));
        s.qfx(j, i) = clamp_r(rho_0 * c_h * u_eff * (qs_s - qv_a), static_cast<Real>(-5e-4),
                              static_cast<Real>(1e-3));
        return;
    }

    Real tslb[4], smois[4], cond_t[4], cap_t[4], cond_w[4];
    const Real smcmax = soil.smcmax;
    const Real smcref = soil.smcref;
    const Real smcwlt = soil.smcwlt;
    const Real inv_avail = kR1 / std::max(static_cast<Real>(1.0e-3), smcref - smcwlt);

    for (int k = 0; k < 4; ++k) {
        tslb[k] = clamp_r(s.tslb(k, j, i), static_cast<Real>(200.0), static_cast<Real>(350.0));
        smois[k] = clamp_r(s.smois(k, j, i), static_cast<Real>(0.01), smcmax);
        const Real sat_frac = clamp_r(smois[k] / smcmax, static_cast<Real>(0.05), kR1);
        const Real ke = std::max(kR0, static_cast<Real>(0.7) * log_r(sat_frac) + kR1);
        cond_t[k] = soil.k_dry + ke * (soil.k_sat - soil.k_dry);
        cap_t[k] = static_cast<Real>(1.5e6) + static_cast<Real>(4.18e6) * smois[k];
        cond_w[k] = static_cast<Real>(5.0e-7);
    }

    // 3-pathway ET coefficients (Noah SMCDRY bare-soil FXEXP=1.5 + 4-layer deep roots).
    const Real lai_eff = (f_veg > kR0) ? std::max(static_cast<Real>(0.2), s.lai(j, i)) : kR0;
    const Real smcdry = tune.smcdry;
    const Real beta_soil =
        pow_r(clamp_r((smois[0] - smcdry) / std::max(static_cast<Real>(0.05), smcref - smcdry),
                      kR0, kR1),
              static_cast<Real>(1.5));
    const Real w0 = clamp_r((smois[0] - smcwlt) * inv_avail, kR0, kR1);
    const Real w1 = clamp_r((smois[1] - smcwlt) * inv_avail, kR0, kR1);
    const Real w2 = clamp_r((smois[2] - smcwlt) * inv_avail, kR0, kR1);
    const Real w3 = clamp_r((smois[3] - smcwlt) * inv_avail, kR0, kR1);

    const Real albedo_raw = s.albedo(j, i);
    const Real albedo = (albedo_raw > static_cast<Real>(0.02))
                            ? clamp_r(albedo_raw, static_cast<Real>(0.05), static_cast<Real>(0.85))
                            : veg.albedo_ref;
    const Real emiss = clamp_r(s.emiss(j, i), static_cast<Real>(0.8), kR1);
    const Real swdn = std::max(kR0, s.swdown(j, i));
    const Real glw = std::max(kR0, s.glw(j, i));

    Real canwat = clamp_r(s.canwat(j, i), kR0, static_cast<Real>(2.0));
    const Real canwat_max = std::max(static_cast<Real>(0.05), static_cast<Real>(0.1) * lai_eff);
    const Real f_wet = (f_veg > kR0 && canwat > static_cast<Real>(1.0e-6))
                           ? pow_r(clamp_r(canwat / canwat_max, kR0, kR1),
                                   static_cast<Real>(2.0 / 3.0))
                           : kR0;

    Real trans_fac = kR0;
    if (f_veg > kR0 && lai_eff > kR0) {
        const Real s_rad = static_cast<Real>(0.004) * swdn;
        const Real f1 = clamp_r((s_rad + static_cast<Real>(0.005)) / (s_rad + kR1),
                                static_cast<Real>(0.02), kR1);
        const Real f2 = clamp_r(static_cast<Real>(0.10) * w0 + static_cast<Real>(0.25) * w1 +
                                    static_cast<Real>(0.35) * w2 + static_cast<Real>(0.30) * w3,
                                kR0, kR1);
        const Real dT_opt = static_cast<Real>(298.0) - T_a;
        const Real f3 = clamp_r(kR1 - static_cast<Real>(0.0016) * dT_opt * dT_opt,
                                static_cast<Real>(0.05), kR1);
        const Real e_a = qv_a * p_0 / kEp2;
        const Real vpd_hpa = std::max(kR0, (es_water(T_a) - e_a) * static_cast<Real>(0.01));
        const Real f4 = clamp_r(kR1 / (kR1 + static_cast<Real>(0.02) * vpd_hpa),
                                static_cast<Real>(0.15), kR1);
        const Real g_s = std::max(static_cast<Real>(1.0e-3), lai_eff * f1 * f2 * f3 * f4);
        const Real r_c = clamp_r((veg.r_cmin * tune.rcmin_scale) / g_s, static_cast<Real>(30.0),
                                 static_cast<Real>(5000.0));
        trans_fac = r_a / (r_a + r_c);
    }

    const Real eff_beta =
        (kR1 - f_veg) * beta_soil + f_veg * (kR1 - f_wet) * trans_fac + f_veg * f_wet;
    const Real q_pot_0 = rho_0 * c_h * u_eff * (qs_s - qv_a);
    const Real qfx_0 = (q_pot_0 > kR0) ? (eff_beta * q_pot_0) : q_pot_0;

    // Linearized implicit skin energy balance (H, Lv*E via Clausius-Clapeyron, LW_up, G)
    const Real tsk2 = tsk * tsk;
    const Real lw_up = emiss * kSigmaSB * tsk2 * tsk2;
    const Real r_net = (kR1 - albedo) * swdn + emiss * glw - lw_up;
    const Real hfx_0 = d_h * (tsk - T_a);
    const Real d_g = cond_t[0] / (static_cast<Real>(0.5) * dz_soil[0]);
    const Real g_flux = d_g * (tsk - tslb[0]);
    constexpr Real c_sfc = static_cast<Real>(2.0e4);
    const Real d_lw = static_cast<Real>(4.0) * emiss * kSigmaSB * tsk2 * tsk;
    const Real dqsat_dT = kLv * qs_s / (kRv * tsk2);
    const Real d_e = (q_pot_0 > kR0) ? (rho_0 * kLv * c_h * u_eff * eff_beta * dqsat_dT) : kR0;
    const Real d_tsk =
        (r_net - hfx_0 - kLv * qfx_0 - g_flux) / (c_sfc / dt + d_lw + d_h + d_e + d_g);
    const Real tsk_new = clamp_r(tsk + d_tsk, static_cast<Real>(200.0), static_cast<Real>(350.0));

    // Recompute 3-pathway fluxes at updated skin temperature
    const Real qs_s_new = qsat_from_es(p_0, es_water(tsk_new));
    const Real q_pot = rho_0 * c_h * u_eff * (qs_s_new - qv_a);
    Real e_dir = kR0, e_t = kR0, e_c = kR0, qfx = kR0;
    if (q_pot > kR0) {
        e_dir = (kR1 - f_veg) * beta_soil * q_pot;
        e_t = f_veg * (kR1 - f_wet) * trans_fac * q_pot;
        e_c = std::min(f_veg * f_wet * q_pot, canwat / dt);
        qfx = e_dir + e_t + e_c;
        canwat = std::max(kR0, canwat - e_c * dt);
    } else {
        qfx = q_pot;  // Dew condensation
    }

    const Real hfx =
        clamp_r(d_h * (tsk_new - T_a), static_cast<Real>(-500.0), static_cast<Real>(1200.0));
    qfx = clamp_r(qfx, static_cast<Real>(-5.0e-4), static_cast<Real>(1.0e-3));

    s.tsk(j, i) = tsk_new;
    s.hfx(j, i) = hfx;
    s.qfx(j, i) = qfx;
    s.canwat(j, i) = canwat;

    // 4-layer soil temperature diffusion with deep-soil BC relaxed toward `s.tmn`
    const Real tmn_raw = s.tmn(j, i);
    const Real tmn_bc = (tmn_raw > static_cast<Real>(200.0) && tmn_raw < static_cast<Real>(340.0))
                            ? tmn_raw
                            : tslb[3];
    solve_soil_temp_4layer(dt, dz_soil, cap_t, cond_t, d_g * tsk_new, d_g, tmn_bc, tslb);

    // Soil moisture extraction from E_dir (layer 0) and 4-layer root-weighted E_t (layers 0..3)
    constexpr Real rw[4] = {static_cast<Real>(0.10), static_cast<Real>(0.25),
                            static_cast<Real>(0.35), static_cast<Real>(0.30)};
    if (e_dir > kR0) {
        const Real dsm0 = e_dir * dt / (kRhoW * dz_soil[0]);
        smois[0] = std::max(smcdry, smois[0] - dsm0);
    }
    if (e_t > kR0) {
        for (int k = 0; k < 4; ++k) {
            const Real dsmk = (rw[k] * e_t * dt) / (kRhoW * dz_soil[k]);
            smois[k] = std::max(smcwlt, smois[k] - dsmk);
        }
    }
    solve_soil_moist_4layer(dt, dz_soil, cond_w, smois);

    for (int k = 0; k < 4; ++k) {
        s.tslb(k, j, i) = clamp_r(tslb[k], static_cast<Real>(200.0), static_cast<Real>(350.0));
        s.smois(k, j, i) = clamp_r(smois[k], static_cast<Real>(0.01), smcmax);
    }
}

/// Batched `kVec` PBL mass column mixing: unit-stride reads/writes + vectorized Thomas solver.
inline void pbl_mass_strip(DomainState& s, Real dt, int j, int i0, int nv, ColStrip& cs,
                           Real* __restrict__ km_buf, const Real* __restrict__ u0_row,
                           const Real* __restrict__ v0_s,
                           const Real* __restrict__ v0_n,
                           const PhysicsTuning& tune) noexcept {
    const int nz = s.nz;
    const int ny = s.ny;
    const int nx = s.nx;
    constexpr Real ri_crit = static_cast<Real>(0.25);
    const Real k_bg = tune.kbg_free;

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
        const Real* __restrict__ qc_r = tune.pbl_cloud_cap ? (s.qc.row_ptr(k, j) + i0) : nullptr;
        for (int v = 0; v < nv; ++v) {
            if (done[v]) continue;
            if (qc_r && qc_r[v] > static_cast<Real>(1.0e-5)) {
                pblh[v] = cs.z[offm1 + v];
                done[v] = 1;
                ++n_done;
                continue;
            }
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
        const Real h = clamp_r(pblh[v], pmin, tune.pblh_max);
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

    const Real inv_dt = kR1 / dt;

    // Sliding u/v cell-center averages across k halve staggered wind loads.
    Real uc_prev[kVec], vc_prev[kVec];
    if (nz > 0) {
        const Real* __restrict__ uk0 = s.u.row_ptr(0, j) + i0;
        const Real* __restrict__ vs0 = s.v.row_ptr(0, j) + i0;
        const Real* __restrict__ vn0 = s.v.row_ptr(0, j + 1) + i0;
#pragma omp simd
        for (int v = 0; v < nv; ++v) {
            uc_prev[v] = static_cast<Real>(0.5) * (uk0[v] + uk0[v + 1]);
            vc_prev[v] = static_cast<Real>(0.5) * (vs0[v] + vn0[v]);
        }
    }

    for (int k = 0; k < nz - 1; ++k) {
        const int off = k * kVec;
        const int off1 = (k + 1) * kVec;
        const Real* __restrict__ uk1 = s.u.row_ptr(k + 1, j) + i0;
        const Real* __restrict__ vs1 = s.v.row_ptr(k + 1, j) + i0;
        const Real* __restrict__ vn1 = s.v.row_ptr(k + 1, j + 1) + i0;
        Real* __restrict__ km_out = km_buf + idx3(k, j, i0, ny, nx);
        Real* __restrict__ gmo = cs.gm + off;
        Real* __restrict__ gho = cs.gh + off;
#pragma omp simd
        for (int v = 0; v < nv; ++v) {
            const Real uc1 = static_cast<Real>(0.5) * (uk1[v] + uk1[v + 1]);
            const Real vc1 = static_cast<Real>(0.5) * (vs1[v] + vn1[v]);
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
                km = clamp_r(k_pbl, k_bg, tune.km_max);
                kh = clamp_r(k_pbl * static_cast<Real>(1.15), k_bg, tune.kh_max);
            } else {
                const Real duk = uc1 - uc_prev[v];
                const Real dvk = vc1 - vc_prev[v];
                const Real s2 = std::max(static_cast<Real>(1e-8),
                                         (duk * duk + dvk * dvk) * inv_dz * inv_dz);
                const Real n2 =
                    (kG / std::max(static_cast<Real>(200.0),
                                   static_cast<Real>(0.5) * (cs.th[off + v] + cs.th[off1 + v]))) *
                    (cs.th[off1 + v] - cs.th[off + v]) * inv_dz;
                const Real ri = n2 / s2;
                const Real f_ri = (ri > kR0) ? (kR1 / (kR1 + static_cast<Real>(5.0) * ri)) : kR1;
                km = clamp_r(static_cast<Real>(900.0) * sqrt_r(s2) * f_ri, k_bg,
                             static_cast<Real>(20.0));
                kh = km;
            }
            uc_prev[v] = uc1;
            vc_prev[v] = vc1;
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

/// Scale-aware Grell-Freitas cumulus parameterization (d01 only; strictly 0 for dx <= 3.5 km).
/// Mixed-layer parcel (0-500 m AGL), 4-condition trigger (CAPE, |CIN|, depth, w/pblh),
/// entraining updraft + evaporative downdraft, exact water & moist enthalpy conservation.
inline double gf_scale_factor(double dx, double dy) noexcept {
    if (dx <= 3500.0 || dy <= 3500.0) return 0.0;
    constexpr double r_plume = 3000.0;  // A_u ~ 2.83e7 m^2 -> scale_gf ~ 0.42 at 9 km
    const double area_grid = std::max(1.0, dx * dy);
    const double sigma = clamp_d((kPi_d * r_plume * r_plume) / area_grid, 0.0, 0.99);
    const double oms = 1.0 - sigma;
    return oms * oms;
}

inline void cumulus_col(DomainState& s, Real dt, int j, int i, int v_off, double scale_gf,
                        ColStrip& cs) noexcept {
    const int nz = s.nz;
    const double dt_d = static_cast<double>(dt);

    // 1. Mixed-layer source parcel averaged over 0-500 m AGL (mass-weighted).
    double dm_ml = 0.0, T_ml = 0.0, qv_ml = 0.0, z_ml = 0.0, p_ml = 0.0;
    int k_ml_top = 0;
    for (int k = 0; k < nz; ++k) {
        const int idx = k * kVec + v_off;
        const double zk = static_cast<double>(cs.z[idx]);
        if (k > 0 && zk > 500.0) break;
        const double dmk = static_cast<double>(cs.dm[idx]);
        dm_ml += dmk;
        T_ml += dmk * static_cast<double>(cs.T[idx]);
        qv_ml += dmk * static_cast<double>(cs.qv[idx]);
        z_ml += dmk * zk;
        p_ml += dmk * static_cast<double>(cs.p[idx]);
        k_ml_top = k;
    }
    if (dm_ml <= 0.0) return;
    T_ml /= dm_ml;
    qv_ml /= dm_ml;
    z_ml /= dm_ml;
    p_ml /= dm_ml;

    // 2. Entraining parcel ascent (eps_u = 2.0e-4 m^-1) from mixed layer to find LCL/LFC/EL/CAPE/CIN.
    constexpr double eps_u = 2.0e-4;
    double T_p = T_ml;
    double qv_p = qv_ml;
    double z_prev = z_ml;
    int k_lcl = -1, k_lfc = -1, k_el = -1;
    double cape = 0.0, cin = 0.0;

    // Also evaluate low-level max vertical velocity trigger (lowest 2 km AGL).
    double w_max_2km = 0.0;
    for (int k = 0; k <= nz; ++k) {
        if (k < nz) {
            const double zk = static_cast<double>(cs.z[k * kVec + v_off]);
            if (zk > 2000.0) break;
        }
        const double wk = static_cast<double>(s.w(k, j, i));
        if (wk > w_max_2km) w_max_2km = wk;
    }

    for (int k = k_ml_top + 1; k < nz; ++k) {
        const int idx = k * kVec + v_off;
        const double zk = static_cast<double>(cs.z[idx]);
        const double dz_step = std::max(1.0, zk - z_prev);
        z_prev = zk;
        const double Te = static_cast<double>(cs.T[idx]);
        const double qve = static_cast<double>(cs.qv[idx]);
        const double pe = static_cast<double>(cs.p[idx]);
        const double dzk = static_cast<double>(cell_dz(s, k, j, i, cs.dm[idx], cs.rho[idx]));

        // Dry adiabatic cooling + lateral entrainment dilution
        T_p -= (kG_d / kCp_d) * dz_step;
        if (k_lcl >= 0) {
            const double mix = clamp_d(eps_u * dz_step, 0.0, 0.3);
            T_p = (1.0 - mix) * T_p + mix * Te;
            qv_p = (1.0 - mix) * qv_p + mix * qve;
        }
        if (T_p < 150.0) break;

        const double qvs_p = qsat_from_es_d(pe, es_water_d(T_p));
        if (qv_p > qvs_p) {
            if (k_lcl < 0) k_lcl = k;
            const double denom = 1.0 + (kLv_d * kLv_d * qvs_p) / (kCp_d * kRv_d * T_p * T_p);
            const double cond = (qv_p - qvs_p) / denom;
            qv_p = std::max(0.0, qv_p - cond);
            T_p += (kLv_d / kCp_d) * cond;
        }

        const double Tpv = T_p * (1.0 + 0.61 * qv_p);
        const double Tev = Te * (1.0 + 0.61 * qve);
        const double buoy = kG_d * (Tpv - Tev) / std::max(150.0, Tev);

        if (k_lfc < 0) {
            if (buoy > 0.0 && k_lcl >= 0) {
                k_lfc = k;
                k_el = k;
                cape += buoy * dzk;
            } else if (buoy < 0.0 && k_lcl >= 0) {
                cin += buoy * dzk;  // Negative energy barrier (LCL -> LFC)
            } else if (buoy < 0.0) {
                cin += buoy * dzk;
            }
        } else {
            if (buoy > 0.0) {
                cape += buoy * dzk;
                k_el = k;
            } else {
                break;  // Reached equilibrium level
            }
        }
    }

    // 3. Enforce ALL 4 Grell-Freitas trigger conditions.
    if (k_lcl < 0 || k_lfc < 0 || k_el <= k_lcl + 1) return;
    const double z_lcl = static_cast<double>(cs.z[k_lcl * kVec + v_off]);
    const double z_el = static_cast<double>(cs.z[k_el * kVec + v_off]);
    const double pblh = static_cast<double>(s.pblh(j, i));

    if (cape < 300.0) return;
    if (std::abs(cin) > 60.0) return;
    if ((z_el - z_lcl) < 3500.0) return;
    if (!(w_max_2km > 0.015 || pblh > 0.7 * z_lcl)) return;

    // 4. Mid-level subsaturation for downdraft efficiency eps_d in [0.30, 0.45].
    const int k_mid = (k_lcl + k_el) / 2;
    const double T_mid = static_cast<double>(cs.T[k_mid * kVec + v_off]);
    const double p_mid = static_cast<double>(cs.p[k_mid * kVec + v_off]);
    const double qv_mid = static_cast<double>(cs.qv[k_mid * kVec + v_off]);
    const double qvs_mid = std::max(1.0e-6, qsat_from_es_d(p_mid, es_water_d(T_mid)));
    const double mid_subsat = clamp_d(1.0 - qv_mid / qvs_mid, 0.0, 1.0);
    const double eps_d = clamp_d(0.30 + 0.15 * mid_subsat, 0.30, 0.45);

    // Closure timescale tau_cu = 3000 s scaled by Grell-Freitas scale_gf.
    constexpr double tau_cu = 3000.0;
    const double adjust_frac =
        clamp_d((dt_d / tau_cu) * scale_gf * std::sqrt(cape / 1000.0), 0.0, 0.18);

    // 5. Updraft drying/condensation in [k_ml_top .. k_el] + downdraft evaporation in [0 .. k_lcl-1].
    double updraft_cond_mass = 0.0;
    double heat_w_sum = 0.0;
    double sub_dm_sum = 0.0;
    const double depth_k = static_cast<double>(std::max(1, k_el - k_lcl));

    for (int k = 0; k < nz; ++k) {
        cs.dq_cu[k] = 0.0;
        cs.dT_cu[k] = 0.0;
        cs.w_heat[k] = 0.0;
    }

    for (int k = 0; k <= k_el; ++k) {
        const int idx = k * kVec + v_off;
        const double dmk = static_cast<double>(cs.dm[idx]);
        const double qvk = static_cast<double>(cs.qv[idx]);
        if (k < k_lcl) {
            sub_dm_sum += dmk;
        } else {
            const double qvs_e = qsat_from_es_d(static_cast<double>(cs.p[idx]),
                                                es_water_d(static_cast<double>(cs.T[idx])));
            const double excess = std::max(0.0, qvk - 0.65 * qvs_e);
            const double dqv = -std::min(0.4 * qvk, adjust_frac * excess);
            if (dqv < 0.0) {
                cs.dq_cu[k] = dqv;
                updraft_cond_mass += (-dqv) * dmk;
            }
            const double frac = static_cast<double>(k - k_lcl) / depth_k;
            const double wh = std::sin(kPi_d * frac) * dmk;
            cs.w_heat[k] = wh;
            heat_w_sum += wh;
        }
    }

    if (updraft_cond_mass <= 0.0 || heat_w_sum <= 0.0) return;

    // Evaporative convective downdraft cools and moistens sub-cloud layer (stabilizing CAPE).
    const double dd_target_mass = (sub_dm_sum > 0.0) ? (eps_d * updraft_cond_mass) : 0.0;
    double dd_actual_mass = 0.0;
    if (dd_target_mass > 0.0) {
        const double dq_dd_req = dd_target_mass / sub_dm_sum;
        for (int k = 0; k < k_lcl; ++k) {
            const int idx = k * kVec + v_off;
            const double dmk = static_cast<double>(cs.dm[idx]);
            const double qvk = static_cast<double>(cs.qv[idx]);
            const double Tk = static_cast<double>(cs.T[idx]);
            const double qvs_k =
                qsat_from_es_d(static_cast<double>(cs.p[idx]), es_water_d(Tk));
            const double room = std::max(0.0, qvs_k - qvk) * 0.5;
            const double dq_dd = std::min(dq_dd_req, room);
            cs.dq_cu[k] += dq_dd;
            cs.dT_cu[k] -= (kLv_d / kCp_d) * dq_dd;  // Exact evaporative cooling
            dd_actual_mass += dq_dd * dmk;
        }
    }

    // Net condensed mass leaving vapor (exact water conservation!).
    const double net_cond_mass = updraft_cond_mass - dd_actual_mass;
    if (net_cond_mass <= 0.0) return;

    // Partition net_cond_mass EXACTLY: 75% surface rainc, 25% detrained qc at EL.
    constexpr double f_prec = 0.75;
    const double rainc_inc = f_prec * net_cond_mass;
    const double detr_mass = net_cond_mass - rainc_inc;
    const int el_idx = k_el * kVec + v_off;
    const double dqc_el = detr_mass / static_cast<double>(cs.dm[el_idx]);

    // Cloud-layer condensation heating normalized so sum(dm * (Cp*dT + Lv*dq)) == 0 identically.
    const double total_up_heat = kLv_d * updraft_cond_mass;
    const double inv_heat_w_sum = 1.0 / heat_w_sum;
    for (int k = k_lcl; k <= k_el; ++k) {
        const int idx = k * kVec + v_off;
        const double dmk = static_cast<double>(cs.dm[idx]);
        cs.dT_cu[k] += (total_up_heat * (cs.w_heat[k] * inv_heat_w_sum)) / (kCp_d * dmk);
    }

    const double inv_dt = 1.0 / dt_d;
    for (int k = 0; k <= k_el; ++k) {
        const int idx = k * kVec + v_off;
        const double qvn = std::max(0.0, static_cast<double>(cs.qv[idx]) + cs.dq_cu[k]);
        const double dT_k = cs.dT_cu[k];
        const double dth_k = dT_k / static_cast<double>(cs.pi[idx]);
        const double th_n = static_cast<double>(cs.th[idx]) + dth_k;
        const double T_n = static_cast<double>(cs.T[idx]) + dT_k;
        cs.qv[idx] = static_cast<Real>(qvn);
        cs.th[idx] = static_cast<Real>(th_n);
        cs.T[idx] = static_cast<Real>(T_n);
        s.qv(k, j, i) = static_cast<Real>(qvn);
        s.t(k, j, i) = static_cast<Real>(th_n - static_cast<double>(kTBase));
        s.temp(k, j, i) = static_cast<Real>(T_n);
        s.cu_qv_tend(k, j, i) = static_cast<Real>(cs.dq_cu[k] * inv_dt);
        s.cu_t_tend(k, j, i) = static_cast<Real>(dth_k * inv_dt);
    }
    s.qc(k_el, j, i) = static_cast<Real>(static_cast<double>(s.qc(k_el, j, i)) + dqc_el);
    s.cu_qc_tend(k_el, j, i) = static_cast<Real>(dqc_el * inv_dt);
    s.rainc(j, i) = static_cast<Real>(static_cast<double>(s.rainc(j, i)) + rainc_inc);
}

/// 2-moment bulk convective microphysics (Thompson/Morrison-inspired) in `double`:
/// - Prognostic mass (qv, qc, qr, qi, qs, qg) + number (nr, ni, ns, ng)
/// - Khairoutdinov-Kogan autoconversion & accretion + rain self-collection/breakup
/// - Morrison/Thompson ventilation rain evaporation (cold-pool fix!)
/// - Cooper ice nucleation, Bergeron deposition, aggregation, riming, wet-bulb melting
/// - 2-moment size-sorting sedimentation (v_mass > v_num)
/// - Exact column water & moist enthalpy conservation.
inline void microphysics_col_active(DomainState& s, Real dt, int j, int i, int v_off,
                                    ColStrip& cs, const PhysicsTuning& tune) noexcept {
    const int nz = s.nz;
    const double dt_d = static_cast<double>(dt);
    const double kNc = std::max(1.0e6, static_cast<double>(tune.mp_nc));
    const double kNcCm3 = kNc * 1.0e-6;
    const double kk_auto_coef = 1350.0 * std::pow(kNcCm3, -1.79);
    const double r0_mass = (4.0 / 3.0) * kPi_d * 1000.0 * std::pow(25.0e-6, 3.0);
    constexpr double lv2_cprv = (kLv_d * kLv_d) / (kCp_d * kRv_d);
    constexpr double ls2_cprv = (kLs_d * kLs_d) / (kCp_d * kRv_d);

    for (int k = 0; k < nz; ++k) {
        const int idx = k * kVec + v_off;
        double qv = std::max(0.0, static_cast<double>(s.qv(k, j, i)));
        double qc = std::max(0.0, static_cast<double>(s.qc(k, j, i)));
        double qr = std::max(0.0, static_cast<double>(s.qr(k, j, i)));
        double qi = std::max(0.0, static_cast<double>(s.qi(k, j, i)));
        double qs = std::max(0.0, static_cast<double>(s.qs(k, j, i)));
        double qg = std::max(0.0, static_cast<double>(s.qg(k, j, i)));

        double nr = std::max(0.0, static_cast<double>(s.nr(k, j, i)));
        double ni = std::max(0.0, static_cast<double>(s.ni(k, j, i)));
        double ns = std::max(0.0, static_cast<double>(s.ns(k, j, i)));
        double ng = std::max(0.0, static_cast<double>(s.ng(k, j, i)));

        enforce_psd_bounds(qr, nr, 1000.0, 50.0e-6, 3.5e-3, 0.8e-3);
        enforce_psd_bounds(qi, ni, 500.0, 10.0e-6, 300.0e-6, 50.0e-6);
        enforce_psd_bounds(qs, ns, 100.0, 100.0e-6, 6.0e-3, 1.0e-3);
        enforce_psd_bounds(qg, ng, 400.0, 150.0e-6, 8.0e-3, 1.5e-3);

        const double qc0 = qc, qr0 = qr, qi0 = qi, qs0 = qs, qg0 = qg;
        const double p_k = static_cast<double>(cs.p[idx]);
        const double pi_k = static_cast<double>(cs.pi[idx]);
        const double rho_k = std::max(0.05, static_cast<double>(cs.rho[idx]));
        const double T_init = static_cast<double>(cs.T[idx]);
        double T_cur = T_init;

        // 1. Khairoutdinov-Kogan warm-rain autoconversion & accretion (clean-continental Nc=100 cm^-3)
        if (qc > 1.0e-12) {
            const double dq_auto = clamp_d(kk_auto_coef * std::pow(qc, 2.47) * dt_d, 0.0, qc);
            if (dq_auto > 0.0) {
                qc -= dq_auto;
                qr += dq_auto;
                nr += dq_auto / r0_mass;
            }
            if (qr > 1.0e-12 && qc > 1.0e-12) {
                const double dq_accr = clamp_d(67.0 * std::pow(qc * qr, 1.15) * dt_d, 0.0, qc);
                qc -= dq_accr;
                qr += dq_accr;
            }
        }

        // Rain self-collection / collisional breakup toward D_eq ~ 1.5 mm
        if (qr > 1.0e-12) {
            enforce_psd_bounds(qr, nr, 1000.0, 50.0e-6, 3.5e-3, 0.8e-3);
            const double lam_r = compute_lambda_exp(qr, nr, 1000.0, 50.0e-6, 3.5e-3);
            const double D_r = 1.0 / lam_r;
            if (D_r > 1.4e-3) {
                // Breakup relaxes mean drop diameter back toward 1.4 mm
                const double n_eq = qr / (kPi_d * 1000.0 * std::pow(1.4e-3, 3.0));
                nr += (n_eq - nr) * clamp_d(0.05 * dt_d, 0.0, 0.5);
            } else if (nr > 1.0) {
                // Self-collection coalescence reduces nr gently
                const double sc_rate = clamp_d(2.0 * rho_k * qr * dt_d, 0.0, 0.15);
                nr *= (1.0 - sc_rate);
            }
            enforce_psd_bounds(qr, nr, 1000.0, 50.0e-6, 3.5e-3, 0.8e-3);
        }

        // 2. Cold-phase / mixed-phase conversions
        if (T_cur <= kTHomFrz_d) {
            if (qc > 0.0) {
                qi += qc;
                ni += kNc / rho_k;
                qc = 0.0;
            }
            if (qr > 0.0) {
                qg += qr;
                ng += nr;
                qr = 0.0;
                nr = 0.0;
            }
        } else if (T_cur < kTFreeze_d) {
            const double dT_sup = kTFreeze_d - T_cur;
            // Cooper (1986) primary ice nucleation when supersaturated w.r.t. ice
            if (T_cur < 268.15) {
                const double qvs_i = qsat_from_es_d(p_k, es_ice_d(T_cur));
                if (qv > qvs_i) {
                    const double n_coop =
                        std::min(5.0e5, 5.0 * std::exp(0.304 * std::min(dT_sup, 40.0))) / rho_k;
                    if (ni < n_coop) {
                        const double dn_nuc = n_coop - ni;
                        const double m_nuc = kPi_d * 500.0 * std::pow(20.0e-6, 3.0);
                        const double dq_nuc = std::min(0.1 * (qv - qvs_i), dn_nuc * m_nuc);
                        if (dq_nuc > 0.0) {
                            qv -= dq_nuc;
                            qi += dq_nuc;
                            ni += dq_nuc / m_nuc;
                        }
                    }
                }
            }
            // Bergeron / heterogeneous freezing of supercooled cloud water (qc -> qi)
            if (qc > 1.0e-12) {
                const double berg = (qi > 1.0e-12) ? (2.0e-4 * dt_d) : 0.0;
                const double het = 1.0 - std::exp(-5.0e-5 * dT_sup * dt_d);
                const double dq_frz_c = clamp_d(qc * std::min(1.0, het + berg), 0.0, qc);
                if (dq_frz_c > 0.0) {
                    qc -= dq_frz_c;
                    qi += dq_frz_c;
                    ni += dq_frz_c / (kPi_d * 500.0 * std::pow(30.0e-6, 3.0));
                }
            }
            // Bigg rain freezing (qr -> qg, conserving drop number)
            if (qr > 1.0e-12) {
                const double rate_frz_r = 1.0e-4 * (std::exp(0.35 * std::min(dT_sup, 40.0)) - 1.0);
                const double frac = 1.0 - std::exp(-rate_frz_r * dt_d);
                const double dq_frz_r = clamp_d(qr * frac, 0.0, qr);
                const double dn_frz_r = nr * (dq_frz_r / qr);
                qr -= dq_frz_r;
                nr = std::max(0.0, nr - dn_frz_r);
                qg += dq_frz_r;
                ng += dn_frz_r;
            }
            // Riming: snow & graupel collecting cloud water and rain
            if (qs > 1.0e-12 && qc > 1.0e-12) {
                const double dq_rim_s = clamp_d(1.5 * qc * std::pow(qs, 0.875) * dt_d, 0.0, qc);
                qc -= dq_rim_s;
                if (qc > 5.0e-4) {
                    qs += 0.5 * dq_rim_s;
                    qg += 0.5 * dq_rim_s;
                    ng += 0.5 * dq_rim_s / (kPi_d * 400.0 * std::pow(1.0e-3, 3.0));
                } else {
                    qs += dq_rim_s;
                }
            }
            if (qg > 1.0e-12 && qc > 1.0e-12) {
                const double dq_rim_g = clamp_d(2.0 * qc * std::pow(qg, 0.875) * dt_d, 0.0, qc);
                qc -= dq_rim_g;
                qg += dq_rim_g;
            }
            if (qs > 1.0e-12 && qr > 1.0e-12) {
                const double dq_rcol_s = clamp_d(2.0 * qr * std::pow(qs, 0.8) * dt_d, 0.0, qr);
                const double dn_rcol_s = nr * (dq_rcol_s / qr);
                qr -= dq_rcol_s;
                nr = std::max(0.0, nr - dn_rcol_s);
                qg += dq_rcol_s;
                ng += dn_rcol_s;
            }
            if (qg > 1.0e-12 && qr > 1.0e-12) {
                const double dq_rcol_g = clamp_d(1.5 * qr * std::pow(qg, 0.8) * dt_d, 0.0, qr);
                const double dn_rcol_g = nr * (dq_rcol_g / qr);
                qr -= dq_rcol_g;
                nr = std::max(0.0, nr - dn_rcol_g);
                qg += dq_rcol_g;
            }
            // Ice aggregation (qi -> qs, conserving pair-reduced number)
            if (qi > 1.0e-4) {
                const double dq_iauto = clamp_d(1.0e-3 * (qi - 1.0e-4) * dt_d, 0.0, qi);
                const double frac_i = dq_iauto / qi;
                const double dn_iauto = ni * frac_i * 0.5;
                qi -= dq_iauto;
                ni = std::max(0.0, ni * (1.0 - frac_i));
                qs += dq_iauto;
                ns += dn_iauto;
            }
            if (qs > 1.0e-12 && qi > 1.0e-12) {
                const double dq_icol_s = clamp_d(qi * std::pow(qs, 0.8) * dt_d, 0.0, qi);
                const double dn_icol_s = ni * (dq_icol_s / qi);
                qi -= dq_icol_s;
                ni = std::max(0.0, ni - dn_icol_s);
                qs += dq_icol_s;
            }
            T_cur = T_init + (kLv_d * ((qc + qr) - (qc0 + qr0)) +
                              kLs_d * ((qi + qs + qg) - (qi0 + qs0 + qg0))) /
                                 kCp_d;
        } else {
            // Wet-bulb energy-budgeted melting (conserving number ns -> nr, ng -> nr)
            double rem_mlt = kCp_d * (T_cur - kTFreeze_d) / kLf_d;
            const double dT_warm = T_cur - kTFreeze_d;
            if (qi > 1.0e-12 && rem_mlt > 0.0) {
                const double dq_mlt_i =
                    std::min({qi, qi * std::min(1.0, 0.05 * dT_warm * dt_d), rem_mlt});
                const double frac_i = dq_mlt_i / qi;
                qi -= dq_mlt_i;
                ni = std::max(0.0, ni * (1.0 - frac_i));
                qc += dq_mlt_i;
                rem_mlt -= dq_mlt_i;
            }
            if (qs > 1.0e-12 && rem_mlt > 0.0) {
                const double dq_mlt_s =
                    std::min({qs, qs * std::min(1.0, 0.004 * dT_warm * dt_d), rem_mlt});
                const double dn_mlt_s = ns * (dq_mlt_s / qs);
                qs -= dq_mlt_s;
                ns = std::max(0.0, ns - dn_mlt_s);
                qr += dq_mlt_s;
                nr += dn_mlt_s;
                rem_mlt -= dq_mlt_s;
            }
            if (qg > 1.0e-12 && rem_mlt > 0.0) {
                const double dq_mlt_g =
                    std::min({qg, qg * std::min(1.0, 0.003 * dT_warm * dt_d), rem_mlt});
                const double dn_mlt_g = ng * (dq_mlt_g / qg);
                qg -= dq_mlt_g;
                ng = std::max(0.0, ng - dn_mlt_g);
                qr += dq_mlt_g;
                nr += dn_mlt_g;
                rem_mlt -= dq_mlt_g;
            }
            T_cur = T_init + (kLv_d * ((qc + qr) - (qc0 + qr0)) +
                              kLs_d * ((qi + qs + qg) - (qi0 + qs0 + qg0))) /
                                 kCp_d;
        }

        // 3. Morrison/Thompson ventilation rain evaporation (cold-pool generator!)
        if (qr > 1.0e-12) {
            enforce_psd_bounds(qr, nr, 1000.0, 50.0e-6, 3.5e-3, 0.8e-3);
            const double qvs_w = qsat_from_es_d(p_k, es_water_d(T_cur));
            if (qv < qvs_w) {
                const double S = qv / qvs_w - 1.0;  // Negative when subsaturated
                const double t_ratio = T_cur / 273.15;
                const double p_ratio = 101325.0 / std::max(100.0, p_k);
                constexpr double K_a = 0.024;  // W / (m K)
                const double D_v = 2.11e-5 * std::pow(t_ratio, 1.94) * p_ratio;
                const double nu_a = 1.328e-5 * std::pow(t_ratio, 1.75) * p_ratio;
                const double Sc = nu_a / D_v;
                const double AB = (kLv_d * kLv_d) / (K_a * kRv_d * T_cur * T_cur) +
                                  1.0 / std::max(1.0e-12, rho_k * qvs_w * D_v);

                const double lam_r = compute_lambda_exp(qr, nr, 1000.0, 50.0e-6, 3.5e-3);
                const double N_0r = rho_k * nr * lam_r;
                const double rho_fac = std::sqrt(1.2 / rho_k);
                // a_r = 841.99667, Gamma((b_r + 5)/2) = Gamma(2.9) = 1.827355
                const double f_v =
                    2.0 * kPi_d * N_0r *
                    (0.78 / (lam_r * lam_r) +
                     0.31 * std::cbrt(Sc) * std::sqrt(841.99667 * rho_fac / nu_a) * 1.827355 /
                         std::pow(lam_r, 2.9));

                const double dq_wb =
                    std::max(0.0, qvs_w - qv) * 0.9 / (1.0 + lv2_cprv * qvs_w / (T_cur * T_cur));
                const double dq_evap_r =
                    std::min({qr, dq_wb,
                              (-S) * f_v / (rho_k * AB) * dt_d *
                                  static_cast<double>(tune.evap_scale)});
                if (dq_evap_r > 0.0) {
                    const double dn_evap_r = nr * (dq_evap_r / qr);
                    qr -= dq_evap_r;
                    nr = std::max(0.0, nr - dn_evap_r);
                    qv += dq_evap_r;
                    T_cur -= (kLv_d / kCp_d) * dq_evap_r;
                }
            }
        }

        // Snow & graupel sublimation in subsaturated sub-freezing air
        if (T_cur < kTFreeze_d && (qs > 1.0e-12 || qg > 1.0e-12)) {
            const double qvs_i = qsat_from_es_d(p_k, es_ice_d(T_cur));
            if (qv < qvs_i) {
                const double denom_i = 1.0 + ls2_cprv * qvs_i / (T_cur * T_cur);
                if (qs > 1.0e-12) {
                    const double s_def_i = qvs_i - qv;
                    const double dq_sub_s =
                        std::min({qs, 5.0e-4 * s_def_i * std::pow(qs, 0.525) * dt_d,
                                  0.5 * s_def_i / denom_i});
                    if (dq_sub_s > 0.0) {
                        const double frac_s = dq_sub_s / qs;
                        qs -= dq_sub_s;
                        ns = std::max(0.0, ns * (1.0 - frac_s));
                        qv += dq_sub_s;
                        T_cur -= (kLs_d / kCp_d) * dq_sub_s;
                    }
                }
                if (qg > 1.0e-12 && qv < qvs_i) {
                    const double s_def_i = qvs_i - qv;
                    const double dq_sub_g =
                        std::min({qg, 3.0e-4 * s_def_i * std::pow(qg, 0.525) * dt_d,
                                  0.5 * s_def_i / denom_i});
                    if (dq_sub_g > 0.0) {
                        const double frac_g = dq_sub_g / qg;
                        qg -= dq_sub_g;
                        ng = std::max(0.0, ng * (1.0 - frac_g));
                        qv += dq_sub_g;
                        T_cur -= (kLs_d / kCp_d) * dq_sub_g;
                    }
                }
            }
        }

        // 4. Mixed-phase saturation adjustment (equilibrium between qv, qc, qi)
        for (int iter = 0; iter < 2; ++iter) {
            const double f_liq = liquid_fraction_d(T_cur);
            const double L_eff = f_liq * kLv_d + (1.0 - f_liq) * kLs_d;
            const double es_mix = (f_liq >= 1.0)
                                      ? es_water_d(T_cur)
                                      : ((f_liq <= 0.0) ? es_ice_d(T_cur)
                                                        : (f_liq * es_water_d(T_cur) +
                                                           (1.0 - f_liq) * es_ice_d(T_cur)));
            const double qvs = qsat_from_es_d(p_k, es_mix);
            const double dqvs_dT = L_eff * qvs / (kRv_d * T_cur * T_cur);
            const double denom = 1.0 + (L_eff / kCp_d) * dqvs_dT;
            const double delta = (qv - qvs) / denom;
            if (delta > 0.0) {
                const double cond = std::min(delta, qv);
                const double d_qc = f_liq * cond;
                const double d_qi = cond - d_qc;
                qv -= cond;
                qc += d_qc;
                qi += d_qi;
                T_cur += (kLv_d * d_qc + kLs_d * d_qi) / kCp_d;
            } else if (delta < 0.0 && (qc > 0.0 || qi > 0.0)) {
                const double evap = std::min(-delta, qc + qi);
                const double d_qc = std::min(evap, qc);
                const double d_qi = std::min(evap - d_qc, qi);
                if (d_qi > 0.0 && qi > 0.0) {
                    ni = std::max(0.0, ni * (1.0 - d_qi / qi));
                }
                qc -= d_qc;
                qi -= d_qi;
                qv += (d_qc + d_qi);
                T_cur -= (kLv_d * d_qc + kLs_d * d_qi) / kCp_d;
            }
        }

        // Exact thermodynamic consistency in double for zero enthalpy drift.
        const double d_liq = (qc + qr) - (qc0 + qr0);
        const double d_ice = (qi + qs + qg) - (qi0 + qs0 + qg0);
        const double dT_exact = (kLv_d * d_liq + kLs_d * d_ice) / kCp_d;
        const double T_final_d = clamp_d(T_init + dT_exact, 100.0, 420.0);
        const Real T_final = static_cast<Real>(T_final_d);

        enforce_psd_bounds(qr, nr, 1000.0, 50.0e-6, 3.5e-3, 0.8e-3);
        enforce_psd_bounds(qi, ni, 500.0, 10.0e-6, 300.0e-6, 50.0e-6);
        enforce_psd_bounds(qs, ns, 100.0, 100.0e-6, 6.0e-3, 1.0e-3);
        enforce_psd_bounds(qg, ng, 400.0, 150.0e-6, 8.0e-3, 1.5e-3);

        const Real qv_out = static_cast<Real>(qv > 0.0 ? qv : 0.0);
        s.qv(k, j, i) = qv_out;
        s.qc(k, j, i) = static_cast<Real>(qc > 0.0 ? qc : 0.0);
        s.t(k, j, i) = static_cast<Real>((T_final_d / pi_k) - static_cast<double>(kTBase));
        s.temp(k, j, i) = T_final;
        cs.qv[idx] = qv_out;
        cs.T[idx] = T_final;

        cs.qr[k] = qr > 0.0 ? qr : 0.0;
        cs.qi[k] = qi > 0.0 ? qi : 0.0;
        cs.qs[k] = qs > 0.0 ? qs : 0.0;
        cs.qg[k] = qg > 0.0 ? qg : 0.0;
        cs.nr[k] = nr > 0.0 ? nr : 0.0;
        cs.ni[k] = ni > 0.0 ? ni : 0.0;
        cs.ns[k] = ns > 0.0 ? ns : 0.0;
        cs.ng[k] = ng > 0.0 ? ng : 0.0;
    }

    // 5. Sub-stepped 2-moment size-sorting sedimentation (v_mass > v_num) into rainnc (mm).
    double precip_inc = 0.0;
    precip_inc += sediment_species_2m(nz, dt_d, cs.dm, cs.rho, v_off, cs.qr, cs.nr, cs.mass,
                                      cs.flux, cs.nmass, cs.nflux, 1000.0, 50.0e-6, 3.5e-3, 0.8e-3,
                                      0.55, vm_rain);
    precip_inc += sediment_species_2m(nz, dt_d, cs.dm, cs.rho, v_off, cs.qi, cs.ni, cs.mass,
                                      cs.flux, cs.nmass, cs.nflux, 500.0, 10.0e-6, 300.0e-6,
                                      50.0e-6, 0.65, vm_ice);
    precip_inc += sediment_species_2m(nz, dt_d, cs.dm, cs.rho, v_off, cs.qs, cs.ns, cs.mass,
                                      cs.flux, cs.nmass, cs.nflux, 100.0, 100.0e-6, 6.0e-3, 1.0e-3,
                                      0.70, vm_snow);
    precip_inc += sediment_species_2m(nz, dt_d, cs.dm, cs.rho, v_off, cs.qg, cs.ng, cs.mass,
                                      cs.flux, cs.nmass, cs.nflux, 400.0, 150.0e-6, 8.0e-3, 1.5e-3,
                                      0.60, vm_graupel);

    for (int k = 0; k < nz; ++k) {
        s.qr(k, j, i) = static_cast<Real>(cs.qr[k]);
        s.qi(k, j, i) = static_cast<Real>(cs.qi[k]);
        s.qs(k, j, i) = static_cast<Real>(cs.qs[k]);
        s.qg(k, j, i) = static_cast<Real>(cs.qg[k]);
        s.nr(k, j, i) = static_cast<Real>(cs.nr[k]);
        s.ni(k, j, i) = static_cast<Real>(cs.ni[k]);
        s.ns(k, j, i) = static_cast<Real>(cs.ns[k]);
        s.ng(k, j, i) = static_cast<Real>(cs.ng[k]);
    }
    s.rainnc(j, i) = static_cast<Real>(static_cast<double>(s.rainnc(j, i)) + precip_inc);
}

/// Unit-stride cloud-free/subsaturated fast-skip mask across `nv` contiguous columns.
inline void microphysics_strip(DomainState& s, Real dt, int j, int i0, int nv,
                               ColStrip& cs, const PhysicsTuning& tune) noexcept {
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
        const Real* __restrict__ nr_r = s.nr.row_ptr(k, j) + i0;
        const Real* __restrict__ ni_r = s.ni.row_ptr(k, j) + i0;
        const Real* __restrict__ ns_r = s.ns.row_ptr(k, j) + i0;
        const Real* __restrict__ ng_r = s.ng.row_ptr(k, j) + i0;
        const Real* __restrict__ qv_r = s.qv.row_ptr(k, j) + i0;

        for (int v = 0; v < nv; ++v) {
            if (active[v]) continue;
            const Real qv_raw = qv_r[v];
            if (qc_r[v] != kR0 || qr_r[v] != kR0 || qi_r[v] != kR0 || qs_r[v] != kR0 ||
                qg_r[v] != kR0 || nr_r[v] != kR0 || ni_r[v] != kR0 || ns_r[v] != kR0 ||
                ng_r[v] != kR0 || qv_raw < kR0) {
                active[v] = 1;
                ++n_active;
                continue;
            }
            const Real Tk = cs.T[off + v];
            // Strictly conservative lower-bound fast-skip (avoids fast_expf on clearly dry layers).
            if ((Tk > static_cast<Real>(275.0) && qv_raw < static_cast<Real>(1.0e-3)) ||
                (Tk > static_cast<Real>(255.0) && qv_raw < static_cast<Real>(1.0e-4)) ||
                (Tk > static_cast<Real>(235.0) && qv_raw < static_cast<Real>(1.0e-5))) {
                continue;
            }
            if (qv_raw >= static_cast<Real>(0.98) * qsat_from_es(cs.p[off + v], es_mix_fast(Tk))) {
                active[v] = 1;
                ++n_active;
            }
        }
    }

    if (n_active == 0) return;
    for (int v = 0; v < nv; ++v) {
        if (active[v]) {
            microphysics_col_active(s, dt, j, i0 + v, v, cs, tune);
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

    const bool interior_u = (i0 >= 1 && i0 + nv <= nx);
    for (int k = 0; k < nz; ++k) {
        const int off = k * kVec;
        const Real c1 = s.c1h(k);
        const Real c2 = s.c2h(k);
        const Real dnw_g = std::abs(s.dnw(k)) * kInvG;
        const Real* __restrict__ ur = s.u.row_ptr(k, j) + i0;
        const Real* __restrict__ rr = s.rho.row_ptr(k, j);
        const Real* __restrict__ zr = s.z.row_ptr(k, j);
        if (interior_u) {
            const Real* __restrict__ rr_l = rr + (i0 - 1);
            const Real* __restrict__ rr_r = rr + i0;
            const Real* __restrict__ zr_l = zr + (i0 - 1);
            const Real* __restrict__ zr_r = zr + i0;
#pragma omp simd
            for (int v = 0; v < nv; ++v) {
                cs.th[off + v] = ur[v];
                cs.dm[off + v] = std::max(static_cast<Real>(1e-6), (c1 * mut_u[v] + c2) * dnw_g);
                Real rk = static_cast<Real>(0.5) * (rr_l[v] + rr_r[v]);
                if (rk <= static_cast<Real>(1e-4)) rk = kR1;
                cs.rho[off + v] = rk;
                cs.z[off + v] = static_cast<Real>(0.5) * (zr_l[v] + zr_r[v]);
            }
        } else {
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
        if (interior_u) {
            const Real* __restrict__ km_l = km_r + (i0 - 1);
            const Real* __restrict__ km_rr = km_r + i0;
#pragma omp simd
            for (int v = 0; v < nv; ++v) {
                const Real dz_half = std::max(kR1, cs.z[off1 + v] - cs.z[off + v]);
                const Real rho_half = static_cast<Real>(0.5) * (cs.rho[off + v] + cs.rho[off1 + v]);
                const Real km = static_cast<Real>(0.5) * (km_l[v] + km_rr[v]);
                cs.gm[off + v] = rho_half * km / dz_half;
            }
        } else {
            for (int v = 0; v < nv; ++v) {
                const Real dz_half = std::max(kR1, cs.z[off1 + v] - cs.z[off + v]);
                const Real rho_half = static_cast<Real>(0.5) * (cs.rho[off + v] + cs.rho[off1 + v]);
                const Real km = static_cast<Real>(0.5) * (km_r[il_a[v]] + km_r[ir_a[v]]);
                cs.gm[off + v] = rho_half * km / dz_half;
            }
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

/// Surface diagnostics using Zilitinkevich thermal roughness `z0h` for `t2` consistency.
inline void surface_diag_strip(DomainState& s, int j, int i0, int nv,
                               const PhysicsTuning& tune) noexcept {
    const Real* __restrict__ xl = s.xland.row_ptr(j) + i0;
    const Real* __restrict__ pb0 = s.pb.row_ptr(0, j) + i0;
    const Real* __restrict__ p0 = s.p.row_ptr(0, j) + i0;
    const Real* __restrict__ t0 = s.t.row_ptr(0, j) + i0;
    const Real* __restrict__ qv0 = s.qv.row_ptr(0, j) + i0;
    const Real* __restrict__ z0_lev = s.z.row_ptr(0, j) + i0;
    const Real* __restrict__ hgt = s.hgt.row_ptr(j) + i0;
    const Real* __restrict__ vegfra = s.vegfra.row_ptr(j) + i0;
    const int* __restrict__ ivg = s.ivgtyp.row_ptr(j) + i0;
    const Real* __restrict__ ust_r = s.ust.row_ptr(j) + i0;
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
        const VegProps& veg = get_veg_props(ivg[v]);
        const Real f_veg = is_water ? kR0
                                    : clamp_r(vegfra[v] * static_cast<Real>(0.01),
                                              kR0, static_cast<Real>(0.95));
        const Real z0_raw = is_water
                                ? static_cast<Real>(1.0e-4)
                                : (f_veg * veg.z0_veg + (kR1 - f_veg) * static_cast<Real>(0.02)) *
                                      tune.z0_scale;
        const Real z0 = clamp_r(z0_raw, static_cast<Real>(1.0e-4), static_cast<Real>(2.0));
        const Real ust = clamp_r(ust_r[v], static_cast<Real>(0.02), static_cast<Real>(5.0));
        constexpr Real nu_air = static_cast<Real>(1.5e-5);
        const Real k_B = is_water
                             ? kR0
                             : clamp_r(static_cast<Real>(0.1) * kVonKarman * sqrt_r(ust * z0 / nu_air),
                                       static_cast<Real>(0.2), static_cast<Real>(2.0));
        const Real z0h = std::max(static_cast<Real>(1.0e-5), z0 * exp_r(-k_B));
        const Real tsk = clamp_r(tsk_r[v], static_cast<Real>(180.0), static_cast<Real>(350.0));

        psfc[v] = clamp_r(p_0 * exp_r(kG * z_1_p / (kRd * Tv_0)),
                          static_cast<Real>(30000.0), static_cast<Real>(115000.0));
        const Real phi_u =
            (tsk > T_0)
                ? std::min(static_cast<Real>(2.5), tune.phiu_scale * sqrt_r(tsk - T_0))
                : kR0;
        const Real w_2m =
            clamp_r((log_r(static_cast<Real>(2.0) / z0h + kR1) + phi_u) /
                        (log_r(z_1 / z0h + kR1) + phi_u),
                    static_cast<Real>(0.15), static_cast<Real>(0.93));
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
    const PhysicsTuning default_tune{};

#pragma omp parallel
    {
        ColStrip cs(nz);
#pragma omp for schedule(static)
        for (int j = 0; j < ny; ++j) {
            for (int i0 = 0; i0 < nx; i0 += kVec) {
                const int nv = std::min(kVec, nx - i0);
                load_strip_thermo(s, j, i0, nv, kR0, cs);
                microphysics_strip(s, dt, j, i0, nv, cs, default_tune);
            }
        }
    }
}

/// Multi-band RRTMGP-inspired correlated-k 2-stream radiative transfer:
/// - Parses true UTC start hour & DOY from `s.start_time_str` (fixes 12h clock bug!)
/// - 6-band LW with diffusivity D=1.66 and true 8-12 um atmospheric window
/// - 4-band SW (UV, Vis, NIR-1, NIR-2) with Rayleigh, O3, H2O, Delta-Eddington clouds,
///   and 1-bounce surface albedo reflection.
void step_radiation(DomainState& s, Real /*dt_rad*/, double sim_time_s, int julian_day) {
    const int nz = s.nz;
    const int ny = s.ny;
    const int nx = s.nx;

    double start_utc_hour = 12.0;
    int doy_int = julian_day;
    parse_start_time_utc(s.start_time_str, julian_day, start_utc_hour, doy_int);

    const double doy = static_cast<double>(doy_int);
    constexpr double kDeg2Rad_d = kPi_d / 180.0;
    const double decl_d = 23.44 * kDeg2Rad_d * std::sin(2.0 * kPi_d * (284.0 + doy) / 365.0);
    const Real sin_decl = static_cast<Real>(std::sin(decl_d));
    const Real cos_decl = static_cast<Real>(std::cos(decl_d));
    const Real ecc_fac = static_cast<Real>(1.0 + 0.033 * std::cos(2.0 * kPi_d * doy / 365.0));
    const Real s0_ecc = kSolarConst * ecc_fac;
    double utc_hour = std::fmod(start_utc_hour + sim_time_s / 3600.0, 24.0);
    if (utc_hour < 0.0) utc_hour += 24.0;

    constexpr Real sw_cap = static_cast<Real>(20.0 / 86400.0);
    constexpr Real lw_cool_cap = static_cast<Real>(-30.0 / 86400.0);
    constexpr Real lw_heat_cap = static_cast<Real>(15.0 / 86400.0);
    constexpr Real kDiff = static_cast<Real>(1.66);

    // 6-band LW weights (sum == 1.0): 0-500, 500-800, 800-1200 (window), 1200-1500, 1500-2000, >2000 cm^-1
    constexpr Real kLwW[6] = {
        static_cast<Real>(0.27), static_cast<Real>(0.22), static_cast<Real>(0.28),
        static_cast<Real>(0.11), static_cast<Real>(0.08), static_cast<Real>(0.04)};
    // 4-band SW solar fractions (sum == 1.0): UV, Vis, NIR-1, NIR-2
    constexpr Real kSwF[4] = {
        static_cast<Real>(0.07), static_cast<Real>(0.41),
        static_cast<Real>(0.33), static_cast<Real>(0.19)};
    constexpr Real kSwOmegaC[4] = {
        static_cast<Real>(0.999), static_cast<Real>(0.9999),
        static_cast<Real>(0.995), static_cast<Real>(0.92)};
    constexpr Real kSwGc = static_cast<Real>(0.85);
    constexpr Real kSwG2 = kSwGc * kSwGc;
    constexpr Real kSwRay[4] = {
        static_cast<Real>(0.35), static_cast<Real>(0.09),
        static_cast<Real>(0.012), static_cast<Real>(0.002)};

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

                const Real albedo =
                    clamp_r(s.albedo(j, i), static_cast<Real>(0.05), static_cast<Real>(0.85));

                for (int k = 0; k < nz; ++k) {
                    const Real p_k = cell_pressure(s, k, j, i);
                    const Real pi_k = fast_exner(p_k);
                    const Real Tk = clamp_r((s.t(k, j, i) + kTBase) * pi_k,
                                            static_cast<Real>(150.0), static_cast<Real>(360.0));
                    const Real dm_k = cell_dm(s, k, mut_ij);
                    const Real qv_k = std::max(kR0, s.qv(k, j, i));
                    const Real qc_k = std::max(kR0, s.qc(k, j, i));
                    const Real qi_k = std::max(kR0, s.qi(k, j, i));
                    const Real qs_k = std::max(kR0, s.qs(k, j, i));
                    const Real qice_k = qi_k + qs_k;
                    const Real dp_p0 = (dm_k * kG) * kInvP0;
                    const Real t2 = Tk * Tk;

                    w.p[k] = p_k;
                    w.T[k] = Tk;
                    w.dm[k] = dm_k;
                    w.qv[k] = qv_k;
                    w.dp_p0[k] = dp_p0;
                    w.wvp[k] = dm_k * qv_k;
                    w.tau_cld_lw[k] = (qc_k > kR0 || qice_k > kR0)
                                          ? (static_cast<Real>(85.0) * dm_k * qc_k +
                                             static_cast<Real>(45.0) * dm_k * qi_k +
                                             static_cast<Real>(30.0) * dm_k * qs_k)
                                          : kR0;
                    w.tau_cld_sw[k] = (qc_k > kR0 || qice_k > kR0)
                                          ? (static_cast<Real>(150.0) * dm_k * qc_k +
                                             static_cast<Real>(60.0) * dm_k * qice_k)
                                          : kR0;
                    // Stratospheric-weighted ozone profile (~1 column avg)
                    w.o3_dp[k] =
                        dp_p0 * (static_cast<Real>(0.25) +
                                 static_cast<Real>(2.5) * exp_r(-p_k / static_cast<Real>(15000.0)));
                    w.bb[k] = kSigmaSB * t2 * t2;
                    w.sw_abs[k] = kR0;
                    w.lw_net[k] = kR0;
                }

                // --- 4-Band Shortwave with Delta-Eddington clouds & 1-bounce albedo ---
                Real swdown_tot = kR0;
                if (cos_z > kR0) {
                    const Real mu0 = std::max(static_cast<Real>(0.08), cos_z);
                    const Real inv_mu0 = kR1 / mu0;
                    const Real s_toa = s0_ecc * cos_z;

                    for (int b = 0; b < 4; ++b) {
                        const Real om_c = kSwOmegaC[b];
                        const Real de_scale = kR1 - om_c * kSwG2;
                        const Real om_de = ((kR1 - kSwG2) * om_c) /
                                           std::max(static_cast<Real>(1e-6), de_scale);
                        const Real g_de = kSwGc / (kR1 + kSwGc);
                        const Real scat_fac = static_cast<Real>(0.75) * (kR1 - g_de) * inv_mu0;
                        const Real abs_c_fac = kR1 - om_de;
                        const Real ray_b = kSwRay[b];
                        const Real ray_bs_fac = static_cast<Real>(0.5) * ray_b * inv_mu0;

                        Real f_clear = s_toa * kSwF[b];
                        Real tau_bs_cum = kR0;

                        for (int k = nz - 1; k >= 0; --k) {
                            const Real dp_p0 = w.dp_p0[k];
                            const Real wvp = w.wvp[k];
                            Real tau_abs_gas = kR0;
                            if (b == 0) {
                                tau_abs_gas = static_cast<Real>(0.18) * w.o3_dp[k];
                            } else if (b == 1) {
                                tau_abs_gas = static_cast<Real>(0.02) * w.o3_dp[k];
                            } else if (b == 2) {
                                tau_abs_gas = static_cast<Real>(0.008) * wvp;
                            } else {
                                tau_abs_gas = static_cast<Real>(0.045) * wvp +
                                              static_cast<Real>(0.05) * dp_p0;
                            }
                            const Real tau_c_de = de_scale * w.tau_cld_sw[k];
                            const Real tau_abs_tot = tau_abs_gas + abs_c_fac * tau_c_de;
                            w.tau_abs_sw[k] = tau_abs_tot;

                            const Real trans_abs =
                                exp_r(-std::min(tau_abs_tot * inv_mu0, static_cast<Real>(12.0)));
                            const Real t_scat_above = kR1 / (kR1 + tau_bs_cum);
                            w.sw_abs[k] += f_clear * t_scat_above * (kR1 - trans_abs);

                            f_clear *= trans_abs;
                            tau_bs_cum += ray_bs_fac * dp_p0 + scat_fac * tau_c_de;
                        }

                        const Real f_sfc_dn = f_clear / (kR1 + tau_bs_cum);
                        swdown_tot += f_sfc_dn;

                        // 1-bounce upward reflected stream absorbed through atmosphere
                        Real f_up = albedo * f_sfc_dn;
                        for (int k = 0; k < nz; ++k) {
                            const Real tr_up =
                                exp_r(-std::min(kDiff * w.tau_abs_sw[k], static_cast<Real>(12.0)));
                            w.sw_abs[k] += f_up * (kR1 - tr_up);
                            f_up *= tr_up;
                        }
                    }
                    for (int k = 0; k < nz; ++k) {
                        s.sw_tend(k, j, i) = clamp_r(w.sw_abs[k] / (kCp * w.dm[k]), kR0, sw_cap);
                    }
                } else {
                    for (int k = 0; k < nz; ++k) s.sw_tend(k, j, i) = kR0;
                }
                s.swdown(j, i) = std::max(kR0, swdown_tot);

                // --- 6-Band Longwave with diffusivity D = 1.66 & 8-12 um atmospheric window ---
                const Real tsk =
                    clamp_r(s.tsk(j, i), static_cast<Real>(180.0), static_cast<Real>(350.0));
                const Real emiss_sfc = clamp_r(s.emiss(j, i), static_cast<Real>(0.8), kR1);
                const Real tsk2 = tsk * tsk;
                const Real bb_sfc = emiss_sfc * kSigmaSB * tsk2 * tsk2;
                Real glw_tot = kR0;

                for (int b = 0; b < 6; ++b) {
                    const Real wb = kLwW[b];
                    for (int k = 0; k < nz; ++k) {
                        const Real wvp = w.wvp[k];
                        const Real dp_p0 = w.dp_p0[k];
                        Real tau_gas = kR0;
                        switch (b) {
                            case 0:  // 0-500 cm^-1 H2O rotational
                                tau_gas = static_cast<Real>(12.0) * wvp;
                                break;
                            case 1:  // 500-800 cm^-1 CO2 15 um + H2O
                                tau_gas = static_cast<Real>(3.5) * dp_p0 +
                                          static_cast<Real>(2.5) * wvp;
                                break;
                            case 2:  // 800-1200 cm^-1 Atmospheric window + e-type continuum + O3
                                tau_gas = (static_cast<Real>(0.015) +
                                           static_cast<Real>(0.15) * w.qv[k] * w.p[k] * kInvP0) *
                                              wvp +
                                          static_cast<Real>(0.04) * dp_p0;
                                break;
                            case 3:  // 1200-1500 cm^-1 H2O/CH4/N2O
                                tau_gas = static_cast<Real>(3.0) * wvp +
                                          static_cast<Real>(0.35) * dp_p0;
                                break;
                            case 4:  // 1500-2000 cm^-1 H2O 6.3 um
                                tau_gas = static_cast<Real>(15.0) * wvp;
                                break;
                            default: // >2000 cm^-1 near-IR tail
                                tau_gas = static_cast<Real>(0.25) * wvp +
                                          static_cast<Real>(0.15) * dp_p0;
                                break;
                        }
                        const Real tau_eff = kDiff * (tau_gas + w.tau_cld_lw[k]);
                        w.eps[k] = kR1 - exp_r(-std::min(tau_eff, static_cast<Real>(25.0)));
                    }

                    w.fup[0] = wb * bb_sfc;
                    for (int k = 0; k < nz; ++k) {
                        const Real bbk = wb * w.bb[k];
                        w.fup[k + 1] = (kR1 - w.eps[k]) * w.fup[k] + w.eps[k] * bbk;
                    }
                    w.fdn[nz] = kR0;
                    for (int k = nz - 1; k >= 0; --k) {
                        const Real bbk = wb * w.bb[k];
                        w.fdn[k] = (kR1 - w.eps[k]) * w.fdn[k + 1] + w.eps[k] * bbk;
                    }
                    glw_tot += w.fdn[0];
                    for (int k = 0; k < nz; ++k) {
                        w.lw_net[k] += (w.fup[k] - w.fup[k + 1]) + (w.fdn[k + 1] - w.fdn[k]);
                    }
                }

                s.glw(j, i) = std::max(kR0, glw_tot);
                for (int k = 0; k < nz; ++k) {
                    s.lw_tend(k, j, i) =
                        clamp_r(w.lw_net[k] / (kCp * w.dm[k]), lw_cool_cap, lw_heat_cap);
                }
            }
        }
    }
}

void step_surface_and_soil(DomainState& s, Real dt) {
    if (dt <= kR0) return;
    const int ny = s.ny;
    const int nx = s.nx;
    const PhysicsTuning default_tune{};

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
                                 u_0, v_0, default_tune);
        }
    }
}

void step_pbl(DomainState& s, Real dt) {
    if (dt <= kR0) return;
    const int nz = s.nz;
    const int ny = s.ny;
    const int nx = s.nx;

    const std::size_t u0_n = static_cast<std::size_t>(ny) * static_cast<std::size_t>(nx + 1);
    const std::size_t v0_n = static_cast<std::size_t>(ny + 1) * static_cast<std::size_t>(nx);
    thread_local PhysicsWorkspaceCache pbl_ws_cache;
    PhysicsWorkspace& ws = pbl_ws_cache.get(nz, ny, nx);
    // Bind plain pointers BEFORE `#pragma omp parallel` (never touch thread_local inside parallel).
    Real* __restrict__ km_p = ws.km_buf.data();
    Real* __restrict__ u0_p = ws.u0_buf.data();
    Real* __restrict__ v0_p = ws.v0_buf.data();
    std::memcpy(u0_p, s.u.plane_ptr(0), u0_n * sizeof(Real));
    std::memcpy(v0_p, s.v.plane_ptr(0), v0_n * sizeof(Real));

    const int u_stride = nx + 1;
    const int v_stride = nx;
    const PhysicsTuning default_tune{};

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
                pbl_mass_strip(s, dt, j, i0, nv, cs, km_p, u0_row, v0_s, v0_n, default_tune);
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

    const double scale_gf = gf_scale_factor(static_cast<double>(s.dx), static_cast<double>(s.dy));
    if (scale_gf <= 0.0) return;

#pragma omp parallel
    {
        ColStrip cs(nz);
#pragma omp for schedule(static)
        for (int j = 0; j < ny; ++j) {
            for (int i0 = 0; i0 < nx; i0 += kVec) {
                const int nv = std::min(kVec, nx - i0);
                load_strip_thermo(s, j, i0, nv, kR0, cs);
                for (int v = 0; v < nv; ++v) {
                    cumulus_col(s, dt, j, i0 + v, v, scale_gf, cs);
                }
            }
        }
    }
}

void update_surface_diagnostics(DomainState& s) {
    const int ny = s.ny;
    const int nx = s.nx;
    const PhysicsTuning default_tune{};

#pragma omp parallel for schedule(static)
    for (int j = 0; j < ny; ++j) {
        for (int i0 = 0; i0 < nx; i0 += kVec) {
            const int nv = std::min(kVec, nx - i0);
            surface_diag_strip(s, j, i0, nv, default_tune);
        }
    }
}

void step_physics(DomainState& s, Real dt, double sim_time_s, bool do_radiation,
                  const DomainConfig& cfg, StepProfile* prof) {
    using ProfClock = std::chrono::steady_clock;
    if (do_radiation) {
        const auto t0 = prof ? ProfClock::now() : ProfClock::time_point{};
        const Real dt_rad = cfg.radt_min * static_cast<Real>(60.0);
        step_radiation(s, dt_rad, sim_time_s, cfg.julian_day);
        if (prof) {
            prof->phys_rad_s += std::chrono::duration<double>(ProfClock::now() - t0).count();
        }
    }

    const auto t_phys = prof ? ProfClock::now() : ProfClock::time_point{};

    if (dt <= kR0) {
        if (cfg.cu_physics == 0) {
            s.cu_t_tend.zero();
            s.cu_qv_tend.zero();
            s.cu_qc_tend.zero();
        }
        update_surface_diagnostics(s);
        if (prof) {
            prof->phys_sfc_pbl_cu_mp_s +=
                std::chrono::duration<double>(ProfClock::now() - t_phys).count();
        }
        return;
    }

    const int nz = s.nz;
    const int ny = s.ny;
    const int nx = s.nx;
    const PhysicsTuning& tune = cfg.tuning;

    Real dz_soil[4] = {static_cast<Real>(0.1), static_cast<Real>(0.3),
                       static_cast<Real>(0.6), static_cast<Real>(1.0)};
    for (int k = 0; k < 4 && k < s.dzs.size(); ++k) {
        if (s.dzs(k) > static_cast<Real>(0.01)) dz_soil[k] = s.dzs(k);
    }

    const bool do_cu = (cfg.cu_physics != 0);
    const double cu_scale =
        do_cu ? gf_scale_factor(static_cast<double>(s.dx), static_cast<double>(s.dy))
              : ((tune.cu_d02_scale > kR0) ? static_cast<double>(tune.cu_d02_scale) : 0.0);
    const bool run_cu_col = (cu_scale > 0.0);

    thread_local PhysicsWorkspaceCache phys_ws_cache;
    PhysicsWorkspace& ws = phys_ws_cache.get(nz, ny, nx);
    if (run_cu_col) {
        s.cu_t_tend.zero();
        s.cu_qv_tend.zero();
        s.cu_qc_tend.zero();
        ws.last_cu_ptr = s.cu_t_tend.data();
        ws.cu_zeroed = false;
    } else if (!ws.cu_zeroed || ws.last_cu_ptr != s.cu_t_tend.data()) {
        s.cu_t_tend.zero();
        s.cu_qv_tend.zero();
        s.cu_qc_tend.zero();
        ws.last_cu_ptr = s.cu_t_tend.data();
        ws.cu_zeroed = true;
    }

    const std::size_t u0_n = static_cast<std::size_t>(ny) * static_cast<std::size_t>(nx + 1);
    const std::size_t v0_n = static_cast<std::size_t>(ny + 1) * static_cast<std::size_t>(nx);
    // Bind plain pointers BEFORE `#pragma omp parallel` (never touch thread_local inside parallel).
    Real* __restrict__ km_p = ws.km_buf.data();
    Real* __restrict__ u0_p = ws.u0_buf.data();
    Real* __restrict__ v0_p = ws.v0_buf.data();
    std::memcpy(u0_p, s.u.plane_ptr(0), u0_n * sizeof(Real));
    std::memcpy(v0_p, s.v.plane_ptr(0), v0_n * sizeof(Real));

    const int u_stride = nx + 1;
    const int v_stride = nx;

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
                                         cs.qv[v], cs.rho[v], cs.z[v], u_0, v_0, tune);
                }

                pbl_mass_strip(s, dt, j, i0, nv, cs, km_p, u0_row, v0_s, v0_n, tune);

                Real rain_before[kVec];
                for (int v = 0; v < nv; ++v) {
                    const int i = i0 + v;
                    rain_before[v] = s.rainnc(j, i) + s.rainc(j, i);
                }

                if (run_cu_col) {
                    for (int v = 0; v < nv; ++v) {
                        cumulus_col(s, dt, j, i0 + v, v, cu_scale, cs);
                    }
                }

                microphysics_strip(s, dt, j, i0, nv, cs, tune);

                // Intercept incremental precipitation into canopy water and infiltrate remainder.
                for (int v = 0; v < nv; ++v) {
                    const int i = i0 + v;
                    if (s.xland(j, i) >= static_cast<Real>(1.5)) continue;
                    const Real d_rain = (s.rainnc(j, i) + s.rainc(j, i)) - rain_before[v];
                    if (d_rain <= kR0) continue;
                    const Real f_veg = clamp_r(s.vegfra(j, i) * static_cast<Real>(0.01),
                                               kR0, static_cast<Real>(0.95));
                    const Real lai_eff =
                        (f_veg > kR0) ? std::max(static_cast<Real>(0.2), s.lai(j, i)) : kR0;
                    const Real canwat_max =
                        std::max(static_cast<Real>(0.05), static_cast<Real>(0.1) * lai_eff);
                    const Real cw_old = clamp_r(s.canwat(j, i), kR0, static_cast<Real>(2.0));
                    const Real cw_add =
                        std::min(f_veg * d_rain, std::max(kR0, canwat_max - cw_old));
                    s.canwat(j, i) = cw_old + cw_add;
                    const Real infil = std::max(kR0, d_rain - cw_add);
                    const SoilProps& soil = get_soil_props(s.isltyp(j, i));
                    s.smois(0, j, i) = std::min(soil.smcmax,
                                                s.smois(0, j, i) + infil / (kRhoW * dz_soil[0]));
                }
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
                surface_diag_strip(s, j, i0, nv, tune);
            }
        }
    }

    if (prof) {
        prof->phys_sfc_pbl_cu_mp_s +=
            std::chrono::duration<double>(ProfClock::now() - t_phys).count();
    }
}

}  // namespace wrf
