#include "physics.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>

#include "dynamics.hpp"

namespace wrf {
namespace {

constexpr int kVec = kPhysVec;  // 16 on CPU (AVX2 strip), 1 on GPU (1 col/thread)

constexpr Real kR0 = static_cast<Real>(0.0);
constexpr Real kR1 = static_cast<Real>(1.0);
constexpr Real kPi = static_cast<Real>(3.14159265358979323846);
constexpr Real kDeg2Rad = kPi / static_cast<Real>(180.0);
constexpr Real kSigmaSB = static_cast<Real>(5.670374419e-8);
constexpr Real kSolarConst = static_cast<Real>(1361.0);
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
constexpr Real kLv = phys_const::Lv;
constexpr Real kLf = phys_const::Lf;
constexpr Real kRhoW = phys_const::rho_w;
constexpr Real kTBase = phys_const::t_base_offset;
constexpr Real kEp1 = kRv / kRd - kR1;
constexpr Real kEp2 = kRd / kRv;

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

// Microphysics/cumulus internal precision: float on GPU f32 builds (Tesla T4 has 1:32 FP64:FP32),
// double everywhere else (CPU OpenMP and GPU f64 builds unchanged).
#if (defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)) && defined(WRF_USE_FLOAT32)
using MpReal = float;
#else
using MpReal = double;
#endif

constexpr MpReal kPi_m = static_cast<MpReal>(3.14159265358979323846);
constexpr MpReal kG_m = static_cast<MpReal>(phys_const::g);
constexpr MpReal kRd_m = static_cast<MpReal>(phys_const::Rd);
constexpr MpReal kRv_m = static_cast<MpReal>(phys_const::Rv);
constexpr MpReal kCp_m = static_cast<MpReal>(phys_const::Cp);
constexpr MpReal kLv_m = static_cast<MpReal>(phys_const::Lv);
constexpr MpReal kLf_m = static_cast<MpReal>(phys_const::Lf);
constexpr MpReal kLs_m = kLv_m + kLf_m;
constexpr MpReal kEp2_m = kRd_m / kRv_m;
constexpr MpReal kTFreeze_m = static_cast<MpReal>(273.15);
constexpr MpReal kTHomFrz_m = static_cast<MpReal>(233.15);
constexpr MpReal kM0 = static_cast<MpReal>(0.0);
constexpr MpReal kM1 = static_cast<MpReal>(1.0);

struct SoilProps {
    Real smcmax;
    Real smcref;
    Real smcwlt;
    Real k_dry;
    Real k_sat;
};

struct VegProps {
    Real r_cmin;
    Real z0_veg;
    Real lai_ref;
    Real albedo_ref;
};

KOKKOS_INLINE_FUNCTION Real clamp_r(Real x, Real lo, Real hi) noexcept {
    return x < lo ? lo : (x > hi ? hi : x);
}

KOKKOS_INLINE_FUNCTION double clamp_d(double x, double lo, double hi) noexcept {
    return x < lo ? lo : (x > hi ? hi : x);
}

KOKKOS_INLINE_FUNCTION MpReal clamp_m(MpReal x, MpReal lo, MpReal hi) noexcept {
    return x < lo ? lo : (x > hi ? hi : x);
}

KOKKOS_INLINE_FUNCTION SoilProps get_soil_props(int isltyp) noexcept {
    const int idx = (isltyp < 1) ? 5 : (isltyp > 12 ? 11 : (isltyp - 1));
    switch (idx) {
        case 0:  return SoilProps{0.395f, 0.236f, 0.010f, 0.27f, 1.90f};
        case 1:  return SoilProps{0.421f, 0.283f, 0.028f, 0.26f, 1.80f};
        case 2:  return SoilProps{0.434f, 0.312f, 0.047f, 0.25f, 1.75f};
        case 3:  return SoilProps{0.476f, 0.360f, 0.084f, 0.22f, 1.50f};
        case 4:  return SoilProps{0.476f, 0.360f, 0.084f, 0.22f, 1.50f};
        case 5:  return SoilProps{0.439f, 0.329f, 0.066f, 0.25f, 1.70f};
        case 6:  return SoilProps{0.404f, 0.314f, 0.067f, 0.26f, 1.65f};
        case 7:  return SoilProps{0.464f, 0.387f, 0.120f, 0.22f, 1.40f};
        case 8:  return SoilProps{0.465f, 0.382f, 0.103f, 0.22f, 1.45f};
        case 9:  return SoilProps{0.406f, 0.338f, 0.100f, 0.24f, 1.50f};
        case 10: return SoilProps{0.468f, 0.404f, 0.126f, 0.20f, 1.35f};
        default: return SoilProps{0.468f, 0.412f, 0.138f, 0.20f, 1.30f};
    }
}

KOKKOS_INLINE_FUNCTION VegProps get_veg_props(int ivgtyp) noexcept {
    const int idx = (ivgtyp < 1) ? 9 : (ivgtyp > 20 ? 19 : (ivgtyp - 1));
    switch (idx) {
        case 0:  return VegProps{125.0f, 0.50f, 4.0f, 0.12f};
        case 1:  return VegProps{150.0f, 0.55f, 4.5f, 0.13f};
        case 2:  return VegProps{125.0f, 0.50f, 3.0f, 0.15f};
        case 3:  return VegProps{100.0f, 0.50f, 3.5f, 0.16f};
        case 4:  return VegProps{125.0f, 0.50f, 3.5f, 0.14f};
        case 5:  return VegProps{150.0f, 0.20f, 2.0f, 0.18f};
        case 6:  return VegProps{170.0f, 0.10f, 1.2f, 0.22f};
        case 7:  return VegProps{100.0f, 0.30f, 2.5f, 0.17f};
        case 8:  return VegProps{70.0f,  0.15f, 2.0f, 0.20f};
        case 9:  return VegProps{45.0f,  0.08f, 2.2f, 0.19f};
        case 10: return VegProps{60.0f,  0.15f, 2.5f, 0.14f};
        case 11: return VegProps{40.0f,  0.10f, 2.8f, 0.18f};
        case 12: return VegProps{200.0f, 0.60f, 1.0f, 0.15f};
        case 13: return VegProps{50.0f,  0.14f, 2.5f, 0.18f};
        case 14: return VegProps{999.0f, 0.01f, 0.1f, 0.70f};
        case 15: return VegProps{999.0f, 0.01f, 0.1f, 0.30f};
        case 16: return VegProps{999.0f, 0.0001f, 0.1f, 0.08f};
        case 17: return VegProps{120.0f, 0.08f, 1.5f, 0.17f};
        case 18: return VegProps{150.0f, 0.05f, 1.0f, 0.19f};
        default: return VegProps{250.0f, 0.02f, 0.5f, 0.22f};
    }
}

KOKKOS_INLINE_FUNCTION Real exp_r(Real x) noexcept { return wrf_fast_exp(x); }
KOKKOS_INLINE_FUNCTION Real log_r(Real x) noexcept { return wrf_fast_log(x); }
KOKKOS_INLINE_FUNCTION Real pow_r(Real x, Real y) noexcept {
    return wrf_fast_pow_exp_log(x, y);
}
KOKKOS_INLINE_FUNCTION Real sqrt_r(Real x) noexcept { return Kokkos::sqrt(x); }

KOKKOS_INLINE_FUNCTION Real fast_exner(Real p) noexcept {
    return exp_r(kKappa * log_r(p * kInvP0));
}

KOKKOS_INLINE_FUNCTION Real es_water(Real T) noexcept {
    const Real Tc = clamp_r(T, static_cast<Real>(150.0), static_cast<Real>(380.0));
    return static_cast<Real>(611.2) *
           exp_r(static_cast<Real>(17.67) * (Tc - kTFreeze) / (Tc - static_cast<Real>(29.65)));
}

KOKKOS_INLINE_FUNCTION Real es_ice(Real T) noexcept {
    const Real Tc = clamp_r(T, static_cast<Real>(130.0), static_cast<Real>(300.0));
    return static_cast<Real>(611.2) *
           exp_r(static_cast<Real>(21.8745584) * (Tc - kTFreeze) / (Tc - static_cast<Real>(7.66)));
}

KOKKOS_INLINE_FUNCTION double es_water_d(double T) noexcept {
    const double Tc = clamp_d(T, 150.0, 380.0);
    return 611.2 * Kokkos::exp(17.67 * (Tc - kTFreeze_d) / (Tc - 29.65));
}

KOKKOS_INLINE_FUNCTION double es_ice_d(double T) noexcept {
    const double Tc = clamp_d(T, 130.0, 300.0);
    return 611.2 * Kokkos::exp(21.8745584 * (Tc - kTFreeze_d) / (Tc - 7.66));
}

KOKKOS_INLINE_FUNCTION double liquid_fraction_d(double T) noexcept {
    if (T >= kTFreeze_d) return 1.0;
    if (T <= kTHomFrz_d) return 0.0;
    return (T - kTHomFrz_d) / (kTFreeze_d - kTHomFrz_d);
}

KOKKOS_INLINE_FUNCTION double qsat_from_es_d(double p, double es) noexcept {
    const double denom = wrf_max(p - es, 0.1 * p);
    return clamp_d(kEp2_d * es / denom, 0.0, 0.25);
}

KOKKOS_INLINE_FUNCTION MpReal es_water_m(MpReal T) noexcept {
    const MpReal Tc = clamp_m(T, static_cast<MpReal>(150.0), static_cast<MpReal>(380.0));
    return static_cast<MpReal>(611.2) *
           Kokkos::exp(static_cast<MpReal>(17.67) * (Tc - kTFreeze_m) / (Tc - static_cast<MpReal>(29.65)));
}

KOKKOS_INLINE_FUNCTION MpReal es_ice_m(MpReal T) noexcept {
    const MpReal Tc = clamp_m(T, static_cast<MpReal>(130.0), static_cast<MpReal>(300.0));
    return static_cast<MpReal>(611.2) *
           Kokkos::exp(static_cast<MpReal>(21.8745584) * (Tc - kTFreeze_m) / (Tc - static_cast<MpReal>(7.66)));
}

KOKKOS_INLINE_FUNCTION MpReal liquid_fraction_m(MpReal T) noexcept {
    if (T >= kTFreeze_m) return kM1;
    if (T <= kTHomFrz_m) return kM0;
    return (T - kTHomFrz_m) / (kTFreeze_m - kTHomFrz_m);
}

KOKKOS_INLINE_FUNCTION MpReal qsat_from_es_m(MpReal p, MpReal es) noexcept {
    const MpReal denom = wrf_max(p - es, static_cast<MpReal>(0.1) * p);
    return clamp_m(kEp2_m * es / denom, kM0, static_cast<MpReal>(0.25));
}

KOKKOS_INLINE_FUNCTION Real es_mix_fast(Real T) noexcept {
    if (T >= kTFreeze) return es_water(T);
    if (T <= kTHomFrz) return es_ice(T);
    const Real f_liq = (T - kTHomFrz) * kInvMixRange;
    return f_liq * es_water(T) + (kR1 - f_liq) * es_ice(T);
}

KOKKOS_INLINE_FUNCTION Real qsat_from_es(Real p, Real es) noexcept {
    const Real denom = wrf_max(p - es, static_cast<Real>(0.1) * p);
    return clamp_r(kEp2 * es / denom, kR0, static_cast<Real>(0.25));
}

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

/// Device-safe lightweight Kokkos::View pack captured by value inside physics kernels.
struct PhysViews {
    int nz, ny, nx;
    ConstView1D<Real> c1h, c2h, dnw;
    ConstView2D<Real> hgt, mub, mu, mut, xland, xlat, xlong, albedo, emiss, vegfra, tmn, lai;
    ConstView2D<int> ivgtyp, isltyp;
    ConstView3D<Real> pb, p, phb, ph, rho, z, w;
    ConstView3D<Real> sw_tend_in, lw_tend_in;

    View2D<Real> tsk, t2, u10, v10, psfc, rainc, rainnc, hfx, qfx, ust, pblh, swdown, glw, canwat;
    View3D<Real> t, temp, u, v, qv, qc, qr, qi, qs, qg, nr, ni, ns, ng;
    View3D<Real> tslb, smois;
    View3D<Real> pbl_t_tend, pbl_u_tend, pbl_v_tend, pbl_qv_tend;
    View3D<Real> cu_t_tend, cu_qv_tend, cu_qc_tend;
    View3D<Real> sw_tend, lw_tend;
    View3D<Real> km_buf;
    View2D<Real> u0_buf, v0_buf;
    View1D<int> mp_active_idx;
    View1D<int> mp_count;

    static PhysViews from_state(DomainState& s) {
        s.ws.ensure_physics(s.nz, s.ny, s.nx);
        PhysViews pv{};
        pv.nz = s.nz; pv.ny = s.ny; pv.nx = s.nx;
        pv.c1h = s.c1h.const_view(); pv.c2h = s.c2h.const_view(); pv.dnw = s.dnw.const_view();
        pv.hgt = s.hgt.const_view(); pv.mub = s.mub.const_view(); pv.mu = s.mu.const_view();
        pv.mut = s.mut.const_view(); pv.xland = s.xland.const_view();
        pv.xlat = s.xlat.const_view(); pv.xlong = s.xlong.const_view();
        pv.albedo = s.albedo.const_view(); pv.emiss = s.emiss.const_view();
        pv.vegfra = s.vegfra.const_view(); pv.tmn = s.tmn.const_view(); pv.lai = s.lai.const_view();
        pv.ivgtyp = s.ivgtyp.const_view(); pv.isltyp = s.isltyp.const_view();
        pv.pb = s.pb.const_view(); pv.p = s.p.const_view();
        pv.phb = s.phb.const_view(); pv.ph = s.ph.const_view();
        pv.rho = s.rho.const_view(); pv.z = s.z.const_view(); pv.w = s.w.const_view();
        pv.sw_tend_in = s.sw_tend.const_view(); pv.lw_tend_in = s.lw_tend.const_view();

        pv.tsk = s.tsk.view(); pv.t2 = s.t2.view(); pv.u10 = s.u10.view(); pv.v10 = s.v10.view();
        pv.psfc = s.psfc.view(); pv.rainc = s.rainc.view(); pv.rainnc = s.rainnc.view();
        pv.hfx = s.hfx.view(); pv.qfx = s.qfx.view(); pv.ust = s.ust.view(); pv.pblh = s.pblh.view();
        pv.swdown = s.swdown.view(); pv.glw = s.glw.view(); pv.canwat = s.canwat.view();
        pv.t = s.t.view(); pv.temp = s.temp.view(); pv.u = s.u.view(); pv.v = s.v.view();
        pv.qv = s.qv.view(); pv.qc = s.qc.view(); pv.qr = s.qr.view();
        pv.qi = s.qi.view(); pv.qs = s.qs.view(); pv.qg = s.qg.view();
        pv.nr = s.nr.view(); pv.ni = s.ni.view(); pv.ns = s.ns.view(); pv.ng = s.ng.view();
        pv.tslb = s.tslb.view(); pv.smois = s.smois.view();
        pv.pbl_t_tend = s.pbl_t_tend.view(); pv.pbl_u_tend = s.pbl_u_tend.view();
        pv.pbl_v_tend = s.pbl_v_tend.view(); pv.pbl_qv_tend = s.pbl_qv_tend.view();
        pv.cu_t_tend = s.cu_t_tend.view(); pv.cu_qv_tend = s.cu_qv_tend.view();
        pv.cu_qc_tend = s.cu_qc_tend.view();
        pv.sw_tend = s.sw_tend.view(); pv.lw_tend = s.lw_tend.view();
        pv.km_buf = s.ws.ph_km_buf.view();
        pv.u0_buf = s.ws.ph_u0_buf.view();
        pv.v0_buf = s.ws.ph_v0_buf.view();
        pv.mp_active_idx = s.ws.ph_mp_active_idx.view();
        pv.mp_count = s.ws.ph_mp_count.view();
        return pv;
    }
};

KOKKOS_INLINE_FUNCTION Real col_mut_v(const PhysViews& pv, int j, int i) noexcept {
    Real m = pv.mut(j, i);
    if (m <= kR0) m = pv.mub(j, i) + pv.mu(j, i);
    return m > kR0 ? m : kR1;
}

KOKKOS_INLINE_FUNCTION Real cell_p_v(const PhysViews& pv, int k, int j, int i) noexcept {
    const Real pt = pv.pb(k, j, i) + pv.p(k, j, i);
    return pt > static_cast<Real>(100.0) ? pt : static_cast<Real>(100.0);
}

KOKKOS_INLINE_FUNCTION Real cell_dm_v(const PhysViews& pv, int k, Real mut_ij) noexcept {
    const Real mu_d = pv.c1h(k) * mut_ij + pv.c2h(k);
    return wrf_max(static_cast<Real>(1e-6), mu_d * Kokkos::abs(pv.dnw(k)) * kInvG);
}

KOKKOS_INLINE_FUNCTION Real cell_rho_v(const PhysViews& pv, int k, int j, int i, Real p, Real T, Real qv) noexcept {
    const Real r = pv.rho(k, j, i);
    if (r > static_cast<Real>(1e-4) && Kokkos::isfinite(r)) return r;
    const Real tv = wrf_max(static_cast<Real>(100.0), T * (kR1 + kEp1 * wrf_max(kR0, qv)));
    return wrf_max(static_cast<Real>(1e-4), p / (kRd * tv));
}

KOKKOS_INLINE_FUNCTION Real cell_dz_v(const PhysViews& pv, int k, int j, int i, Real dm_k, Real rho_k) noexcept {
    const Real dph = (pv.phb(k + 1, j, i) + pv.ph(k + 1, j, i)) - (pv.phb(k, j, i) + pv.ph(k, j, i));
    if (dph > kR0 && Kokkos::isfinite(dph)) return dph * kInvG;
    return wrf_max(kR1, dm_k / wrf_max(static_cast<Real>(1e-5), rho_k));
}

/// Fixed-size stack strip workspace (kVec=16 on CPU, kVec=1 on GPU; ZERO std::vector!).
struct ColStrip {
    Real p[kMaxNz * kVec];
    Real pi[kMaxNz * kVec];
    Real dm[kMaxNz * kVec];
    Real rho[kMaxNz * kVec];
    Real z[kMaxNz * kVec];
    Real th[kMaxNz * kVec];
    Real T[kMaxNz * kVec];
    Real qv[kMaxNz * kVec];
    Real gh[kMaxNz * kVec];
    Real gm[kMaxNz * kVec];
    Real a[kMaxNz * kVec];
    Real b[kMaxNz * kVec];
    Real c[kMaxNz * kVec];
    Real rhs[kMaxNz * kVec];
    Real th_new[kMaxNz * kVec];
    Real qv_new[kMaxNz * kVec];

    MpReal qr[kMaxNz], qi[kMaxNz], qs[kMaxNz], qg[kMaxNz];
    MpReal nr[kMaxNz], ni[kMaxNz], ns[kMaxNz], ng[kMaxNz];
    MpReal mass[kMaxNz], flux[kMaxNz], nmass[kMaxNz], nflux[kMaxNz];
    MpReal w_heat[kMaxNz], dq_cu[kMaxNz], dT_cu[kMaxNz];
};

/// Lean stack workspace for wind-only PBL tridiagonal solve (pbl_u / pbl_v).
struct PblUvStrip {
    Real dm[kMaxNz * kVec];
    Real rho[kMaxNz * kVec];
    Real z[kMaxNz * kVec];
    Real th[kMaxNz * kVec];
    Real gm[kMaxNz * kVec];
    Real a[kMaxNz * kVec];
    Real b[kMaxNz * kVec];
    Real c[kMaxNz * kVec];
    Real rhs[kMaxNz * kVec];
    Real th_new[kMaxNz * kVec];
};

/// Lean stack workspace for GPU surface + scalar PBL kernel (no cumulus/microphysics arrays).
struct SfcPblStrip {
    Real p[kMaxNz * kVec];
    Real pi[kMaxNz * kVec];
    Real dm[kMaxNz * kVec];
    Real rho[kMaxNz * kVec];
    Real z[kMaxNz * kVec];
    Real th[kMaxNz * kVec];
    Real T[kMaxNz * kVec];
    Real qv[kMaxNz * kVec];
    Real gh[kMaxNz * kVec];
    Real gm[kMaxNz * kVec];
    Real a[kMaxNz * kVec];
    Real b[kMaxNz * kVec];
    Real c[kMaxNz * kVec];
    Real rhs[kMaxNz * kVec];
    Real th_new[kMaxNz * kVec];
    Real qv_new[kMaxNz * kVec];
};

/// Lean stack workspace for GPU cumulus kernel (d01 only).
struct CuStrip {
    Real p[kMaxNz * kVec];
    Real pi[kMaxNz * kVec];
    Real dm[kMaxNz * kVec];
    Real rho[kMaxNz * kVec];
    Real z[kMaxNz * kVec];
    Real th[kMaxNz * kVec];
    Real T[kMaxNz * kVec];
    Real qv[kMaxNz * kVec];
    MpReal w_heat[kMaxNz], dq_cu[kMaxNz], dT_cu[kMaxNz];
};

/// Lean stack workspace for compacted GPU active-column microphysics kernel.
struct MpStrip {
    Real p[kMaxNz * kVec];
    Real pi[kMaxNz * kVec];
    Real dm[kMaxNz * kVec];
    Real rho[kMaxNz * kVec];
    Real z[kMaxNz * kVec];
    Real th[kMaxNz * kVec];
    Real T[kMaxNz * kVec];
    Real qv[kMaxNz * kVec];
    MpReal qr[kMaxNz], qi[kMaxNz], qs[kMaxNz], qg[kMaxNz];
    MpReal nr[kMaxNz], ni[kMaxNz], ns[kMaxNz], ng[kMaxNz];
    MpReal mass[kMaxNz], flux[kMaxNz], nmass[kMaxNz], nflux[kMaxNz];
};

KOKKOS_INLINE_FUNCTION void solve_tridiag_strip(int nz, int nv,
                                                Real* a, Real* b, Real* c,
                                                Real* rhs, Real* x) noexcept {
    constexpr Real kTiny = static_cast<Real>(1e-30);
    if (nz <= 0) return;
    if (nz == 1) {
        for (int v = 0; v < nv; ++v) {
            const Real piv = Kokkos::abs(b[v]) > kTiny ? b[v] : kTiny;
            x[v] = rhs[v] / piv;
        }
        return;
    }
    for (int k = 1; k < nz; ++k) {
        const int off = k * kVec;
        const int offm = (k - 1) * kVec;
        WRF_IVDEP
        for (int v = 0; v < nv; ++v) {
            const Real piv = Kokkos::abs(b[offm + v]) > kTiny ? b[offm + v] : kTiny;
            const Real m = a[off + v] / piv;
            b[off + v] -= m * c[offm + v];
            rhs[off + v] -= m * rhs[offm + v];
        }
    }
    {
        const int off = (nz - 1) * kVec;
        WRF_IVDEP
        for (int v = 0; v < nv; ++v) {
            const Real piv = Kokkos::abs(b[off + v]) > kTiny ? b[off + v] : kTiny;
            x[off + v] = rhs[off + v] / piv;
        }
    }
    for (int k = nz - 2; k >= 0; --k) {
        const int off = k * kVec;
        const int offp = (k + 1) * kVec;
        WRF_IVDEP
        for (int v = 0; v < nv; ++v) {
            const Real piv = Kokkos::abs(b[off + v]) > kTiny ? b[off + v] : kTiny;
            x[off + v] = (rhs[off + v] - c[off + v] * x[offp + v]) / piv;
        }
    }
}

KOKKOS_INLINE_FUNCTION void diffuse_scalar_strip_implicit(
    int nz, int nv, Real dt,
    const Real* dm, const Real* g_half, const Real* f_sfc,
    const Real* phi_in, Real* phi_out,
    Real* a, Real* b, Real* c, Real* rhs) noexcept {
    const Real inv_dt = kR1 / dt;
    for (int k = 0; k < nz; ++k) {
        const int off = k * kVec;
        for (int v = 0; v < nv; ++v) {
            const Real cap = dm[off + v] * inv_dt;
            const Real g_dn = (k > 0) ? g_half[(k - 1) * kVec + v] : kR0;
            const Real g_up = (k + 1 < nz) ? g_half[off + v] : kR0;
            a[off + v] = -g_dn;
            c[off + v] = -g_up;
            b[off + v] = cap + g_dn + g_up;
            rhs[off + v] = cap * phi_in[off + v] + ((k == 0) ? f_sfc[v] : kR0);
        }
    }
    solve_tridiag_strip(nz, nv, a, b, c, rhs, phi_out);
}

KOKKOS_INLINE_FUNCTION void diffuse_wind_strip_implicit(
    int nz, int nv, Real dt,
    const Real* dm, const Real* g_half, const Real* g_sfc,
    const Real* u_in, Real* u_out,
    Real* a, Real* b, Real* c, Real* rhs) noexcept {
    const Real inv_dt = kR1 / dt;
    for (int k = 0; k < nz; ++k) {
        const int off = k * kVec;
        for (int v = 0; v < nv; ++v) {
            const Real cap = dm[off + v] * inv_dt;
            const Real g_dn = (k > 0) ? g_half[(k - 1) * kVec + v] : g_sfc[v];
            const Real g_up = (k + 1 < nz) ? g_half[off + v] : kR0;
            a[off + v] = (k > 0) ? -g_dn : kR0;
            c[off + v] = -g_up;
            b[off + v] = cap + g_dn + g_up;
            rhs[off + v] = cap * u_in[off + v];
        }
    }
    solve_tridiag_strip(nz, nv, a, b, c, rhs, u_out);
}

KOKKOS_INLINE_FUNCTION void enforce_psd_bounds(MpReal qx, MpReal& nx, MpReal rho_x,
                                               MpReal d_min, MpReal d_max, MpReal d_def) noexcept {
    if (qx <= static_cast<MpReal>(1.0e-12)) { nx = static_cast<MpReal>(0.0); return; }
    const MpReal n_min = qx / (kPi_m * rho_x * d_max * d_max * d_max);
    const MpReal n_max = qx / (kPi_m * rho_x * d_min * d_min * d_min);
    if (!(nx > static_cast<MpReal>(0.0)) || !Kokkos::isfinite(nx)) {
        nx = qx / (kPi_m * rho_x * d_def * d_def * d_def);
    }
    nx = clamp_m(nx, n_min, n_max);
}

KOKKOS_INLINE_FUNCTION MpReal compute_lambda_exp(MpReal qx, MpReal nx, MpReal rho_x,
                                                 MpReal d_min, MpReal d_max) noexcept {
    const MpReal lam_min = static_cast<MpReal>(1.0) / d_max;
    const MpReal lam_max = static_cast<MpReal>(1.0) / d_min;
    if (qx <= static_cast<MpReal>(1.0e-12) || nx <= static_cast<MpReal>(0.0)) return static_cast<MpReal>(1.0) / (static_cast<MpReal>(0.5) * (d_min + d_max));
    const MpReal lam = Kokkos::cbrt(kPi_m * rho_x * nx / qx);
    return clamp_m(lam, lam_min, lam_max);
}

KOKKOS_INLINE_FUNCTION MpReal vm_rain(MpReal rho, MpReal qr, MpReal nr) noexcept {
    if (qr <= static_cast<MpReal>(1.0e-12)) return static_cast<MpReal>(0.0);
    const MpReal lam = compute_lambda_exp(qr, nr, static_cast<MpReal>(1000.0), static_cast<MpReal>(50.0e-6), static_cast<MpReal>(3.5e-3));
    const MpReal rho_fac = Kokkos::sqrt(static_cast<MpReal>(1.2) / wrf_max(static_cast<MpReal>(0.05), rho));
    return clamp_m(static_cast<MpReal>(841.99667) * static_cast<MpReal>(1.9386) * Kokkos::pow(lam, -static_cast<MpReal>(0.8)) * rho_fac, static_cast<MpReal>(0.0), static_cast<MpReal>(9.5));
}

KOKKOS_INLINE_FUNCTION MpReal vm_ice(MpReal rho, MpReal qi, MpReal ni) noexcept {
    if (qi <= static_cast<MpReal>(1.0e-12)) return static_cast<MpReal>(0.0);
    const MpReal lam = compute_lambda_exp(qi, ni, static_cast<MpReal>(500.0), static_cast<MpReal>(10.0e-6), static_cast<MpReal>(300.0e-6));
    const MpReal rho_fac = Kokkos::sqrt(static_cast<MpReal>(1.2) / wrf_max(static_cast<MpReal>(0.05), rho));
    const MpReal d_m = clamp_m(static_cast<MpReal>(1.0) / lam, static_cast<MpReal>(10.0e-6), static_cast<MpReal>(300.0e-6));
    return clamp_m(static_cast<MpReal>(700.0) * d_m * rho_fac, static_cast<MpReal>(0.0), static_cast<MpReal>(1.2));
}

KOKKOS_INLINE_FUNCTION MpReal vm_snow(MpReal rho, MpReal qs, MpReal ns) noexcept {
    if (qs <= static_cast<MpReal>(1.0e-12)) return static_cast<MpReal>(0.0);
    const MpReal lam = compute_lambda_exp(qs, ns, static_cast<MpReal>(100.0), static_cast<MpReal>(100.0e-6), static_cast<MpReal>(6.0e-3));
    const MpReal rho_fac = Kokkos::sqrt(static_cast<MpReal>(1.2) / wrf_max(static_cast<MpReal>(0.05), rho));
    return clamp_m(static_cast<MpReal>(11.72) * static_cast<MpReal>(1.67) * Kokkos::pow(lam, -static_cast<MpReal>(0.41)) * rho_fac, static_cast<MpReal>(0.0), static_cast<MpReal>(2.0));
}

KOKKOS_INLINE_FUNCTION MpReal vm_graupel(MpReal rho, MpReal qg, MpReal ng) noexcept {
    if (qg <= static_cast<MpReal>(1.0e-12)) return static_cast<MpReal>(0.0);
    const MpReal lam = compute_lambda_exp(qg, ng, static_cast<MpReal>(400.0), static_cast<MpReal>(150.0e-6), static_cast<MpReal>(8.0e-3));
    const MpReal rho_fac = Kokkos::sqrt(static_cast<MpReal>(1.2) / wrf_max(static_cast<MpReal>(0.05), rho));
    return clamp_m(static_cast<MpReal>(19.3) * static_cast<MpReal>(1.60) * Kokkos::pow(lam, -static_cast<MpReal>(0.37)) * rho_fac, static_cast<MpReal>(0.0), static_cast<MpReal>(10.0));
}

template <typename MassSpeedFn>
KOKKOS_INLINE_FUNCTION MpReal sediment_species_2m(
    int nz, MpReal dt, const Real* dm_strided, const Real* rho_strided, int v_off,
    MpReal* q, MpReal* n, MpReal* mass, MpReal* flux, MpReal* nmass, MpReal* nflux,
    MpReal rho_x, MpReal d_min, MpReal d_max, MpReal d_def,
    MpReal num_speed_ratio, MassSpeedFn&& vm_fn) noexcept {
    MpReal max_cfl = static_cast<MpReal>(0.0);
    bool any_active = false;
    for (int k = 0; k < nz; ++k) {
        const MpReal qk = q[k];
        const MpReal dmk = static_cast<MpReal>(dm_strided[k * kVec + v_off]);
        const MpReal rk = static_cast<MpReal>(rho_strided[k * kVec + v_off]);
        if (qk > static_cast<MpReal>(1.0e-12)) {
            any_active = true;
            enforce_psd_bounds(qk, n[k], rho_x, d_min, d_max, d_def);
            const MpReal vk = vm_fn(rk, qk, n[k]);
            const MpReal dz_eff = wrf_max(static_cast<MpReal>(1.0), dmk / wrf_max(static_cast<MpReal>(1.0e-5), rk));
            const MpReal cfl = vk * dt / dz_eff;
            if (cfl > max_cfl) max_cfl = cfl;
        } else {
            n[k] = static_cast<MpReal>(0.0);
        }
        mass[k] = dmk * qk;
        nmass[k] = dmk * n[k];
    }
    if (!any_active || max_cfl <= static_cast<MpReal>(0.0)) return static_cast<MpReal>(0.0);

    int n_sub = static_cast<int>(Kokkos::ceil(max_cfl / static_cast<MpReal>(0.5)));
    if (n_sub < 1) n_sub = 1;
    if (n_sub > 32) n_sub = 32;
    const MpReal dts = dt / static_cast<MpReal>(n_sub);

    MpReal precip_mm = static_cast<MpReal>(0.0);
    for (int sub = 0; sub < n_sub; ++sub) {
        for (int k = 0; k < nz; ++k) {
            const MpReal mk = mass[k];
            if (mk <= static_cast<MpReal>(0.0)) { flux[k] = static_cast<MpReal>(0.0); nflux[k] = static_cast<MpReal>(0.0); continue; }
            const MpReal dmk = static_cast<MpReal>(dm_strided[k * kVec + v_off]);
            const MpReal rk = static_cast<MpReal>(rho_strided[k * kVec + v_off]);
            const MpReal qk = mk / dmk;
            const MpReal nk = nmass[k] / dmk;
            const MpReal vm = (qk > static_cast<MpReal>(1.0e-12)) ? vm_fn(rk, qk, nk) : static_cast<MpReal>(0.0);
            const MpReal vn = vm * num_speed_ratio;
            const MpReal dz_eff = wrf_max(static_cast<MpReal>(1.0), dmk / wrf_max(static_cast<MpReal>(1.0e-5), rk));
            flux[k] = mk * clamp_m(vm * dts / dz_eff, static_cast<MpReal>(0.0), static_cast<MpReal>(1.0));
            nflux[k] = nmass[k] * clamp_m(vn * dts / dz_eff, static_cast<MpReal>(0.0), static_cast<MpReal>(1.0));
        }
        precip_mm += flux[0];
        for (int k = 0; k < nz; ++k) {
            const MpReal in_m = (k + 1 < nz) ? flux[k + 1] : static_cast<MpReal>(0.0);
            const MpReal in_n = (k + 1 < nz) ? nflux[k + 1] : static_cast<MpReal>(0.0);
            const MpReal m_new = mass[k] - flux[k] + in_m;
            const MpReal n_new = nmass[k] - nflux[k] + in_n;
            mass[k] = m_new > static_cast<MpReal>(0.0) ? m_new : static_cast<MpReal>(0.0);
            nmass[k] = n_new > static_cast<MpReal>(0.0) ? n_new : static_cast<MpReal>(0.0);
        }
    }
    for (int k = 0; k < nz; ++k) {
        const MpReal dmk = static_cast<MpReal>(dm_strided[k * kVec + v_off]);
        q[k] = mass[k] / dmk;
        n[k] = nmass[k] / dmk;
        enforce_psd_bounds(q[k], n[k], rho_x, d_min, d_max, d_def);
    }
    return precip_mm;
}

KOKKOS_INLINE_FUNCTION void solve_soil_temp_4layer(
    Real dt, const Real dz[4], const Real cap_vol[4], const Real cond[4],
    Real top_flux, Real top_lin_coeff, Real tmn_bc, Real vals[4]) noexcept {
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
        const Real piv = Kokkos::abs(b[k - 1]) > kTiny ? b[k - 1] : kTiny;
        const Real m = a[k] / piv;
        b[k] -= m * c[k - 1];
        rhs[k] -= m * rhs[k - 1];
    }
    vals[3] = rhs[3] / (Kokkos::abs(b[3]) > kTiny ? b[3] : kTiny);
    for (int k = 2; k >= 0; --k) {
        const Real piv = Kokkos::abs(b[k]) > kTiny ? b[k] : kTiny;
        vals[k] = (rhs[k] - c[k] * vals[k + 1]) / piv;
    }
}

KOKKOS_INLINE_FUNCTION void solve_soil_moist_4layer(
    Real dt, const Real dz[4], const Real cond[4], Real vals[4]) noexcept {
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
        const Real piv = Kokkos::abs(b[k - 1]) > kTiny ? b[k - 1] : kTiny;
        const Real m = a[k] / piv;
        b[k] -= m * c[k - 1];
        rhs[k] -= m * rhs[k - 1];
    }
    vals[3] = rhs[3] / (Kokkos::abs(b[3]) > kTiny ? b[3] : kTiny);
    for (int k = 2; k >= 0; --k) {
        const Real piv = Kokkos::abs(b[k]) > kTiny ? b[k] : kTiny;
        vals[k] = (rhs[k] - c[k] * vals[k + 1]) / piv;
    }
}

template <typename StripT>
KOKKOS_INLINE_FUNCTION void load_strip_thermo(
    const PhysViews& pv, int j, int i0, int nv, Real dt_rad_apply, StripT& cs) noexcept {
    const int nz = pv.nz;
    const Real* __restrict__ mut_r = &pv.mut(j, i0);
    const Real* __restrict__ mub_r = &pv.mub(j, i0);
    const Real* __restrict__ mu_r = &pv.mu(j, i0);
    const Real* __restrict__ hgt_r = &pv.hgt(j, i0);
    Real mut_v[kVec];
    for (int v = 0; v < nv; ++v) {
        Real m = mut_r[v];
        if (m <= kR0) m = mub_r[v] + mu_r[v];
        mut_v[v] = m > kR0 ? m : kR1;
    }
    for (int k = 0; k < nz; ++k) {
        const int off = k * kVec;
        const Real c1 = pv.c1h(k);
        const Real c2 = pv.c2h(k);
        const Real dnw_g = Kokkos::abs(pv.dnw(k)) * kInvG;
        const Real* __restrict__ pb_r = &pv.pb(k, j, i0);
        const Real* __restrict__ p_r = &pv.p(k, j, i0);
        Real* __restrict__ t_r = &pv.t(k, j, i0);
        Real* __restrict__ temp_r = &pv.temp(k, j, i0);
        const Real* __restrict__ qv_r = &pv.qv(k, j, i0);
        const Real* __restrict__ rho_r = &pv.rho(k, j, i0);
        const Real* __restrict__ z_r = &pv.z(k, j, i0);
        const Real* __restrict__ sw_r = (dt_rad_apply > kR0) ? &pv.sw_tend_in(k, j, i0) : nullptr;
        const Real* __restrict__ lw_r = (dt_rad_apply > kR0) ? &pv.lw_tend_in(k, j, i0) : nullptr;
        Real* __restrict__ po = cs.p + off;
        Real* __restrict__ pio = cs.pi + off;
        Real* __restrict__ tho = cs.th + off;
        Real* __restrict__ To = cs.T + off;
        Real* __restrict__ qvo = cs.qv + off;
        Real* __restrict__ dmo = cs.dm + off;
        Real* __restrict__ rhoo = cs.rho + off;
        Real* __restrict__ zo = cs.z + off;
        WRF_IVDEP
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
            const Real dmk = wrf_max(static_cast<Real>(1e-6), (c1 * mut_v[v] + c2) * dnw_g);
            Real rk = rho_r[v];
            if (!(rk > static_cast<Real>(1e-4))) {
                const Real tv = wrf_max(static_cast<Real>(100.0), Tk * (kR1 + kEp1 * qvk));
                rk = wrf_max(static_cast<Real>(1e-4), pk / (kRd * tv));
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

KOKKOS_INLINE_FUNCTION void surface_and_soil_col(
    const PhysViews& pv, Real dt, int j, int i, const Real dz_soil[4],
    Real p_0, Real pi_0, Real theta_a, Real qv_a, Real rho_0,
    Real z_1_raw, Real u_0, Real v_0, const PhysicsTuning& tune) noexcept {
    const bool is_water = pv.xland(j, i) >= static_cast<Real>(1.5);
    const Real T_a = clamp_r(theta_a * pi_0, static_cast<Real>(180.0), static_cast<Real>(350.0));
    const Real ws = wrf_max(kR1, sqrt_r(u_0 * u_0 + v_0 * v_0));
    const Real z_1 = wrf_max(static_cast<Real>(5.0), z_1_raw);

    const VegProps veg = get_veg_props(pv.ivgtyp(j, i));
    const SoilProps soil = get_soil_props(pv.isltyp(j, i));

    const Real f_veg = is_water ? kR0
                                : clamp_r(pv.vegfra(j, i) * static_cast<Real>(0.01),
                                          kR0, static_cast<Real>(0.95));
    const Real z0_raw = is_water ? static_cast<Real>(1.0e-4)
                                 : (f_veg * veg.z0_veg + (kR1 - f_veg) * static_cast<Real>(0.02)) *
                                       tune.z0_scale;
    const Real z0 = clamp_r(z0_raw, static_cast<Real>(1.0e-4), static_cast<Real>(2.0));
    const Real log_zm = log_r(z_1 / z0 + kR1);
    const Real vk_zm = kVonKarman / log_zm;
    const Real c_dmn = clamp_r(vk_zm * vk_zm, static_cast<Real>(5.0e-4), static_cast<Real>(0.03));

    const Real tsk = clamp_r(pv.tsk(j, i), static_cast<Real>(200.0), static_cast<Real>(350.0));
    const Real theta_s = tsk / pi_0;
    const Real rib = (kG / wrf_max(static_cast<Real>(200.0), theta_a)) * (theta_a - theta_s) *
                     z_1 / (ws * ws);
    Real f_stab_m = kR1, f_stab_h = kR1;
    if (rib < kR0) {
        const Real mrib = -rib;
        f_stab_m = wrf_min(tune.fm_max,
                               kR1 + static_cast<Real>(9.4) * mrib /
                                         (kR1 + static_cast<Real>(7.5) * c_dmn *
                                                    sqrt_r(mrib * z_1 / z0)));
    } else {
        const Real d = kR1 + static_cast<Real>(4.7) * rib;
        f_stab_m = wrf_max(static_cast<Real>(0.1), kR1 / (d * d));
        f_stab_h = f_stab_m;
    }
    const Real ust = clamp_r(sqrt_r(c_dmn * f_stab_m) * ws, static_cast<Real>(0.02), static_cast<Real>(5.0));
    pv.ust(j, i) = ust;

    constexpr Real nu_air = static_cast<Real>(1.5e-5);
    const Real k_B = is_water ? kR0
                              : clamp_r(static_cast<Real>(0.1) * kVonKarman * sqrt_r(ust * z0 / nu_air),
                                        static_cast<Real>(0.2), static_cast<Real>(2.0));
    const Real z0h = wrf_max(static_cast<Real>(1.0e-5), z0 * exp_r(-k_B));
    const Real log_zh = log_r(z_1 / z0h + kR1);
    const Real c_dhn = clamp_r((kVonKarman * kVonKarman) / (log_zm * log_zh),
                               static_cast<Real>(3.0e-4), static_cast<Real>(0.03));
    if (rib < kR0) {
        const Real mrib = -rib;
        f_stab_h = wrf_min(static_cast<Real>(3.5),
                               kR1 + static_cast<Real>(15.0) * mrib /
                                         (kR1 + static_cast<Real>(7.5) * c_dhn *
                                                    sqrt_r(mrib * z_1 / z0)));
    }
    const Real c_h = c_dhn * f_stab_h;

    Real w_star = kR0;
    if (tsk > T_a) {
        const Real hfx_prev = pv.hfx(j, i);
        const Real wt_sfc = wrf_max(hfx_prev / (rho_0 * kCp),
                                        static_cast<Real>(0.002) * (tsk - T_a));
        const Real pblh_eff = clamp_r(pv.pblh(j, i), static_cast<Real>(300.0), static_cast<Real>(2500.0));
        const Real buo_term = (kG / T_a) * wt_sfc * pblh_eff;
        w_star = (buo_term > kR0) ? clamp_r(pow_r(buo_term, static_cast<Real>(1.0 / 3.0)),
                                            kR0, static_cast<Real>(2.8))
                                  : kR0;
    }
    const Real wg = static_cast<Real>(1.2) * w_star;
    const Real u_eff = wrf_max(kR1, sqrt_r(u_0 * u_0 + v_0 * v_0 + wg * wg));
    const Real r_a = kR1 / wrf_max(c_h * u_eff, static_cast<Real>(1.0e-4));
    const Real qs_s = qsat_from_es(p_0, es_water(tsk));
    const Real d_h = rho_0 * kCp * c_h * u_eff;

    if (is_water) {
        pv.hfx(j, i) = clamp_r(d_h * (tsk - T_a), static_cast<Real>(-500.0), static_cast<Real>(1200.0));
        pv.qfx(j, i) = clamp_r(rho_0 * c_h * u_eff * (qs_s - qv_a),
                               static_cast<Real>(-5e-4), static_cast<Real>(1e-3));
        return;
    }

    Real tslb[4], smois[4], cond_t[4], cap_t[4], cond_w[4];
    const Real smcmax = soil.smcmax;
    const Real smcref = soil.smcref;
    const Real smcwlt = soil.smcwlt;
    const Real inv_avail = kR1 / wrf_max(static_cast<Real>(1.0e-3), smcref - smcwlt);

    for (int k = 0; k < 4; ++k) {
        tslb[k] = clamp_r(pv.tslb(k, j, i), static_cast<Real>(200.0), static_cast<Real>(350.0));
        smois[k] = clamp_r(pv.smois(k, j, i), static_cast<Real>(0.01), smcmax);
        const Real sat_frac = clamp_r(smois[k] / smcmax, static_cast<Real>(0.05), kR1);
        const Real ke = wrf_max(kR0, static_cast<Real>(0.7) * log_r(sat_frac) + kR1);
        cond_t[k] = soil.k_dry + ke * (soil.k_sat - soil.k_dry);
        cap_t[k] = static_cast<Real>(1.5e6) + static_cast<Real>(4.18e6) * smois[k];
        cond_w[k] = static_cast<Real>(5.0e-7);
    }

    const Real lai_eff = (f_veg > kR0) ? wrf_max(static_cast<Real>(0.2), pv.lai(j, i)) : kR0;
    const Real smcdry = tune.smcdry;
    const Real beta_soil = pow_r(
        clamp_r((smois[0] - smcdry) / wrf_max(static_cast<Real>(0.05), smcref - smcdry),
                kR0, kR1),
        static_cast<Real>(1.5));
    const Real w0 = clamp_r((smois[0] - smcwlt) * inv_avail, kR0, kR1);
    const Real w1 = clamp_r((smois[1] - smcwlt) * inv_avail, kR0, kR1);
    const Real w2 = clamp_r((smois[2] - smcwlt) * inv_avail, kR0, kR1);
    const Real w3 = clamp_r((smois[3] - smcwlt) * inv_avail, kR0, kR1);

    const Real albedo_raw = pv.albedo(j, i);
    const Real albedo = (albedo_raw > static_cast<Real>(0.02))
                            ? clamp_r(albedo_raw, static_cast<Real>(0.05), static_cast<Real>(0.85))
                            : veg.albedo_ref;
    const Real emiss = clamp_r(pv.emiss(j, i), static_cast<Real>(0.8), kR1);
    const Real swdn = wrf_max(kR0, pv.swdown(j, i));
    const Real glw = wrf_max(kR0, pv.glw(j, i));

    Real canwat = clamp_r(pv.canwat(j, i), kR0, static_cast<Real>(2.0));
    const Real canwat_max = wrf_max(static_cast<Real>(0.05), static_cast<Real>(0.1) * lai_eff);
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
        const Real vpd_hpa = wrf_max(kR0, (es_water(T_a) - e_a) * static_cast<Real>(0.01));
        const Real f4 = clamp_r(kR1 / (kR1 + static_cast<Real>(0.02) * vpd_hpa),
                                static_cast<Real>(0.15), kR1);
        const Real g_s = wrf_max(static_cast<Real>(1.0e-3), lai_eff * f1 * f2 * f3 * f4);
        const Real r_c = clamp_r((veg.r_cmin * tune.rcmin_scale) / g_s,
                                 static_cast<Real>(30.0), static_cast<Real>(5000.0));
        trans_fac = r_a / (r_a + r_c);
    }

    const Real eff_beta =
        (kR1 - f_veg) * beta_soil + f_veg * (kR1 - f_wet) * trans_fac + f_veg * f_wet;
    const Real q_pot_0 = rho_0 * c_h * u_eff * (qs_s - qv_a);
    const Real qfx_0 = (q_pot_0 > kR0) ? (eff_beta * q_pot_0) : q_pot_0;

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

    const Real qs_s_new = qsat_from_es(p_0, es_water(tsk_new));
    const Real q_pot = rho_0 * c_h * u_eff * (qs_s_new - qv_a);
    Real e_dir = kR0, e_t = kR0, e_c = kR0, qfx = kR0;
    if (q_pot > kR0) {
        e_dir = (kR1 - f_veg) * beta_soil * q_pot;
        e_t = f_veg * (kR1 - f_wet) * trans_fac * q_pot;
        e_c = wrf_min(f_veg * f_wet * q_pot, canwat / dt);
        qfx = e_dir + e_t + e_c;
        canwat = wrf_max(kR0, canwat - e_c * dt);
    } else {
        qfx = q_pot;
    }

    pv.tsk(j, i) = tsk_new;
    pv.hfx(j, i) = clamp_r(d_h * (tsk_new - T_a), static_cast<Real>(-500.0), static_cast<Real>(1200.0));
    pv.qfx(j, i) = clamp_r(qfx, static_cast<Real>(-5.0e-4), static_cast<Real>(1.0e-3));
    pv.canwat(j, i) = canwat;

    const Real tmn_raw = pv.tmn(j, i);
    const Real tmn_bc = (tmn_raw > static_cast<Real>(200.0) && tmn_raw < static_cast<Real>(340.0))
                            ? tmn_raw : tslb[3];
    solve_soil_temp_4layer(dt, dz_soil, cap_t, cond_t, d_g * tsk_new, d_g, tmn_bc, tslb);

    constexpr Real rw[4] = {static_cast<Real>(0.10), static_cast<Real>(0.25),
                            static_cast<Real>(0.35), static_cast<Real>(0.30)};
    if (e_dir > kR0) {
        smois[0] = wrf_max(smcdry, smois[0] - e_dir * dt / (kRhoW * dz_soil[0]));
    }
    if (e_t > kR0) {
        for (int k = 0; k < 4; ++k) {
            smois[k] = wrf_max(smcwlt, smois[k] - (rw[k] * e_t * dt) / (kRhoW * dz_soil[k]));
        }
    }
    solve_soil_moist_4layer(dt, dz_soil, cond_w, smois);

    for (int k = 0; k < 4; ++k) {
        pv.tslb(k, j, i) = clamp_r(tslb[k], static_cast<Real>(200.0), static_cast<Real>(350.0));
        pv.smois(k, j, i) = clamp_r(smois[k], static_cast<Real>(0.01), smcmax);
    }
}

template <typename StripT>
KOKKOS_INLINE_FUNCTION void pbl_mass_strip(
    const PhysViews& pv, Real dt, int j, int i0, int nv, StripT& cs,
    const PhysicsTuning& tune) noexcept {
    const int nz = pv.nz;
    constexpr Real ri_crit = static_cast<Real>(0.25);
    const Real k_bg = tune.kbg_free;

    Real pblh[kVec], inv_pblh[kVec], ws_pbl[kVec], f_sfc_th[kVec], f_sfc_qv[kVec];
    Real thv0[kVec], g_over_thv0[kVec], u0[kVec], v0[kVec], prev_rib[kVec];
    int done[kVec];

    for (int v = 0; v < nv; ++v) {
        const int i = i0 + v;
        const Real hfx = pv.hfx(j, i);
        const Real thv = cs.th[v] * (kR1 + static_cast<Real>(0.61) * cs.qv[v]);
        thv0[v] = thv;
        g_over_thv0[v] = kG / wrf_max(static_cast<Real>(200.0), thv);
        u0[v] = static_cast<Real>(0.5) * (pv.u0_buf(j, i) + pv.u0_buf(j, i + 1));
        v0[v] = static_cast<Real>(0.5) * (pv.v0_buf(j, i) + pv.v0_buf(j + 1, i));
        pblh[v] = (hfx > kR0) ? static_cast<Real>(150.0) : static_cast<Real>(50.0);
        prev_rib[v] = kR0;
        done[v] = 0;
    }

    int n_done = 0;
    for (int k = 1; k < nz && n_done < nv; ++k) {
        const int off = k * kVec;
        const int offm1 = (k - 1) * kVec;
        const Real* __restrict__ ur = &pv.u(k, j, i0);
        const Real* __restrict__ vs = &pv.v(k, j, i0);
        const Real* __restrict__ vn = &pv.v(k, j + 1, i0);
        const Real* __restrict__ qcr = tune.pbl_cloud_cap ? &pv.qc(k, j, i0) : nullptr;
        for (int v = 0; v < nv; ++v) {
            if (done[v]) continue;
            if (qcr && qcr[v] > static_cast<Real>(1.0e-5)) {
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
            const Real ws2 = wrf_max(kR1, du * du + dv * dv);
            const Real dz_sfc = wrf_max(kR1, cs.z[off + v] - cs.z[v]);
            const Real rib = g_over_thv0[v] * (thvk - thv0[v]) * dz_sfc / ws2;
            if (rib >= ri_crit) {
                const Real frac = (ri_crit - prev_rib[v]) /
                                  wrf_max(static_cast<Real>(1e-6), rib - prev_rib[v]);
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

    for (int v = 0; v < nv; ++v) {
        const int i = i0 + v;
        const Real hfx = pv.hfx(j, i);
        const Real qfx = pv.qfx(j, i);
        const Real ust = clamp_r(pv.ust(j, i), static_cast<Real>(0.02), static_cast<Real>(5.0));
        const Real pmin = (hfx > kR0) ? static_cast<Real>(150.0) : static_cast<Real>(50.0);
        const Real h = clamp_r(pblh[v], pmin, tune.pblh_max);
        pblh[v] = h;
        inv_pblh[v] = kR1 / h;
        pv.pblh(j, i) = h;
        ws_pbl[v] = clamp_r(ust * (kR1 + static_cast<Real>(0.003) * wrf_max(kR0, hfx)),
                            static_cast<Real>(0.1), static_cast<Real>(4.0));
        f_sfc_th[v] = hfx / (kCp * cs.pi[v]);
        f_sfc_qv[v] = (qfx < kR0)
                          ? wrf_max(qfx, static_cast<Real>(-0.5) * cs.dm[v] * cs.qv[v] / dt)
                          : qfx;
    }

    Real uc_prev[kVec], vc_prev[kVec];
    if (nz > 0) {
        for (int v = 0; v < nv; ++v) {
            const int i = i0 + v;
            uc_prev[v] = static_cast<Real>(0.5) * (pv.u(0, j, i) + pv.u(0, j, i + 1));
            vc_prev[v] = static_cast<Real>(0.5) * (pv.v(0, j, i) + pv.v(0, j + 1, i));
        }
    }

    for (int k = 0; k < nz - 1; ++k) {
        const int off = k * kVec;
        const int off1 = (k + 1) * kVec;
        const Real* __restrict__ uk1 = &pv.u(k + 1, j, i0);
        const Real* __restrict__ vs1 = &pv.v(k + 1, j, i0);
        const Real* __restrict__ vn1 = &pv.v(k + 1, j + 1, i0);
        Real* __restrict__ km_out = &pv.km_buf(k, j, i0);
        Real* __restrict__ gmo = cs.gm + off;
        Real* __restrict__ gho = cs.gh + off;
        for (int v = 0; v < nv; ++v) {
            const Real uc1 = static_cast<Real>(0.5) * (uk1[v] + uk1[v + 1]);
            const Real vc1 = static_cast<Real>(0.5) * (vs1[v] + vn1[v]);
            const Real z_half = static_cast<Real>(0.5) * (cs.z[off + v] + cs.z[off1 + v]);
            const Real dz_half = wrf_max(kR1, cs.z[off1 + v] - cs.z[off + v]);
            const Real inv_dz = kR1 / dz_half;
            const Real rho_half = static_cast<Real>(0.5) * (cs.rho[off + v] + cs.rho[off1 + v]);
            Real km = k_bg, kh = k_bg;
            if (z_half < pblh[v]) {
                const Real zeta = clamp_r(z_half * inv_pblh[v], kR0, kR1);
                const Real omz = kR1 - zeta;
                const Real k_pbl = kVonKarman * ws_pbl[v] * z_half * omz * omz;
                km = clamp_r(k_pbl, k_bg, tune.km_max);
                kh = clamp_r(k_pbl * static_cast<Real>(1.15), k_bg, tune.kh_max);
            } else {
                const Real duk = uc1 - uc_prev[v];
                const Real dvk = vc1 - vc_prev[v];
                const Real s2 = wrf_max(static_cast<Real>(1e-8),
                                            (duk * duk + dvk * dvk) * inv_dz * inv_dz);
                const Real n2 = (kG / wrf_max(static_cast<Real>(200.0),
                                                  static_cast<Real>(0.5) * (cs.th[off + v] + cs.th[off1 + v]))) *
                                (cs.th[off1 + v] - cs.th[off + v]) * inv_dz;
                const Real ri = n2 / s2;
                const Real f_ri = (ri > kR0) ? (kR1 / (kR1 + static_cast<Real>(5.0) * ri)) : kR1;
                km = clamp_r(static_cast<Real>(900.0) * sqrt_r(s2) * f_ri, k_bg, static_cast<Real>(20.0));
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
        for (int v = 0; v < nv; ++v) pv.km_buf(nz - 1, j, i0 + v) = k_bg;
    }

    diffuse_scalar_strip_implicit(nz, nv, dt, cs.dm, cs.gh, f_sfc_th, cs.th, cs.th_new, cs.a, cs.b, cs.c, cs.rhs);
    diffuse_scalar_strip_implicit(nz, nv, dt, cs.dm, cs.gh, f_sfc_qv, cs.qv, cs.qv_new, cs.a, cs.b, cs.c, cs.rhs);

    const Real inv_dt = kR1 / dt;
    for (int k = 0; k < nz; ++k) {
        const int off = k * kVec;
        Real* __restrict__ pt_t = &pv.pbl_t_tend(k, j, i0);
        Real* __restrict__ pq_t = &pv.pbl_qv_tend(k, j, i0);
        Real* __restrict__ t_r = &pv.t(k, j, i0);
        Real* __restrict__ temp_r = &pv.temp(k, j, i0);
        Real* __restrict__ qv_r = &pv.qv(k, j, i0);
        WRF_IVDEP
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

inline double gf_scale_factor(double dx, double dy) noexcept {
    if (dx <= 3500.0 || dy <= 3500.0) return 0.0;
    constexpr double r_plume = 3000.0;
    const double area_grid = std::max(1.0, dx * dy);
    const double sigma = clamp_d((kPi_d * r_plume * r_plume) / area_grid, 0.0, 0.99);
    const double oms = 1.0 - sigma;
    return oms * oms;
}

template <typename StripT>
KOKKOS_INLINE_FUNCTION void cumulus_col(
    const PhysViews& pv, Real dt, int j, int i, int v_off, MpReal scale_gf, StripT& cs) noexcept {
    const int nz = pv.nz;
    const MpReal dt_d = static_cast<MpReal>(dt);

    MpReal dm_ml = static_cast<MpReal>(0.0), T_ml = static_cast<MpReal>(0.0), qv_ml = static_cast<MpReal>(0.0), z_ml = static_cast<MpReal>(0.0);
    int k_ml_top = 0;
    for (int k = 0; k < nz; ++k) {
        const int idx = k * kVec + v_off;
        const MpReal zk = static_cast<MpReal>(cs.z[idx]);
        if (k > 0 && zk > static_cast<MpReal>(500.0)) break;
        const MpReal dmk = static_cast<MpReal>(cs.dm[idx]);
        dm_ml += dmk;
        T_ml += dmk * static_cast<MpReal>(cs.T[idx]);
        qv_ml += dmk * static_cast<MpReal>(cs.qv[idx]);
        z_ml += dmk * zk;
        k_ml_top = k;
    }
    if (dm_ml <= static_cast<MpReal>(0.0)) return;
    T_ml /= dm_ml; qv_ml /= dm_ml; z_ml /= dm_ml;

    constexpr MpReal eps_u = static_cast<MpReal>(2.0e-4);
    MpReal T_p = T_ml, qv_p = qv_ml, z_prev = z_ml;
    int k_lcl = -1, k_lfc = -1, k_el = -1;
    MpReal cape = static_cast<MpReal>(0.0), cin = static_cast<MpReal>(0.0);

    MpReal w_max_2km = static_cast<MpReal>(0.0);
    for (int k = 0; k <= nz; ++k) {
        if (k < nz && static_cast<MpReal>(cs.z[k * kVec + v_off]) > static_cast<MpReal>(2000.0)) break;
        const MpReal wk = static_cast<MpReal>(pv.w(k, j, i));
        if (wk > w_max_2km) w_max_2km = wk;
    }

    for (int k = k_ml_top + 1; k < nz; ++k) {
        const int idx = k * kVec + v_off;
        const MpReal zk = static_cast<MpReal>(cs.z[idx]);
        const MpReal dz_step = wrf_max(static_cast<MpReal>(1.0), zk - z_prev);
        z_prev = zk;
        const MpReal Te = static_cast<MpReal>(cs.T[idx]);
        const MpReal qve = static_cast<MpReal>(cs.qv[idx]);
        const MpReal pe = static_cast<MpReal>(cs.p[idx]);
        const MpReal dzk = static_cast<MpReal>(cell_dz_v(pv, k, j, i, cs.dm[idx], cs.rho[idx]));

        T_p -= (kG_m / kCp_m) * dz_step;
        if (k_lcl >= 0) {
            const MpReal mix = clamp_m(eps_u * dz_step, static_cast<MpReal>(0.0), static_cast<MpReal>(0.3));
            T_p = (static_cast<MpReal>(1.0) - mix) * T_p + mix * Te;
            qv_p = (static_cast<MpReal>(1.0) - mix) * qv_p + mix * qve;
        }
        if (T_p < static_cast<MpReal>(150.0)) break;

        const MpReal qvs_p = qsat_from_es_m(pe, es_water_m(T_p));
        if (qv_p > qvs_p) {
            if (k_lcl < 0) k_lcl = k;
            const MpReal denom = static_cast<MpReal>(1.0) + (kLv_m * kLv_m * qvs_p) / (kCp_m * kRv_m * T_p * T_p);
            const MpReal cond = (qv_p - qvs_p) / denom;
            qv_p = wrf_max(static_cast<MpReal>(0.0), qv_p - cond);
            T_p += (kLv_m / kCp_m) * cond;
        }
        const MpReal Tpv = T_p * (static_cast<MpReal>(1.0) + static_cast<MpReal>(0.61) * qv_p);
        const MpReal Tev = Te * (static_cast<MpReal>(1.0) + static_cast<MpReal>(0.61) * qve);
        const MpReal buoy = kG_m * (Tpv - Tev) / wrf_max(static_cast<MpReal>(150.0), Tev);

        if (k_lfc < 0) {
            if (buoy > static_cast<MpReal>(0.0) && k_lcl >= 0) {
                k_lfc = k; k_el = k; cape += buoy * dzk;
            } else if (buoy < static_cast<MpReal>(0.0)) {
                cin += buoy * dzk;
            }
        } else {
            if (buoy > static_cast<MpReal>(0.0)) { cape += buoy * dzk; k_el = k; }
            else break;
        }
    }

    if (k_lcl < 0 || k_lfc < 0 || k_el <= k_lcl + 1) return;
    const MpReal z_lcl = static_cast<MpReal>(cs.z[k_lcl * kVec + v_off]);
    const MpReal z_el = static_cast<MpReal>(cs.z[k_el * kVec + v_off]);
    const MpReal pblh = static_cast<MpReal>(pv.pblh(j, i));

    if (cape < static_cast<MpReal>(300.0)) return;
    if (Kokkos::abs(cin) > static_cast<MpReal>(60.0)) return;
    if ((z_el - z_lcl) < static_cast<MpReal>(3500.0)) return;
    if (!(w_max_2km > static_cast<MpReal>(0.015) || pblh > static_cast<MpReal>(0.7) * z_lcl)) return;

    const int k_mid = (k_lcl + k_el) / 2;
    const MpReal qvs_mid = wrf_max(static_cast<MpReal>(1.0e-6), qsat_from_es_m(
        static_cast<MpReal>(cs.p[k_mid * kVec + v_off]),
        es_water_m(static_cast<MpReal>(cs.T[k_mid * kVec + v_off]))));
    const MpReal mid_subsat = clamp_m(static_cast<MpReal>(1.0) - static_cast<MpReal>(cs.qv[k_mid * kVec + v_off]) / qvs_mid, static_cast<MpReal>(0.0), static_cast<MpReal>(1.0));
    const MpReal eps_d = clamp_m(static_cast<MpReal>(0.30) + static_cast<MpReal>(0.15) * mid_subsat, static_cast<MpReal>(0.30), static_cast<MpReal>(0.45));
    const MpReal adjust_frac = clamp_m((dt_d / static_cast<MpReal>(3000.0)) * scale_gf * Kokkos::sqrt(cape / static_cast<MpReal>(1000.0)), static_cast<MpReal>(0.0), static_cast<MpReal>(0.18));

    MpReal updraft_cond_mass = static_cast<MpReal>(0.0), heat_w_sum = static_cast<MpReal>(0.0), sub_dm_sum = static_cast<MpReal>(0.0);
    const MpReal depth_k = static_cast<MpReal>((k_el - k_lcl) > 1 ? (k_el - k_lcl) : 1);
    for (int k = 0; k < nz; ++k) { cs.dq_cu[k] = static_cast<MpReal>(0.0); cs.dT_cu[k] = static_cast<MpReal>(0.0); cs.w_heat[k] = static_cast<MpReal>(0.0); }

    for (int k = 0; k <= k_el; ++k) {
        const int idx = k * kVec + v_off;
        const MpReal dmk = static_cast<MpReal>(cs.dm[idx]);
        const MpReal qvk = static_cast<MpReal>(cs.qv[idx]);
        if (k < k_lcl) {
            sub_dm_sum += dmk;
        } else {
            const MpReal qvs_e = qsat_from_es_m(static_cast<MpReal>(cs.p[idx]),
                                                es_water_m(static_cast<MpReal>(cs.T[idx])));
            const MpReal excess = wrf_max(static_cast<MpReal>(0.0), qvk - static_cast<MpReal>(0.65) * qvs_e);
            const MpReal dqv = -wrf_min(static_cast<MpReal>(0.4) * qvk, adjust_frac * excess);
            if (dqv < static_cast<MpReal>(0.0)) { cs.dq_cu[k] = dqv; updraft_cond_mass += (-dqv) * dmk; }
            const MpReal wh = Kokkos::sin(kPi_m * static_cast<MpReal>(k - k_lcl) / depth_k) * dmk;
            cs.w_heat[k] = wh;
            heat_w_sum += wh;
        }
    }
    if (updraft_cond_mass <= static_cast<MpReal>(0.0) || heat_w_sum <= static_cast<MpReal>(0.0)) return;

    const MpReal dd_target_mass = (sub_dm_sum > static_cast<MpReal>(0.0)) ? (eps_d * updraft_cond_mass) : static_cast<MpReal>(0.0);
    MpReal dd_actual_mass = static_cast<MpReal>(0.0);
    if (dd_target_mass > static_cast<MpReal>(0.0)) {
        const MpReal dq_dd_req = dd_target_mass / sub_dm_sum;
        for (int k = 0; k < k_lcl; ++k) {
            const int idx = k * kVec + v_off;
            const MpReal dmk = static_cast<MpReal>(cs.dm[idx]);
            const MpReal qvk = static_cast<MpReal>(cs.qv[idx]);
            const MpReal qvs_k = qsat_from_es_m(static_cast<MpReal>(cs.p[idx]),
                                                es_water_m(static_cast<MpReal>(cs.T[idx])));
            const MpReal dq_dd = wrf_min(dq_dd_req, wrf_max(static_cast<MpReal>(0.0), qvs_k - qvk) * static_cast<MpReal>(0.5));
            cs.dq_cu[k] += dq_dd;
            cs.dT_cu[k] -= (kLv_m / kCp_m) * dq_dd;
            dd_actual_mass += dq_dd * dmk;
        }
    }

    const MpReal net_cond_mass = updraft_cond_mass - dd_actual_mass;
    if (net_cond_mass <= static_cast<MpReal>(0.0)) return;

    const MpReal rainc_inc = static_cast<MpReal>(0.75) * net_cond_mass;
    const MpReal dqc_el = (net_cond_mass - rainc_inc) / static_cast<MpReal>(cs.dm[k_el * kVec + v_off]);
    const MpReal total_up_heat = kLv_m * updraft_cond_mass;
    const MpReal inv_heat_w_sum = static_cast<MpReal>(1.0) / heat_w_sum;
    for (int k = k_lcl; k <= k_el; ++k) {
        cs.dT_cu[k] += (total_up_heat * (cs.w_heat[k] * inv_heat_w_sum)) /
                       (kCp_m * static_cast<MpReal>(cs.dm[k * kVec + v_off]));
    }

    const MpReal inv_dt = static_cast<MpReal>(1.0) / dt_d;
    for (int k = 0; k <= k_el; ++k) {
        const int idx = k * kVec + v_off;
        const MpReal qvn = wrf_max(static_cast<MpReal>(0.0), static_cast<MpReal>(cs.qv[idx]) + cs.dq_cu[k]);
        const MpReal dT_k = cs.dT_cu[k];
        const MpReal dth_k = dT_k / static_cast<MpReal>(cs.pi[idx]);
        const MpReal th_n = static_cast<MpReal>(cs.th[idx]) + dth_k;
        const MpReal T_n = static_cast<MpReal>(cs.T[idx]) + dT_k;
        cs.qv[idx] = static_cast<Real>(qvn);
        cs.th[idx] = static_cast<Real>(th_n);
        cs.T[idx] = static_cast<Real>(T_n);
        pv.qv(k, j, i) = static_cast<Real>(qvn);
        pv.t(k, j, i) = static_cast<Real>(th_n - static_cast<MpReal>(kTBase));
        pv.temp(k, j, i) = static_cast<Real>(T_n);
        pv.cu_qv_tend(k, j, i) = static_cast<Real>(cs.dq_cu[k] * inv_dt);
        pv.cu_t_tend(k, j, i) = static_cast<Real>(dth_k * inv_dt);
    }
    pv.qc(k_el, j, i) = static_cast<Real>(static_cast<MpReal>(pv.qc(k_el, j, i)) + dqc_el);
    pv.cu_qc_tend(k_el, j, i) = static_cast<Real>(dqc_el * inv_dt);
    pv.rainc(j, i) = static_cast<Real>(static_cast<MpReal>(pv.rainc(j, i)) + rainc_inc);
}

template <typename StripT>
KOKKOS_INLINE_FUNCTION void microphysics_col_active(
    const PhysViews& pv, Real dt, int j, int i, int v_off,
    StripT& cs, const PhysicsTuning& tune) noexcept {
    const int nz = pv.nz;
    const MpReal dt_d = static_cast<MpReal>(dt);
    const MpReal kNc = wrf_max(static_cast<MpReal>(1.0e6), static_cast<MpReal>(tune.mp_nc));
    const MpReal kk_auto_coef = static_cast<MpReal>(1350.0) * Kokkos::pow(kNc * static_cast<MpReal>(1.0e-6), -static_cast<MpReal>(1.79));
    constexpr MpReal r0_mass = (static_cast<MpReal>(4.0) / static_cast<MpReal>(3.0)) * kPi_m * static_cast<MpReal>(1000.0) * (static_cast<MpReal>(25.0e-6) * static_cast<MpReal>(25.0e-6) * static_cast<MpReal>(25.0e-6));
    constexpr MpReal lv2_cprv = (kLv_m * kLv_m) / (kCp_m * kRv_m);
    constexpr MpReal ls2_cprv = (kLs_m * kLs_m) / (kCp_m * kRv_m);

    for (int k = 0; k < nz; ++k) {
        const int idx = k * kVec + v_off;
        MpReal qv = wrf_max(static_cast<MpReal>(0.0), static_cast<MpReal>(pv.qv(k, j, i)));
        MpReal qc = wrf_max(static_cast<MpReal>(0.0), static_cast<MpReal>(pv.qc(k, j, i)));
        MpReal qr = wrf_max(static_cast<MpReal>(0.0), static_cast<MpReal>(pv.qr(k, j, i)));
        MpReal qi = wrf_max(static_cast<MpReal>(0.0), static_cast<MpReal>(pv.qi(k, j, i)));
        MpReal qs = wrf_max(static_cast<MpReal>(0.0), static_cast<MpReal>(pv.qs(k, j, i)));
        MpReal qg = wrf_max(static_cast<MpReal>(0.0), static_cast<MpReal>(pv.qg(k, j, i)));

        MpReal nr = wrf_max(static_cast<MpReal>(0.0), static_cast<MpReal>(pv.nr(k, j, i)));
        MpReal ni = wrf_max(static_cast<MpReal>(0.0), static_cast<MpReal>(pv.ni(k, j, i)));
        MpReal ns = wrf_max(static_cast<MpReal>(0.0), static_cast<MpReal>(pv.ns(k, j, i)));
        MpReal ng = wrf_max(static_cast<MpReal>(0.0), static_cast<MpReal>(pv.ng(k, j, i)));

        enforce_psd_bounds(qr, nr, static_cast<MpReal>(1000.0), static_cast<MpReal>(50.0e-6), static_cast<MpReal>(3.5e-3), static_cast<MpReal>(0.8e-3));
        enforce_psd_bounds(qi, ni, static_cast<MpReal>(500.0), static_cast<MpReal>(10.0e-6), static_cast<MpReal>(300.0e-6), static_cast<MpReal>(50.0e-6));
        enforce_psd_bounds(qs, ns, static_cast<MpReal>(100.0), static_cast<MpReal>(100.0e-6), static_cast<MpReal>(6.0e-3), static_cast<MpReal>(1.0e-3));
        enforce_psd_bounds(qg, ng, static_cast<MpReal>(400.0), static_cast<MpReal>(150.0e-6), static_cast<MpReal>(8.0e-3), static_cast<MpReal>(1.5e-3));

        const MpReal qc0 = qc, qr0 = qr, qi0 = qi, qs0 = qs, qg0 = qg;
        const MpReal p_k = static_cast<MpReal>(cs.p[idx]);
        const MpReal pi_k = static_cast<MpReal>(cs.pi[idx]);
        const MpReal rho_k = wrf_max(static_cast<MpReal>(0.05), static_cast<MpReal>(cs.rho[idx]));
        const MpReal T_init = static_cast<MpReal>(cs.T[idx]);
        MpReal T_cur = T_init;

        if (qc > static_cast<MpReal>(1.0e-12)) {
            const MpReal dq_auto = clamp_m(kk_auto_coef * Kokkos::pow(qc, static_cast<MpReal>(2.47)) * dt_d, static_cast<MpReal>(0.0), qc);
            if (dq_auto > static_cast<MpReal>(0.0)) { qc -= dq_auto; qr += dq_auto; nr += dq_auto / r0_mass; }
            if (qr > static_cast<MpReal>(1.0e-12) && qc > static_cast<MpReal>(1.0e-12)) {
                const MpReal dq_accr = clamp_m(static_cast<MpReal>(67.0) * Kokkos::pow(qc * qr, static_cast<MpReal>(1.15)) * dt_d, static_cast<MpReal>(0.0), qc);
                qc -= dq_accr; qr += dq_accr;
            }
        }

        if (qr > static_cast<MpReal>(1.0e-12)) {
            enforce_psd_bounds(qr, nr, static_cast<MpReal>(1000.0), static_cast<MpReal>(50.0e-6), static_cast<MpReal>(3.5e-3), static_cast<MpReal>(0.8e-3));
            const MpReal lam_r = compute_lambda_exp(qr, nr, static_cast<MpReal>(1000.0), static_cast<MpReal>(50.0e-6), static_cast<MpReal>(3.5e-3));
            const MpReal D_r = static_cast<MpReal>(1.0) / lam_r;
            if (D_r > static_cast<MpReal>(1.4e-3)) {
                const MpReal n_eq = qr / (kPi_m * static_cast<MpReal>(1000.0) * (static_cast<MpReal>(1.4e-3) * static_cast<MpReal>(1.4e-3) * static_cast<MpReal>(1.4e-3)));
                nr += (n_eq - nr) * clamp_m(static_cast<MpReal>(0.05) * dt_d, static_cast<MpReal>(0.0), static_cast<MpReal>(0.5));
            } else if (nr > static_cast<MpReal>(1.0)) {
                nr *= (static_cast<MpReal>(1.0) - clamp_m(static_cast<MpReal>(2.0) * rho_k * qr * dt_d, static_cast<MpReal>(0.0), static_cast<MpReal>(0.15)));
            }
            enforce_psd_bounds(qr, nr, static_cast<MpReal>(1000.0), static_cast<MpReal>(50.0e-6), static_cast<MpReal>(3.5e-3), static_cast<MpReal>(0.8e-3));
        }

        if (T_cur <= kTHomFrz_m) {
            if (qc > static_cast<MpReal>(0.0)) { qi += qc; ni += kNc / rho_k; qc = static_cast<MpReal>(0.0); }
            if (qr > static_cast<MpReal>(0.0)) { qg += qr; ng += nr; qr = static_cast<MpReal>(0.0); nr = static_cast<MpReal>(0.0); }
        } else if (T_cur < kTFreeze_m) {
            const MpReal dT_sup = kTFreeze_m - T_cur;
            if (T_cur < static_cast<MpReal>(268.15)) {
                const MpReal qvs_i = qsat_from_es_m(p_k, es_ice_m(T_cur));
                if (qv > qvs_i) {
                    const MpReal n_coop = wrf_min(static_cast<MpReal>(5.0e5), static_cast<MpReal>(5.0) * Kokkos::exp(static_cast<MpReal>(0.304) * wrf_min(dT_sup, static_cast<MpReal>(40.0)))) / rho_k;
                    if (ni < n_coop) {
                        constexpr MpReal m_nuc = kPi_m * static_cast<MpReal>(500.0) * (static_cast<MpReal>(20.0e-6) * static_cast<MpReal>(20.0e-6) * static_cast<MpReal>(20.0e-6));
                        const MpReal dq_nuc = wrf_min(static_cast<MpReal>(0.1) * (qv - qvs_i), (n_coop - ni) * m_nuc);
                        if (dq_nuc > static_cast<MpReal>(0.0)) { qv -= dq_nuc; qi += dq_nuc; ni += dq_nuc / m_nuc; }
                    }
                }
            }
            if (qc > static_cast<MpReal>(1.0e-12)) {
                const MpReal berg = (qi > static_cast<MpReal>(1.0e-12)) ? (static_cast<MpReal>(2.0e-4) * dt_d) : static_cast<MpReal>(0.0);
                const MpReal het = static_cast<MpReal>(1.0) - Kokkos::exp(-static_cast<MpReal>(5.0e-5) * dT_sup * dt_d);
                const MpReal dq_frz_c = clamp_m(qc * wrf_min(static_cast<MpReal>(1.0), het + berg), static_cast<MpReal>(0.0), qc);
                if (dq_frz_c > static_cast<MpReal>(0.0)) {
                    qc -= dq_frz_c; qi += dq_frz_c;
                    ni += dq_frz_c / (kPi_m * static_cast<MpReal>(500.0) * (static_cast<MpReal>(30.0e-6) * static_cast<MpReal>(30.0e-6) * static_cast<MpReal>(30.0e-6)));
                }
            }
            if (qr > static_cast<MpReal>(1.0e-12)) {
                const MpReal rate_frz_r = static_cast<MpReal>(1.0e-4) * (Kokkos::exp(static_cast<MpReal>(0.35) * wrf_min(dT_sup, static_cast<MpReal>(40.0))) - static_cast<MpReal>(1.0));
                const MpReal dq_frz_r = clamp_m(qr * (static_cast<MpReal>(1.0) - Kokkos::exp(-rate_frz_r * dt_d)), static_cast<MpReal>(0.0), qr);
                const MpReal dn_frz_r = nr * (dq_frz_r / qr);
                qr -= dq_frz_r; nr = wrf_max(static_cast<MpReal>(0.0), nr - dn_frz_r);
                qg += dq_frz_r; ng += dn_frz_r;
            }
            if (qs > static_cast<MpReal>(1.0e-12) && qc > static_cast<MpReal>(1.0e-12)) {
                const MpReal dq_rim_s = clamp_m(static_cast<MpReal>(1.5) * qc * Kokkos::pow(qs, static_cast<MpReal>(0.875)) * dt_d, static_cast<MpReal>(0.0), qc);
                qc -= dq_rim_s;
                if (qc > static_cast<MpReal>(5.0e-4)) {
                    qs += static_cast<MpReal>(0.5) * dq_rim_s; qg += static_cast<MpReal>(0.5) * dq_rim_s;
                    ng += static_cast<MpReal>(0.5) * dq_rim_s / (kPi_m * static_cast<MpReal>(400.0) * static_cast<MpReal>(1.0e-9));
                } else {
                    qs += dq_rim_s;
                }
            }
            if (qg > static_cast<MpReal>(1.0e-12) && qc > static_cast<MpReal>(1.0e-12)) {
                const MpReal dq_rim_g = clamp_m(static_cast<MpReal>(2.0) * qc * Kokkos::pow(qg, static_cast<MpReal>(0.875)) * dt_d, static_cast<MpReal>(0.0), qc);
                qc -= dq_rim_g; qg += dq_rim_g;
            }
            if (qs > static_cast<MpReal>(1.0e-12) && qr > static_cast<MpReal>(1.0e-12)) {
                const MpReal dq_rcol_s = clamp_m(static_cast<MpReal>(2.0) * qr * Kokkos::pow(qs, static_cast<MpReal>(0.8)) * dt_d, static_cast<MpReal>(0.0), qr);
                const MpReal dn_rcol_s = nr * (dq_rcol_s / qr);
                qr -= dq_rcol_s; nr = wrf_max(static_cast<MpReal>(0.0), nr - dn_rcol_s);
                qg += dq_rcol_s; ng += dn_rcol_s;
            }
            if (qg > static_cast<MpReal>(1.0e-12) && qr > static_cast<MpReal>(1.0e-12)) {
                const MpReal dq_rcol_g = clamp_m(static_cast<MpReal>(1.5) * qr * Kokkos::pow(qg, static_cast<MpReal>(0.8)) * dt_d, static_cast<MpReal>(0.0), qr);
                const MpReal dn_rcol_g = nr * (dq_rcol_g / qr);
                qr -= dq_rcol_g; nr = wrf_max(static_cast<MpReal>(0.0), nr - dn_rcol_g);
                qg += dq_rcol_g;
            }
            if (qi > static_cast<MpReal>(1.0e-4)) {
                const MpReal dq_iauto = clamp_m(static_cast<MpReal>(1.0e-3) * (qi - static_cast<MpReal>(1.0e-4)) * dt_d, static_cast<MpReal>(0.0), qi);
                const MpReal frac_i = dq_iauto / qi;
                const MpReal dn_iauto = ni * frac_i * static_cast<MpReal>(0.5);
                qi -= dq_iauto; ni = wrf_max(static_cast<MpReal>(0.0), ni * (static_cast<MpReal>(1.0) - frac_i));
                qs += dq_iauto; ns += dn_iauto;
            }
            if (qs > static_cast<MpReal>(1.0e-12) && qi > static_cast<MpReal>(1.0e-12)) {
                const MpReal dq_icol_s = clamp_m(qi * Kokkos::pow(qs, static_cast<MpReal>(0.8)) * dt_d, static_cast<MpReal>(0.0), qi);
                const MpReal dn_icol_s = ni * (dq_icol_s / qi);
                qi -= dq_icol_s; ni = wrf_max(static_cast<MpReal>(0.0), ni - dn_icol_s);
                qs += dq_icol_s;
            }
            T_cur = T_init + (kLv_m * ((qc + qr) - (qc0 + qr0)) +
                              kLs_m * ((qi + qs + qg) - (qi0 + qs0 + qg0))) / kCp_m;
        } else {
            MpReal rem_mlt = kCp_m * (T_cur - kTFreeze_m) / kLf_m;
            const MpReal dT_warm = T_cur - kTFreeze_m;
            if (qi > static_cast<MpReal>(1.0e-12) && rem_mlt > static_cast<MpReal>(0.0)) {
                const MpReal dq = wrf_min(wrf_min(qi, qi * wrf_min(static_cast<MpReal>(1.0), static_cast<MpReal>(0.05) * dT_warm * dt_d)), rem_mlt);
                const MpReal frac = dq / qi;
                qi -= dq; ni = wrf_max(static_cast<MpReal>(0.0), ni * (static_cast<MpReal>(1.0) - frac)); qc += dq; rem_mlt -= dq;
            }
            if (qs > static_cast<MpReal>(1.0e-12) && rem_mlt > static_cast<MpReal>(0.0)) {
                const MpReal dq = wrf_min(wrf_min(qs, qs * wrf_min(static_cast<MpReal>(1.0), static_cast<MpReal>(0.004) * dT_warm * dt_d)), rem_mlt);
                const MpReal dn = ns * (dq / qs);
                qs -= dq; ns = wrf_max(static_cast<MpReal>(0.0), ns - dn); qr += dq; nr += dn; rem_mlt -= dq;
            }
            if (qg > static_cast<MpReal>(1.0e-12) && rem_mlt > static_cast<MpReal>(0.0)) {
                const MpReal dq = wrf_min(wrf_min(qg, qg * wrf_min(static_cast<MpReal>(1.0), static_cast<MpReal>(0.003) * dT_warm * dt_d)), rem_mlt);
                const MpReal dn = ng * (dq / qg);
                qg -= dq; ng = wrf_max(static_cast<MpReal>(0.0), ng - dn); qr += dq; nr += dn; rem_mlt -= dq;
            }
            T_cur = T_init + (kLv_m * ((qc + qr) - (qc0 + qr0)) +
                              kLs_m * ((qi + qs + qg) - (qi0 + qs0 + qg0))) / kCp_m;
        }

        if (qr > static_cast<MpReal>(1.0e-12)) {
            enforce_psd_bounds(qr, nr, static_cast<MpReal>(1000.0), static_cast<MpReal>(50.0e-6), static_cast<MpReal>(3.5e-3), static_cast<MpReal>(0.8e-3));
            const MpReal qvs_w = qsat_from_es_m(p_k, es_water_m(T_cur));
            if (qv < qvs_w) {
                const MpReal S = qv / qvs_w - static_cast<MpReal>(1.0);
                const MpReal t_ratio = T_cur / static_cast<MpReal>(273.15);
                const MpReal p_ratio = static_cast<MpReal>(101325.0) / wrf_max(static_cast<MpReal>(100.0), p_k);
                constexpr MpReal K_a = static_cast<MpReal>(0.024);
                const MpReal D_v = static_cast<MpReal>(2.11e-5) * Kokkos::pow(t_ratio, static_cast<MpReal>(1.94)) * p_ratio;
                const MpReal nu_a = static_cast<MpReal>(1.328e-5) * Kokkos::pow(t_ratio, static_cast<MpReal>(1.75)) * p_ratio;
                const MpReal Sc = nu_a / D_v;
                const MpReal AB = (kLv_m * kLv_m) / (K_a * kRv_m * T_cur * T_cur) +
                                  static_cast<MpReal>(1.0) / wrf_max(static_cast<MpReal>(1.0e-12), rho_k * qvs_w * D_v);
                const MpReal lam_r = compute_lambda_exp(qr, nr, static_cast<MpReal>(1000.0), static_cast<MpReal>(50.0e-6), static_cast<MpReal>(3.5e-3));
                const MpReal N_0r = rho_k * nr * lam_r;
                const MpReal rho_fac = Kokkos::sqrt(static_cast<MpReal>(1.2) / rho_k);
                const MpReal f_v = static_cast<MpReal>(2.0) * kPi_m * N_0r *
                    (static_cast<MpReal>(0.78) / (lam_r * lam_r) +
                     static_cast<MpReal>(0.31) * Kokkos::cbrt(Sc) * Kokkos::sqrt(static_cast<MpReal>(841.99667) * rho_fac / nu_a) * static_cast<MpReal>(1.827355) /
                         Kokkos::pow(lam_r, static_cast<MpReal>(2.9)));
                const MpReal dq_wb = wrf_max(static_cast<MpReal>(0.0), qvs_w - qv) * static_cast<MpReal>(0.9) / (static_cast<MpReal>(1.0) + lv2_cprv * qvs_w / (T_cur * T_cur));
                const MpReal dq_evap_r = wrf_min(
                    wrf_min(qr, dq_wb),
                    (-S) * f_v / (rho_k * AB) * dt_d * static_cast<MpReal>(tune.evap_scale));
                if (dq_evap_r > static_cast<MpReal>(0.0)) {
                    const MpReal dn_evap_r = nr * (dq_evap_r / qr);
                    qr -= dq_evap_r; nr = wrf_max(static_cast<MpReal>(0.0), nr - dn_evap_r);
                    qv += dq_evap_r; T_cur -= (kLv_m / kCp_m) * dq_evap_r;
                }
            }
        }

        if (T_cur < kTFreeze_m && (qs > static_cast<MpReal>(1.0e-12) || qg > static_cast<MpReal>(1.0e-12))) {
            const MpReal qvs_i = qsat_from_es_m(p_k, es_ice_m(T_cur));
            if (qv < qvs_i) {
                const MpReal denom_i = static_cast<MpReal>(1.0) + ls2_cprv * qvs_i / (T_cur * T_cur);
                if (qs > static_cast<MpReal>(1.0e-12)) {
                    const MpReal s_def_i = qvs_i - qv;
                    const MpReal dq = wrf_min(wrf_min(qs, static_cast<MpReal>(5.0e-4) * s_def_i * Kokkos::pow(qs, static_cast<MpReal>(0.525)) * dt_d),
                                                  static_cast<MpReal>(0.5) * s_def_i / denom_i);
                    if (dq > static_cast<MpReal>(0.0)) {
                        const MpReal frac = dq / qs;
                        qs -= dq; ns = wrf_max(static_cast<MpReal>(0.0), ns * (static_cast<MpReal>(1.0) - frac));
                        qv += dq; T_cur -= (kLs_m / kCp_m) * dq;
                    }
                }
                if (qg > static_cast<MpReal>(1.0e-12) && qv < qvs_i) {
                    const MpReal s_def_i = qvs_i - qv;
                    const MpReal dq = wrf_min(wrf_min(qg, static_cast<MpReal>(3.0e-4) * s_def_i * Kokkos::pow(qg, static_cast<MpReal>(0.525)) * dt_d),
                                                  static_cast<MpReal>(0.5) * s_def_i / denom_i);
                    if (dq > static_cast<MpReal>(0.0)) {
                        const MpReal frac = dq / qg;
                        qg -= dq; ng = wrf_max(static_cast<MpReal>(0.0), ng * (static_cast<MpReal>(1.0) - frac));
                        qv += dq; T_cur -= (kLs_m / kCp_m) * dq;
                    }
                }
            }
        }

        for (int iter = 0; iter < 2; ++iter) {
            const MpReal f_liq = liquid_fraction_m(T_cur);
            const MpReal L_eff = f_liq * kLv_m + (static_cast<MpReal>(1.0) - f_liq) * kLs_m;
            const MpReal es_mix = (f_liq >= static_cast<MpReal>(1.0)) ? es_water_m(T_cur)
                                                 : ((f_liq <= static_cast<MpReal>(0.0)) ? es_ice_m(T_cur)
                                                                   : (f_liq * es_water_m(T_cur) +
                                                                      (static_cast<MpReal>(1.0) - f_liq) * es_ice_m(T_cur)));
            const MpReal qvs = qsat_from_es_m(p_k, es_mix);
            const MpReal dqvs_dT = L_eff * qvs / (kRv_m * T_cur * T_cur);
            const MpReal delta = (qv - qvs) / (static_cast<MpReal>(1.0) + (L_eff / kCp_m) * dqvs_dT);
            if (delta > static_cast<MpReal>(0.0)) {
                const MpReal cond = wrf_min(delta, qv);
                const MpReal d_qc = f_liq * cond;
                const MpReal d_qi = cond - d_qc;
                qv -= cond; qc += d_qc; qi += d_qi;
                T_cur += (kLv_m * d_qc + kLs_m * d_qi) / kCp_m;
            } else if (delta < static_cast<MpReal>(0.0) && (qc > static_cast<MpReal>(0.0) || qi > static_cast<MpReal>(0.0))) {
                const MpReal evap = wrf_min(-delta, qc + qi);
                const MpReal d_qc = wrf_min(evap, qc);
                const MpReal d_qi = wrf_min(evap - d_qc, qi);
                if (d_qi > static_cast<MpReal>(0.0) && qi > static_cast<MpReal>(0.0)) ni = wrf_max(static_cast<MpReal>(0.0), ni * (static_cast<MpReal>(1.0) - d_qi / qi));
                qc -= d_qc; qi -= d_qi; qv += (d_qc + d_qi);
                T_cur -= (kLv_m * d_qc + kLs_m * d_qi) / kCp_m;
            }
        }

        const MpReal dT_exact = (kLv_m * ((qc + qr) - (qc0 + qr0)) +
                                 kLs_m * ((qi + qs + qg) - (qi0 + qs0 + qg0))) / kCp_m;
        const MpReal T_final_d = clamp_m(T_init + dT_exact, static_cast<MpReal>(100.0), static_cast<MpReal>(420.0));
        const Real T_final = static_cast<Real>(T_final_d);

        enforce_psd_bounds(qr, nr, static_cast<MpReal>(1000.0), static_cast<MpReal>(50.0e-6), static_cast<MpReal>(3.5e-3), static_cast<MpReal>(0.8e-3));
        enforce_psd_bounds(qi, ni, static_cast<MpReal>(500.0), static_cast<MpReal>(10.0e-6), static_cast<MpReal>(300.0e-6), static_cast<MpReal>(50.0e-6));
        enforce_psd_bounds(qs, ns, static_cast<MpReal>(100.0), static_cast<MpReal>(100.0e-6), static_cast<MpReal>(6.0e-3), static_cast<MpReal>(1.0e-3));
        enforce_psd_bounds(qg, ng, static_cast<MpReal>(400.0), static_cast<MpReal>(150.0e-6), static_cast<MpReal>(8.0e-3), static_cast<MpReal>(1.5e-3));

        const Real qv_out = static_cast<Real>(qv > static_cast<MpReal>(0.0) ? qv : static_cast<MpReal>(0.0));
        pv.qv(k, j, i) = qv_out;
        pv.qc(k, j, i) = static_cast<Real>(qc > static_cast<MpReal>(0.0) ? qc : static_cast<MpReal>(0.0));
        pv.t(k, j, i) = static_cast<Real>((T_final_d / pi_k) - static_cast<MpReal>(kTBase));
        pv.temp(k, j, i) = T_final;
        cs.qv[idx] = qv_out;
        cs.T[idx] = T_final;

        cs.qr[k] = qr > static_cast<MpReal>(0.0) ? qr : static_cast<MpReal>(0.0); cs.qi[k] = qi > static_cast<MpReal>(0.0) ? qi : static_cast<MpReal>(0.0);
        cs.qs[k] = qs > static_cast<MpReal>(0.0) ? qs : static_cast<MpReal>(0.0); cs.qg[k] = qg > static_cast<MpReal>(0.0) ? qg : static_cast<MpReal>(0.0);
        cs.nr[k] = nr > static_cast<MpReal>(0.0) ? nr : static_cast<MpReal>(0.0); cs.ni[k] = ni > static_cast<MpReal>(0.0) ? ni : static_cast<MpReal>(0.0);
        cs.ns[k] = ns > static_cast<MpReal>(0.0) ? ns : static_cast<MpReal>(0.0); cs.ng[k] = ng > static_cast<MpReal>(0.0) ? ng : static_cast<MpReal>(0.0);
    }

    MpReal precip_inc = static_cast<MpReal>(0.0);
    precip_inc += sediment_species_2m(nz, dt_d, cs.dm, cs.rho, v_off, cs.qr, cs.nr, cs.mass,
                                      cs.flux, cs.nmass, cs.nflux, static_cast<MpReal>(1000.0), static_cast<MpReal>(50.0e-6), static_cast<MpReal>(3.5e-3), static_cast<MpReal>(0.8e-3),
                                      static_cast<MpReal>(0.55), [](MpReal r, MpReal q, MpReal n) { return vm_rain(r, q, n); });
    precip_inc += sediment_species_2m(nz, dt_d, cs.dm, cs.rho, v_off, cs.qi, cs.ni, cs.mass,
                                      cs.flux, cs.nmass, cs.nflux, static_cast<MpReal>(500.0), static_cast<MpReal>(10.0e-6), static_cast<MpReal>(300.0e-6), static_cast<MpReal>(50.0e-6),
                                      static_cast<MpReal>(0.65), [](MpReal r, MpReal q, MpReal n) { return vm_ice(r, q, n); });
    precip_inc += sediment_species_2m(nz, dt_d, cs.dm, cs.rho, v_off, cs.qs, cs.ns, cs.mass,
                                      cs.flux, cs.nmass, cs.nflux, static_cast<MpReal>(100.0), static_cast<MpReal>(100.0e-6), static_cast<MpReal>(6.0e-3), static_cast<MpReal>(1.0e-3),
                                      static_cast<MpReal>(0.70), [](MpReal r, MpReal q, MpReal n) { return vm_snow(r, q, n); });
    precip_inc += sediment_species_2m(nz, dt_d, cs.dm, cs.rho, v_off, cs.qg, cs.ng, cs.mass,
                                      cs.flux, cs.nmass, cs.nflux, static_cast<MpReal>(400.0), static_cast<MpReal>(150.0e-6), static_cast<MpReal>(8.0e-3), static_cast<MpReal>(1.5e-3),
                                      static_cast<MpReal>(0.60), [](MpReal r, MpReal q, MpReal n) { return vm_graupel(r, q, n); });

    for (int k = 0; k < nz; ++k) {
        pv.qr(k, j, i) = static_cast<Real>(cs.qr[k]);
        pv.qi(k, j, i) = static_cast<Real>(cs.qi[k]);
        pv.qs(k, j, i) = static_cast<Real>(cs.qs[k]);
        pv.qg(k, j, i) = static_cast<Real>(cs.qg[k]);
        pv.nr(k, j, i) = static_cast<Real>(cs.nr[k]);
        pv.ni(k, j, i) = static_cast<Real>(cs.ni[k]);
        pv.ns(k, j, i) = static_cast<Real>(cs.ns[k]);
        pv.ng(k, j, i) = static_cast<Real>(cs.ng[k]);
    }
    pv.rainnc(j, i) = static_cast<Real>(static_cast<MpReal>(pv.rainnc(j, i)) + precip_inc);
}

template <typename StripT>
KOKKOS_INLINE_FUNCTION void microphysics_strip(
    const PhysViews& pv, Real dt, int j, int i0, int nv,
    StripT& cs, const PhysicsTuning& tune) noexcept {
    const int nz = pv.nz;
    int active[kVec] = {};
    int n_active = 0;

    for (int k = 0; k < nz && n_active < nv; ++k) {
        const int off = k * kVec;
        const Real* __restrict__ qc_r = &pv.qc(k, j, i0);
        const Real* __restrict__ qr_r = &pv.qr(k, j, i0);
        const Real* __restrict__ qi_r = &pv.qi(k, j, i0);
        const Real* __restrict__ qs_r = &pv.qs(k, j, i0);
        const Real* __restrict__ qg_r = &pv.qg(k, j, i0);
        const Real* __restrict__ nr_r = &pv.nr(k, j, i0);
        const Real* __restrict__ ni_r = &pv.ni(k, j, i0);
        const Real* __restrict__ ns_r = &pv.ns(k, j, i0);
        const Real* __restrict__ ng_r = &pv.ng(k, j, i0);
        const Real* __restrict__ qv_r = &pv.qv(k, j, i0);
        for (int v = 0; v < nv; ++v) {
            if (active[v]) continue;
            const Real qv_raw = qv_r[v];
            if (qc_r[v] != kR0 || qr_r[v] != kR0 || qi_r[v] != kR0 || qs_r[v] != kR0 ||
                qg_r[v] != kR0 || nr_r[v] != kR0 || ni_r[v] != kR0 || ns_r[v] != kR0 ||
                ng_r[v] != kR0 || qv_raw < kR0) {
                active[v] = 1; ++n_active; continue;
            }
            const Real Tk = cs.T[off + v];
            if ((Tk > static_cast<Real>(275.0) && qv_raw < static_cast<Real>(1.0e-3)) ||
                (Tk > static_cast<Real>(255.0) && qv_raw < static_cast<Real>(1.0e-4)) ||
                (Tk > static_cast<Real>(235.0) && qv_raw < static_cast<Real>(1.0e-5))) {
                continue;
            }
            if (qv_raw >= static_cast<Real>(0.98) * qsat_from_es(cs.p[off + v], es_mix_fast(Tk))) {
                active[v] = 1; ++n_active;
            }
        }
    }
    if (n_active == 0) return;
    for (int v = 0; v < nv; ++v) {
        if (active[v]) microphysics_col_active(pv, dt, j, i0 + v, v, cs, tune);
    }
}

KOKKOS_INLINE_FUNCTION void pbl_u_strip(
    const PhysViews& pv, Real dt, int j, int i0, int nv, PblUvStrip& cs) noexcept {
    const int nz = pv.nz, nx = pv.nx;
    Real mut_u[kVec], ust_u[kVec], v_at_u[kVec], g_sfc[kVec];
    int il_a[kVec], ir_a[kVec];
    for (int v = 0; v < nv; ++v) {
        const int i = i0 + v;
        const int il = (i > 0) ? (i - 1) : 0;
        const int ir = (i < nx) ? i : (nx - 1);
        il_a[v] = il; ir_a[v] = ir;
        mut_u[v] = static_cast<Real>(0.5) * (col_mut_v(pv, j, il) + col_mut_v(pv, j, ir));
        ust_u[v] = static_cast<Real>(0.5) * (pv.ust(j, il) + pv.ust(j, ir));
        v_at_u[v] = static_cast<Real>(0.25) * (pv.v0_buf(j, il) + pv.v0_buf(j + 1, il) +
                                               pv.v0_buf(j, ir) + pv.v0_buf(j + 1, ir));
    }
    const bool interior_u = (i0 >= 1 && i0 + nv <= nx);
    for (int k = 0; k < nz; ++k) {
        const int off = k * kVec;
        const Real c1 = pv.c1h(k), c2 = pv.c2h(k);
        const Real dnw_g = Kokkos::abs(pv.dnw(k)) * kInvG;
        const Real* __restrict__ ur = &pv.u(k, j, i0);
        if (interior_u) {
            const Real* __restrict__ rr_l = &pv.rho(k, j, i0 - 1);
            const Real* __restrict__ rr_r = &pv.rho(k, j, i0);
            const Real* __restrict__ zr_l = &pv.z(k, j, i0 - 1);
            const Real* __restrict__ zr_r = &pv.z(k, j, i0);
            WRF_IVDEP
            for (int v = 0; v < nv; ++v) {
                cs.th[off + v] = ur[v];
                cs.dm[off + v] = wrf_max(static_cast<Real>(1e-6), (c1 * mut_u[v] + c2) * dnw_g);
                Real rk = static_cast<Real>(0.5) * (rr_l[v] + rr_r[v]);
                if (rk <= static_cast<Real>(1e-4)) rk = kR1;
                cs.rho[off + v] = rk;
                cs.z[off + v] = static_cast<Real>(0.5) * (zr_l[v] + zr_r[v]);
            }
        } else {
            for (int v = 0; v < nv; ++v) {
                const int il = il_a[v], ir = ir_a[v];
                cs.th[off + v] = ur[v];
                cs.dm[off + v] = wrf_max(static_cast<Real>(1e-6), (c1 * mut_u[v] + c2) * dnw_g);
                Real rk = static_cast<Real>(0.5) * (pv.rho(k, j, il) + pv.rho(k, j, ir));
                if (rk <= static_cast<Real>(1e-4)) rk = kR1;
                cs.rho[off + v] = rk;
                cs.z[off + v] = static_cast<Real>(0.5) * (pv.z(k, j, il) + pv.z(k, j, ir));
            }
        }
    }
    for (int v = 0; v < nv; ++v) {
        const Real ws = wrf_max(kR1, sqrt_r(cs.th[v] * cs.th[v] + v_at_u[v] * v_at_u[v]));
        g_sfc[v] = cs.rho[v] * ust_u[v] * ust_u[v] / ws;
    }
    for (int k = 0; k < nz - 1; ++k) {
        const int off = k * kVec, off1 = (k + 1) * kVec;
        if (interior_u) {
            const Real* __restrict__ km_l = &pv.km_buf(k, j, i0 - 1);
            const Real* __restrict__ km_r = &pv.km_buf(k, j, i0);
            WRF_IVDEP
            for (int v = 0; v < nv; ++v) {
                const Real dz_half = wrf_max(kR1, cs.z[off1 + v] - cs.z[off + v]);
                const Real rho_half = static_cast<Real>(0.5) * (cs.rho[off + v] + cs.rho[off1 + v]);
                cs.gm[off + v] = rho_half * static_cast<Real>(0.5) * (km_l[v] + km_r[v]) / dz_half;
            }
        } else {
            for (int v = 0; v < nv; ++v) {
                const Real dz_half = wrf_max(kR1, cs.z[off1 + v] - cs.z[off + v]);
                const Real rho_half = static_cast<Real>(0.5) * (cs.rho[off + v] + cs.rho[off1 + v]);
                const Real km = static_cast<Real>(0.5) * (pv.km_buf(k, j, il_a[v]) + pv.km_buf(k, j, ir_a[v]));
                cs.gm[off + v] = rho_half * km / dz_half;
            }
        }
    }
    diffuse_wind_strip_implicit(nz, nv, dt, cs.dm, cs.gm, g_sfc, cs.th, cs.th_new, cs.a, cs.b, cs.c, cs.rhs);
    const Real inv_dt = kR1 / dt;
    for (int k = 0; k < nz; ++k) {
        const int off = k * kVec;
        WRF_IVDEP
        for (int v = 0; v < nv; ++v) {
            const int i = i0 + v;
            const Real un = cs.th_new[off + v];
            pv.pbl_u_tend(k, j, i) = (un - cs.th[off + v]) * inv_dt;
            pv.u(k, j, i) = un;
        }
    }
}

KOKKOS_INLINE_FUNCTION void pbl_v_strip(
    const PhysViews& pv, Real dt, int j, int i0, int nv, PblUvStrip& cs) noexcept {
    const int nz = pv.nz, ny = pv.ny;
    const int js = (j > 0) ? (j - 1) : 0;
    const int jn = (j < ny) ? j : (ny - 1);
    Real mut_v[kVec], ust_v[kVec], u_at_v[kVec], g_sfc[kVec];
    for (int v = 0; v < nv; ++v) {
        const int i = i0 + v;
        mut_v[v] = static_cast<Real>(0.5) * (col_mut_v(pv, js, i) + col_mut_v(pv, jn, i));
        ust_v[v] = static_cast<Real>(0.5) * (pv.ust(js, i) + pv.ust(jn, i));
        u_at_v[v] = static_cast<Real>(0.25) * (pv.u0_buf(js, i) + pv.u0_buf(js, i + 1) +
                                               pv.u0_buf(jn, i) + pv.u0_buf(jn, i + 1));
    }
    for (int k = 0; k < nz; ++k) {
        const int off = k * kVec;
        const Real c1 = pv.c1h(k), c2 = pv.c2h(k);
        const Real dnw_g = Kokkos::abs(pv.dnw(k)) * kInvG;
        const Real* __restrict__ vr = &pv.v(k, j, i0);
        const Real* __restrict__ rs = &pv.rho(k, js, i0);
        const Real* __restrict__ rn = &pv.rho(k, jn, i0);
        const Real* __restrict__ zs = &pv.z(k, js, i0);
        const Real* __restrict__ zn = &pv.z(k, jn, i0);
        WRF_IVDEP
        for (int v = 0; v < nv; ++v) {
            cs.th[off + v] = vr[v];
            cs.dm[off + v] = wrf_max(static_cast<Real>(1e-6), (c1 * mut_v[v] + c2) * dnw_g);
            Real rk = static_cast<Real>(0.5) * (rs[v] + rn[v]);
            if (rk <= static_cast<Real>(1e-4)) rk = kR1;
            cs.rho[off + v] = rk;
            cs.z[off + v] = static_cast<Real>(0.5) * (zs[v] + zn[v]);
        }
    }
    for (int v = 0; v < nv; ++v) {
        const Real ws = wrf_max(kR1, sqrt_r(u_at_v[v] * u_at_v[v] + cs.th[v] * cs.th[v]));
        g_sfc[v] = cs.rho[v] * ust_v[v] * ust_v[v] / ws;
    }
    for (int k = 0; k < nz - 1; ++k) {
        const int off = k * kVec, off1 = (k + 1) * kVec;
        const Real* __restrict__ kms = &pv.km_buf(k, js, i0);
        const Real* __restrict__ kmn = &pv.km_buf(k, jn, i0);
        WRF_IVDEP
        for (int v = 0; v < nv; ++v) {
            const Real dz_half = wrf_max(kR1, cs.z[off1 + v] - cs.z[off + v]);
            const Real rho_half = static_cast<Real>(0.5) * (cs.rho[off + v] + cs.rho[off1 + v]);
            cs.gm[off + v] = rho_half * static_cast<Real>(0.5) * (kms[v] + kmn[v]) / dz_half;
        }
    }
    diffuse_wind_strip_implicit(nz, nv, dt, cs.dm, cs.gm, g_sfc, cs.th, cs.th_new, cs.a, cs.b, cs.c, cs.rhs);
    const Real inv_dt = kR1 / dt;
    for (int k = 0; k < nz; ++k) {
        const int off = k * kVec;
        WRF_IVDEP
        for (int v = 0; v < nv; ++v) {
            const int i = i0 + v;
            const Real vn = cs.th_new[off + v];
            pv.pbl_v_tend(k, j, i) = (vn - cs.th[off + v]) * inv_dt;
            pv.v(k, j, i) = vn;
        }
    }
}

KOKKOS_INLINE_FUNCTION void surface_diag_col(
    const PhysViews& pv, int j, int i, const PhysicsTuning& tune) noexcept {
    const bool is_water = pv.xland(j, i) >= static_cast<Real>(1.5);
    const Real pt = pv.pb(0, j, i) + pv.p(0, j, i);
    const Real p_0 = pt > static_cast<Real>(100.0) ? pt : static_cast<Real>(100.0);
    const Real pi_0 = fast_exner(p_0);
    const Real T_0 = clamp_r((pv.t(0, j, i) + kTBase) * pi_0,
                             static_cast<Real>(180.0), static_cast<Real>(350.0));
    const Real qv_0 = pv.qv(0, j, i) > kR0 ? pv.qv(0, j, i) : kR0;
    const Real Tv_0 = clamp_r(T_0 * (kR1 + kEp1 * qv_0),
                              static_cast<Real>(180.0), static_cast<Real>(360.0));
    const Real z_1_raw = pv.z(0, j, i) - pv.hgt(j, i);
    const Real z_1_p = z_1_raw > kR0 ? z_1_raw : kR0;
    const Real z_1 = z_1_raw > static_cast<Real>(2.5) ? z_1_raw : static_cast<Real>(2.5);
    const VegProps veg = get_veg_props(pv.ivgtyp(j, i));
    const Real f_veg = is_water ? kR0
                                : clamp_r(pv.vegfra(j, i) * static_cast<Real>(0.01),
                                          kR0, static_cast<Real>(0.95));
    const Real z0_raw = is_water ? static_cast<Real>(1.0e-4)
                                 : (f_veg * veg.z0_veg + (kR1 - f_veg) * static_cast<Real>(0.02)) *
                                       tune.z0_scale;
    const Real z0 = clamp_r(z0_raw, static_cast<Real>(1.0e-4), static_cast<Real>(2.0));
    const Real ust = clamp_r(pv.ust(j, i), static_cast<Real>(0.02), static_cast<Real>(5.0));
    constexpr Real nu_air = static_cast<Real>(1.5e-5);
    const Real k_B = is_water ? kR0
                              : clamp_r(static_cast<Real>(0.1) * kVonKarman * sqrt_r(ust * z0 / nu_air),
                                        static_cast<Real>(0.2), static_cast<Real>(2.0));
    const Real z0h = wrf_max(static_cast<Real>(1.0e-5), z0 * exp_r(-k_B));
    const Real tsk = clamp_r(pv.tsk(j, i), static_cast<Real>(180.0), static_cast<Real>(350.0));

    pv.psfc(j, i) = clamp_r(p_0 * exp_r(kG * z_1_p / (kRd * Tv_0)),
                            static_cast<Real>(30000.0), static_cast<Real>(115000.0));
    const Real phi_u = (tsk > T_0)
                           ? wrf_min(static_cast<Real>(2.5), tune.phiu_scale * sqrt_r(tsk - T_0))
                           : kR0;
    const Real w_2m = clamp_r((log_r(static_cast<Real>(2.0) / z0h + kR1) + phi_u) /
                                  (log_r(z_1 / z0h + kR1) + phi_u),
                              static_cast<Real>(0.15), static_cast<Real>(0.93));
    pv.t2(j, i) = tsk + w_2m * (T_0 - tsk);
    const Real f_10m = clamp_r(log_r(static_cast<Real>(10.0) / z0 + kR1) /
                                   log_r(wrf_max(static_cast<Real>(10.5), z_1) / z0 + kR1),
                               static_cast<Real>(0.3), kR1);
    pv.u10(j, i) = static_cast<Real>(0.5) * (pv.u(0, j, i) + pv.u(0, j, i + 1)) * f_10m;
    pv.v10(j, i) = static_cast<Real>(0.5) * (pv.v(0, j, i) + pv.v(0, j + 1, i)) * f_10m;
}

void copy_uv0_to_ws(PhysViews& pv) {
    const int ny = pv.ny, nx = pv.nx;
#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP) && !defined(KOKKOS_ENABLE_SYCL)
    if constexpr (kIsHostExec) {
        Kokkos::parallel_for("phys_copy_uv0", Kokkos::RangePolicy<ExecSpace>(0, ny + 1), KOKKOS_LAMBDA(int j) {
            if (j < ny) {
                const Real* __restrict__ ur = &pv.u(0, j, 0);
                Real* __restrict__ uo = &pv.u0_buf(j, 0);
                WRF_IVDEP
                for (int i = 0; i <= nx; ++i) uo[i] = ur[i];
            }
            const Real* __restrict__ vr = &pv.v(0, j, 0);
            Real* __restrict__ vo = &pv.v0_buf(j, 0);
            WRF_IVDEP
            for (int i = 0; i < nx; ++i) vo[i] = vr[i];
        });
        return;
    }
#endif
    parallel_for_2d("phys_copy_u0", 0, ny, 0, nx + 1, KOKKOS_LAMBDA(int j, int i) {
        pv.u0_buf(j, i) = pv.u(0, j, i);
    });
    parallel_for_2d("phys_copy_v0", 0, ny + 1, 0, nx, KOKKOS_LAMBDA(int j, int i) {
        pv.v0_buf(j, i) = pv.v(0, j, i);
    });
}

void zero_cu_tends(PhysViews& pv) {
    Kokkos::deep_copy(pv.cu_t_tend, kR0);
    Kokkos::deep_copy(pv.cu_qv_tend, kR0);
    Kokkos::deep_copy(pv.cu_qc_tend, kR0);
}

}  // namespace

void step_microphysics(DomainState& s, Real dt) {
    if (dt <= kR0) return;
    assert(s.nz <= kMaxNz);
    PhysViews pv = PhysViews::from_state(s);
    const PhysicsTuning default_tune{};
    const int nx = s.nx, ny = s.ny;
    const int n_strips = (nx + kVec - 1) / kVec;
    parallel_for_2d("step_microphysics", 0, ny, 0, n_strips, KOKKOS_LAMBDA(int j, int strip) {
        const int i0 = strip * kVec;
        const int nv = (i0 + kVec <= nx) ? kVec : (nx - i0);
        MpStrip cs;
        load_strip_thermo(pv, j, i0, nv, kR0, cs);
        microphysics_strip(pv, dt, j, i0, nv, cs, default_tune);
    });
}

void step_radiation(DomainState& s, Real /*dt_rad*/, double sim_time_s, int julian_day) {
    assert(s.nz <= kMaxNz);
    const int nz = s.nz, ny = s.ny, nx = s.nx;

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

    PhysViews pv = PhysViews::from_state(s);

    parallel_for_2d("step_radiation", 0, ny, 0, nx, KOKKOS_LAMBDA(int j, int i) {
        constexpr Real sw_cap = static_cast<Real>(20.0 / 86400.0);
        constexpr Real lw_cool_cap = static_cast<Real>(-30.0 / 86400.0);
        constexpr Real lw_heat_cap = static_cast<Real>(15.0 / 86400.0);
        constexpr Real kDiff = static_cast<Real>(1.66);
        constexpr Real kLwW[6] = {
            static_cast<Real>(0.27), static_cast<Real>(0.22), static_cast<Real>(0.28),
            static_cast<Real>(0.11), static_cast<Real>(0.08), static_cast<Real>(0.04)};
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

        Real w_p[kMaxNz], w_dm[kMaxNz], w_qv[kMaxNz];
        Real w_dp_p0[kMaxNz], w_wvp[kMaxNz], w_tau_cld_lw[kMaxNz], w_tau_cld_sw[kMaxNz];
        Real w_o3_dp[kMaxNz], w_bb[kMaxNz], w_eps[kMaxNz];
        Real w_sw_abs[kMaxNz], w_lw_net[kMaxNz], w_tau_abs_sw[kMaxNz];
        Real w_fup[kMaxNz + 1], w_fdn[kMaxNz + 1];

        const Real mut_ij = col_mut_v(pv, j, i);
        const Real lat_rad = pv.xlat(j, i) * kDeg2Rad;
        const double lon_deg = static_cast<double>(pv.xlong(j, i));

        double solar_hour = Kokkos::fmod(utc_hour + lon_deg / 15.0, 24.0);
        if (solar_hour < 0.0) solar_hour += 24.0;
        const Real hour_angle = static_cast<Real>((solar_hour - 12.0) * 15.0 * kDeg2Rad_d);
        const Real cos_z = Kokkos::sin(lat_rad) * sin_decl +
                           Kokkos::cos(lat_rad) * cos_decl * Kokkos::cos(hour_angle);
        const Real albedo = clamp_r(pv.albedo(j, i), static_cast<Real>(0.05), static_cast<Real>(0.85));

        for (int k = 0; k < nz; ++k) {
            const Real p_k = cell_p_v(pv, k, j, i);
            const Real pi_k = fast_exner(p_k);
            const Real Tk = clamp_r((pv.t(k, j, i) + kTBase) * pi_k,
                                    static_cast<Real>(150.0), static_cast<Real>(360.0));
            const Real dm_k = cell_dm_v(pv, k, mut_ij);
            const Real qv_k = wrf_max(kR0, pv.qv(k, j, i));
            const Real qc_k = wrf_max(kR0, pv.qc(k, j, i));
            const Real qi_k = wrf_max(kR0, pv.qi(k, j, i));
            const Real qs_k = wrf_max(kR0, pv.qs(k, j, i));
            const Real qice_k = qi_k + qs_k;
            const Real dp_p0 = (dm_k * kG) * kInvP0;
            const Real t2 = Tk * Tk;
            w_p[k] = p_k; w_dm[k] = dm_k; w_qv[k] = qv_k;
            w_dp_p0[k] = dp_p0; w_wvp[k] = dm_k * qv_k;
            w_tau_cld_lw[k] = (qc_k > kR0 || qice_k > kR0)
                                  ? (static_cast<Real>(85.0) * dm_k * qc_k +
                                     static_cast<Real>(45.0) * dm_k * qi_k +
                                     static_cast<Real>(30.0) * dm_k * qs_k)
                                  : kR0;
            w_tau_cld_sw[k] = (qc_k > kR0 || qice_k > kR0)
                                  ? (static_cast<Real>(150.0) * dm_k * qc_k +
                                     static_cast<Real>(60.0) * dm_k * qice_k)
                                  : kR0;
            w_o3_dp[k] = dp_p0 * (static_cast<Real>(0.25) +
                                  static_cast<Real>(2.5) * exp_r(-p_k / static_cast<Real>(15000.0)));
            w_bb[k] = kSigmaSB * t2 * t2;
            w_sw_abs[k] = kR0;
            w_lw_net[k] = kR0;
        }

        Real swdown_tot = kR0;
        if (cos_z > kR0) {
            const Real mu0 = wrf_max(static_cast<Real>(0.08), cos_z);
            const Real inv_mu0 = kR1 / mu0;
            const Real s_toa = s0_ecc * cos_z;
            for (int b = 0; b < 4; ++b) {
                const Real om_c = kSwOmegaC[b];
                const Real de_scale = kR1 - om_c * kSwG2;
                const Real om_de = ((kR1 - kSwG2) * om_c) / wrf_max(static_cast<Real>(1e-6), de_scale);
                const Real g_de = kSwGc / (kR1 + kSwGc);
                const Real scat_fac = static_cast<Real>(0.75) * (kR1 - g_de) * inv_mu0;
                const Real abs_c_fac = kR1 - om_de;
                const Real ray_bs_fac = static_cast<Real>(0.5) * kSwRay[b] * inv_mu0;
                Real f_clear = s_toa * kSwF[b];
                Real tau_bs_cum = kR0;

                for (int k = nz - 1; k >= 0; --k) {
                    const Real dp_p0 = w_dp_p0[k], wvp = w_wvp[k];
                    Real tau_abs_gas = kR0;
                    if (b == 0) tau_abs_gas = static_cast<Real>(0.18) * w_o3_dp[k];
                    else if (b == 1) tau_abs_gas = static_cast<Real>(0.02) * w_o3_dp[k];
                    else if (b == 2) tau_abs_gas = static_cast<Real>(0.008) * wvp;
                    else tau_abs_gas = static_cast<Real>(0.045) * wvp + static_cast<Real>(0.05) * dp_p0;
                    const Real tau_c_de = de_scale * w_tau_cld_sw[k];
                    const Real tau_abs_tot = tau_abs_gas + abs_c_fac * tau_c_de;
                    w_tau_abs_sw[k] = tau_abs_tot;
                    const Real trans_abs = exp_r(-wrf_min(tau_abs_tot * inv_mu0, static_cast<Real>(12.0)));
                    w_sw_abs[k] += f_clear * (kR1 / (kR1 + tau_bs_cum)) * (kR1 - trans_abs);
                    f_clear *= trans_abs;
                    tau_bs_cum += ray_bs_fac * dp_p0 + scat_fac * tau_c_de;
                }
                const Real f_sfc_dn = f_clear / (kR1 + tau_bs_cum);
                swdown_tot += f_sfc_dn;
                Real f_up = albedo * f_sfc_dn;
                for (int k = 0; k < nz; ++k) {
                    const Real tr_up = exp_r(-wrf_min(kDiff * w_tau_abs_sw[k], static_cast<Real>(12.0)));
                    w_sw_abs[k] += f_up * (kR1 - tr_up);
                    f_up *= tr_up;
                }
            }
            for (int k = 0; k < nz; ++k) {
                pv.sw_tend(k, j, i) = clamp_r(w_sw_abs[k] / (kCp * w_dm[k]), kR0, sw_cap);
            }
        } else {
            for (int k = 0; k < nz; ++k) pv.sw_tend(k, j, i) = kR0;
        }
        pv.swdown(j, i) = wrf_max(kR0, swdown_tot);

        const Real tsk = clamp_r(pv.tsk(j, i), static_cast<Real>(180.0), static_cast<Real>(350.0));
        const Real emiss_sfc = clamp_r(pv.emiss(j, i), static_cast<Real>(0.8), kR1);
        const Real tsk2 = tsk * tsk;
        const Real bb_sfc = emiss_sfc * kSigmaSB * tsk2 * tsk2;
        Real glw_tot = kR0;

        for (int b = 0; b < 6; ++b) {
            const Real wb = kLwW[b];
            for (int k = 0; k < nz; ++k) {
                const Real wvp = w_wvp[k], dp_p0 = w_dp_p0[k];
                Real tau_gas = kR0;
                if (b == 0) tau_gas = static_cast<Real>(12.0) * wvp;
                else if (b == 1) tau_gas = static_cast<Real>(3.5) * dp_p0 + static_cast<Real>(2.5) * wvp;
                else if (b == 2) tau_gas = (static_cast<Real>(0.015) + static_cast<Real>(0.15) * w_qv[k] * w_p[k] * kInvP0) * wvp + static_cast<Real>(0.04) * dp_p0;
                else if (b == 3) tau_gas = static_cast<Real>(3.0) * wvp + static_cast<Real>(0.35) * dp_p0;
                else if (b == 4) tau_gas = static_cast<Real>(15.0) * wvp;
                else tau_gas = static_cast<Real>(0.25) * wvp + static_cast<Real>(0.15) * dp_p0;
                const Real tau_eff = kDiff * (tau_gas + w_tau_cld_lw[k]);
                w_eps[k] = kR1 - exp_r(-wrf_min(tau_eff, static_cast<Real>(25.0)));
            }
            w_fup[0] = wb * bb_sfc;
            for (int k = 0; k < nz; ++k) {
                w_fup[k + 1] = (kR1 - w_eps[k]) * w_fup[k] + w_eps[k] * wb * w_bb[k];
            }
            w_fdn[nz] = kR0;
            for (int k = nz - 1; k >= 0; --k) {
                w_fdn[k] = (kR1 - w_eps[k]) * w_fdn[k + 1] + w_eps[k] * wb * w_bb[k];
            }
            glw_tot += w_fdn[0];
            for (int k = 0; k < nz; ++k) {
                w_lw_net[k] += (w_fup[k] - w_fup[k + 1]) + (w_fdn[k + 1] - w_fdn[k]);
            }
        }
        pv.glw(j, i) = wrf_max(kR0, glw_tot);
        for (int k = 0; k < nz; ++k) {
            pv.lw_tend(k, j, i) = clamp_r(w_lw_net[k] / (kCp * w_dm[k]), lw_cool_cap, lw_heat_cap);
        }
    });
}

void step_surface_and_soil(DomainState& s, Real dt) {
    if (dt <= kR0) return;
    PhysViews pv = PhysViews::from_state(s);
    const PhysicsTuning default_tune{};
    Real dz0 = static_cast<Real>(0.1), dz1 = static_cast<Real>(0.3),
         dz2 = static_cast<Real>(0.6), dz3 = static_cast<Real>(1.0);
    if (s.dzs.size() >= 4) {
        auto dzs = s.dzs.host_view();
        if (dzs(0) > static_cast<Real>(0.01)) dz0 = dzs(0);
        if (dzs(1) > static_cast<Real>(0.01)) dz1 = dzs(1);
        if (dzs(2) > static_cast<Real>(0.01)) dz2 = dzs(2);
        if (dzs(3) > static_cast<Real>(0.01)) dz3 = dzs(3);
    }
    parallel_for_2d("step_surface", 0, s.ny, 0, s.nx, KOKKOS_LAMBDA(int j, int i) {
        const Real dz_soil[4] = {dz0, dz1, dz2, dz3};
        const Real p_0 = cell_p_v(pv, 0, j, i);
        const Real pi_0 = fast_exner(p_0);
        const Real theta_a = pv.t(0, j, i) + kTBase;
        const Real T_a = theta_a * pi_0;
        const Real qv_a = wrf_max(kR0, pv.qv(0, j, i));
        const Real rho_0 = cell_rho_v(pv, 0, j, i, p_0, T_a, qv_a);
        const Real z_1_raw = pv.z(0, j, i) - pv.hgt(j, i);
        const Real u_0 = static_cast<Real>(0.5) * (pv.u(0, j, i) + pv.u(0, j, i + 1));
        const Real v_0 = static_cast<Real>(0.5) * (pv.v(0, j, i) + pv.v(0, j + 1, i));
        surface_and_soil_col(pv, dt, j, i, dz_soil, p_0, pi_0, theta_a, qv_a, rho_0, z_1_raw,
                             u_0, v_0, default_tune);
    });
}

void step_pbl(DomainState& s, Real dt) {
    if (dt <= kR0) return;
    assert(s.nz <= kMaxNz);
    PhysViews pv = PhysViews::from_state(s);
    const PhysicsTuning default_tune{};
    const int ny = s.ny, nx = s.nx;
    copy_uv0_to_ws(pv);

    const int n_strips_m = (nx + kVec - 1) / kVec;
    parallel_for_2d("pbl_mass", 0, ny, 0, n_strips_m, KOKKOS_LAMBDA(int j, int strip) {
        const int i0 = strip * kVec;
        const int nv = (i0 + kVec <= nx) ? kVec : (nx - i0);
        SfcPblStrip cs;
        load_strip_thermo(pv, j, i0, nv, kR0, cs);
        pbl_mass_strip(pv, dt, j, i0, nv, cs, default_tune);
    });
    const int n_strips_u = (nx + 1 + kVec - 1) / kVec;
    parallel_for_2d("pbl_u", 0, ny, 0, n_strips_u, KOKKOS_LAMBDA(int j, int strip) {
        const int i0 = strip * kVec;
        const int nv = (i0 + kVec <= nx + 1) ? kVec : ((nx + 1) - i0);
        PblUvStrip cs;
        pbl_u_strip(pv, dt, j, i0, nv, cs);
    });
    parallel_for_2d("pbl_v", 0, ny + 1, 0, n_strips_m, KOKKOS_LAMBDA(int j, int strip) {
        const int i0 = strip * kVec;
        const int nv = (i0 + kVec <= nx) ? kVec : (nx - i0);
        PblUvStrip cs;
        pbl_v_strip(pv, dt, j, i0, nv, cs);
    });
}

void step_cumulus(DomainState& s, Real dt) {
    assert(s.nz <= kMaxNz);
    PhysViews pv = PhysViews::from_state(s);
    zero_cu_tends(pv);
    if (dt <= kR0) return;
    const double scale_gf = gf_scale_factor(static_cast<double>(s.dx), static_cast<double>(s.dy));
    if (scale_gf <= 0.0) return;
    const int ny = s.ny, nx = s.nx;
    const int n_strips = (nx + kVec - 1) / kVec;
    parallel_for_2d("step_cumulus", 0, ny, 0, n_strips, KOKKOS_LAMBDA(int j, int strip) {
        const int i0 = strip * kVec;
        const int nv = (i0 + kVec <= nx) ? kVec : (nx - i0);
        CuStrip cs;
        load_strip_thermo(pv, j, i0, nv, kR0, cs);
        for (int v = 0; v < nv; ++v) cumulus_col(pv, dt, j, i0 + v, v, static_cast<MpReal>(scale_gf), cs);
    });
}

void update_surface_diagnostics(DomainState& s) {
    PhysViews pv = PhysViews::from_state(s);
    const PhysicsTuning default_tune{};
    parallel_for_2d("surface_diag", 0, s.ny, 0, s.nx, KOKKOS_LAMBDA(int j, int i) {
        surface_diag_col(pv, j, i, default_tune);
    });
}

KOKKOS_INLINE_FUNCTION void apply_rain_infiltration(
    const PhysViews& pv, int j, int i, Real d_rain, const Real dz_soil[4]) noexcept {
    if (pv.xland(j, i) >= static_cast<Real>(1.5)) return;
    if (d_rain <= kR0) return;
    const Real f_veg = clamp_r(pv.vegfra(j, i) * static_cast<Real>(0.01),
                               kR0, static_cast<Real>(0.95));
    const Real lai_eff = (f_veg > kR0) ? wrf_max(static_cast<Real>(0.2), pv.lai(j, i)) : kR0;
    const Real canwat_max = wrf_max(static_cast<Real>(0.05), static_cast<Real>(0.1) * lai_eff);
    const Real cw_old = clamp_r(pv.canwat(j, i), kR0, static_cast<Real>(2.0));
    const Real cw_add = wrf_min(f_veg * d_rain, wrf_max(kR0, canwat_max - cw_old));
    pv.canwat(j, i) = cw_old + cw_add;
    const Real infil = wrf_max(kR0, d_rain - cw_add);
    const SoilProps soil = get_soil_props(pv.isltyp(j, i));
    pv.smois(0, j, i) = wrf_min(soil.smcmax, pv.smois(0, j, i) + infil / (kRhoW * dz_soil[0]));
}

void step_physics(DomainState& s, Real dt, double sim_time_s, bool do_radiation,
                  const DomainConfig& cfg, StepProfile* prof) {
    using ProfClock = std::chrono::steady_clock;
    if (do_radiation) {
        const auto t0 = prof ? ProfClock::now() : ProfClock::time_point{};
        const Real dt_rad = cfg.radt_min * static_cast<Real>(60.0);
        step_radiation(s, dt_rad, sim_time_s, cfg.julian_day);
        if (prof) {
            Kokkos::fence();
            prof->phys_rad_s += std::chrono::duration<double>(ProfClock::now() - t0).count();
        }
    }

    const auto t_phys = prof ? ProfClock::now() : ProfClock::time_point{};
    assert(s.nz <= kMaxNz);
    PhysViews pv = PhysViews::from_state(s);

    if (dt <= kR0) {
        if (cfg.cu_physics == 0) zero_cu_tends(pv);
        update_surface_diagnostics(s);
        if (prof) {
            Kokkos::fence();
            prof->phys_sfc_pbl_cu_mp_s +=
                std::chrono::duration<double>(ProfClock::now() - t_phys).count();
        }
        return;
    }

    const int ny = s.ny, nx = s.nx;
    const PhysicsTuning tune = cfg.tuning;

    Real dz0 = static_cast<Real>(0.1), dz1 = static_cast<Real>(0.3),
         dz2 = static_cast<Real>(0.6), dz3 = static_cast<Real>(1.0);
    if (s.dzs.size() >= 4) {
        auto dzs = s.dzs.host_view();
        if (dzs(0) > static_cast<Real>(0.01)) dz0 = dzs(0);
        if (dzs(1) > static_cast<Real>(0.01)) dz1 = dzs(1);
        if (dzs(2) > static_cast<Real>(0.01)) dz2 = dzs(2);
        if (dzs(3) > static_cast<Real>(0.01)) dz3 = dzs(3);
    }

    const bool do_cu = (cfg.cu_physics != 0);
    const double cu_scale =
        do_cu ? gf_scale_factor(static_cast<double>(s.dx), static_cast<double>(s.dy))
              : ((tune.cu_d02_scale > kR0) ? static_cast<double>(tune.cu_d02_scale) : 0.0);
    const bool run_cu_col = (cu_scale > 0.0);

    if (run_cu_col) {
        zero_cu_tends(pv);
        s.ws.ph_cu_zeroed = false;
    } else if (!s.ws.ph_cu_zeroed) {
        zero_cu_tends(pv);
        s.ws.ph_cu_zeroed = true;
    }

    copy_uv0_to_ws(pv);



#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP) && !defined(KOKKOS_ENABLE_SYCL)
    const int n_strips_m = (nx + kVec - 1) / kVec;
    const MpReal cu_scale_m = static_cast<MpReal>(cu_scale);
    parallel_for_2d("phys_fused_col", 0, ny, 0, n_strips_m, KOKKOS_LAMBDA(int j, int strip) {
        const Real dz_soil[4] = {dz0, dz1, dz2, dz3};
        const int i0 = strip * kVec;
        const int nv = (i0 + kVec <= nx) ? kVec : (nx - i0);
        ColStrip cs;
        load_strip_thermo(pv, j, i0, nv, dt, cs);

        for (int v = 0; v < nv; ++v) {
            const int i = i0 + v;
            const Real u_0 = static_cast<Real>(0.5) * (pv.u0_buf(j, i) + pv.u0_buf(j, i + 1));
            const Real v_0 = static_cast<Real>(0.5) * (pv.v0_buf(j, i) + pv.v0_buf(j + 1, i));
            surface_and_soil_col(pv, dt, j, i, dz_soil, cs.p[v], cs.pi[v], cs.th[v],
                                 cs.qv[v], cs.rho[v], cs.z[v], u_0, v_0, tune);
        }

        pbl_mass_strip(pv, dt, j, i0, nv, cs, tune);

        Real rain_before[kVec];
        for (int v = 0; v < nv; ++v) {
            rain_before[v] = pv.rainnc(j, i0 + v) + pv.rainc(j, i0 + v);
        }
        if (run_cu_col) {
            for (int v = 0; v < nv; ++v) cumulus_col(pv, dt, j, i0 + v, v, cu_scale_m, cs);
        }
        microphysics_strip(pv, dt, j, i0, nv, cs, tune);

        for (int v = 0; v < nv; ++v) {
            const int i = i0 + v;
            const Real d_rain = (pv.rainnc(j, i) + pv.rainc(j, i)) - rain_before[v];
            apply_rain_infiltration(pv, j, i, d_rain, dz_soil);
        }
    });

    const int n_strips_u = (nx + 1 + kVec - 1) / kVec;
    if constexpr (kIsHostExec) {
        const int u_tasks = ny * n_strips_u;
        const int v_tasks = (ny + 1) * n_strips_m;
        Kokkos::parallel_for("phys_pbl_uv_h", Kokkos::RangePolicy<ExecSpace>(0, u_tasks + v_tasks),
                             KOKKOS_LAMBDA(int idx) {
            PblUvStrip cs;
            if (idx < u_tasks) {
                const int j = idx / n_strips_u;
                const int strip = idx % n_strips_u;
                const int i0 = strip * kVec;
                const int nv = (i0 + kVec <= nx + 1) ? kVec : ((nx + 1) - i0);
                pbl_u_strip(pv, dt, j, i0, nv, cs);
            } else {
                const int idx2 = idx - u_tasks;
                const int j = idx2 / n_strips_m;
                const int strip = idx2 % n_strips_m;
                const int i0 = strip * kVec;
                const int nv = (i0 + kVec <= nx) ? kVec : (nx - i0);
                pbl_v_strip(pv, dt, j, i0, nv, cs);
            }
        });
    } else {
        parallel_for_2d("phys_pbl_u", 0, ny, 0, n_strips_u, KOKKOS_LAMBDA(int j, int strip) {
            const int i0 = strip * kVec;
            const int nv = (i0 + kVec <= nx + 1) ? kVec : ((nx + 1) - i0);
            PblUvStrip cs;
            pbl_u_strip(pv, dt, j, i0, nv, cs);
        });
        parallel_for_2d("phys_pbl_v", 0, ny + 1, 0, n_strips_m, KOKKOS_LAMBDA(int j, int strip) {
            const int i0 = strip * kVec;
            const int nv = (i0 + kVec <= nx) ? kVec : (nx - i0);
            PblUvStrip cs;
            pbl_v_strip(pv, dt, j, i0, nv, cs);
        });
    }
#else
    // Opt B: Split GPU physics into lean per-stage kernels + compacted active-column microphysics.
    const MpReal cu_scale_m = static_cast<MpReal>(cu_scale);
    // 1. Surface + soil + scalar PBL (no cumulus/microphysics stack arrays!)
    parallel_for_2d("phys_sfc_pbl_gpu", 0, ny, 0, nx, KOKKOS_LAMBDA(int j, int i) {
        const Real dz_soil[4] = {dz0, dz1, dz2, dz3};
        SfcPblStrip cs;
        load_strip_thermo(pv, j, i, 1, dt, cs);
        const Real u_0 = static_cast<Real>(0.5) * (pv.u0_buf(j, i) + pv.u0_buf(j, i + 1));
        const Real v_0 = static_cast<Real>(0.5) * (pv.v0_buf(j, i) + pv.v0_buf(j + 1, i));
        surface_and_soil_col(pv, dt, j, i, dz_soil, cs.p[0], cs.pi[0], cs.th[0],
                             cs.qv[0], cs.rho[0], cs.z[0], u_0, v_0, tune);
        pbl_mass_strip(pv, dt, j, i, 1, cs, tune);
    });

    // 2. Cumulus (d01 only — completely skipped on d02!)
    if (run_cu_col) {
        parallel_for_2d("phys_cu_gpu", 0, ny, 0, nx, KOKKOS_LAMBDA(int j, int i) {
            const Real dz_soil[4] = {dz0, dz1, dz2, dz3};
            CuStrip cs;
            const Real r0 = pv.rainc(j, i);
            load_strip_thermo(pv, j, i, 1, kR0, cs);
            cumulus_col(pv, dt, j, i, 0, cu_scale_m, cs);
            apply_rain_infiltration(pv, j, i, pv.rainc(j, i) - r0, dz_soil);
        });
    }

    // 3. Active-column microphysics compaction (eliminates warp divergence on clear-sky columns)
    Kokkos::deep_copy(pv.mp_count, 0);
    const int n_cols = ny * nx;
    const int nz_loc = s.nz;
    Kokkos::parallel_for("phys_mp_scan_gpu", Kokkos::RangePolicy<ExecSpace>(0, n_cols),
                         KOKKOS_LAMBDA(int idx) {
        const int j = idx / nx;
        const int i = idx % nx;
        bool act = false;
        for (int k = 0; k < nz_loc; ++k) {
            const Real qv_raw = pv.qv(k, j, i);
            if (pv.qc(k, j, i) != kR0 || pv.qr(k, j, i) != kR0 || pv.qi(k, j, i) != kR0 ||
                pv.qs(k, j, i) != kR0 || pv.qg(k, j, i) != kR0 || pv.nr(k, j, i) != kR0 ||
                pv.ni(k, j, i) != kR0 || pv.ns(k, j, i) != kR0 || pv.ng(k, j, i) != kR0 ||
                qv_raw < kR0) {
                act = true;
                break;
            }
            const Real Tk = pv.temp(k, j, i);
            if ((Tk > static_cast<Real>(275.0) && qv_raw < static_cast<Real>(1.0e-3)) ||
                (Tk > static_cast<Real>(255.0) && qv_raw < static_cast<Real>(1.0e-4)) ||
                (Tk > static_cast<Real>(235.0) && qv_raw < static_cast<Real>(1.0e-5))) {
                continue;
            }
            const Real pt = pv.pb(k, j, i) + pv.p(k, j, i);
            const Real pk = pt > static_cast<Real>(100.0) ? pt : static_cast<Real>(100.0);
            if (qv_raw >= static_cast<Real>(0.98) * qsat_from_es(pk, es_mix_fast(Tk))) {
                act = true;
                break;
            }
        }
        if (act) {
            const int pos = Kokkos::atomic_fetch_add(&pv.mp_count(0), 1);
            pv.mp_active_idx(pos) = idx;
        }
    });
    s.ws.ph_mp_count.sync_to_host();
    const int n_mp_active = s.ws.ph_mp_count(0);
    if (n_mp_active > 0) {
        Kokkos::parallel_for("phys_mp_active_gpu", Kokkos::RangePolicy<ExecSpace>(0, n_mp_active),
                             KOKKOS_LAMBDA(int a) {
            const int idx = pv.mp_active_idx(a);
            const int j = idx / nx;
            const int i = idx % nx;
            const Real dz_soil[4] = {dz0, dz1, dz2, dz3};
            MpStrip cs;
            const Real r0 = pv.rainnc(j, i);
            load_strip_thermo(pv, j, i, 1, kR0, cs);
            microphysics_col_active(pv, dt, j, i, 0, cs, tune);
            apply_rain_infiltration(pv, j, i, pv.rainnc(j, i) - r0, dz_soil);
        });
    }

    // 4. Fused PBL U/V momentum diffusion with lean PblUvStrip
    const int u_tasks = ny * (nx + 1);
    const int v_tasks = (ny + 1) * nx;
    Kokkos::parallel_for("phys_pbl_uv_gpu", Kokkos::RangePolicy<ExecSpace>(0, u_tasks + v_tasks),
                         KOKKOS_LAMBDA(int idx) {
        PblUvStrip cs;
        if (idx < u_tasks) {
            const int j = idx / (nx + 1);
            const int i = idx % (nx + 1);
            pbl_u_strip(pv, dt, j, i, 1, cs);
        } else {
            const int idx2 = idx - u_tasks;
            const int j = idx2 / nx;
            const int i = idx2 % nx;
            pbl_v_strip(pv, dt, j, i, 1, cs);
        }
    });
#endif
    parallel_for_2d("phys_sfc_diag", 0, ny, 0, nx, KOKKOS_LAMBDA(int j, int i) {
        surface_diag_col(pv, j, i, tune);
    });

    if (prof) {
        Kokkos::fence();
        prof->phys_sfc_pbl_cu_mp_s +=
            std::chrono::duration<double>(ProfClock::now() - t_phys).count();
    }
}

}  // namespace wrf
