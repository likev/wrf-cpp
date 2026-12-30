#pragma once

#include <cmath>
#include <cstdint>
#include <string>

#include "config.hpp"
#include "field.hpp"

namespace wrf {

/// Precomputed 2D bilinear interpolation descriptor for one child border strip cell.
struct NestCell {
    std::uint32_t dst_off = 0;
    std::uint32_t p00 = 0;
    std::uint32_t p01 = 0;
    std::uint32_t p10 = 0;
    std::uint32_t p11 = 0;
    Real c00 = static_cast<Real>(0.0);
    Real c01 = static_cast<Real>(0.0);
    Real c10 = static_cast<Real>(0.0);
    Real c11 = static_cast<Real>(0.0);
    Real w = static_cast<Real>(0.0);
    Real omw = static_cast<Real>(0.0);
};

/// Border-strip dry-column-mass tables for d01 lateral boundary uncoupling.
struct BorderMutBuffers {
    int W = 0;
    int ny = 0;
    int nx = 0;
    Field2D<Real> south;  // (W, nx)
    Field2D<Real> north;  // (W, nx)
    Field2D<Real> west;   // (ny, W)
    Field2D<Real> east;   // (ny, W)

    void ensure(int w_in, int ny_in, int nx_in) {
        if (W == w_in && ny == ny_in && nx == nx_in) return;
        W = w_in; ny = ny_in; nx = nx_in;
        south.resize(W, nx);
        north.resize(W, nx);
        west.resize(ny, W);
        east.resize(ny, W);
    }
};

struct NestMapBuffer {
    int ny_c = 0, nx_c = 0, ny_p = 0, nx_p = 0;
    int i_ps = 0, j_ps = 0, ratio = 0, W = 0, stag = -1;
    Field1D<NestCell> cells;
};

/// Owned per-domain workspaces (eliminates ALL thread_local / static Kokkos View caches).
struct DomainWorkspaces {
    DomainWorkspaces() = default;
    DomainWorkspaces(const DomainWorkspaces&) = delete;
    DomainWorkspaces& operator=(const DomainWorkspaces&) = delete;
    DomainWorkspaces(DomainWorkspaces&&) noexcept = default;
    DomainWorkspaces& operator=(DomainWorkspaces&&) noexcept = default;

    // Scalar advection flux workspace (dynamics.cpp)
    int sc_nz = 0, sc_ny = 0, sc_nx = 0;
    Field3D<Real> sc_fx;
    Field3D<Real> sc_fy;
    Field3D<Real> sc_fz;
    Field3D<Real> sc_scale;
    Field2D<std::uint8_t> sc_row_nz;
    Field2D<std::uint8_t> sc_row_active;

    void ensure_scalar(int nz_, int ny_, int nx_) {
        if (sc_nz == nz_ && sc_ny == ny_ && sc_nx == nx_) return;
        sc_nz = nz_; sc_ny = ny_; sc_nx = nx_;
        sc_fx.resize(nz_, ny_, nx_ + 1);
        sc_fy.resize(nz_, ny_ + 1, nx_);
        sc_fz.resize(nz_ + 1, ny_, nx_);
        sc_scale.resize(nz_, ny_, nx_);
        sc_row_nz.resize(nz_, ny_);
        sc_row_active.resize(nz_, ny_);
    }

    // Acoustic substep reference workspace (dynamics.cpp)
    int ac_nz = 0, ac_ny = 0, ac_nx = 0;
    Field3D<Real> ac_p_full_save;
    Field3D<Real> ac_alpha_t_save;
    Field3D<Real> ac_c_coef;
    Field3D<Real> ac_mt_init;
    Field3D<Real> ac_mt_save;
    Field3D<Real> ac_base_div_t;
    Field3D<Real> ac_t_rhs_base;
    Field3D<Real> ac_qt_cache;
    Field3D<Real> ac_p_old;
    Field3D<Real> ac_al_old;
    Field3D<Real> ac_alt_old;
    Field2D<Real> ac_mut_t0;
    Field2D<Real> ac_mut_a;
    Field2D<Real> ac_mut_b;
    Field2D<Real> ac_mu_new;
    Field2D<Real> ac_inv_msfu;
    Field2D<Real> ac_inv_msfv;
    Field2D<Real> ac_msft2;
    Field2D<Real> ac_w_bot_dhx;
    Field2D<Real> ac_w_bot_dhy;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
    Field1D<Real> ac_inv_dznu;
    Field3D<Real> ac_dphi_ref;
    bool ac_geom_ready = false;
#endif

    void ensure_acoustic(int nz_, int ny_, int nx_) {
        if (ac_nz == nz_ && ac_ny == ny_ && ac_nx == nx_) return;
        ac_nz = nz_; ac_ny = ny_; ac_nx = nx_;
        ac_p_full_save.resize(nz_, ny_, nx_);
        ac_alpha_t_save.resize(nz_, ny_, nx_);
        ac_c_coef.resize(nz_, ny_, nx_);
        ac_mt_init.resize(nz_, ny_, nx_);
        ac_mt_save.resize(nz_, ny_, nx_);
        ac_base_div_t.resize(nz_, ny_, nx_);
        ac_t_rhs_base.resize(nz_, ny_, nx_);
        ac_qt_cache.resize(nz_, ny_, nx_);
        ac_p_old.resize(nz_, ny_, nx_);
        ac_al_old.resize(nz_, ny_, nx_);
        ac_alt_old.resize(nz_, ny_, nx_);
        ac_mut_t0.resize(ny_, nx_);
        ac_mut_a.resize(ny_, nx_);
        ac_mut_b.resize(ny_, nx_);
        ac_mu_new.resize(ny_, nx_);
        ac_inv_msfu.resize(ny_, nx_ + 1);
        ac_inv_msfv.resize(ny_ + 1, nx_);
        ac_msft2.resize(ny_, nx_);
        ac_w_bot_dhx.resize(ny_, nx_);
        ac_w_bot_dhy.resize(ny_, nx_);
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
        ac_inv_dznu.resize(nz_);
        ac_dphi_ref.resize(nz_ + 1, ny_, nx_);
        ac_geom_ready = false;
#endif
    }

    // Physics workspace (physics.cpp)
    int ph_nz = 0, ph_ny = 0, ph_nx = 0;
    Field3D<Real> ph_km_buf;
    Field2D<Real> ph_u0_buf;
    Field2D<Real> ph_v0_buf;
    Field1D<int> ph_mp_active_idx;
    Field1D<int> ph_mp_count;
    bool ph_cu_zeroed = false;

    void ensure_physics(int nz_, int ny_, int nx_) {
        if (ph_nz == nz_ && ph_ny == ny_ && ph_nx == nx_) return;
        ph_nz = nz_; ph_ny = ny_; ph_nx = nx_;
        ph_km_buf.resize(nz_, ny_, nx_);
        ph_u0_buf.resize(ny_, nx_ + 1);
        ph_v0_buf.resize(ny_ + 1, nx_);
        ph_mp_active_idx.resize(ny_ * nx_);
        ph_mp_count.resize(1);
        ph_cu_zeroed = false;
    }

    // Cached lateral boundary & nesting workspaces (boundary.cpp)
    BorderMutBuffers bdy_mut_mass;
    BorderMutBuffers bdy_mut_u;
    BorderMutBuffers bdy_mut_v;
    NestMapBuffer nest_mass;
    NestMapBuffer nest_u;
    NestMapBuffer nest_v;
};

/// Staggered WRF-ARW domain state with preallocated RK3, acoustic, and physics buffers.
///
/// Field shapes (k, j, i) with i unit-stride:
/// - Mass/scalar 3D fields:  (nz,   ny,   nx)
/// - U-staggered 3D fields:  (nz,   ny,   nx+1)
/// - V-staggered 3D fields:  (nz,   ny+1, nx)
/// - W/PH-staggered 3D:      (nz+1, ny,   nx)
/// - Soil 3D fields:         (4,    ny,   nx)
///
/// Convention: `t` is WRF perturbation potential temperature `theta - 300.0` (K).
/// Full dry/moist potential temperature is `theta = t + 300.0`.
struct DomainState {
    // Domain metadata
    int id = 1;
    int nx = 0;
    int ny = 0;
    int nz = 0;
    int num_soil_layers = 4;
    Real dx = static_cast<Real>(9000.0);
    Real dy = static_cast<Real>(9000.0);
    Real p_top = static_cast<Real>(5000.0);
    Real cen_lat = static_cast<Real>(35.0);
    Real cen_lon = static_cast<Real>(-97.0);
    double sim_time_s = 0.0;
    std::string start_time_str = "2024-06-21_12:00:00";

    // Vertical eta coordinates (1D)
    Field1D<Real> znu;   ///< Full-level (mass) eta coordinate (nz)
    Field1D<Real> znw;   ///< Half-level (w) eta coordinate (nz+1)
    Field1D<Real> dnw;   ///< Layer delta-eta between w levels (nz), negative in WRF
    Field1D<Real> dn;    ///< Layer delta-eta between mass levels (nz)
    Field1D<Real> rdnw;  ///< 1 / dnw (nz)
    Field1D<Real> rdn;   ///< 1 / dn (nz)
    Field1D<Real> c1h;   ///< Hybrid vertical coord coeff C1 on half (mass) levels (nz); pure sigma = 1
    Field1D<Real> c2h;   ///< Hybrid vertical coord coeff C2 on half (mass) levels (nz); pure sigma = 0
    Field1D<Real> c1f;   ///< Hybrid vertical coord coeff C1 on full (w) levels (nz+1); pure sigma = 1
    Field1D<Real> c2f;   ///< Hybrid vertical coord coeff C2 on full (w) levels (nz+1); pure sigma = 0
    Field1D<Real> dzs;   ///< Soil layer thicknesses (4)

    // 2D static terrain, map scale factors, Coriolis, geolocation
    Field2D<Real> hgt;    ///< Terrain elevation (m)
    Field2D<Real> msft;   ///< Map factor on mass points
    Field2D<Real> msfu;   ///< Map factor on u points (ny, nx+1)
    Field2D<Real> msfv;   ///< Map factor on v points (ny+1, nx)
    Field2D<Real> f;      ///< Coriolis parameter f = 2*Omega*sin(lat) (1/s)
    Field2D<Real> e;      ///< Horizontal Coriolis parameter e = 2*Omega*cos(lat) (1/s)
    Field2D<Real> xlat;   ///< Latitude (deg)
    Field2D<Real> xlong;  ///< Longitude (deg)

    // 3D base-state and diagnostic fields
    Field3D<Real> pb;     ///< Base-state dry hydrostatic pressure (Pa) (nz,ny,nx)
    Field3D<Real> phb;    ///< Base-state geopotential (m^2/s^2) (nz+1,ny,nx)
    Field3D<Real> alb;    ///< Base-state inverse dry density (m^3/kg) (nz,ny,nx)
    Field3D<Real> alt;    ///< Full inverse dry density (m^3/kg) (nz,ny,nx)
    Field3D<Real> p;      ///< Perturbation pressure (Pa) (nz,ny,nx)
    Field3D<Real> al;     ///< Perturbation inverse dry density (m^3/kg) (nz,ny,nx)
    Field3D<Real> rho;    ///< Full air density (kg/m^3) (nz,ny,nx)
    Field3D<Real> z;      ///< Cell-center geometric height AGL/MSL (m) (nz,ny,nx)
    Field3D<Real> temp;   ///< Physical air temperature diagnostic (K) (nz,ny,nx)
    Field3D<Real> ww;     ///< Coupled vertical coordinate velocity (Pa/s eq.) (nz+1,ny,nx)
    Field3D<Real> eddy_k; ///< Smagorinsky eddy diffusivity/viscosity (m^2/s) (nz,ny,nx)

    // 2D column dry mass (base, perturbation, total)
    Field2D<Real> mub;    ///< Base-state dry air mass in column (Pa) (ny,nx)
    Field2D<Real> mu;     ///< Perturbation dry air mass in column (Pa) (ny,nx)
    Field2D<Real> mut;    ///< Total dry air mass = mub + mu (Pa) (ny,nx)

    // 3D prognostic fields
    Field3D<Real> u;      ///< West-east wind (m/s) (nz,ny,nx+1)
    Field3D<Real> v;      ///< South-north wind (m/s) (nz,ny+1,nx)
    Field3D<Real> w;      ///< Vertical wind (m/s) (nz+1,ny,nx)
    Field3D<Real> ph;     ///< Perturbation geopotential (m^2/s^2) (nz+1,ny,nx)
    Field3D<Real> t;      ///< Perturbation potential temperature theta - 300 (K) (nz,ny,nx)
    Field3D<Real> qv;     ///< Water vapor mixing ratio (kg/kg)
    Field3D<Real> qc;     ///< Cloud water mixing ratio (kg/kg)
    Field3D<Real> qr;     ///< Rain water mixing ratio (kg/kg)
    Field3D<Real> qi;     ///< Cloud ice mixing ratio (kg/kg)
    Field3D<Real> qs;     ///< Snow mixing ratio (kg/kg)
    Field3D<Real> qg;     ///< Graupel mixing ratio (kg/kg)
    Field3D<Real> nr;     ///< Rain number concentration (#/kg dry air)
    Field3D<Real> ni;     ///< Cloud ice number concentration (#/kg dry air)
    Field3D<Real> ns;     ///< Snow number concentration (#/kg dry air)
    Field3D<Real> ng;     ///< Graupel number concentration (#/kg dry air)

    // Preallocated RK3 saved states (*_old)
    Field3D<Real> u_old;
    Field3D<Real> v_old;
    Field3D<Real> w_old;
    Field3D<Real> ph_old;
    Field3D<Real> t_old;
    Field2D<Real> mu_old;
    Field3D<Real> qv_old;
    Field3D<Real> qc_old;
    Field3D<Real> qr_old;
    Field3D<Real> qi_old;
    Field3D<Real> qs_old;
    Field3D<Real> qg_old;
    Field3D<Real> nr_old;
    Field3D<Real> ni_old;
    Field3D<Real> ns_old;
    Field3D<Real> ng_old;

    // Preallocated tendencies (*_tend)
    Field3D<Real> u_tend;
    Field3D<Real> v_tend;
    Field3D<Real> w_tend;
    Field3D<Real> ph_tend;
    Field3D<Real> t_tend;
    Field2D<Real> mu_tend;
    Field3D<Real> qv_tend;
    Field3D<Real> qc_tend;
    Field3D<Real> qr_tend;
    Field3D<Real> qi_tend;
    Field3D<Real> qs_tend;
    Field3D<Real> qg_tend;
    Field3D<Real> nr_tend;
    Field3D<Real> ni_tend;
    Field3D<Real> ns_tend;
    Field3D<Real> ng_tend;

    // Preallocated acoustic / scratch buffers (allocation-free time stepping)
    Field3D<Real> u_save;
    Field3D<Real> v_save;
    Field3D<Real> w_save;
    Field3D<Real> ph_save;
    Field3D<Real> t_save;
    Field2D<Real> mu_save;

    Field3D<Real> scratch_s1;
    Field3D<Real> scratch_s2;
    Field3D<Real> scratch_w;
    Field3D<Real> scratch_u;
    Field3D<Real> scratch_v;
    Field3D<Real> scratch_flux_x;
    Field3D<Real> scratch_flux_y;
    Field3D<Real> scratch_flux_z;
    Field3D<Real> div3d;
    Field2D<Real> scratch_2d;

    // Surface, soil, radiation, PBL, cumulus diagnostics
    Field2D<Real> tsk;     ///< Surface skin temperature (K)
    Field3D<Real> tslb;    ///< Soil temperature (4, ny, nx) (K)
    Field3D<Real> smois;   ///< Soil volumetric moisture (4, ny, nx) (m^3/m^3)
    Field2D<Real> t2;      ///< 2-m temperature (K)
    Field2D<Real> u10;     ///< 10-m u wind (m/s)
    Field2D<Real> v10;     ///< 10-m v wind (m/s)
    Field2D<Real> psfc;    ///< Surface pressure (Pa)
    Field2D<Real> rainc;   ///< Accumulated cumulus precipitation (mm)
    Field2D<Real> rainnc;  ///< Accumulated grid-scale precipitation (mm)
    Field2D<Real> hfx;     ///< Upward sensible heat flux at surface (W/m^2)
    Field2D<Real> qfx;     ///< Upward moisture flux at surface (kg/m^2/s)
    Field2D<Real> ust;     ///< Friction velocity u* (m/s)
    Field2D<Real> pblh;    ///< PBL height (m)
    Field2D<Real> swdown;  ///< Downward shortwave flux at surface (W/m^2)
    Field2D<Real> glw;     ///< Downward longwave flux at surface (W/m^2)
    Field2D<Real> albedo;  ///< Surface albedo (0..1)
    Field2D<Real> emiss;   ///< Surface emissivity (0..1)
    Field2D<Real> z0;      ///< Roughness length (m)
    Field2D<Real> vegfra;  ///< Vegetation fraction (0..100%)
    Field2D<Real> tmn;     ///< Deep-soil temperature (K)
    Field2D<Real> canwat;  ///< Canopy intercepted water (mm / kg m^-2)
    Field2D<Real> lai;     ///< Leaf area index (m^2/m^2)

    Field3D<Real> lw_tend;      ///< Longwave radiative heating rate (K/s)
    Field3D<Real> sw_tend;      ///< Shortwave radiative heating rate (K/s)
    Field3D<Real> pbl_t_tend;   ///< PBL potential temperature tendency (K/s)
    Field3D<Real> pbl_u_tend;   ///< PBL u-wind tendency (m/s^2) (nz,ny,nx+1)
    Field3D<Real> pbl_v_tend;   ///< PBL v-wind tendency (m/s^2) (nz,ny+1,nx)
    Field3D<Real> pbl_qv_tend;  ///< PBL water vapor tendency (kg/kg/s)
    Field3D<Real> cu_t_tend;    ///< Cumulus potential temperature tendency (K/s)
    Field3D<Real> cu_qv_tend;   ///< Cumulus water vapor tendency (kg/kg/s)
    Field3D<Real> cu_qc_tend;   ///< Cumulus cloud water tendency (kg/kg/s)

    Field2D<Real> xland;        ///< Land mask (1 = land, 2 = water)
    Field2D<int> ivgtyp;        ///< Vegetation category (USGS/MODIS)
    Field2D<int> isltyp;        ///< Soil category (STATSGO)

    mutable DomainWorkspaces ws; ///< Device/host scratch workspaces (owned, no thread_local Views)

    DomainState() = default;
    DomainState(const DomainState&) = delete;
    DomainState& operator=(const DomainState&) = delete;
    DomainState(DomainState&&) noexcept = default;
    DomainState& operator=(DomainState&&) noexcept = default;

    explicit DomainState(const DomainConfig& cfg)
        : id(cfg.id),
          nx(cfg.nx),
          ny(cfg.ny),
          nz(cfg.nz),
          num_soil_layers(4),
          dx(cfg.dx),
          dy(cfg.dy),
          p_top(cfg.p_top),
          cen_lat(cfg.cen_lat),
          cen_lon(cfg.cen_lon),
          znu(nz),
          znw(nz + 1),
          dnw(nz),
          dn(nz),
          rdnw(nz),
          rdn(nz),
          c1h(nz),
          c2h(nz),
          c1f(nz + 1),
          c2f(nz + 1),
          dzs(4),
          hgt(ny, nx),
          msft(ny, nx),
          msfu(ny, nx + 1),
          msfv(ny + 1, nx),
          f(ny, nx),
          e(ny, nx),
          xlat(ny, nx),
          xlong(ny, nx),
          pb(nz, ny, nx),
          phb(nz + 1, ny, nx),
          alb(nz, ny, nx),
          alt(nz, ny, nx),
          p(nz, ny, nx),
          al(nz, ny, nx),
          rho(nz, ny, nx),
          z(nz, ny, nx),
          temp(nz, ny, nx),
          ww(nz + 1, ny, nx),
          eddy_k(nz, ny, nx),
          mub(ny, nx),
          mu(ny, nx),
          mut(ny, nx),
          u(nz, ny, nx + 1),
          v(nz, ny + 1, nx),
          w(nz + 1, ny, nx),
          ph(nz + 1, ny, nx),
          t(nz, ny, nx),
          qv(nz, ny, nx),
          qc(nz, ny, nx),
          qr(nz, ny, nx),
          qi(nz, ny, nx),
          qs(nz, ny, nx),
          qg(nz, ny, nx),
          nr(nz, ny, nx),
          ni(nz, ny, nx),
          ns(nz, ny, nx),
          ng(nz, ny, nx),
          u_old(nz, ny, nx + 1),
          v_old(nz, ny + 1, nx),
          w_old(nz + 1, ny, nx),
          ph_old(nz + 1, ny, nx),
          t_old(nz, ny, nx),
          mu_old(ny, nx),
          qv_old(nz, ny, nx),
          qc_old(nz, ny, nx),
          qr_old(nz, ny, nx),
          qi_old(nz, ny, nx),
          qs_old(nz, ny, nx),
          qg_old(nz, ny, nx),
          nr_old(nz, ny, nx),
          ni_old(nz, ny, nx),
          ns_old(nz, ny, nx),
          ng_old(nz, ny, nx),
          u_tend(nz, ny, nx + 1),
          v_tend(nz, ny + 1, nx),
          w_tend(nz + 1, ny, nx),
          ph_tend(nz + 1, ny, nx),
          t_tend(nz, ny, nx),
          mu_tend(ny, nx),
          qv_tend(nz, ny, nx),
          qc_tend(nz, ny, nx),
          qr_tend(nz, ny, nx),
          qi_tend(nz, ny, nx),
          qs_tend(nz, ny, nx),
          qg_tend(nz, ny, nx),
          nr_tend(nz, ny, nx),
          ni_tend(nz, ny, nx),
          ns_tend(nz, ny, nx),
          ng_tend(nz, ny, nx),
          u_save(nz, ny, nx + 1),
          v_save(nz, ny + 1, nx),
          w_save(nz + 1, ny, nx),
          ph_save(nz + 1, ny, nx),
          t_save(nz, ny, nx),
          mu_save(ny, nx),
          scratch_s1(nz, ny, nx),
          scratch_s2(nz, ny, nx),
          scratch_w(nz + 1, ny, nx),
          scratch_u(nz, ny, nx + 1),
          scratch_v(nz, ny + 1, nx),
          scratch_flux_x(nz, ny, nx + 1),
          scratch_flux_y(nz, ny + 1, nx),
          scratch_flux_z(nz + 1, ny, nx),
          div3d(nz, ny, nx),
          scratch_2d(ny, nx),
          tsk(ny, nx),
          tslb(4, ny, nx),
          smois(4, ny, nx),
          t2(ny, nx),
          u10(ny, nx),
          v10(ny, nx),
          psfc(ny, nx),
          rainc(ny, nx),
          rainnc(ny, nx),
          hfx(ny, nx),
          qfx(ny, nx),
          ust(ny, nx),
          pblh(ny, nx),
          swdown(ny, nx),
          glw(ny, nx),
          albedo(ny, nx),
          emiss(ny, nx),
          z0(ny, nx),
          vegfra(ny, nx),
          tmn(ny, nx),
          canwat(ny, nx),
          lai(ny, nx),
          lw_tend(nz, ny, nx),
          sw_tend(nz, ny, nx),
          pbl_t_tend(nz, ny, nx),
          pbl_u_tend(nz, ny, nx + 1),
          pbl_v_tend(nz, ny + 1, nx),
          pbl_qv_tend(nz, ny, nx),
          cu_t_tend(nz, ny, nx),
          cu_qv_tend(nz, ny, nx),
          cu_qc_tend(nz, ny, nx),
          xland(ny, nx),
          ivgtyp(ny, nx),
          isltyp(ny, nx) {
        c1h.fill(static_cast<Real>(1.0));
        c2h.fill(static_cast<Real>(0.0));
        c1f.fill(static_cast<Real>(1.0));
        c2f.fill(static_cast<Real>(0.0));
        msft.fill(static_cast<Real>(1.0));
        msfu.fill(static_cast<Real>(1.0));
        msfv.fill(static_cast<Real>(1.0));
        xland.fill(static_cast<Real>(1.0));
        ivgtyp.fill(10);  // Grasslands
        isltyp.fill(6);   // Loam
        albedo.fill(static_cast<Real>(0.20));
        emiss.fill(static_cast<Real>(0.95));
        z0.fill(static_cast<Real>(0.10));
        vegfra.fill(static_cast<Real>(50.0));
        tmn.fill(static_cast<Real>(292.0));
        canwat.zero();
        lai.fill(static_cast<Real>(2.0));
        dzs(0) = static_cast<Real>(0.1);
        dzs(1) = static_cast<Real>(0.3);
        dzs(2) = static_cast<Real>(0.6);
        dzs(3) = static_cast<Real>(1.0);
    }

    /// Initialize a hydrostatically balanced US Standard Atmosphere with optional warm bubble.
    void init_synthetic_standard_atmosphere(bool add_warm_bubble = false) {
        constexpr double g = 9.81;
        constexpr double Rd = 287.05;
        constexpr double Cp = 1004.5;
        constexpr double p0 = 100000.0;
        constexpr double kappa = Rd / Cp;
        constexpr double t_base_offset = 300.0;
        constexpr double ps_ref = 101325.0;
        constexpr double ts_ref = 296.0;
        constexpr double lapse = 0.0065;  // K/m in troposphere
        constexpr double z_trop = 11000.0;
        constexpr double t_trop = ts_ref - lapse * z_trop;
        constexpr double omega = 7.292115e-5;
        constexpr double deg2rad = 3.14159265358979323846 / 180.0;

        // Stretched eta levels (higher resolution in boundary layer)
        for (int k = 0; k <= nz; ++k) {
            const double frac = static_cast<double>(k) / static_cast<double>(nz);
            // Smooth stretching: znw=1 at surface, znw=0 at top
            const double s = 1.0 - frac;
            znw(k) = static_cast<Real>(s * s * (0.4 + 0.6 * s));
        }
        znw(0) = static_cast<Real>(1.0);
        znw(nz) = static_cast<Real>(0.0);

        for (int k = 0; k < nz; ++k) {
            dnw(k) = znw(k + 1) - znw(k);  // Negative, matching WRF-ARW
            rdnw(k) = static_cast<Real>(1.0) / dnw(k);
            znu(k) = static_cast<Real>(0.5) * (znw(k) + znw(k + 1));
        }
        for (int k = 0; k < nz; ++k) {
            if (k == 0) {
                dn(k) = dnw(k);
            } else {
                dn(k) = znu(k) - znu(k - 1);
            }
            rdn(k) = static_cast<Real>(1.0) / dn(k);
        }

        const double mub_val = ps_ref - static_cast<double>(p_top);
        const double lat_rad = static_cast<double>(cen_lat) * deg2rad;
        const Real f_val = static_cast<Real>(2.0 * omega * std::sin(lat_rad));
        const Real e_val = static_cast<Real>(2.0 * omega * std::cos(lat_rad));

        hgt.zero();
        c1h.fill(static_cast<Real>(1.0));
        c2h.fill(static_cast<Real>(0.0));
        c1f.fill(static_cast<Real>(1.0));
        c2f.fill(static_cast<Real>(0.0));
        msft.fill(static_cast<Real>(1.0));
        msfu.fill(static_cast<Real>(1.0));
        msfv.fill(static_cast<Real>(1.0));
        f.fill(f_val);
        e.fill(e_val);
        mub.fill(static_cast<Real>(mub_val));
        mu.zero();
        mut.fill(static_cast<Real>(mub_val));
        psfc.fill(static_cast<Real>(ps_ref));

        const double p_trop = ps_ref * std::pow(t_trop / ts_ref, g / (Rd * lapse));
        auto temp_from_p = [&](double pres) {
            if (pres >= p_trop) {
                return ts_ref * std::pow(pres / ps_ref, Rd * lapse / g);
            }
            return t_trop;
        };

        for (int j = 0; j < ny; ++j) {
            const double dy_km = (j - 0.5 * (ny - 1)) * static_cast<double>(dy) / 1000.0;
            const double lat = static_cast<double>(cen_lat) + dy_km / 111.195;
            const double cos_lat = std::max(0.1, std::cos(lat * deg2rad));
            for (int i = 0; i < nx; ++i) {
                const double dx_km = (i - 0.5 * (nx - 1)) * static_cast<double>(dx) / 1000.0;
                xlat(j, i) = static_cast<Real>(lat);
                xlong(j, i) = static_cast<Real>(static_cast<double>(cen_lon) + dx_km / (111.195 * cos_lat));

                // Integrate base-state geopotential hydrostatically from surface
                phb(0, j, i) = static_cast<Real>(0.0);
                for (int k = 0; k < nz; ++k) {
                    const double pb_k = static_cast<double>(znu(k)) * mub_val + static_cast<double>(p_top);
                    const double tk = temp_from_p(pb_k);
                    const double theta_k = tk * std::pow(p0 / pb_k, kappa);
                    const double alb_k = Rd * tk / pb_k;
                    const double dphb = -mub_val * alb_k * static_cast<double>(dnw(k));

                    pb(k, j, i) = static_cast<Real>(pb_k);
                    alb(k, j, i) = static_cast<Real>(alb_k);
                    alt(k, j, i) = static_cast<Real>(alb_k);
                    al(k, j, i) = static_cast<Real>(0.0);
                    p(k, j, i) = static_cast<Real>(0.0);
                    rho(k, j, i) = static_cast<Real>(1.0 / alb_k);
                    temp(k, j, i) = static_cast<Real>(tk);
                    t(k, j, i) = static_cast<Real>(theta_k - t_base_offset);
                    phb(k + 1, j, i) = static_cast<Real>(static_cast<double>(phb(k, j, i)) + dphb);
                    ph(k, j, i) = static_cast<Real>(0.0);
                    const double zk = 0.5 * (static_cast<double>(phb(k, j, i)) +
                                             static_cast<double>(phb(k + 1, j, i))) / g;
                    z(k, j, i) = static_cast<Real>(zk);

                    // Low-level moisture profile favoring modest convective instability
                    const double qv_sfc = 0.014;
                    const double qv_val = qv_sfc * std::exp(-zk / 2500.0);
                    qv(k, j, i) = static_cast<Real>(qv_val);
                }
                ph(nz, j, i) = static_cast<Real>(0.0);

                // Surface / soil initialization
                tsk(j, i) = static_cast<Real>(ts_ref + 2.0);
                t2(j, i) = static_cast<Real>(ts_ref);
                tslb(0, j, i) = static_cast<Real>(ts_ref + 1.0);
                tslb(1, j, i) = static_cast<Real>(ts_ref - 1.0);
                tslb(2, j, i) = static_cast<Real>(ts_ref - 3.0);
                tslb(3, j, i) = static_cast<Real>(ts_ref - 5.0);
                smois(0, j, i) = static_cast<Real>(0.28);
                smois(1, j, i) = static_cast<Real>(0.30);
                smois(2, j, i) = static_cast<Real>(0.32);
                smois(3, j, i) = static_cast<Real>(0.34);
                ust(j, i) = static_cast<Real>(0.25);
                pblh(j, i) = static_cast<Real>(800.0);
                vegfra(j, i) = static_cast<Real>(55.0);
                tmn(j, i) = static_cast<Real>(ts_ref - 5.0);
                canwat(j, i) = static_cast<Real>(0.0);
                lai(j, i) = static_cast<Real>(2.0);
            }
        }

        // Gentle westerly shear profile for realism
        for (int k = 0; k < nz; ++k) {
            const double z_approx = 0.5 * (static_cast<double>(phb(k, ny / 2, nx / 2)) +
                                           static_cast<double>(phb(k + 1, ny / 2, nx / 2))) / g;
            const Real u_prof = static_cast<Real>(4.0 + 12.0 * std::min(1.0, z_approx / 10000.0));
            for (int j = 0; j < ny; ++j) {
                for (int i = 0; i <= nx; ++i) {
                    u(k, j, i) = u_prof;
                }
            }
        }
        v.zero();
        w.zero();
        ww.zero();
        qc.zero();
        qr.zero();
        qi.zero();
        qs.zero();
        qg.zero();
        nr.zero();
        ni.zero();
        ns.zero();
        ng.zero();
        nr_old.zero();
        ni_old.zero();
        ns_old.zero();
        ng_old.zero();
        nr_tend.zero();
        ni_tend.zero();
        ns_tend.zero();
        ng_tend.zero();
        rainc.zero();
        rainnc.zero();
        hfx.zero();
        qfx.zero();
        swdown.zero();
        glw.zero();
        lw_tend.zero();
        sw_tend.zero();
        pbl_t_tend.zero();
        pbl_u_tend.zero();
        pbl_v_tend.zero();
        pbl_qv_tend.zero();
        cu_t_tend.zero();
        cu_qv_tend.zero();
        cu_qc_tend.zero();
        eddy_k.zero();

        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                u10(j, i) = static_cast<Real>(0.5) * (u(0, j, i) + u(0, j, i + 1));
                v10(j, i) = static_cast<Real>(0.5) * (v(0, j, i) + v(0, j + 1, i));
            }
        }

        if (add_warm_bubble) {
            const double cx = 0.5 * (nx - 1) * static_cast<double>(dx);
            const double cy = 0.5 * (ny - 1) * static_cast<double>(dy);
            const double cz = 2000.0;
            const double rx = 18000.0;
            const double ry = 18000.0;
            const double rz = 1500.0;
            const double dtheta_max = 3.0;
            for (int k = 0; k < nz; ++k) {
                for (int j = 0; j < ny; ++j) {
                    const double y_m = j * static_cast<double>(dy) - cy;
                    for (int i = 0; i < nx; ++i) {
                        const double x_m = i * static_cast<double>(dx) - cx;
                        const double z_m = static_cast<double>(z(k, j, i)) - cz;
                        const double r2 = (x_m * x_m) / (rx * rx) +
                                          (y_m * y_m) / (ry * ry) +
                                          (z_m * z_m) / (rz * rz);
                        if (r2 < 1.0) {
                            const double c = std::cos(0.5 * 3.14159265358979323846 * std::sqrt(r2));
                            t(k, j, i) = static_cast<Real>(static_cast<double>(t(k, j, i)) +
                                                           dtheta_max * c * c);
                        }
                    }
                }
            }
        }
        sync_all_to_device();
    }

    /// Synchronize all host-loaded fields to the active Kokkos device (no-op on CPU).
    void sync_all_to_device() {
        if constexpr (kIsHostExec) return;
        znu.sync_to_device(); znw.sync_to_device(); dnw.sync_to_device(); dn.sync_to_device();
        rdnw.sync_to_device(); rdn.sync_to_device();
        c1h.sync_to_device(); c2h.sync_to_device(); c1f.sync_to_device(); c2f.sync_to_device();
        dzs.sync_to_device();
        hgt.sync_to_device(); msft.sync_to_device(); msfu.sync_to_device(); msfv.sync_to_device();
        f.sync_to_device(); e.sync_to_device(); xlat.sync_to_device(); xlong.sync_to_device();
        pb.sync_to_device(); phb.sync_to_device(); alb.sync_to_device(); alt.sync_to_device();
        p.sync_to_device(); al.sync_to_device(); rho.sync_to_device(); z.sync_to_device();
        temp.sync_to_device(); ww.sync_to_device(); eddy_k.sync_to_device();
        mub.sync_to_device(); mu.sync_to_device(); mut.sync_to_device();
        u.sync_to_device(); v.sync_to_device(); w.sync_to_device(); ph.sync_to_device();
        t.sync_to_device();
        qv.sync_to_device(); qc.sync_to_device(); qr.sync_to_device();
        qi.sync_to_device(); qs.sync_to_device(); qg.sync_to_device();
        nr.sync_to_device(); ni.sync_to_device(); ns.sync_to_device(); ng.sync_to_device();
        tsk.sync_to_device(); tslb.sync_to_device(); smois.sync_to_device();
        t2.sync_to_device(); u10.sync_to_device(); v10.sync_to_device();
        psfc.sync_to_device(); rainc.sync_to_device(); rainnc.sync_to_device();
        hfx.sync_to_device(); qfx.sync_to_device(); ust.sync_to_device(); pblh.sync_to_device();
        swdown.sync_to_device(); glw.sync_to_device(); albedo.sync_to_device();
        emiss.sync_to_device(); z0.sync_to_device(); vegfra.sync_to_device();
        tmn.sync_to_device(); canwat.sync_to_device(); lai.sync_to_device();
        lw_tend.sync_to_device(); sw_tend.sync_to_device();
        pbl_t_tend.sync_to_device(); pbl_u_tend.sync_to_device();
        pbl_v_tend.sync_to_device(); pbl_qv_tend.sync_to_device();
        cu_t_tend.sync_to_device(); cu_qv_tend.sync_to_device(); cu_qc_tend.sync_to_device();
        xland.sync_to_device(); ivgtyp.sync_to_device(); isltyp.sync_to_device();
    }

    /// Synchronize history/diagnostic fields from Kokkos device to host (no-op on CPU).
    void sync_outputs_to_host() {
        if constexpr (kIsHostExec) return;
        u.sync_to_host(); v.sync_to_host(); w.sync_to_host();
        ph.sync_to_host(); phb.sync_to_host();
        t.sync_to_host(); p.sync_to_host(); pb.sync_to_host();
        qv.sync_to_host(); qc.sync_to_host(); qr.sync_to_host();
        qi.sync_to_host(); qs.sync_to_host(); qg.sync_to_host();
        mu.sync_to_host(); mub.sync_to_host();
        t2.sync_to_host(); u10.sync_to_host(); v10.sync_to_host();
        psfc.sync_to_host(); rainc.sync_to_host(); rainnc.sync_to_host();
        swdown.sync_to_host(); glw.sync_to_host();
        hfx.sync_to_host(); qfx.sync_to_host(); tsk.sync_to_host(); pblh.sync_to_host();
    }

    /// Synchronize all state fields from Kokkos device to host (no-op on CPU).
    void sync_all_to_host() {
        if constexpr (kIsHostExec) return;
        znu.sync_to_host(); znw.sync_to_host(); dnw.sync_to_host(); dn.sync_to_host();
        rdnw.sync_to_host(); rdn.sync_to_host();
        c1h.sync_to_host(); c2h.sync_to_host(); c1f.sync_to_host(); c2f.sync_to_host();
        dzs.sync_to_host();
        hgt.sync_to_host(); msft.sync_to_host(); msfu.sync_to_host(); msfv.sync_to_host();
        f.sync_to_host(); e.sync_to_host(); xlat.sync_to_host(); xlong.sync_to_host();
        pb.sync_to_host(); phb.sync_to_host(); alb.sync_to_host(); alt.sync_to_host();
        p.sync_to_host(); al.sync_to_host(); rho.sync_to_host(); z.sync_to_host();
        temp.sync_to_host(); ww.sync_to_host(); eddy_k.sync_to_host();
        mub.sync_to_host(); mu.sync_to_host(); mut.sync_to_host();
        u.sync_to_host(); v.sync_to_host(); w.sync_to_host(); ph.sync_to_host();
        t.sync_to_host();
        qv.sync_to_host(); qc.sync_to_host(); qr.sync_to_host();
        qi.sync_to_host(); qs.sync_to_host(); qg.sync_to_host();
        nr.sync_to_host(); ni.sync_to_host(); ns.sync_to_host(); ng.sync_to_host();
        tsk.sync_to_host(); tslb.sync_to_host(); smois.sync_to_host();
        t2.sync_to_host(); u10.sync_to_host(); v10.sync_to_host();
        psfc.sync_to_host(); rainc.sync_to_host(); rainnc.sync_to_host();
        hfx.sync_to_host(); qfx.sync_to_host(); ust.sync_to_host(); pblh.sync_to_host();
        swdown.sync_to_host(); glw.sync_to_host(); albedo.sync_to_host();
        emiss.sync_to_host(); z0.sync_to_host(); vegfra.sync_to_host();
        tmn.sync_to_host(); canwat.sync_to_host(); lai.sync_to_host();
        lw_tend.sync_to_host(); sw_tend.sync_to_host();
        pbl_t_tend.sync_to_host(); pbl_u_tend.sync_to_host();
        pbl_v_tend.sync_to_host(); pbl_qv_tend.sync_to_host();
        cu_t_tend.sync_to_host(); cu_qv_tend.sync_to_host(); cu_qc_tend.sync_to_host();
        xland.sync_to_host(); ivgtyp.sync_to_host(); isltyp.sync_to_host();
    }
};

}  // namespace wrf
