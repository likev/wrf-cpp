#pragma once

#include <cstdint>
#include <string>

#include "field.hpp"

namespace wrf {

/// Optional per-kernel wall-time profile accumulators (seconds, zero overhead when unused).
struct StepProfile {
    double dyn_init_s = 0.0;
    double dyn_mom_cor_s = 0.0;
    double dyn_smag_s = 0.0;
    double dyn_acoustic_s = 0.0;
    double dyn_scalar_adv_s = 0.0;
    double dyn_ray_bdy_eos_s = 0.0;
    double phys_rad_s = 0.0;
    double phys_sfc_pbl_cu_mp_s = 0.0;
    double check_finite_s = 0.0;
    double io_s = 0.0;
};

/// Optional physics-tuning knobs (defaults match promoted v6.3 exp04).
struct PhysicsTuning {
    bool pbl_cloud_cap = false;
    Real pblh_max = static_cast<Real>(4500.0);
    Real km_max = static_cast<Real>(200.0);
    Real kh_max = static_cast<Real>(450.0);
    Real kbg_free = static_cast<Real>(0.5);
    Real fm_max = static_cast<Real>(1.2);
    Real z0_scale = static_cast<Real>(0.5);
    Real smcdry = static_cast<Real>(0.02);
    Real rcmin_scale = static_cast<Real>(0.8);
    Real phiu_scale = static_cast<Real>(0.65);
    Real evap_scale = static_cast<Real>(1.0);
    Real mp_nc = static_cast<Real>(1.0e8);
    Real cu_d02_scale = static_cast<Real>(0.0);
};

/// Per-domain configuration matching Fortran WRF v4.8.1 300x300 km convective setup.
struct DomainConfig {
    int id = 1;                    ///< Domain index (1 = outer d01, 2 = nested d02)
    int parent_id = 0;             ///< Parent domain index (0 for d01)

    // Staggered WRF grid point counts (mass cells are e_* - 1)
    int e_we = 100;
    int e_sn = 100;
    int e_vert = 45;

    // Unstaggered mass-cell dimensions
    int nx = 99;
    int ny = 99;
    int nz = 44;

    // Horizontal spacing (m) and main RK3 timestep (s)
    Real dx = static_cast<Real>(9000.0);
    Real dy = static_cast<Real>(9000.0);
    Real dt = static_cast<Real>(36.0);

    // Nesting geometry (1-based WRF convention)
    int i_parent_start = 1;
    int j_parent_start = 1;
    int parent_grid_ratio = 1;
    int parent_time_step_ratio = 1;

    // Physics scheme IDs (WRF namelist.input convention)
    int mp_physics = 8;            ///< Thompson aerosol-aware / bulk 2-moment
    int ra_lw_physics = 4;         ///< RRTMG longwave
    int ra_sw_physics = 4;         ///< RRTMG shortwave
    int sf_surface_physics = 2;    ///< Noah LSM (4 soil layers)
    int bl_pbl_physics = 5;        ///< MYNN2.5
    int cu_physics = 3;            ///< Grell-Freitas (d01=3, d02=0 explicit)
    Real radt_min = static_cast<Real>(9.0);  ///< Radiation call interval (min)

    // Vertical top, damping, and acoustic integration
    Real p_top = static_cast<Real>(5000.0);  ///< Model top pressure (Pa)
    Real zdamp = static_cast<Real>(5000.0);  ///< Rayleigh damping layer depth (m)
    Real dampcoef = static_cast<Real>(0.2);  ///< Rayleigh damping coefficient (1/s scale)
    bool w_damping = true;                   ///< Enable vertical velocity damping (w_damping=1)
    int acoustic_substeps = 6;               ///< Klemp-Wilhelmson substeps per RK3 stage

    // Lateral boundary relaxation & input update interval
    int spec_bdy_width = 5;                  ///< Boundary zone width (grid cells)
    Real interval_seconds = static_cast<Real>(10800.0);  ///< wrfbdy update interval (s)

    // Numerical stabilization coefficients
    Real epssm = static_cast<Real>(0.1);     ///< Acoustic time off-centering
    Real emdiv = static_cast<Real>(0.1);     ///< 3D divergence damping coefficient
    Real c_s = static_cast<Real>(0.25);      ///< Smagorinsky constant

    // Output control
    Real history_interval_min = static_cast<Real>(60.0);
    int frames_per_outfile = 24;

    // Domain geolocation & calendar defaults
    int julian_day = 172;                    ///< Summer solstice (June 21)
    Real start_hour_utc = static_cast<Real>(12.0);
    Real cen_lat = static_cast<Real>(35.0);
    Real cen_lon = static_cast<Real>(-97.0);

    // Optional two-way feedback (off by default: one-way nesting)
    bool feedback = false;

    // Optional physics-tuning overrides (v6.2 defaults)
    PhysicsTuning tuning{};
};

/// Default outer domain d01: 9 km, 99x99x44 mass cells, dt = 36 s.
inline DomainConfig make_d01_config() {
    DomainConfig c;
    c.id = 1;
    c.parent_id = 0;
    c.e_we = 100;
    c.e_sn = 100;
    c.e_vert = 45;
    c.nx = 99;
    c.ny = 99;
    c.nz = 44;
    c.dx = static_cast<Real>(9000.0);
    c.dy = static_cast<Real>(9000.0);
    c.dt = static_cast<Real>(36.0);
    c.i_parent_start = 1;
    c.j_parent_start = 1;
    c.parent_grid_ratio = 1;
    c.parent_time_step_ratio = 1;
    c.cu_physics = 3;
    c.mp_physics = 8;
    c.bl_pbl_physics = 5;
    c.sf_surface_physics = 2;
    c.ra_lw_physics = 4;
    c.ra_sw_physics = 4;
    c.radt_min = static_cast<Real>(9.0);
    c.p_top = static_cast<Real>(5000.0);
    c.zdamp = static_cast<Real>(5000.0);
    c.dampcoef = static_cast<Real>(0.2);
    c.w_damping = true;
    c.acoustic_substeps = 6;
    c.spec_bdy_width = 5;
    c.interval_seconds = static_cast<Real>(10800.0);
    c.history_interval_min = static_cast<Real>(60.0);
    c.frames_per_outfile = 24;
    return c;
}

/// Default nested domain d02: 3 km, 102x102x44 mass cells, dt = 12 s (300x300 km).
inline DomainConfig make_d02_config() {
    DomainConfig c;
    c.id = 2;
    c.parent_id = 1;
    c.e_we = 103;
    c.e_sn = 103;
    c.e_vert = 45;
    c.nx = 102;
    c.ny = 102;
    c.nz = 44;
    c.dx = static_cast<Real>(3000.0);
    c.dy = static_cast<Real>(3000.0);
    c.dt = static_cast<Real>(12.0);
    c.i_parent_start = 34;
    c.j_parent_start = 34;
    c.parent_grid_ratio = 3;
    c.parent_time_step_ratio = 3;
    c.cu_physics = 0;  // Convection-permitting (explicit)
    c.mp_physics = 8;
    c.bl_pbl_physics = 5;
    c.sf_surface_physics = 2;
    c.ra_lw_physics = 4;
    c.ra_sw_physics = 4;
    c.radt_min = static_cast<Real>(9.0);
    c.p_top = static_cast<Real>(5000.0);
    c.zdamp = static_cast<Real>(5000.0);
    c.dampcoef = static_cast<Real>(0.2);
    c.w_damping = true;
    c.acoustic_substeps = 6;
    c.spec_bdy_width = 5;
    c.interval_seconds = static_cast<Real>(10800.0);
    c.c_s = static_cast<Real>(0.12);
    c.history_interval_min = static_cast<Real>(15.0);
    c.frames_per_outfile = 4;
    return c;
}

/// Top-level runtime options parsed from CLI flags.
struct RunConfig {
    DomainConfig d01 = make_d01_config();
    DomainConfig d02 = make_d02_config();
    std::string input_dir = ".";
    std::string output_dir = ".";
    double hours = 1.0;
    int threads = 0;         ///< 0 = OpenMP default
    bool synthetic = false;  ///< Initialize standard atmosphere instead of reading wrfinput/wrfbdy
    bool no_io = false;      ///< Disable wrfout NetCDF output
    bool profile = false;    ///< Collect and print per-kernel StepProfile breakdown
    int check_every = 10;    ///< Finiteness check interval in steps (always checks step 0, history & final)
    std::string start_time_str = "2024-06-21_12:00:00";
};

}  // namespace wrf
