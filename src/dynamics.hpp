#pragma once

#include "config.hpp"
#include "field.hpp"
#include "state.hpp"

namespace wrf {

struct BoundaryData;

/// Fundamental physical constants used across dynamics and physics (SI units).
namespace phys_const {
inline constexpr Real g = static_cast<Real>(9.81);
inline constexpr Real Rd = static_cast<Real>(287.05);
inline constexpr Real Rv = static_cast<Real>(461.5);
inline constexpr Real Cp = static_cast<Real>(1004.5);
inline constexpr Real Cv = static_cast<Real>(717.5);
inline constexpr Real gamma = Cp / Cv;
inline constexpr Real kappa = Rd / Cp;
inline constexpr Real p0 = static_cast<Real>(100000.0);
inline constexpr Real Lv = static_cast<Real>(2.5e6);
inline constexpr Real Lf = static_cast<Real>(3.34e5);
inline constexpr Real Ls = static_cast<Real>(2.834e6);
inline constexpr Real T0 = static_cast<Real>(273.15);
inline constexpr Real rho_w = static_cast<Real>(1000.0);
inline constexpr Real t_base_offset = static_cast<Real>(300.0);
inline constexpr Real omega = static_cast<Real>(7.292115e-5);
inline constexpr Real ep_1 = Rv / Rd - static_cast<Real>(1.0);
inline constexpr Real ep_2 = Rd / Rv;
}  // namespace phys_const

/// Advance a single scalar field by 5th-order horizontal / 3rd-order vertical WENO/upwind
/// flux-form advection over substep `dt_rk` from `phi_old` into `phi` (positive-definite option).
void advect_scalar_rk3_step(
    const DomainState& s,
    const Field3D<Real>& phi_old,
    const Field3D<Real>& phi_adv,
    Field3D<Real>& phi_out,
    Real dt_rk,
    bool positive_definite = false);

/// Compute advective tendencies for staggered momentum (u, v, w) and perturbation theta/ph
/// into `s.u_tend`, `s.v_tend`, `s.w_tend`, `s.t_tend`, `s.ph_tend`.
void advect_momentum_tendencies(DomainState& s);

/// Update hydrostatic diagnostics (`mut`, `z`, `ww`, dry-column diagnostics) from current state.
void compute_hydrostatic_diagnostics(DomainState& s);

/// Compute full inverse density (`alt`, `al`), perturbation pressure (`p`), air density (`rho`),
/// and physical temperature (`temp`) from equation of state and geopotential.
void compute_pressure_and_density(DomainState& s);

/// Klemp-Wilhelmson split-explicit acoustic substep loop advancing (u, v, w, ph, t, mu)
/// over RK3 stage timestep `dt_rk` with `ns` acoustic substeps.
void acoustic_substep_klemp_wilhelmson(
    DomainState& s,
    Real dt_rk,
    int ns,
    const DomainConfig& cfg);

/// Accumulate horizontal Coriolis acceleration tendencies into `s.u_tend`, `s.v_tend`, `s.w_tend`.
void apply_coriolis(DomainState& s);

/// Compute Smagorinsky eddy diffusivity/viscosity `s.eddy_k` and add subgrid mixing tendencies.
void apply_smagorinsky_diffusion(DomainState& s, const DomainConfig& cfg);

/// Apply upper-level Rayleigh gravity-wave damping to `w` within `cfg.zdamp` of model top.
void apply_rayleigh_damping(DomainState& s, Real dt, const DomainConfig& cfg);

/// Apply WRF-style vertical velocity damping (`w_damping=1`) when CFL_w approaches stability limit.
void apply_w_damping(DomainState& s, Real dt, const DomainConfig& cfg);

/// Top-level 3-stage Wicker-Skamarock RK3 dynamical core step with acoustic substeps,
/// scalar advection, diffusion, damping, and lateral/nested boundary enforcement.
void rk3_dynamics_step(
    DomainState& s,
    Real dt,
    int ns,
    const DomainConfig& cfg,
    double sim_time_s,
    const BoundaryData* bdy_d01 = nullptr,
    const DomainState* parent_d01 = nullptr,
    StepProfile* prof = nullptr);

}  // namespace wrf
