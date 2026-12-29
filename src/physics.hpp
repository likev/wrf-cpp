#pragma once

#include "config.hpp"
#include "state.hpp"

namespace wrf {

/// Bulk warm+ice cloud microphysics (Thompson-inspired 6-species: qv, qc, qr, qi, qs, qg).
/// Updates hydrometeors, perturbation potential temperature `s.t`, and `s.rainnc` (mm).
void step_microphysics(DomainState& s, Real dt);

/// Two-stream longwave/shortwave radiative transfer (RRTMG-inspired).
/// Updates `s.swdown`, `s.glw`, `s.sw_tend`, and `s.lw_tend`.
void step_radiation(DomainState& s, Real dt_rad, double sim_time_s, int julian_day);

/// 4-layer Noah-inspired land surface & soil heat/moisture diffusion model.
/// Updates `s.tsk`, `s.tslb`, `s.smois`, `s.hfx`, `s.qfx`, `s.ust`.
void step_surface_and_soil(DomainState& s, Real dt);

/// MYNN2.5-inspired local/TKE vertical boundary-layer mixing scheme.
/// Updates `s.pblh`, `s.pbl_t_tend`, `s.pbl_u_tend`, `s.pbl_v_tend`, `s.pbl_qv_tend`.
void step_pbl(DomainState& s, Real dt);

/// Grell-Freitas-inspired deep/shallow mass-flux cumulus parameterization (active when cu_physics > 0).
/// Updates `s.cu_t_tend`, `s.cu_qv_tend`, `s.cu_qc_tend`, and `s.rainc` (mm).
void step_cumulus(DomainState& s, Real dt);

/// Diagnose near-surface fields `s.t2`, `s.u10`, `s.v10`, and `s.psfc`.
void update_surface_diagnostics(DomainState& s);

/// Top-level column physics driver called once per domain main timestep `dt`.
void step_physics(
    DomainState& s,
    Real dt,
    double sim_time_s,
    bool do_radiation,
    const DomainConfig& cfg);

}  // namespace wrf
