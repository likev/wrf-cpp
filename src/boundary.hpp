#pragma once

#include <string>

#include "config.hpp"
#include "field.hpp"
#include "state.hpp"

namespace wrf {

/// Lateral boundary edge slab for a 3D prognostic field (matches WRF `wrfbdy_d01` layout).
/// Each edge holds boundary value (`bxs/bxe/bys/bye`) and time tendency (`btxs/btxe/btys/btye`).
/// Shapes:
/// - West/East slabs (`bxs`, `bxe`):  (bdy_width, nz, ny_edge)
/// - South/North slabs (`bys`, `bye`): (bdy_width, nz, nx_edge)
struct LateralSlab3D {
    Field3D<Real> bxs, bxe, bys, bye;
    Field3D<Real> btxs, btxe, btys, btye;

    void allocate(int bdy_width, int nz, int ny_edge, int nx_edge) {
        bxs.resize(bdy_width, nz, ny_edge);
        bxe.resize(bdy_width, nz, ny_edge);
        bys.resize(bdy_width, nz, nx_edge);
        bye.resize(bdy_width, nz, nx_edge);
        btxs.resize(bdy_width, nz, ny_edge);
        btxe.resize(bdy_width, nz, ny_edge);
        btys.resize(bdy_width, nz, nx_edge);
        btye.resize(bdy_width, nz, nx_edge);
    }

    bool allocated() const noexcept { return !bxs.empty(); }

    void sync_to_device() {
        if constexpr (kIsHostExec) return;
        bxs.sync_to_device(); bxe.sync_to_device();
        bys.sync_to_device(); bye.sync_to_device();
        btxs.sync_to_device(); btxe.sync_to_device();
        btys.sync_to_device(); btye.sync_to_device();
    }
};

/// Lateral boundary edge slab for a 2D field (`MU`).
/// Shapes:
/// - West/East slabs (`bxs`, `bxe`):  (bdy_width, ny_edge)
/// - South/North slabs (`bys`, `bye`): (bdy_width, nx_edge)
struct LateralSlab2D {
    Field2D<Real> bxs, bxe, bys, bye;
    Field2D<Real> btxs, btxe, btys, btye;

    void allocate(int bdy_width, int ny_edge, int nx_edge) {
        bxs.resize(bdy_width, ny_edge);
        bxe.resize(bdy_width, ny_edge);
        bys.resize(bdy_width, nx_edge);
        bye.resize(bdy_width, nx_edge);
        btxs.resize(bdy_width, ny_edge);
        btxe.resize(bdy_width, ny_edge);
        btys.resize(bdy_width, nx_edge);
        btye.resize(bdy_width, nx_edge);
    }

    bool allocated() const noexcept { return !bxs.empty(); }

    void sync_to_device() {
        if constexpr (kIsHostExec) return;
        bxs.sync_to_device(); bxe.sync_to_device();
        bys.sync_to_device(); bye.sync_to_device();
        btxs.sync_to_device(); btxe.sync_to_device();
        btys.sync_to_device(); btye.sync_to_device();
    }
};

/// Outer-domain lateral boundary state read from `wrfbdy_d01`.
struct BoundaryData {
    int spec_bdy_width = 5;
    int nz = 0;
    int ny = 0;
    int nx = 0;
    int num_times = 0;
    int current_slice = 0;
    double interval_seconds = 10800.0;
    double slice_start_time_s = 0.0;
    bool loaded = false;

    LateralSlab3D u;       ///< U edge slabs (ny, nx+1)
    LateralSlab3D v;       ///< V edge slabs (ny+1, nx)
    LateralSlab3D w;       ///< W edge slabs (nz+1, ny, nx)
    LateralSlab3D ph;      ///< PH edge slabs (nz+1, ny, nx)
    LateralSlab3D t;       ///< T (pert. theta) edge slabs (nz, ny, nx)
    LateralSlab2D mu;      ///< MU edge slabs (ny, nx)
    LateralSlab3D qv;      ///< QVAPOR edge slabs (nz, ny, nx)

    void allocate_for_domain(const DomainConfig& cfg) {
        spec_bdy_width = cfg.spec_bdy_width;
        nz = cfg.nz;
        ny = cfg.ny;
        nx = cfg.nx;
        interval_seconds = static_cast<double>(cfg.interval_seconds);
        u.allocate(spec_bdy_width, nz, ny, nx + 1);
        v.allocate(spec_bdy_width, nz, ny + 1, nx);
        w.allocate(spec_bdy_width, nz + 1, ny, nx);
        ph.allocate(spec_bdy_width, nz + 1, ny, nx);
        t.allocate(spec_bdy_width, nz, ny, nx);
        mu.allocate(spec_bdy_width, ny, nx);
        qv.allocate(spec_bdy_width, nz, ny, nx);
    }

    void sync_to_device() {
        if constexpr (kIsHostExec) return;
        u.sync_to_device();
        v.sync_to_device();
        w.sync_to_device();
        ph.sync_to_device();
        t.sync_to_device();
        mu.sync_to_device();
        qv.sync_to_device();
    }
};

/// Apply Davies linear+exponential specified/relaxation lateral boundary conditions to d01.
void apply_lateral_boundary_d01(
    DomainState& s,
    const BoundaryData& bdy,
    double sim_time_s,
    int spec_bdy_width,
    Real dt);

/// Apply one-way nested lateral boundary conditions on d02 interpolated bilinearly from d01.
void apply_nested_boundary_d02(
    DomainState& child,
    const DomainState& parent,
    const DomainConfig& child_cfg,
    int spec_bdy_width);

/// Advance `bdy` to the boundary time slice bracketing `sim_time_s` (reloading from `bdy_path` if needed).
/// Returns true if a new slice was loaded, false if already current or unavailable.
bool advance_boundary_slice_if_needed(
    BoundaryData& bdy,
    double sim_time_s,
    const std::string& bdy_path = "");

}  // namespace wrf
