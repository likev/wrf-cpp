#include "boundary.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "dynamics.hpp"
#include "io_netcdf.hpp"

namespace wrf {

namespace {

constexpr int kMaxBdyWidth = 32;

/// Precompute Davies relaxation weights into `w_tab[0..width-1]`:
/// - b == 0: 1.0 (exact specified boundary)
/// - 1 <= b < width: smooth exponential * linear decay toward 0
/// - b >= width: 0.0 (interior untouched)
inline void fill_davies_weights(int width, Real* __restrict__ w_tab) noexcept {
    const int W = std::min(width, kMaxBdyWidth);
    if (W <= 0) return;
    w_tab[0] = static_cast<Real>(1.0);
    const Real inv_w = static_cast<Real>(1.0) / static_cast<Real>(W);
    for (int b = 1; b < W; ++b) {
        const Real x = static_cast<Real>(b) * inv_w;
        w_tab[b] = std::exp(static_cast<Real>(-3.0) * x) * (static_cast<Real>(1.0) - x);
    }
}

/// Time elapsed since active `wrfbdy` slice start, safely clamped when interval_seconds > 0.
inline Real compute_dt_since_slice(const BoundaryData& bdy, double sim_time_s) noexcept {
    double dt_s = sim_time_s - bdy.slice_start_time_s;
    if (bdy.interval_seconds > 0.0) {
        dt_s = std::clamp(dt_s, 0.0, bdy.interval_seconds);
    }
    return static_cast<Real>(dt_s);
}

/// Detect whether `BoundaryData` holds WRF-ARW dry-mass-coupled slabs (from real.exe)
/// versus uncoupled physical-unit slabs (from unit tests / synthetic setups).
bool detect_coupled_bdy(const BoundaryData& bdy) noexcept {
    auto scan3 = [](const Field3D<Real>& f) noexcept -> Real {
        const std::size_t n = f.size();
        const Real* __restrict__ p = f.data();
        Real max_abs = static_cast<Real>(0.0);
        const std::size_t stride = (n > 4096) ? (n / 1024) : 1;
        for (std::size_t i = 0; i < n; i += stride) {
            const Real v = std::abs(p[i]);
            if (std::isfinite(v) && v > max_abs) max_abs = v;
        }
        return max_abs;
    };
    if (!bdy.mu.allocated()) return false;
    const Real max_t = bdy.t.allocated() ? scan3(bdy.t.bxs) : static_cast<Real>(0.0);
    const Real max_qv = bdy.qv.allocated() ? scan3(bdy.qv.bxs) : static_cast<Real>(0.0);
    const Real max_u = bdy.u.allocated() ? scan3(bdy.u.bxs) : static_cast<Real>(0.0);
    return (max_t > static_cast<Real>(5000.0)) ||
           (max_qv > static_cast<Real>(1.0)) ||
           (max_u > static_cast<Real>(5000.0));
}

enum class StaggerType { Mass, U, V };

/// Evaluate 2D `mu_bdy(t)` at mass point `(j, i)` inside the boundary zone (native `Real`).
inline Real eval_mu_bdy_mass(
    const LateralSlab2D& mu_slab,
    int ny,
    int nx,
    int j,
    int i,
    Real dt_r,
    int W,
    Real fallback_mu) noexcept {
    const int d_xs = i;
    const int d_xe = (nx - 1) - i;
    const int d_ys = j;
    const int d_ye = (ny - 1) - j;
    const int b = std::min({d_xs, d_xe, d_ys, d_ye});
    if (b >= W) return fallback_mu;
    Real sum = static_cast<Real>(0.0);
    int cnt = 0;
    if (d_xs == b) { sum += mu_slab.bxs(b, j) + mu_slab.btxs(b, j) * dt_r; ++cnt; }
    if (d_xe == b) { sum += mu_slab.bxe(b, j) + mu_slab.btxe(b, j) * dt_r; ++cnt; }
    if (d_ys == b) { sum += mu_slab.bys(b, i) + mu_slab.btys(b, i) * dt_r; ++cnt; }
    if (d_ye == b) { sum += mu_slab.bye(b, i) + mu_slab.btye(b, i) * dt_r; ++cnt; }
    return (cnt > 0) ? (sum / static_cast<Real>(cnt)) : fallback_mu;
}

/// Compact reusable native-`Real` border-strip dry-column-mass tables (`mut = mub + mu_bdy(t)`).
/// Avoids per-step heap allocations and cuts L1/L2 traffic in half under `WRF_USE_FLOAT32`.
struct BorderMut {
    int W = 0;
    int ny = 0;
    int nx = 0;
    std::vector<Real> south;  // [W][nx] for j = 0..W-1
    std::vector<Real> north;  // [W][nx] for j = ny-W..ny-1 (row r -> j = ny-1-r)
    std::vector<Real> west;   // [ny][W] for i = 0..W-1
    std::vector<Real> east;   // [ny][W] for i = nx-W..nx-1 (col c -> i = nx-1-c)

    void ensure(int width, int ny_e, int nx_e) {
        W = width;
        ny = ny_e;
        nx = nx_e;
        const std::size_t sn = static_cast<std::size_t>(W) * nx;
        const std::size_t ew = static_cast<std::size_t>(ny) * W;
        if (south.size() != sn) south.resize(sn);
        if (north.size() != sn) north.resize(sn);
        if (west.size() != ew) west.resize(ew);
        if (east.size() != ew) east.resize(ew);
    }

    void build_mass(
        const DomainState& s,
        const LateralSlab2D& mu_slab,
        Real dt_r,
        int width) {
        const int Wm = std::min({width, s.nx / 2, s.ny / 2});
        if (Wm <= 0) {
            W = 0;
            return;
        }
        ensure(Wm, s.ny, s.nx);
        const int mu_W = mu_slab.allocated() ? std::min({width, mu_slab.bxs.ny(), nx / 2, ny / 2}) : 0;

        auto mut_at = [&](int j, int i) noexcept -> Real {
            const Real mub_ij = s.mub(j, i);
            const Real mu_ij = (mu_W > 0)
                                   ? eval_mu_bdy_mass(mu_slab, ny, nx, j, i, dt_r, mu_W, s.mu(j, i))
                                   : s.mu(j, i);
            const Real mut_ij = mub_ij + mu_ij;
            return (mut_ij > static_cast<Real>(1.0)) ? mut_ij : static_cast<Real>(1.0);
        };

        for (int b = 0; b < W; ++b) {
            Real* __restrict__ ps = south.data() + static_cast<std::size_t>(b) * nx;
            Real* __restrict__ pn = north.data() + static_cast<std::size_t>(b) * nx;
            const int jn = ny - 1 - b;
            for (int i = 0; i < nx; ++i) {
                ps[i] = mut_at(b, i);
                pn[i] = mut_at(jn, i);
            }
        }
        for (int j = 0; j < ny; ++j) {
            Real* __restrict__ pw = west.data() + static_cast<std::size_t>(j) * W;
            Real* __restrict__ pe = east.data() + static_cast<std::size_t>(j) * W;
            for (int b = 0; b < W; ++b) {
                pw[b] = mut_at(j, b);
                pe[b] = mut_at(j, nx - 1 - b);
            }
        }
    }

    inline Real mut_mass_at(const DomainState& s, int j, int i) const noexcept {
        if (j < W) return south[static_cast<std::size_t>(j) * nx + i];
        if (j >= ny - W) return north[static_cast<std::size_t>(ny - 1 - j) * nx + i];
        if (i < W) return west[static_cast<std::size_t>(j) * W + i];
        if (i >= nx - W) return east[static_cast<std::size_t>(j) * W + (nx - 1 - i)];
        const Real mut_ij = s.mub(j, i) + s.mu(j, i);
        return (mut_ij > static_cast<Real>(1.0)) ? mut_ij : static_cast<Real>(1.0);
    }

    inline Real mut_u_at(const DomainState& s, int j, int i) const noexcept {
        if (i <= 0) return mut_mass_at(s, j, 0);
        if (i >= nx) return mut_mass_at(s, j, nx - 1);
        return static_cast<Real>(0.5) * (mut_mass_at(s, j, i - 1) + mut_mass_at(s, j, i));
    }

    inline Real mut_v_at(const DomainState& s, int j, int i) const noexcept {
        if (j <= 0) return mut_mass_at(s, 0, i);
        if (j >= ny) return mut_mass_at(s, ny - 1, i);
        return static_cast<Real>(0.5) * (mut_mass_at(s, j - 1, i) + mut_mass_at(s, j, i));
    }
};

struct BorderMutWorkspace {
    BorderMut mass;
    BorderMut u;
    BorderMut v;
};

/// Build staggered `BorderMut` for U or V directly from mass `BorderMut` (zero allocations after step 1).
void build_staggered_mut(
    const DomainState& s,
    const BorderMut& mass_mut,
    int ny_e,
    int nx_e,
    int width,
    StaggerType stag,
    BorderMut& dst) {
    const int W = std::min({width, nx_e / 2, ny_e / 2});
    if (W <= 0) {
        dst.W = 0;
        return;
    }
    dst.ensure(W, ny_e, nx_e);

    auto get_mut = [&](int j, int i) noexcept -> Real {
        if (stag == StaggerType::Mass) return mass_mut.mut_mass_at(s, j, i);
        if (stag == StaggerType::U) return mass_mut.mut_u_at(s, j, i);
        return mass_mut.mut_v_at(s, j, i);
    };

    for (int b = 0; b < W; ++b) {
        Real* __restrict__ ps = dst.south.data() + static_cast<std::size_t>(b) * nx_e;
        Real* __restrict__ pn = dst.north.data() + static_cast<std::size_t>(b) * nx_e;
        const int jn = ny_e - 1 - b;
        for (int i = 0; i < nx_e; ++i) {
            ps[i] = get_mut(b, i);
            pn[i] = get_mut(jn, i);
        }
    }
    for (int j = 0; j < ny_e; ++j) {
        Real* __restrict__ pw = dst.west.data() + static_cast<std::size_t>(j) * W;
        Real* __restrict__ pe = dst.east.data() + static_cast<std::size_t>(j) * W;
        for (int b = 0; b < W; ++b) {
            pw[b] = get_mut(j, b);
            pe[b] = get_mut(j, nx_e - 1 - b);
        }
    }
}

/// Apply Davies relaxation on a 2D field (`MU`) touching ONLY the 4 border strips (native `Real`).
void relax_field2d_bdy(
    Field2D<Real>& f,
    const LateralSlab2D& slab,
    Real dt_r,
    int req_width,
    const Real* __restrict__ w_tab) noexcept {
    if (!slab.allocated()) return;
    const int ny = f.ny();
    const int nx = f.nx();
    const int W = std::min({req_width, slab.bxs.ny(), kMaxBdyWidth, nx / 2, ny / 2});
    if (W <= 0) return;

    auto eval_cell = [&](int j, int i) noexcept {
        const int d_xs = i;
        const int d_xe = (nx - 1) - i;
        const int d_ys = j;
        const int d_ye = (ny - 1) - j;
        const int b = std::min({d_xs, d_xe, d_ys, d_ye});
        Real sum = static_cast<Real>(0.0);
        int cnt = 0;
        if (d_xs == b) { sum += slab.bxs(b, j) + slab.btxs(b, j) * dt_r; ++cnt; }
        if (d_xe == b) { sum += slab.bxe(b, j) + slab.btxe(b, j) * dt_r; ++cnt; }
        if (d_ys == b) { sum += slab.bys(b, i) + slab.btys(b, i) * dt_r; ++cnt; }
        if (d_ye == b) { sum += slab.bye(b, i) + slab.btye(b, i) * dt_r; ++cnt; }
        const Real w = w_tab[b];
        f(j, i) = (static_cast<Real>(1.0) - w) * f(j, i) + w * (sum / static_cast<Real>(cnt));
    };

    for (int j = 0; j < W; ++j) {
        const int jn = ny - 1 - j;
        for (int i = 0; i < nx; ++i) {
            eval_cell(j, i);
            eval_cell(jn, i);
        }
    }
    for (int j = W; j < ny - W; ++j) {
        for (int i = 0; i < W; ++i) eval_cell(j, i);
        for (int i = nx - W; i < nx; ++i) eval_cell(j, i);
    }
}

/// Fast native-`Real` Davies relaxation on a 3D field touching ONLY the 4 border strips,
/// with precomputed Davies weights, reusable 2D `mut` strip tables, and exact WRF v4 hybrid
/// uncoupling `1 / (c1(k)*mut + c2(k))` (reduces identically to `1/mut` for pure sigma).
/// When `qv_for_thm` is non-null and `coupled` is true, converts WRF v4 moist `THM = theta_m - 300`
/// boundary values back to dry perturbation potential temperature `t = theta - 300`.
void relax_field3d_bdy(
    Field3D<Real>& f,
    const LateralSlab3D& slab,
    Real dt_r,
    int req_width,
    const Real* __restrict__ w_tab,
    bool coupled,
    const Field1D<Real>& c1,
    const Field1D<Real>& c2,
    const BorderMut* mut_tbl,
    bool non_negative,
    const LateralSlab3D* qv_for_thm = nullptr) noexcept {
    if (!slab.allocated()) return;
    const int nz = f.nz();
    const int ny = f.ny();
    const int nx = f.nx();
    const int W = std::min({req_width, slab.bxs.nz(), kMaxBdyWidth, nx / 2, ny / 2});
    if (W <= 0) return;

    const int nz_apply = std::min(nz, slab.bxs.ny());
    const bool convert_thm = coupled && qv_for_thm != nullptr && qv_for_thm->allocated();
    constexpr Real kZero = static_cast<Real>(0.0);
    constexpr Real kOne = static_cast<Real>(1.0);
    constexpr Real kRvOverRd = phys_const::Rv / phys_const::Rd;
    constexpr Real kT0 = phys_const::t_base_offset;

    const Real* __restrict__ mut_s = (coupled && mut_tbl) ? mut_tbl->south.data() : nullptr;
    const Real* __restrict__ mut_n = (coupled && mut_tbl) ? mut_tbl->north.data() : nullptr;
    const Real* __restrict__ mut_w = (coupled && mut_tbl) ? mut_tbl->west.data() : nullptr;
    const Real* __restrict__ mut_e = (coupled && mut_tbl) ? mut_tbl->east.data() : nullptr;

    auto blend = [&](Real cur, Real target, Real w, Real omw) noexcept -> Real {
        if (non_negative && target < kZero) target = kZero;
        Real val = omw * cur + w * target;
        if (non_negative && val < kZero) val = kZero;
        return val;
    };

    for (int k = 0; k < nz_apply; ++k) {
        const Real c1_k = (k < c1.size()) ? c1(k) : kOne;
        const Real c2_k = (k < c2.size()) ? c2(k) : kZero;
        auto inv_hyb = [&](Real m) noexcept -> Real {
            const Real mh = c1_k * m + c2_k;
            return (mh > kOne) ? (kOne / mh) : kOne;
        };

        // 1. South strip (j = 0..W-1) & North strip (j = ny-W..ny-1)
        for (int b = 0; b < W; ++b) {
            const Real w = w_tab[b];
            const Real omw = kOne - w;

            Real* __restrict__ row_s = f.row_ptr(k, b);
            const Real* __restrict__ bys_row = slab.bys.row_ptr(b, k);
            const Real* __restrict__ btys_row = slab.btys.row_ptr(b, k);
            const Real* __restrict__ ms_row = coupled ? (mut_s + static_cast<std::size_t>(b) * nx) : nullptr;
            const Real* __restrict__ qvs_row = convert_thm ? qv_for_thm->bys.row_ptr(b, k) : nullptr;
            const Real* __restrict__ qvts_row = convert_thm ? qv_for_thm->btys.row_ptr(b, k) : nullptr;

            const int jn = ny - 1 - b;
            Real* __restrict__ row_n = f.row_ptr(k, jn);
            const Real* __restrict__ bye_row = slab.bye.row_ptr(b, k);
            const Real* __restrict__ btye_row = slab.btye.row_ptr(b, k);
            const Real* __restrict__ mn_row = coupled ? (mut_n + static_cast<std::size_t>(b) * nx) : nullptr;
            const Real* __restrict__ qvn_row = convert_thm ? qv_for_thm->bye.row_ptr(b, k) : nullptr;
            const Real* __restrict__ qvtn_row = convert_thm ? qv_for_thm->btye.row_ptr(b, k) : nullptr;

            // Strictly interior x-range: i in [b+1, nx-2-b] -> ONLY YS/YE side dominates
            const int i_lo = b + 1;
            const int i_hi = nx - 1 - b;
            if (!coupled && !non_negative) {
                for (int i = i_lo; i < i_hi; ++i) {
                    row_s[i] = omw * row_s[i] + w * (bys_row[i] + btys_row[i] * dt_r);
                    row_n[i] = omw * row_n[i] + w * (bye_row[i] + btye_row[i] * dt_r);
                }
            } else if (convert_thm) {
                for (int i = i_lo; i < i_hi; ++i) {
                    const Real ims = inv_hyb(ms_row[i]);
                    const Real imn = inv_hyb(mn_row[i]);
                    Real ts = (bys_row[i] + btys_row[i] * dt_r) * ims;
                    Real tn = (bye_row[i] + btye_row[i] * dt_r) * imn;
                    const Real qs = std::max(kZero, (qvs_row[i] + qvts_row[i] * dt_r) * ims);
                    const Real qn = std::max(kZero, (qvn_row[i] + qvtn_row[i] * dt_r) * imn);
                    ts = (kT0 + ts) / (kOne + kRvOverRd * qs) - kT0;
                    tn = (kT0 + tn) / (kOne + kRvOverRd * qn) - kT0;
                    row_s[i] = omw * row_s[i] + w * ts;
                    row_n[i] = omw * row_n[i] + w * tn;
                }
            } else if (coupled) {
                if (non_negative) {
                    for (int i = i_lo; i < i_hi; ++i) {
                        const Real ts = (bys_row[i] + btys_row[i] * dt_r) * inv_hyb(ms_row[i]);
                        const Real tn = (bye_row[i] + btye_row[i] * dt_r) * inv_hyb(mn_row[i]);
                        row_s[i] = blend(row_s[i], ts, w, omw);
                        row_n[i] = blend(row_n[i], tn, w, omw);
                    }
                } else {
                    for (int i = i_lo; i < i_hi; ++i) {
                        const Real ts = (bys_row[i] + btys_row[i] * dt_r) * inv_hyb(ms_row[i]);
                        const Real tn = (bye_row[i] + btye_row[i] * dt_r) * inv_hyb(mn_row[i]);
                        row_s[i] = omw * row_s[i] + w * ts;
                        row_n[i] = omw * row_n[i] + w * tn;
                    }
                }
            } else {
                for (int i = i_lo; i < i_hi; ++i) {
                    row_s[i] = blend(row_s[i], bys_row[i] + btys_row[i] * dt_r, w, omw);
                    row_n[i] = blend(row_n[i], bye_row[i] + btye_row[i] * dt_r, w, omw);
                }
            }

            // Corner cells for row b and jn: i in [0, b] and [nx-1-b, nx-1]
            auto do_corner = [&](int j, int i, Real mut_val) noexcept {
                const int d_xs = i;
                const int d_xe = (nx - 1) - i;
                const int d_ys = j;
                const int d_ye = (ny - 1) - j;
                const int bc = std::min({d_xs, d_xe, d_ys, d_ye});
                Real sum = kZero;
                Real qsum = kZero;
                int cnt = 0;
                if (d_xs == bc) {
                    sum += slab.bxs(bc, k, j) + slab.btxs(bc, k, j) * dt_r;
                    if (convert_thm) qsum += qv_for_thm->bxs(bc, k, j) + qv_for_thm->btxs(bc, k, j) * dt_r;
                    ++cnt;
                }
                if (d_xe == bc) {
                    sum += slab.bxe(bc, k, j) + slab.btxe(bc, k, j) * dt_r;
                    if (convert_thm) qsum += qv_for_thm->bxe(bc, k, j) + qv_for_thm->btxe(bc, k, j) * dt_r;
                    ++cnt;
                }
                if (d_ys == bc) {
                    sum += slab.bys(bc, k, i) + slab.btys(bc, k, i) * dt_r;
                    if (convert_thm) qsum += qv_for_thm->bys(bc, k, i) + qv_for_thm->btys(bc, k, i) * dt_r;
                    ++cnt;
                }
                if (d_ye == bc) {
                    sum += slab.bye(bc, k, i) + slab.btye(bc, k, i) * dt_r;
                    if (convert_thm) qsum += qv_for_thm->bye(bc, k, i) + qv_for_thm->btye(bc, k, i) * dt_r;
                    ++cnt;
                }
                const Real inv_cnt = kOne / static_cast<Real>(cnt);
                Real target = sum * inv_cnt;
                if (coupled) {
                    const Real im = inv_hyb(mut_val);
                    target *= im;
                    if (convert_thm) {
                        const Real qv_c = std::max(kZero, (qsum * inv_cnt) * im);
                        target = (kT0 + target) / (kOne + kRvOverRd * qv_c) - kT0;
                    }
                }
                const Real wc = w_tab[bc];
                f(k, j, i) = blend(f(k, j, i), target, wc, kOne - wc);
            };
            for (int i = 0; i <= b; ++i) {
                do_corner(b, i, coupled ? ms_row[i] : kOne);
                do_corner(jn, i, coupled ? mn_row[i] : kOne);
            }
            for (int i = nx - 1 - b; i < nx; ++i) {
                do_corner(b, i, coupled ? ms_row[i] : kOne);
                do_corner(jn, i, coupled ? mn_row[i] : kOne);
            }
        }

        // 2. West & East strips for interior y-range: j in [W, ny-W-1] (NO corners!)
        for (int b = 0; b < W; ++b) {
            const Real w = w_tab[b];
            const Real omw = kOne - w;
            const Real* __restrict__ bxs_row = slab.bxs.row_ptr(b, k);
            const Real* __restrict__ btxs_row = slab.btxs.row_ptr(b, k);
            const Real* __restrict__ bxe_row = slab.bxe.row_ptr(b, k);
            const Real* __restrict__ btxe_row = slab.btxe.row_ptr(b, k);
            const Real* __restrict__ qvw_row = convert_thm ? qv_for_thm->bxs.row_ptr(b, k) : nullptr;
            const Real* __restrict__ qvtw_row = convert_thm ? qv_for_thm->btxs.row_ptr(b, k) : nullptr;
            const Real* __restrict__ qve_row = convert_thm ? qv_for_thm->bxe.row_ptr(b, k) : nullptr;
            const Real* __restrict__ qvte_row = convert_thm ? qv_for_thm->btxe.row_ptr(b, k) : nullptr;
            const int iw = b;
            const int ie = nx - 1 - b;

            Real* __restrict__ p_plane = f.plane_ptr(k);
            if (!coupled && !non_negative) {
                for (int j = W; j < ny - W; ++j) {
                    const std::size_t row_off = static_cast<std::size_t>(j) * nx;
                    p_plane[row_off + iw] = omw * p_plane[row_off + iw] + w * (bxs_row[j] + btxs_row[j] * dt_r);
                    p_plane[row_off + ie] = omw * p_plane[row_off + ie] + w * (bxe_row[j] + btxe_row[j] * dt_r);
                }
            } else if (convert_thm) {
                for (int j = W; j < ny - W; ++j) {
                    const std::size_t row_off = static_cast<std::size_t>(j) * nx;
                    const std::size_t m_off = static_cast<std::size_t>(j) * W + b;
                    const Real imw = inv_hyb(mut_w[m_off]);
                    const Real ime = inv_hyb(mut_e[m_off]);
                    Real tw = (bxs_row[j] + btxs_row[j] * dt_r) * imw;
                    Real te = (bxe_row[j] + btxe_row[j] * dt_r) * ime;
                    const Real qw = std::max(kZero, (qvw_row[j] + qvtw_row[j] * dt_r) * imw);
                    const Real qe = std::max(kZero, (qve_row[j] + qvte_row[j] * dt_r) * ime);
                    tw = (kT0 + tw) / (kOne + kRvOverRd * qw) - kT0;
                    te = (kT0 + te) / (kOne + kRvOverRd * qe) - kT0;
                    p_plane[row_off + iw] = omw * p_plane[row_off + iw] + w * tw;
                    p_plane[row_off + ie] = omw * p_plane[row_off + ie] + w * te;
                }
            } else if (coupled) {
                if (non_negative) {
                    for (int j = W; j < ny - W; ++j) {
                        const std::size_t row_off = static_cast<std::size_t>(j) * nx;
                        const std::size_t m_off = static_cast<std::size_t>(j) * W + b;
                        const Real tw = (bxs_row[j] + btxs_row[j] * dt_r) * inv_hyb(mut_w[m_off]);
                        const Real te = (bxe_row[j] + btxe_row[j] * dt_r) * inv_hyb(mut_e[m_off]);
                        p_plane[row_off + iw] = blend(p_plane[row_off + iw], tw, w, omw);
                        p_plane[row_off + ie] = blend(p_plane[row_off + ie], te, w, omw);
                    }
                } else {
                    for (int j = W; j < ny - W; ++j) {
                        const std::size_t row_off = static_cast<std::size_t>(j) * nx;
                        const std::size_t m_off = static_cast<std::size_t>(j) * W + b;
                        const Real tw = (bxs_row[j] + btxs_row[j] * dt_r) * inv_hyb(mut_w[m_off]);
                        const Real te = (bxe_row[j] + btxe_row[j] * dt_r) * inv_hyb(mut_e[m_off]);
                        p_plane[row_off + iw] = omw * p_plane[row_off + iw] + w * tw;
                        p_plane[row_off + ie] = omw * p_plane[row_off + ie] + w * te;
                    }
                }
            } else {
                for (int j = W; j < ny - W; ++j) {
                    const std::size_t row_off = static_cast<std::size_t>(j) * nx;
                    p_plane[row_off + iw] = blend(p_plane[row_off + iw], bxs_row[j] + btxs_row[j] * dt_r, w, omw);
                    p_plane[row_off + ie] = blend(p_plane[row_off + ie], bxe_row[j] + btxe_row[j] * dt_r, w, omw);
                }
            }
        }
    }
}

/// Zero-gradient outer edge and non-negative enforcement for hydrometeor scalars (border strips only).
void apply_zero_grad_nonneg_scalar(Field3D<Real>& q, int req_width) noexcept {
    const int nz = q.nz();
    const int ny = q.ny();
    const int nx = q.nx();
    if (nx < 2 || ny < 2) return;
    const int W = std::min({req_width, nx / 2, ny / 2});
    constexpr Real kZero = static_cast<Real>(0.0);

    for (int k = 0; k < nz; ++k) {
        Real* __restrict__ plane = q.plane_ptr(k);
        // Outermost west/east zero-gradient edges
        for (int j = 0; j < ny; ++j) {
            Real* __restrict__ row = plane + static_cast<std::size_t>(j) * nx;
            row[0] = std::max(kZero, row[1]);
            row[nx - 1] = std::max(kZero, row[nx - 2]);
        }
        // Outermost south/north zero-gradient edges
        Real* __restrict__ r0 = plane;
        Real* __restrict__ r1 = plane + nx;
        Real* __restrict__ rm1 = plane + static_cast<std::size_t>(ny - 1) * nx;
        Real* __restrict__ rm2 = plane + static_cast<std::size_t>(ny - 2) * nx;
        for (int i = 0; i < nx; ++i) {
            r0[i] = std::max(kZero, r1[i]);
            rm1[i] = std::max(kZero, rm2[i]);
        }
        // Clamp interior of relaxation zone non-negative
        for (int j = 1; j < W; ++j) {
            Real* __restrict__ rs = plane + static_cast<std::size_t>(j) * nx;
            Real* __restrict__ rn = plane + static_cast<std::size_t>(ny - 1 - j) * nx;
            for (int i = 0; i < nx; ++i) {
                if (rs[i] < kZero) rs[i] = kZero;
                if (rn[i] < kZero) rn[i] = kZero;
            }
        }
        for (int j = W; j < ny - W; ++j) {
            Real* __restrict__ row = plane + static_cast<std::size_t>(j) * nx;
            for (int i = 1; i < W; ++i) {
                if (row[i] < kZero) row[i] = kZero;
            }
            for (int i = nx - W; i < nx - 1; ++i) {
                if (row[i] < kZero) row[i] = kZero;
            }
        }
    }
}

/// Precomputed 2D bilinear interpolation descriptor for one child border strip cell.
/// Eliminates all `floor`, `clamp`, `min`, and `double` math from the 3D nesting loop.
struct NestCell {
    std::uint32_t dst_off;
    std::uint32_t p00;
    std::uint32_t p01;
    std::uint32_t p10;
    std::uint32_t p11;
    Real c00;
    Real c01;
    Real c10;
    Real c11;
    Real w;
    Real omw;
};

struct NestBorderMap {
    int ny_c = 0;
    int nx_c = 0;
    int ny_p = 0;
    int nx_p = 0;
    int i_parent_start = 0;
    int j_parent_start = 0;
    int ratio = 0;
    int W = 0;
    StaggerType stag = StaggerType::Mass;
    std::vector<NestCell> cells;

    void ensure(
        int ny_c_in,
        int nx_c_in,
        int ny_p_in,
        int nx_p_in,
        int i_ps,
        int j_ps,
        int ratio_in,
        int req_width,
        StaggerType stag_in,
        const Real* __restrict__ w_tab) {
        const int W_eff = std::min({req_width, kMaxBdyWidth, nx_c_in / 2, ny_c_in / 2});
        if (ny_c == ny_c_in && nx_c == nx_c_in && ny_p == ny_p_in && nx_p == nx_p_in &&
            i_parent_start == i_ps && j_parent_start == j_ps && ratio == ratio_in &&
            W == W_eff && stag == stag_in) {
            return;
        }
        ny_c = ny_c_in;
        nx_c = nx_c_in;
        ny_p = ny_p_in;
        nx_p = nx_p_in;
        i_parent_start = i_ps;
        j_parent_start = j_ps;
        ratio = ratio_in;
        W = W_eff;
        stag = stag_in;
        cells.clear();
        if (W <= 0 || ny_p <= 0 || nx_p <= 0 || ratio <= 0) return;

        const std::size_t est = static_cast<std::size_t>(2 * W * (nx_c + ny_c));
        cells.reserve(est);

        const double ip0 = static_cast<double>(i_ps - 1);
        const double jp0 = static_cast<double>(j_ps - 1);
        const double inv_ratio = 1.0 / static_cast<double>(ratio);
        const double x_off = (stag == StaggerType::U) ? 0.0 : 0.5;
        const double y_off = (stag == StaggerType::V) ? 0.0 : 0.5;
        const double x_bias = (stag == StaggerType::U) ? 0.0 : -0.5;
        const double y_bias = (stag == StaggerType::V) ? 0.0 : -0.5;

        auto push_cell = [&](int j, int i) {
            const int b = std::min({i, nx_c - 1 - i, j, ny_c - 1 - j});
            const double xp = ip0 + (static_cast<double>(i) + x_off) * inv_ratio + x_bias;
            const double yp = jp0 + (static_cast<double>(j) + y_off) * inv_ratio + y_bias;

            const double yc = std::clamp(yp, 0.0, static_cast<double>(std::max(0, ny_p - 1)));
            const double xc = std::clamp(xp, 0.0, static_cast<double>(std::max(0, nx_p - 1)));

            const int j0 = (ny_p > 1) ? std::clamp(static_cast<int>(std::floor(yc)), 0, ny_p - 2) : 0;
            const int i0 = (nx_p > 1) ? std::clamp(static_cast<int>(std::floor(xc)), 0, nx_p - 2) : 0;
            const int j1 = std::min(j0 + 1, ny_p - 1);
            const int i1 = std::min(i0 + 1, nx_p - 1);

            const double ty = std::clamp((ny_p > 1) ? (yp - static_cast<double>(j0)) : 0.0, -0.5, 1.5);
            const double tx = std::clamp((nx_p > 1) ? (xp - static_cast<double>(i0)) : 0.0, -0.5, 1.5);

            NestCell c{};
            c.dst_off = static_cast<std::uint32_t>(static_cast<std::size_t>(j) * nx_c + i);
            c.p00 = static_cast<std::uint32_t>(static_cast<std::size_t>(j0) * nx_p + i0);
            c.p01 = static_cast<std::uint32_t>(static_cast<std::size_t>(j0) * nx_p + i1);
            c.p10 = static_cast<std::uint32_t>(static_cast<std::size_t>(j1) * nx_p + i0);
            c.p11 = static_cast<std::uint32_t>(static_cast<std::size_t>(j1) * nx_p + i1);
            c.c00 = static_cast<Real>((1.0 - tx) * (1.0 - ty));
            c.c01 = static_cast<Real>(tx * (1.0 - ty));
            c.c10 = static_cast<Real>((1.0 - tx) * ty);
            c.c11 = static_cast<Real>(tx * ty);
            c.w = w_tab[b];
            c.omw = static_cast<Real>(1.0) - c.w;
            cells.push_back(c);
        };

        for (int j = 0; j < W; ++j) {
            for (int i = 0; i < nx_c; ++i) push_cell(j, i);
        }
        for (int j = W; j < ny_c - W; ++j) {
            for (int i = 0; i < W; ++i) push_cell(j, i);
            for (int i = nx_c - W; i < nx_c; ++i) push_cell(j, i);
        }
        for (int j = ny_c - W; j < ny_c; ++j) {
            for (int i = 0; i < nx_c; ++i) push_cell(j, i);
        }
    }
};

struct NestMapCache {
    NestBorderMap mass;
    NestBorderMap u;
    NestBorderMap v;
};

inline void apply_nest_map_2d(
    Field2D<Real>& child,
    const Field2D<Real>& parent,
    const NestBorderMap& map) noexcept {
    Real* __restrict__ dst = child.data();
    const Real* __restrict__ src = parent.data();
    const NestCell* __restrict__ cells = map.cells.data();
    const std::size_t n = map.cells.size();
    for (std::size_t m = 0; m < n; ++m) {
        const NestCell& c = cells[m];
        const Real target = c.c00 * src[c.p00] + c.c01 * src[c.p01] +
                            c.c10 * src[c.p10] + c.c11 * src[c.p11];
        dst[c.dst_off] = c.omw * dst[c.dst_off] + c.w * target;
    }
}

inline void apply_nest_map_3d(
    Field3D<Real>& child,
    const Field3D<Real>& parent,
    const NestBorderMap& map,
    bool non_negative) noexcept {
    const int nz = child.nz();
    const int p_nz = parent.nz();
    if (nz <= 0 || p_nz <= 0) return;
    const NestCell* __restrict__ cells = map.cells.data();
    const std::size_t n = map.cells.size();
    constexpr Real kZero = static_cast<Real>(0.0);

    if (!non_negative) {
        for (int k = 0; k < nz; ++k) {
            const int kp = (k < p_nz) ? k : (p_nz - 1);
            Real* __restrict__ dst = child.plane_ptr(k);
            const Real* __restrict__ src = parent.plane_ptr(kp);
            for (std::size_t m = 0; m < n; ++m) {
                const NestCell& c = cells[m];
                const Real target = c.c00 * src[c.p00] + c.c01 * src[c.p01] +
                                    c.c10 * src[c.p10] + c.c11 * src[c.p11];
                dst[c.dst_off] = c.omw * dst[c.dst_off] + c.w * target;
            }
        }
    } else {
        for (int k = 0; k < nz; ++k) {
            const int kp = (k < p_nz) ? k : (p_nz - 1);
            Real* __restrict__ dst = child.plane_ptr(k);
            const Real* __restrict__ src = parent.plane_ptr(kp);
            for (std::size_t m = 0; m < n; ++m) {
                const NestCell& c = cells[m];
                Real target = c.c00 * src[c.p00] + c.c01 * src[c.p01] +
                              c.c10 * src[c.p10] + c.c11 * src[c.p11];
                if (target < kZero) target = kZero;
                Real val = c.omw * dst[c.dst_off] + c.w * target;
                if (val < kZero) val = kZero;
                dst[c.dst_off] = val;
            }
        }
    }
}

}  // namespace

void apply_lateral_boundary_d01(
    DomainState& s,
    const BoundaryData& bdy,
    double sim_time_s,
    int spec_bdy_width,
    Real dt) {
    (void)dt;
    if (!bdy.loaded || spec_bdy_width <= 0) return;

    const int W = std::min({spec_bdy_width, bdy.spec_bdy_width, kMaxBdyWidth});
    if (W <= 0) return;

    std::array<Real, kMaxBdyWidth> w_tab{};
    fill_davies_weights(W, w_tab.data());

    const Real dt_r = compute_dt_since_slice(bdy, sim_time_s);
    const bool coupled = detect_coupled_bdy(bdy);

    // Reusable thread-local border tables (no OpenMP parallel region inside boundary.cpp)
    thread_local BorderMutWorkspace ws;
    if (coupled) {
        ws.mass.build_mass(s, bdy.mu, dt_r, W);
        build_staggered_mut(s, ws.mass, s.ny, s.nx + 1, W, StaggerType::U, ws.u);
        build_staggered_mut(s, ws.mass, s.ny + 1, s.nx, W, StaggerType::V, ws.v);
    }

    // Relax prognostic fields toward linearly time-interpolated wrfbdy slabs
    // using exact WRF v4 hybrid uncoupling (c1h/c2h for U,V,T,QV; c1f/c2f for W,PH)
    // and THM -> dry theta conversion for T.
    relax_field3d_bdy(s.u, bdy.u, dt_r, W, w_tab.data(), coupled, s.c1h, s.c2h, &ws.u, false);
    relax_field3d_bdy(s.v, bdy.v, dt_r, W, w_tab.data(), coupled, s.c1h, s.c2h, &ws.v, false);
    relax_field3d_bdy(s.w, bdy.w, dt_r, W, w_tab.data(), coupled, s.c1f, s.c2f, &ws.mass, false);
    relax_field3d_bdy(s.ph, bdy.ph, dt_r, W, w_tab.data(), coupled, s.c1f, s.c2f, &ws.mass, false);
    relax_field3d_bdy(s.t, bdy.t, dt_r, W, w_tab.data(), coupled, s.c1h, s.c2h, &ws.mass, false, &bdy.qv);
    relax_field3d_bdy(s.qv, bdy.qv, dt_r, W, w_tab.data(), coupled, s.c1h, s.c2h, &ws.mass, true);
    relax_field2d_bdy(s.mu, bdy.mu, dt_r, W, w_tab.data());

    // Keep total dry air mass consistent in boundary zone
    const int Wm = std::min({W, s.nx / 2, s.ny / 2});
    for (int j = 0; j < Wm; ++j) {
        const int jn = s.ny - 1 - j;
        Real* __restrict__ mut_s = s.mut.row_ptr(j);
        const Real* __restrict__ mub_s = s.mub.row_ptr(j);
        const Real* __restrict__ mu_s = s.mu.row_ptr(j);
        Real* __restrict__ mut_n = s.mut.row_ptr(jn);
        const Real* __restrict__ mub_n = s.mub.row_ptr(jn);
        const Real* __restrict__ mu_n = s.mu.row_ptr(jn);
        for (int i = 0; i < s.nx; ++i) {
            mut_s[i] = mub_s[i] + mu_s[i];
            mut_n[i] = mub_n[i] + mu_n[i];
        }
    }
    for (int j = Wm; j < s.ny - Wm; ++j) {
        Real* __restrict__ mut_r = s.mut.row_ptr(j);
        const Real* __restrict__ mub_r = s.mub.row_ptr(j);
        const Real* __restrict__ mu_r = s.mu.row_ptr(j);
        for (int i = 0; i < Wm; ++i) mut_r[i] = mub_r[i] + mu_r[i];
        for (int i = s.nx - Wm; i < s.nx; ++i) mut_r[i] = mub_r[i] + mu_r[i];
    }

    // Zero-gradient outer edge and non-negative enforcement for hydrometeors & number concentrations
    apply_zero_grad_nonneg_scalar(s.qc, W);
    apply_zero_grad_nonneg_scalar(s.qr, W);
    apply_zero_grad_nonneg_scalar(s.qi, W);
    apply_zero_grad_nonneg_scalar(s.qs, W);
    apply_zero_grad_nonneg_scalar(s.qg, W);
    apply_zero_grad_nonneg_scalar(s.nr, W);
    apply_zero_grad_nonneg_scalar(s.ni, W);
    apply_zero_grad_nonneg_scalar(s.ns, W);
    apply_zero_grad_nonneg_scalar(s.ng, W);
}

void apply_nested_boundary_d02(
    DomainState& child,
    const DomainState& parent,
    const DomainConfig& child_cfg,
    int spec_bdy_width) {
    if (spec_bdy_width <= 0 || child_cfg.parent_grid_ratio <= 0) return;

    const int W = std::min(spec_bdy_width, kMaxBdyWidth);
    std::array<Real, kMaxBdyWidth> w_tab{};
    fill_davies_weights(W, w_tab.data());

    // Precomputed border-strip bilinear descriptors (zero floor/clamp/double in 3D loops)
    thread_local NestMapCache cache;
    cache.mass.ensure(child.ny, child.nx, parent.ny, parent.nx,
                      child_cfg.i_parent_start, child_cfg.j_parent_start,
                      child_cfg.parent_grid_ratio, W, StaggerType::Mass, w_tab.data());
    cache.u.ensure(child.ny, child.nx + 1, parent.ny, parent.nx + 1,
                   child_cfg.i_parent_start, child_cfg.j_parent_start,
                   child_cfg.parent_grid_ratio, W, StaggerType::U, w_tab.data());
    cache.v.ensure(child.ny + 1, child.nx, parent.ny + 1, parent.nx,
                   child_cfg.i_parent_start, child_cfg.j_parent_start,
                   child_cfg.parent_grid_ratio, W, StaggerType::V, w_tab.data());

    apply_nest_map_3d(child.u, parent.u, cache.u, false);
    apply_nest_map_3d(child.v, parent.v, cache.v, false);
    apply_nest_map_3d(child.w, parent.w, cache.mass, false);
    apply_nest_map_3d(child.ph, parent.ph, cache.mass, false);
    apply_nest_map_3d(child.t, parent.t, cache.mass, false);
    apply_nest_map_2d(child.mu, parent.mu, cache.mass);
    apply_nest_map_3d(child.qv, parent.qv, cache.mass, true);
    apply_nest_map_3d(child.qc, parent.qc, cache.mass, true);
    apply_nest_map_3d(child.qr, parent.qr, cache.mass, true);
    apply_nest_map_3d(child.qi, parent.qi, cache.mass, true);
    apply_nest_map_3d(child.qs, parent.qs, cache.mass, true);
    apply_nest_map_3d(child.qg, parent.qg, cache.mass, true);
    apply_nest_map_3d(child.nr, parent.nr, cache.mass, true);
    apply_nest_map_3d(child.ni, parent.ni, cache.mass, true);
    apply_nest_map_3d(child.ns, parent.ns, cache.mass, true);
    apply_nest_map_3d(child.ng, parent.ng, cache.mass, true);

    const int Wm = std::min({W, child.nx / 2, child.ny / 2});
    for (int j = 0; j < Wm; ++j) {
        const int jn = child.ny - 1 - j;
        Real* __restrict__ mut_s = child.mut.row_ptr(j);
        const Real* __restrict__ mub_s = child.mub.row_ptr(j);
        const Real* __restrict__ mu_s = child.mu.row_ptr(j);
        Real* __restrict__ mut_n = child.mut.row_ptr(jn);
        const Real* __restrict__ mub_n = child.mub.row_ptr(jn);
        const Real* __restrict__ mu_n = child.mu.row_ptr(jn);
        for (int i = 0; i < child.nx; ++i) {
            mut_s[i] = mub_s[i] + mu_s[i];
            mut_n[i] = mub_n[i] + mu_n[i];
        }
    }
    for (int j = Wm; j < child.ny - Wm; ++j) {
        Real* __restrict__ mut_r = child.mut.row_ptr(j);
        const Real* __restrict__ mub_r = child.mub.row_ptr(j);
        const Real* __restrict__ mu_r = child.mu.row_ptr(j);
        for (int i = 0; i < Wm; ++i) mut_r[i] = mub_r[i] + mu_r[i];
        for (int i = child.nx - Wm; i < child.nx; ++i) mut_r[i] = mub_r[i] + mu_r[i];
    }
}

bool advance_boundary_slice_if_needed(
    BoundaryData& bdy,
    double sim_time_s,
    const std::string& bdy_path) {
    if (!bdy.loaded || bdy.interval_seconds <= 0.0 || bdy.num_times <= 1) {
        return false;
    }

    int target_slice = static_cast<int>(std::floor(sim_time_s / bdy.interval_seconds + 1e-9));
    target_slice = std::clamp(target_slice, 0, bdy.num_times - 1);

    if (target_slice == bdy.current_slice) {
        return false;
    }
    if (bdy_path.empty()) {
        return false;
    }

    std::string err;
    return load_wrfbdy(bdy_path, bdy, bdy.interval_seconds, &err, target_slice);
}

}  // namespace wrf
