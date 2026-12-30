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

inline Real compute_dt_since_slice(const BoundaryData& bdy, double sim_time_s) noexcept {
    double dt_s = sim_time_s - bdy.slice_start_time_s;
    if (bdy.interval_seconds > 0.0) {
        dt_s = std::clamp(dt_s, 0.0, bdy.interval_seconds);
    }
    return static_cast<Real>(dt_s);
}

KOKKOS_INLINE_FUNCTION Real davies_weight(int b, int W) noexcept {
    if (b <= 0) return static_cast<Real>(1.0);
    if (b >= W) return static_cast<Real>(0.0);
    const Real x = static_cast<Real>(b) / static_cast<Real>(W);
    return Kokkos::exp(static_cast<Real>(-3.0) * x) * (static_cast<Real>(1.0) - x);
}

KOKKOS_INLINE_FUNCTION Real eval_mu_bdy_mass_view(
    ConstView2D<Real> bxs, ConstView2D<Real> bxe,
    ConstView2D<Real> bys, ConstView2D<Real> bye,
    ConstView2D<Real> btxs, ConstView2D<Real> btxe,
    ConstView2D<Real> btys, ConstView2D<Real> btye,
    int ny, int nx, int j, int i, Real dt_r, int W, Real fallback_mu) noexcept {
    const int d_xs = i;
    const int d_xe = (nx - 1) - i;
    const int d_ys = j;
    const int d_ye = (ny - 1) - j;
    const int b = Kokkos::min(Kokkos::min(d_xs, d_xe), Kokkos::min(d_ys, d_ye));
    if (b >= W) return fallback_mu;
    Real sum = static_cast<Real>(0.0);
    int cnt = 0;
    if (d_xs == b) { sum += bxs(b, j) + btxs(b, j) * dt_r; ++cnt; }
    if (d_xe == b) { sum += bxe(b, j) + btxe(b, j) * dt_r; ++cnt; }
    if (d_ys == b) { sum += bys(b, i) + btys(b, i) * dt_r; ++cnt; }
    if (d_ye == b) { sum += bye(b, i) + btye(b, i) * dt_r; ++cnt; }
    return (cnt > 0) ? (sum / static_cast<Real>(cnt)) : fallback_mu;
}

KOKKOS_INLINE_FUNCTION Real mut_from_border_mass(
    ConstView2D<Real> s_mut,
    ConstView2D<Real> m_south, ConstView2D<Real> m_north,
    ConstView2D<Real> m_west, ConstView2D<Real> m_east,
    int ny, int nx, int W, int j, int i) noexcept {
    if (j < W) return m_south(j, i);
    if (j >= ny - W) return m_north(ny - 1 - j, i);
    if (i < W) return m_west(j, i);
    if (i >= nx - W) return m_east(j, nx - 1 - i);
    const Real mut_ij = s_mut(j, i);
    return (mut_ij > static_cast<Real>(1.0)) ? mut_ij : static_cast<Real>(1.0);
}

KOKKOS_INLINE_FUNCTION Real mut_u_helper(
    ConstView2D<Real> s_mut,
    ConstView2D<Real> m_south, ConstView2D<Real> m_north,
    ConstView2D<Real> m_west, ConstView2D<Real> m_east,
    int ny, int nx, int Wm, int j, int i) noexcept {
    if (i <= 0) return mut_from_border_mass(s_mut, m_south, m_north, m_west, m_east, ny, nx, Wm, j, 0);
    if (i >= nx) return mut_from_border_mass(s_mut, m_south, m_north, m_west, m_east, ny, nx, Wm, j, nx - 1);
    return static_cast<Real>(0.5) *
           (mut_from_border_mass(s_mut, m_south, m_north, m_west, m_east, ny, nx, Wm, j, i - 1) +
            mut_from_border_mass(s_mut, m_south, m_north, m_west, m_east, ny, nx, Wm, j, i));
}

KOKKOS_INLINE_FUNCTION Real mut_v_helper(
    ConstView2D<Real> s_mut,
    ConstView2D<Real> m_south, ConstView2D<Real> m_north,
    ConstView2D<Real> m_west, ConstView2D<Real> m_east,
    int ny, int nx, int Wm, int j, int i) noexcept {
    if (j <= 0) return mut_from_border_mass(s_mut, m_south, m_north, m_west, m_east, ny, nx, Wm, 0, i);
    if (j >= ny) return mut_from_border_mass(s_mut, m_south, m_north, m_west, m_east, ny, nx, Wm, ny - 1, i);
    return static_cast<Real>(0.5) *
           (mut_from_border_mass(s_mut, m_south, m_north, m_west, m_east, ny, nx, Wm, j - 1, i) +
            mut_from_border_mass(s_mut, m_south, m_north, m_west, m_east, ny, nx, Wm, j, i));
}

KOKKOS_INLINE_FUNCTION void relax_cell_2d(
    View2D<Real> fv,
    ConstView2D<Real> bxs, ConstView2D<Real> bxe,
    ConstView2D<Real> bys, ConstView2D<Real> bye,
    ConstView2D<Real> btxs, ConstView2D<Real> btxe,
    ConstView2D<Real> btys, ConstView2D<Real> btye,
    int ny, int nx, int W, Real dt_r, int j, int i) noexcept {
    const int d_xs = i;
    const int d_xe = (nx - 1) - i;
    const int d_ys = j;
    const int d_ye = (ny - 1) - j;
    const int b = Kokkos::min(Kokkos::min(d_xs, d_xe), Kokkos::min(d_ys, d_ye));
    if (b >= W) return;
    Real sum = static_cast<Real>(0.0);
    int cnt = 0;
    if (d_xs == b) { sum += bxs(b, j) + btxs(b, j) * dt_r; ++cnt; }
    if (d_xe == b) { sum += bxe(b, j) + btxe(b, j) * dt_r; ++cnt; }
    if (d_ys == b) { sum += bys(b, i) + btys(b, i) * dt_r; ++cnt; }
    if (d_ye == b) { sum += bye(b, i) + btye(b, i) * dt_r; ++cnt; }
    const Real w = davies_weight(b, W);
    fv(j, i) = (static_cast<Real>(1.0) - w) * fv(j, i) + w * (sum / static_cast<Real>(cnt));
}

KOKKOS_INLINE_FUNCTION void relax_cell_3d(
    View3D<Real> fv,
    ConstView1D<Real> c1v, ConstView1D<Real> c2v, int c1_n, int c2_n,
    ConstView3D<Real> bxs, ConstView3D<Real> bxe,
    ConstView3D<Real> bys, ConstView3D<Real> bye,
    ConstView3D<Real> btxs, ConstView3D<Real> btxe,
    ConstView3D<Real> btys, ConstView3D<Real> btye,
    ConstView3D<Real> qbxs, ConstView3D<Real> qbxe,
    ConstView3D<Real> qbys, ConstView3D<Real> qbye,
    ConstView3D<Real> qbtxs, ConstView3D<Real> qbtxe,
    ConstView3D<Real> qbtys, ConstView3D<Real> qbtye,
    int ny, int nx, int W, Real dt_r,
    bool use_mut, bool convert_thm, bool non_negative,
    int k, int j, int i, Real mut_val) noexcept {
    constexpr Real kZero = static_cast<Real>(0.0);
    constexpr Real kOne = static_cast<Real>(1.0);
    constexpr Real kRvOverRd = phys_const::Rv / phys_const::Rd;
    constexpr Real kT0 = phys_const::t_base_offset;

    const int d_xs = i;
    const int d_xe = (nx - 1) - i;
    const int d_ys = j;
    const int d_ye = (ny - 1) - j;
    const int bc = Kokkos::min(Kokkos::min(d_xs, d_xe), Kokkos::min(d_ys, d_ye));
    if (bc >= W) return;

    Real sum = kZero;
    Real qsum = kZero;
    int cnt = 0;
    if (d_xs == bc) {
        sum += bxs(bc, k, j) + btxs(bc, k, j) * dt_r;
        if (convert_thm) qsum += qbxs(bc, k, j) + qbtxs(bc, k, j) * dt_r;
        ++cnt;
    }
    if (d_xe == bc) {
        sum += bxe(bc, k, j) + btxe(bc, k, j) * dt_r;
        if (convert_thm) qsum += qbxe(bc, k, j) + qbtxe(bc, k, j) * dt_r;
        ++cnt;
    }
    if (d_ys == bc) {
        sum += bys(bc, k, i) + btys(bc, k, i) * dt_r;
        if (convert_thm) qsum += qbys(bc, k, i) + qbtys(bc, k, i) * dt_r;
        ++cnt;
    }
    if (d_ye == bc) {
        sum += bye(bc, k, i) + btye(bc, k, i) * dt_r;
        if (convert_thm) qsum += qbye(bc, k, i) + qbtye(bc, k, i) * dt_r;
        ++cnt;
    }

    const Real inv_cnt = kOne / static_cast<Real>(cnt);
    Real target = sum * inv_cnt;
    if (use_mut) {
        const Real c1_k = (k < c1_n) ? c1v(k) : kOne;
        const Real c2_k = (k < c2_n) ? c2v(k) : kZero;
        const Real mh = c1_k * mut_val + c2_k;
        const Real im = (mh > kOne) ? (kOne / mh) : kOne;
        target *= im;
        if (convert_thm) {
            const Real qv_c = Kokkos::max(kZero, (qsum * inv_cnt) * im);
            target = (kT0 + target) / (kOne + kRvOverRd * qv_c) - kT0;
        }
    }
    if (non_negative && target < kZero) target = kZero;
    const Real wc = davies_weight(bc, W);
    Real val = (kOne - wc) * fv(k, j, i) + wc * target;
    if (non_negative && val < kZero) val = kZero;
    fv(k, j, i) = val;
}

bool detect_coupled_bdy(const BoundaryData& bdy) noexcept {
    auto scan3 = [](const Field3D<Real>& f) -> Real {
        const std::size_t n = f.size();
        if (n == 0) return static_cast<Real>(0.0);
        const std::size_t stride = (n > 4096) ? (n / 1024) : 1;
        const std::size_t n_samp = (n + stride - 1) / stride;
        const int ny = f.ny();
        const int nx = f.nx();
        const std::size_t plane = static_cast<std::size_t>(ny) * static_cast<std::size_t>(nx);
        auto v = f.view();
        Real max_abs = static_cast<Real>(0.0);
        Kokkos::parallel_reduce(
            "detect_coupled_bdy",
            Kokkos::RangePolicy<ExecSpace>(0, n_samp),
            KOKKOS_LAMBDA(std::size_t s_idx, Real& lmax) {
                const std::size_t idx = s_idx * stride;
                const int k = static_cast<int>(idx / plane);
                const std::size_t rem = idx % plane;
                const int j = static_cast<int>(rem / static_cast<std::size_t>(nx));
                const int i = static_cast<int>(rem % static_cast<std::size_t>(nx));
                const Real val = Kokkos::abs(v(k, j, i));
                if (Kokkos::isfinite(static_cast<double>(val)) && val > lmax) lmax = val;
            },
            Kokkos::Max<Real>(max_abs));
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

enum class StaggerType { Mass = 0, U = 1, V = 2 };

void build_border_mut_tables(
    DomainState& s,
    const LateralSlab2D& mu_slab,
    Real dt_r,
    int width) {
    const int ny = s.ny;
    const int nx = s.nx;
    const int Wm = std::min({width, nx / 2, ny / 2});
    if (Wm <= 0) {
        s.ws.bdy_mut_mass.W = 0;
        s.ws.bdy_mut_u.W = 0;
        s.ws.bdy_mut_v.W = 0;
        return;
    }
    s.ws.bdy_mut_mass.ensure(Wm, ny, nx);
    const int mu_W = mu_slab.allocated() ? std::min({width, mu_slab.bxs.ny(), nx / 2, ny / 2}) : 0;

    auto mub = s.mub.const_view();
    auto mu = s.mu.const_view();
    auto ms = s.ws.bdy_mut_mass.south.view();
    auto mn = s.ws.bdy_mut_mass.north.view();
    auto mw = s.ws.bdy_mut_mass.west.view();
    auto me = s.ws.bdy_mut_mass.east.view();
    auto bxs = mu_slab.bxs.const_view();
    auto bxe = mu_slab.bxe.const_view();
    auto bys = mu_slab.bys.const_view();
    auto bye = mu_slab.bye.const_view();
    auto btxs = mu_slab.btxs.const_view();
    auto btxe = mu_slab.btxe.const_view();
    auto btys = mu_slab.btys.const_view();
    auto btye = mu_slab.btye.const_view();

    parallel_for_2d("bdy_mut_mass_sn", 0, Wm, 0, nx, KOKKOS_LAMBDA(int b, int i) {
        const int jn = ny - 1 - b;
        const Real mu_s = (mu_W > 0) ? eval_mu_bdy_mass_view(bxs, bxe, bys, bye, btxs, btxe, btys, btye,
                                                              ny, nx, b, i, dt_r, mu_W, mu(b, i))
                                     : mu(b, i);
        const Real mu_n = (mu_W > 0) ? eval_mu_bdy_mass_view(bxs, bxe, bys, bye, btxs, btxe, btys, btye,
                                                              ny, nx, jn, i, dt_r, mu_W, mu(jn, i))
                                     : mu(jn, i);
        const Real v_s = mub(b, i) + mu_s;
        const Real v_n = mub(jn, i) + mu_n;
        ms(b, i) = (v_s > static_cast<Real>(1.0)) ? v_s : static_cast<Real>(1.0);
        mn(b, i) = (v_n > static_cast<Real>(1.0)) ? v_n : static_cast<Real>(1.0);
    });
    parallel_for_2d("bdy_mut_mass_we", 0, ny, 0, Wm, KOKKOS_LAMBDA(int j, int b) {
        const int ie = nx - 1 - b;
        const Real mu_w = (mu_W > 0) ? eval_mu_bdy_mass_view(bxs, bxe, bys, bye, btxs, btxe, btys, btye,
                                                              ny, nx, j, b, dt_r, mu_W, mu(j, b))
                                     : mu(j, b);
        const Real mu_e = (mu_W > 0) ? eval_mu_bdy_mass_view(bxs, bxe, bys, bye, btxs, btxe, btys, btye,
                                                              ny, nx, j, ie, dt_r, mu_W, mu(j, ie))
                                     : mu(j, ie);
        const Real v_w = mub(j, b) + mu_w;
        const Real v_e = mub(j, ie) + mu_e;
        mw(j, b) = (v_w > static_cast<Real>(1.0)) ? v_w : static_cast<Real>(1.0);
        me(j, b) = (v_e > static_cast<Real>(1.0)) ? v_e : static_cast<Real>(1.0);
    });

    auto s_mut = s.mut.const_view();
    // Staggered U border mut
    const int Wu = std::min({width, (nx + 1) / 2, ny / 2});
    s.ws.bdy_mut_u.ensure(Wu, ny, nx + 1);
    if (Wu > 0) {
        auto us = s.ws.bdy_mut_u.south.view();
        auto un = s.ws.bdy_mut_u.north.view();
        auto uw = s.ws.bdy_mut_u.west.view();
        auto ue = s.ws.bdy_mut_u.east.view();
        parallel_for_2d("bdy_mut_u_sn", 0, Wu, 0, nx + 1, KOKKOS_LAMBDA(int b, int i) {
            us(b, i) = mut_u_helper(s_mut, ms, mn, mw, me, ny, nx, Wm, b, i);
            un(b, i) = mut_u_helper(s_mut, ms, mn, mw, me, ny, nx, Wm, ny - 1 - b, i);
        });
        parallel_for_2d("bdy_mut_u_we", 0, ny, 0, Wu, KOKKOS_LAMBDA(int j, int b) {
            uw(j, b) = mut_u_helper(s_mut, ms, mn, mw, me, ny, nx, Wm, j, b);
            ue(j, b) = mut_u_helper(s_mut, ms, mn, mw, me, ny, nx, Wm, j, nx - b);
        });
    }

    // Staggered V border mut
    const int Wv = std::min({width, nx / 2, (ny + 1) / 2});
    s.ws.bdy_mut_v.ensure(Wv, ny + 1, nx);
    if (Wv > 0) {
        auto vs = s.ws.bdy_mut_v.south.view();
        auto vn = s.ws.bdy_mut_v.north.view();
        auto vw = s.ws.bdy_mut_v.west.view();
        auto ve = s.ws.bdy_mut_v.east.view();
        parallel_for_2d("bdy_mut_v_sn", 0, Wv, 0, nx, KOKKOS_LAMBDA(int b, int i) {
            vs(b, i) = mut_v_helper(s_mut, ms, mn, mw, me, ny, nx, Wm, b, i);
            vn(b, i) = mut_v_helper(s_mut, ms, mn, mw, me, ny, nx, Wm, ny - b, i);
        });
        parallel_for_2d("bdy_mut_v_we", 0, ny + 1, 0, Wv, KOKKOS_LAMBDA(int j, int b) {
            vw(j, b) = mut_v_helper(s_mut, ms, mn, mw, me, ny, nx, Wm, j, b);
            ve(j, b) = mut_v_helper(s_mut, ms, mn, mw, me, ny, nx, Wm, j, nx - 1 - b);
        });
    }
}

void relax_field2d_bdy(
    Field2D<Real>& f,
    const LateralSlab2D& slab,
    Real dt_r,
    int req_width) {
    if (!slab.allocated()) return;
    const int ny = f.ny();
    const int nx = f.nx();
    const int W = std::min({req_width, slab.bxs.ny(), kMaxBdyWidth, nx / 2, ny / 2});
    if (W <= 0) return;

    auto fv = f.view();
    auto bxs = slab.bxs.const_view();
    auto bxe = slab.bxe.const_view();
    auto bys = slab.bys.const_view();
    auto bye = slab.bye.const_view();
    auto btxs = slab.btxs.const_view();
    auto btxe = slab.btxe.const_view();
    auto btys = slab.btys.const_view();
    auto btye = slab.btye.const_view();

    parallel_for_2d("relax_2d_sn", 0, W, 0, nx, KOKKOS_LAMBDA(int b, int i) {
        relax_cell_2d(fv, bxs, bxe, bys, bye, btxs, btxe, btys, btye, ny, nx, W, dt_r, b, i);
        relax_cell_2d(fv, bxs, bxe, bys, bye, btxs, btxe, btys, btye, ny, nx, W, dt_r, ny - 1 - b, i);
    });
    parallel_for_2d("relax_2d_we", W, ny - W, 0, W, KOKKOS_LAMBDA(int j, int b) {
        relax_cell_2d(fv, bxs, bxe, bys, bye, btxs, btxe, btys, btye, ny, nx, W, dt_r, j, b);
        relax_cell_2d(fv, bxs, bxe, bys, bye, btxs, btxe, btys, btye, ny, nx, W, dt_r, j, nx - 1 - b);
    });
}

void relax_field3d_bdy(
    Field3D<Real>& f,
    const LateralSlab3D& slab,
    Real dt_r,
    int req_width,
    bool coupled,
    const Field1D<Real>& c1,
    const Field1D<Real>& c2,
    const BorderMutBuffers* mut_tbl,
    bool non_negative,
    const LateralSlab3D* qv_for_thm = nullptr) {
    if (!slab.allocated()) return;
    const int nz = f.nz();
    const int ny = f.ny();
    const int nx = f.nx();
    const int W = std::min({req_width, slab.bxs.nz(), kMaxBdyWidth, nx / 2, ny / 2});
    if (W <= 0) return;

    const int nz_apply = std::min(nz, slab.bxs.ny());
    const bool convert_thm = coupled && qv_for_thm != nullptr && qv_for_thm->allocated();
    const bool use_mut = coupled && mut_tbl != nullptr && mut_tbl->W > 0;
    const int c1_n = c1.size();
    const int c2_n = c2.size();

    auto fv = f.view();
    auto c1v = c1.const_view();
    auto c2v = c2.const_view();
    auto bxs = slab.bxs.const_view();
    auto bxe = slab.bxe.const_view();
    auto bys = slab.bys.const_view();
    auto bye = slab.bye.const_view();
    auto btxs = slab.btxs.const_view();
    auto btxe = slab.btxe.const_view();
    auto btys = slab.btys.const_view();
    auto btye = slab.btye.const_view();

    ConstView2D<Real> ms = use_mut ? mut_tbl->south.const_view() : ConstView2D<Real>{};
    ConstView2D<Real> mn = use_mut ? mut_tbl->north.const_view() : ConstView2D<Real>{};
    ConstView2D<Real> mw = use_mut ? mut_tbl->west.const_view() : ConstView2D<Real>{};
    ConstView2D<Real> me = use_mut ? mut_tbl->east.const_view() : ConstView2D<Real>{};

    ConstView3D<Real> qbxs = convert_thm ? qv_for_thm->bxs.const_view() : ConstView3D<Real>{};
    ConstView3D<Real> qbxe = convert_thm ? qv_for_thm->bxe.const_view() : ConstView3D<Real>{};
    ConstView3D<Real> qbys = convert_thm ? qv_for_thm->bys.const_view() : ConstView3D<Real>{};
    ConstView3D<Real> qbye = convert_thm ? qv_for_thm->bye.const_view() : ConstView3D<Real>{};
    ConstView3D<Real> qbtxs = convert_thm ? qv_for_thm->btxs.const_view() : ConstView3D<Real>{};
    ConstView3D<Real> qbtxe = convert_thm ? qv_for_thm->btxe.const_view() : ConstView3D<Real>{};
    ConstView3D<Real> qbtys = convert_thm ? qv_for_thm->btys.const_view() : ConstView3D<Real>{};
    ConstView3D<Real> qbtye = convert_thm ? qv_for_thm->btye.const_view() : ConstView3D<Real>{};

    constexpr Real kOne = static_cast<Real>(1.0);

    parallel_for_3d("relax_3d_sn", 0, nz_apply, 0, W, 0, nx,
                    KOKKOS_LAMBDA(int k, int b, int i) {
                        const Real mut_s = use_mut ? ms(b, i) : kOne;
                        const Real mut_n = use_mut ? mn(b, i) : kOne;
                        relax_cell_3d(fv, c1v, c2v, c1_n, c2_n,
                                      bxs, bxe, bys, bye, btxs, btxe, btys, btye,
                                      qbxs, qbxe, qbys, qbye, qbtxs, qbtxe, qbtys, qbtye,
                                      ny, nx, W, dt_r, use_mut, convert_thm, non_negative,
                                      k, b, i, mut_s);
                        relax_cell_3d(fv, c1v, c2v, c1_n, c2_n,
                                      bxs, bxe, bys, bye, btxs, btxe, btys, btye,
                                      qbxs, qbxe, qbys, qbye, qbtxs, qbtxe, qbtys, qbtye,
                                      ny, nx, W, dt_r, use_mut, convert_thm, non_negative,
                                      k, ny - 1 - b, i, mut_n);
                    });
    parallel_for_3d("relax_3d_we", 0, nz_apply, W, ny - W, 0, W,
                    KOKKOS_LAMBDA(int k, int j, int b) {
                        const Real mut_w = use_mut ? mw(j, b) : kOne;
                        const Real mut_e = use_mut ? me(j, b) : kOne;
                        relax_cell_3d(fv, c1v, c2v, c1_n, c2_n,
                                      bxs, bxe, bys, bye, btxs, btxe, btys, btye,
                                      qbxs, qbxe, qbys, qbye, qbtxs, qbtxe, qbtys, qbtye,
                                      ny, nx, W, dt_r, use_mut, convert_thm, non_negative,
                                      k, j, b, mut_w);
                        relax_cell_3d(fv, c1v, c2v, c1_n, c2_n,
                                      bxs, bxe, bys, bye, btxs, btxe, btys, btye,
                                      qbxs, qbxe, qbys, qbye, qbtxs, qbtxe, qbtys, qbtye,
                                      ny, nx, W, dt_r, use_mut, convert_thm, non_negative,
                                      k, j, nx - 1 - b, mut_e);
                    });
}

void apply_zero_grad_nonneg_scalar(Field3D<Real>& q, int req_width) {
    const int nz = q.nz();
    const int ny = q.ny();
    const int nx = q.nx();
    if (nx < 2 || ny < 2) return;
    const int W = std::min({req_width, nx / 2, ny / 2});
    constexpr Real kZero = static_cast<Real>(0.0);
    auto qv = q.view();

    parallel_for_2d("zgrad_we", 0, nz, 0, ny, KOKKOS_LAMBDA(int k, int j) {
        qv(k, j, 0) = Kokkos::max(kZero, qv(k, j, 1));
        qv(k, j, nx - 1) = Kokkos::max(kZero, qv(k, j, nx - 2));
    });
    parallel_for_2d("zgrad_sn", 0, nz, 0, nx, KOKKOS_LAMBDA(int k, int i) {
        qv(k, 0, i) = Kokkos::max(kZero, qv(k, 1, i));
        qv(k, ny - 1, i) = Kokkos::max(kZero, qv(k, ny - 2, i));
    });
    if (W > 1) {
        parallel_for_3d("clamp_bdy_sn", 0, nz, 1, W, 0, nx, KOKKOS_LAMBDA(int k, int j, int i) {
            if (qv(k, j, i) < kZero) qv(k, j, i) = kZero;
            const int jn = ny - 1 - j;
            if (qv(k, jn, i) < kZero) qv(k, jn, i) = kZero;
        });
        parallel_for_3d("clamp_bdy_we", 0, nz, W, ny - W, 1, W, KOKKOS_LAMBDA(int k, int j, int b) {
            if (qv(k, j, b) < kZero) qv(k, j, b) = kZero;
            const int ie = nx - 1 - b;
            if (qv(k, j, ie) < kZero) qv(k, j, ie) = kZero;
        });
    }
}

void update_mut_border(DomainState& s, int width) {
    const int ny = s.ny;
    const int nx = s.nx;
    const int Wm = std::min({width, nx / 2, ny / 2});
    if (Wm <= 0) return;
    auto mut = s.mut.view();
    auto mub = s.mub.const_view();
    auto mu = s.mu.const_view();

    parallel_for_2d("mut_bdy_sn", 0, Wm, 0, nx, KOKKOS_LAMBDA(int b, int i) {
        mut(b, i) = mub(b, i) + mu(b, i);
        const int jn = ny - 1 - b;
        mut(jn, i) = mub(jn, i) + mu(jn, i);
    });
    parallel_for_2d("mut_bdy_we", Wm, ny - Wm, 0, Wm, KOKKOS_LAMBDA(int j, int b) {
        mut(j, b) = mub(j, b) + mu(j, b);
        const int ie = nx - 1 - b;
        mut(j, ie) = mub(j, ie) + mu(j, ie);
    });
}

void ensure_nest_map(
    NestMapBuffer& buf,
    int ny_c_in, int nx_c_in,
    int ny_p_in, int nx_p_in,
    int i_ps, int j_ps,
    int ratio_in, int req_width,
    StaggerType stag_in,
    const Real* __restrict__ w_tab) {
    const int W_eff = std::min({req_width, kMaxBdyWidth, nx_c_in / 2, ny_c_in / 2});
    const int stag_i = static_cast<int>(stag_in);
    if (buf.ny_c == ny_c_in && buf.nx_c == nx_c_in &&
        buf.ny_p == ny_p_in && buf.nx_p == nx_p_in &&
        buf.i_ps == i_ps && buf.j_ps == j_ps &&
        buf.ratio == ratio_in && buf.W == W_eff && buf.stag == stag_i) {
        return;
    }
    buf.ny_c = ny_c_in; buf.nx_c = nx_c_in;
    buf.ny_p = ny_p_in; buf.nx_p = nx_p_in;
    buf.i_ps = i_ps; buf.j_ps = j_ps;
    buf.ratio = ratio_in; buf.W = W_eff; buf.stag = stag_i;

    std::vector<NestCell> tmp;
    if (W_eff > 0 && ny_p_in > 0 && nx_p_in > 0 && ratio_in > 0) {
        tmp.reserve(static_cast<std::size_t>(2 * W_eff * (nx_c_in + ny_c_in)));
        const double ip0 = static_cast<double>(i_ps - 1);
        const double jp0 = static_cast<double>(j_ps - 1);
        const double inv_ratio = 1.0 / static_cast<double>(ratio_in);
        const double x_off = (stag_in == StaggerType::U) ? 0.0 : 0.5;
        const double y_off = (stag_in == StaggerType::V) ? 0.0 : 0.5;
        const double x_bias = (stag_in == StaggerType::U) ? 0.0 : -0.5;
        const double y_bias = (stag_in == StaggerType::V) ? 0.0 : -0.5;

        auto push_cell = [&](int j, int i) {
            const int b = std::min({i, nx_c_in - 1 - i, j, ny_c_in - 1 - j});
            const double xp = ip0 + (static_cast<double>(i) + x_off) * inv_ratio + x_bias;
            const double yp = jp0 + (static_cast<double>(j) + y_off) * inv_ratio + y_bias;
            const double yc = std::clamp(yp, 0.0, static_cast<double>(std::max(0, ny_p_in - 1)));
            const double xc = std::clamp(xp, 0.0, static_cast<double>(std::max(0, nx_p_in - 1)));
            const int j0 = (ny_p_in > 1) ? std::clamp(static_cast<int>(std::floor(yc)), 0, ny_p_in - 2) : 0;
            const int i0 = (nx_p_in > 1) ? std::clamp(static_cast<int>(std::floor(xc)), 0, nx_p_in - 2) : 0;
            const int j1 = std::min(j0 + 1, ny_p_in - 1);
            const int i1 = std::min(i0 + 1, nx_p_in - 1);
            const double ty = std::clamp((ny_p_in > 1) ? (yp - static_cast<double>(j0)) : 0.0, -0.5, 1.5);
            const double tx = std::clamp((nx_p_in > 1) ? (xp - static_cast<double>(i0)) : 0.0, -0.5, 1.5);

            NestCell c{};
            c.dst_off = static_cast<std::uint32_t>(static_cast<std::size_t>(j) * nx_c_in + i);
            c.p00 = static_cast<std::uint32_t>(static_cast<std::size_t>(j0) * nx_p_in + i0);
            c.p01 = static_cast<std::uint32_t>(static_cast<std::size_t>(j0) * nx_p_in + i1);
            c.p10 = static_cast<std::uint32_t>(static_cast<std::size_t>(j1) * nx_p_in + i0);
            c.p11 = static_cast<std::uint32_t>(static_cast<std::size_t>(j1) * nx_p_in + i1);
            c.c00 = static_cast<Real>((1.0 - tx) * (1.0 - ty));
            c.c01 = static_cast<Real>(tx * (1.0 - ty));
            c.c10 = static_cast<Real>((1.0 - tx) * ty);
            c.c11 = static_cast<Real>(tx * ty);
            c.w = w_tab[b];
            c.omw = static_cast<Real>(1.0) - c.w;
            tmp.push_back(c);
        };

        for (int j = 0; j < W_eff; ++j) {
            for (int i = 0; i < nx_c_in; ++i) push_cell(j, i);
        }
        for (int j = W_eff; j < ny_c_in - W_eff; ++j) {
            for (int i = 0; i < W_eff; ++i) push_cell(j, i);
            for (int i = nx_c_in - W_eff; i < nx_c_in; ++i) push_cell(j, i);
        }
        for (int j = ny_c_in - W_eff; j < ny_c_in; ++j) {
            for (int i = 0; i < nx_c_in; ++i) push_cell(j, i);
        }
    }

    buf.cells.resize(static_cast<int>(tmp.size()));
    for (std::size_t m = 0; m < tmp.size(); ++m) {
        buf.cells(static_cast<int>(m)) = tmp[m];
    }
    buf.cells.sync_to_device();
}

void apply_nest_map_2d(
    Field2D<Real>& child,
    const Field2D<Real>& parent,
    const NestMapBuffer& map) {
    const int n = map.cells.size();
    if (n <= 0) return;
    auto dst = child.view();
    auto src = parent.const_view();
    auto cells = map.cells.const_view();
    parallel_for_1d("nest_2d", 0, n, KOKKOS_LAMBDA(int m) {
        Real* __restrict__ dst_p = &dst(0, 0);
        const Real* __restrict__ src_p = &src(0, 0);
        const NestCell c = cells(m);
        const Real target = c.c00 * src_p[c.p00] + c.c01 * src_p[c.p01] +
                            c.c10 * src_p[c.p10] + c.c11 * src_p[c.p11];
        dst_p[c.dst_off] = c.omw * dst_p[c.dst_off] + c.w * target;
    });
}

void apply_nest_map_3d(
    Field3D<Real>& child,
    const Field3D<Real>& parent,
    const NestMapBuffer& map,
    bool non_negative) {
    const int nz = child.nz();
    const int p_nz = parent.nz();
    const int n = map.cells.size();
    if (nz <= 0 || p_nz <= 0 || n <= 0) return;
    auto dst = child.view();
    auto src = parent.const_view();
    auto cells = map.cells.const_view();
    constexpr Real kZero = static_cast<Real>(0.0);

    parallel_for_2d("nest_3d", 0, nz, 0, n, KOKKOS_LAMBDA(int k, int m) {
        const int kp = (k < p_nz) ? k : (p_nz - 1);
        Real* __restrict__ dst_p = &dst(k, 0, 0);
        const Real* __restrict__ src_p = &src(kp, 0, 0);
        const NestCell c = cells(m);
        Real target = c.c00 * src_p[c.p00] + c.c01 * src_p[c.p01] +
                      c.c10 * src_p[c.p10] + c.c11 * src_p[c.p11];
        if (non_negative && target < kZero) target = kZero;
        Real val = c.omw * dst_p[c.dst_off] + c.w * target;
        if (non_negative && val < kZero) val = kZero;
        dst_p[c.dst_off] = val;
    });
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

    const Real dt_r = compute_dt_since_slice(bdy, sim_time_s);
    const bool coupled = detect_coupled_bdy(bdy);

    if (coupled) {
        build_border_mut_tables(s, bdy.mu, dt_r, W);
    }

    relax_field3d_bdy(s.u, bdy.u, dt_r, W, coupled, s.c1h, s.c2h, &s.ws.bdy_mut_u, false);
    relax_field3d_bdy(s.v, bdy.v, dt_r, W, coupled, s.c1h, s.c2h, &s.ws.bdy_mut_v, false);
    relax_field3d_bdy(s.w, bdy.w, dt_r, W, coupled, s.c1f, s.c2f, &s.ws.bdy_mut_mass, false);
    relax_field3d_bdy(s.ph, bdy.ph, dt_r, W, coupled, s.c1f, s.c2f, &s.ws.bdy_mut_mass, false);
    relax_field3d_bdy(s.t, bdy.t, dt_r, W, coupled, s.c1h, s.c2h, &s.ws.bdy_mut_mass, false, &bdy.qv);
    relax_field3d_bdy(s.qv, bdy.qv, dt_r, W, coupled, s.c1h, s.c2h, &s.ws.bdy_mut_mass, true);
    relax_field2d_bdy(s.mu, bdy.mu, dt_r, W);

    update_mut_border(s, W);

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

    ensure_nest_map(child.ws.nest_mass, child.ny, child.nx, parent.ny, parent.nx,
                    child_cfg.i_parent_start, child_cfg.j_parent_start,
                    child_cfg.parent_grid_ratio, W, StaggerType::Mass, w_tab.data());
    ensure_nest_map(child.ws.nest_u, child.ny, child.nx + 1, parent.ny, parent.nx + 1,
                    child_cfg.i_parent_start, child_cfg.j_parent_start,
                    child_cfg.parent_grid_ratio, W, StaggerType::U, w_tab.data());
    ensure_nest_map(child.ws.nest_v, child.ny + 1, child.nx, parent.ny + 1, parent.nx,
                    child_cfg.i_parent_start, child_cfg.j_parent_start,
                    child_cfg.parent_grid_ratio, W, StaggerType::V, w_tab.data());

    apply_nest_map_3d(child.u, parent.u, child.ws.nest_u, false);
    apply_nest_map_3d(child.v, parent.v, child.ws.nest_v, false);
    apply_nest_map_3d(child.w, parent.w, child.ws.nest_mass, false);
    apply_nest_map_3d(child.ph, parent.ph, child.ws.nest_mass, false);
    apply_nest_map_3d(child.t, parent.t, child.ws.nest_mass, false);
    apply_nest_map_2d(child.mu, parent.mu, child.ws.nest_mass);
    apply_nest_map_3d(child.qv, parent.qv, child.ws.nest_mass, true);
    apply_nest_map_3d(child.qc, parent.qc, child.ws.nest_mass, true);
    apply_nest_map_3d(child.qr, parent.qr, child.ws.nest_mass, true);
    apply_nest_map_3d(child.qi, parent.qi, child.ws.nest_mass, true);
    apply_nest_map_3d(child.qs, parent.qs, child.ws.nest_mass, true);
    apply_nest_map_3d(child.qg, parent.qg, child.ws.nest_mass, true);
    apply_nest_map_3d(child.nr, parent.nr, child.ws.nest_mass, true);
    apply_nest_map_3d(child.ni, parent.ni, child.ws.nest_mass, true);
    apply_nest_map_3d(child.ns, parent.ns, child.ws.nest_mass, true);
    apply_nest_map_3d(child.ng, parent.ng, child.ws.nest_mass, true);

    update_mut_border(child, W);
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
