#include "io_netcdf.hpp"

#include <netcdf.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "dynamics.hpp"

namespace wrf {

namespace {

/// RAII wrapper for a NetCDF file handle.
struct NcHandle {
    int id = -1;
    ~NcHandle() {
        if (id >= 0) nc_close(id);
    }
    NcHandle() = default;
    explicit NcHandle(int ncid) : id(ncid) {}
    NcHandle(const NcHandle&) = delete;
    NcHandle& operator=(const NcHandle&) = delete;
};

bool set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

bool nc_ok(int status, const std::string& ctx, std::string* err) {
    if (status == NC_NOERR) return true;
    return set_err(err, ctx + ": " + nc_strerror(status));
}

bool get_dim_len_opt(int ncid, const char* name, std::size_t& out) {
    int dimid = -1;
    if (nc_inq_dimid(ncid, name, &dimid) != NC_NOERR) return false;
    return nc_inq_dimlen(ncid, dimid, &out) == NC_NOERR;
}

bool get_dim_len_req(int ncid, const char* name, std::size_t& out, std::string* err) {
    if (!get_dim_len_opt(ncid, name, out)) {
        return set_err(err, std::string("Missing required NetCDF dimension: ") + name);
    }
    return true;
}

bool get_global_attr_double_opt(int ncid, const char* name, double& out) {
    nc_type xtype = NC_NAT;
    std::size_t len = 0;
    if (nc_inq_att(ncid, NC_GLOBAL, name, &xtype, &len) != NC_NOERR || len < 1) {
        return false;
    }
    double val = 0.0;
    if (nc_get_att_double(ncid, NC_GLOBAL, name, &val) != NC_NOERR) return false;
    out = val;
    return true;
}

bool get_global_attr_string_opt(int ncid, const char* name, std::string& out) {
    nc_type xtype = NC_NAT;
    std::size_t len = 0;
    if (nc_inq_att(ncid, NC_GLOBAL, name, &xtype, &len) != NC_NOERR || len == 0) {
        return false;
    }
    if (xtype != NC_CHAR) return false;
    std::vector<char> buf(len + 1, '\0');
    if (nc_get_att_text(ncid, NC_GLOBAL, name, buf.data()) != NC_NOERR) return false;
    std::string s(buf.data(), len);
    while (!s.empty() && (s.back() == '\0' || s.back() == ' ')) s.pop_back();
    out = s;
    return true;
}

bool read_times_string(int ncid, int time_slice, std::string& out) {
    int varid = -1;
    if (nc_inq_varid(ncid, "Times", &varid) != NC_NOERR) return false;
    int ndims = 0;
    if (nc_inq_varndims(ncid, varid, &ndims) != NC_NOERR || ndims != 2) return false;
    int dimids[2] = {-1, -1};
    if (nc_inq_vardimid(ncid, varid, dimids) != NC_NOERR) return false;
    std::size_t n_times = 0, str_len = 0;
    if (nc_inq_dimlen(ncid, dimids[0], &n_times) != NC_NOERR) return false;
    if (nc_inq_dimlen(ncid, dimids[1], &str_len) != NC_NOERR) return false;
    if (static_cast<std::size_t>(time_slice) >= n_times || str_len == 0) return false;

    std::vector<char> buf(str_len + 1, '\0');
    std::size_t start[2] = {static_cast<std::size_t>(time_slice), 0};
    std::size_t count[2] = {1, str_len};
    if (nc_get_vara_text(ncid, varid, start, count, buf.data()) != NC_NOERR) return false;
    std::string s(buf.data(), str_len);
    while (!s.empty() && (s.back() == '\0' || s.back() == ' ')) s.pop_back();
    if (!s.empty()) out = s;
    return !s.empty();
}

bool read_scalar_real_opt(int ncid, const char* name, int time_slice, Real& out) {
    int varid = -1;
    if (nc_inq_varid(ncid, name, &varid) != NC_NOERR) return false;
    int ndims = 0;
    if (nc_inq_varndims(ncid, varid, &ndims) != NC_NOERR) return false;
    double val = 0.0;
    if (ndims == 0) {
        if (nc_get_var_double(ncid, varid, &val) != NC_NOERR) return false;
    } else if (ndims == 1) {
        std::size_t start[1] = {static_cast<std::size_t>(time_slice)};
        if (nc_get_var1_double(ncid, varid, start, &val) != NC_NOERR) return false;
    } else {
        return false;
    }
    out = static_cast<Real>(val);
    return true;
}

bool read_field1d(
    int ncid,
    const char* name,
    Field1D<Real>& dst,
    int time_slice,
    bool required,
    std::string* err) {
    int varid = -1;
    int status = nc_inq_varid(ncid, name, &varid);
    if (status != NC_NOERR) {
        if (!required) return true;
        return set_err(err, std::string("Missing required 1D variable: ") + name);
    }

    int ndims = 0;
    if (!nc_ok(nc_inq_varndims(ncid, varid, &ndims), name, err)) return false;
    int dimids[4] = {-1, -1, -1, -1};
    if (ndims < 1 || ndims > 2) {
        return set_err(err, std::string("Unexpected ndims for 1D variable ") + name);
    }
    if (!nc_ok(nc_inq_vardimid(ncid, varid, dimids), name, err)) return false;

    std::size_t len = 0;
    std::size_t start[2] = {0, 0};
    std::size_t count[2] = {0, 0};
    if (ndims == 1) {
        if (!nc_ok(nc_inq_dimlen(ncid, dimids[0], &len), name, err)) return false;
        start[0] = 0;
        count[0] = len;
    } else {
        if (!nc_ok(nc_inq_dimlen(ncid, dimids[1], &len), name, err)) return false;
        start[0] = static_cast<std::size_t>(time_slice);
        start[1] = 0;
        count[0] = 1;
        count[1] = len;
    }

    if (static_cast<int>(len) != dst.size()) {
        std::ostringstream oss;
        oss << "Dimension mismatch for " << name << ": file has " << len
            << ", DomainState expects " << dst.size();
        return set_err(err, oss.str());
    }

    std::vector<double> tmp(len);
    if (!nc_ok(nc_get_vara_double(ncid, varid, start, count, tmp.data()), name, err)) {
        return false;
    }
    Real* __restrict__ p = dst.data();
    for (std::size_t i = 0; i < len; ++i) p[i] = static_cast<Real>(tmp[i]);
    return true;
}

bool read_field2d(
    int ncid,
    const char* name,
    Field2D<Real>& dst,
    int time_slice,
    bool required,
    std::string* err) {
    int varid = -1;
    int status = nc_inq_varid(ncid, name, &varid);
    if (status != NC_NOERR) {
        if (!required) return true;
        return set_err(err, std::string("Missing required 2D variable: ") + name);
    }

    int ndims = 0;
    if (!nc_ok(nc_inq_varndims(ncid, varid, &ndims), name, err)) return false;
    if (ndims != 2 && ndims != 3) {
        return set_err(err, std::string("Unexpected ndims for 2D variable ") + name);
    }
    int dimids[3] = {-1, -1, -1};
    if (!nc_ok(nc_inq_vardimid(ncid, varid, dimids), name, err)) return false;

    std::size_t ny = 0, nx = 0;
    std::size_t start[3] = {0, 0, 0};
    std::size_t count[3] = {0, 0, 0};
    if (ndims == 2) {
        if (!nc_ok(nc_inq_dimlen(ncid, dimids[0], &ny), name, err)) return false;
        if (!nc_ok(nc_inq_dimlen(ncid, dimids[1], &nx), name, err)) return false;
        start[0] = 0; start[1] = 0;
        count[0] = ny; count[1] = nx;
    } else {
        if (!nc_ok(nc_inq_dimlen(ncid, dimids[1], &ny), name, err)) return false;
        if (!nc_ok(nc_inq_dimlen(ncid, dimids[2], &nx), name, err)) return false;
        start[0] = static_cast<std::size_t>(time_slice); start[1] = 0; start[2] = 0;
        count[0] = 1; count[1] = ny; count[2] = nx;
    }

    if (static_cast<int>(ny) != dst.ny() || static_cast<int>(nx) != dst.nx()) {
        std::ostringstream oss;
        oss << "Dimension mismatch for " << name << ": file has (" << ny << "," << nx
            << "), target expects (" << dst.ny() << "," << dst.nx() << ")";
        return set_err(err, oss.str());
    }

    const std::size_t n = ny * nx;
    std::vector<double> tmp(n);
    if (!nc_ok(nc_get_vara_double(ncid, varid, start, count, tmp.data()), name, err)) {
        return false;
    }
    Real* __restrict__ p = dst.data();
    for (std::size_t i = 0; i < n; ++i) p[i] = static_cast<Real>(tmp[i]);
    return true;
}

bool read_field2d_int(
    int ncid,
    const char* name,
    Field2D<int>& dst,
    int time_slice,
    bool required,
    std::string* err) {
    int varid = -1;
    int status = nc_inq_varid(ncid, name, &varid);
    if (status != NC_NOERR) {
        if (!required) return true;
        return set_err(err, std::string("Missing required int 2D variable: ") + name);
    }

    int ndims = 0;
    if (!nc_ok(nc_inq_varndims(ncid, varid, &ndims), name, err)) return false;
    if (ndims != 2 && ndims != 3) {
        return set_err(err, std::string("Unexpected ndims for 2D variable ") + name);
    }
    int dimids[3] = {-1, -1, -1};
    if (!nc_ok(nc_inq_vardimid(ncid, varid, dimids), name, err)) return false;

    std::size_t ny = 0, nx = 0;
    std::size_t start[3] = {0, 0, 0};
    std::size_t count[3] = {0, 0, 0};
    if (ndims == 2) {
        if (!nc_ok(nc_inq_dimlen(ncid, dimids[0], &ny), name, err)) return false;
        if (!nc_ok(nc_inq_dimlen(ncid, dimids[1], &nx), name, err)) return false;
        count[0] = ny; count[1] = nx;
    } else {
        if (!nc_ok(nc_inq_dimlen(ncid, dimids[1], &ny), name, err)) return false;
        if (!nc_ok(nc_inq_dimlen(ncid, dimids[2], &nx), name, err)) return false;
        start[0] = static_cast<std::size_t>(time_slice);
        count[0] = 1; count[1] = ny; count[2] = nx;
    }

    if (static_cast<int>(ny) != dst.ny() || static_cast<int>(nx) != dst.nx()) {
        std::ostringstream oss;
        oss << "Dimension mismatch for " << name << ": file has (" << ny << "," << nx
            << "), target expects (" << dst.ny() << "," << dst.nx() << ")";
        return set_err(err, oss.str());
    }

    return nc_ok(nc_get_vara_int(ncid, varid, start, count, dst.data()), name, err);
}

bool read_field3d(
    int ncid,
    const char* name,
    Field3D<Real>& dst,
    int time_slice,
    bool required,
    std::string* err,
    bool* was_read = nullptr) {
    if (was_read) *was_read = false;
    int varid = -1;
    int status = nc_inq_varid(ncid, name, &varid);
    if (status != NC_NOERR) {
        if (!required) return true;
        return set_err(err, std::string("Missing required 3D variable: ") + name);
    }

    int ndims = 0;
    if (!nc_ok(nc_inq_varndims(ncid, varid, &ndims), name, err)) return false;
    if (ndims != 3 && ndims != 4) {
        return set_err(err, std::string("Unexpected ndims for 3D variable ") + name);
    }
    int dimids[4] = {-1, -1, -1, -1};
    if (!nc_ok(nc_inq_vardimid(ncid, varid, dimids), name, err)) return false;

    std::size_t nz = 0, ny = 0, nx = 0;
    std::size_t start[4] = {0, 0, 0, 0};
    std::size_t count[4] = {0, 0, 0, 0};
    if (ndims == 3) {
        if (!nc_ok(nc_inq_dimlen(ncid, dimids[0], &nz), name, err)) return false;
        if (!nc_ok(nc_inq_dimlen(ncid, dimids[1], &ny), name, err)) return false;
        if (!nc_ok(nc_inq_dimlen(ncid, dimids[2], &nx), name, err)) return false;
        count[0] = nz; count[1] = ny; count[2] = nx;
    } else {
        if (!nc_ok(nc_inq_dimlen(ncid, dimids[1], &nz), name, err)) return false;
        if (!nc_ok(nc_inq_dimlen(ncid, dimids[2], &ny), name, err)) return false;
        if (!nc_ok(nc_inq_dimlen(ncid, dimids[3], &nx), name, err)) return false;
        start[0] = static_cast<std::size_t>(time_slice);
        count[0] = 1; count[1] = nz; count[2] = ny; count[3] = nx;
    }

    if (static_cast<int>(nz) != dst.nz() ||
        static_cast<int>(ny) != dst.ny() ||
        static_cast<int>(nx) != dst.nx()) {
        std::ostringstream oss;
        oss << "Dimension mismatch for " << name << ": file has (" << nz << "," << ny << "," << nx
            << "), target expects (" << dst.nz() << "," << dst.ny() << "," << dst.nx() << ")";
        return set_err(err, oss.str());
    }

    const std::size_t n = nz * ny * nx;
    std::vector<double> tmp(n);
    if (!nc_ok(nc_get_vara_double(ncid, varid, start, count, tmp.data()), name, err)) {
        return false;
    }
    Real* __restrict__ p = dst.data();
    for (std::size_t i = 0; i < n; ++i) p[i] = static_cast<Real>(tmp[i]);
    if (was_read) *was_read = true;
    return true;
}

bool read_slab3d(
    int ncid,
    const std::string& prefix,
    LateralSlab3D& slab,
    int time_slice,
    std::string* err) {
    return read_field3d(ncid, (prefix + "_BXS").c_str(), slab.bxs, time_slice, true, err) &&
           read_field3d(ncid, (prefix + "_BXE").c_str(), slab.bxe, time_slice, true, err) &&
           read_field3d(ncid, (prefix + "_BYS").c_str(), slab.bys, time_slice, true, err) &&
           read_field3d(ncid, (prefix + "_BYE").c_str(), slab.bye, time_slice, true, err) &&
           read_field3d(ncid, (prefix + "_BTXS").c_str(), slab.btxs, time_slice, true, err) &&
           read_field3d(ncid, (prefix + "_BTXE").c_str(), slab.btxe, time_slice, true, err) &&
           read_field3d(ncid, (prefix + "_BTYS").c_str(), slab.btys, time_slice, true, err) &&
           read_field3d(ncid, (prefix + "_BTYE").c_str(), slab.btye, time_slice, true, err);
}

bool read_slab2d(
    int ncid,
    const std::string& prefix,
    LateralSlab2D& slab,
    int time_slice,
    std::string* err) {
    return read_field2d(ncid, (prefix + "_BXS").c_str(), slab.bxs, time_slice, true, err) &&
           read_field2d(ncid, (prefix + "_BXE").c_str(), slab.bxe, time_slice, true, err) &&
           read_field2d(ncid, (prefix + "_BYS").c_str(), slab.bys, time_slice, true, err) &&
           read_field2d(ncid, (prefix + "_BYE").c_str(), slab.bye, time_slice, true, err) &&
           read_field2d(ncid, (prefix + "_BTXS").c_str(), slab.btxs, time_slice, true, err) &&
           read_field2d(ncid, (prefix + "_BTXE").c_str(), slab.btxe, time_slice, true, err) &&
           read_field2d(ncid, (prefix + "_BTYS").c_str(), slab.btys, time_slice, true, err) &&
           read_field2d(ncid, (prefix + "_BTYE").c_str(), slab.btye, time_slice, true, err);
}

long long days_from_civil(int y, unsigned m, unsigned d) noexcept {
    y -= m <= 2;
    const int era = (y >= 0 ? y : y - 399) / 400;
    const unsigned yoe = static_cast<unsigned>(y - era * 400);
    const unsigned doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
    const unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return static_cast<long long>(era) * 146097LL + static_cast<long long>(doe) - 719468LL;
}

void civil_from_days(long long z, int& y, unsigned& m, unsigned& d) noexcept {
    z += 719468LL;
    const long long era = (z >= 0 ? z : z - 146096LL) / 146097LL;
    const unsigned doe = static_cast<unsigned>(z - era * 146097LL);
    const unsigned yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    y = static_cast<int>(yoe) + static_cast<int>(era) * 400;
    const unsigned doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    const unsigned mp = (5 * doy + 2) / 153;
    d = doy - (153 * mp + 2) / 5 + 1;
    m = mp + (mp < 10 ? 3 : -9);
    y += (m <= 2);
}

std::string format_time_str(const std::string& start_str, double offset_s) {
    int year = 2024, mon = 6, day = 21, hour = 12, min = 0, sec = 0;
    if (std::sscanf(start_str.c_str(), "%d-%d-%d_%d:%d:%d",
                    &year, &mon, &day, &hour, &min, &sec) != 6) {
        year = 2024;
        mon = 6;
        day = 21;
        hour = 12;
        min = 0;
        sec = 0;
    }
    const long long base_days = days_from_civil(year, static_cast<unsigned>(mon), static_cast<unsigned>(day));
    const long long base_s = base_days * 86400LL + hour * 3600LL + min * 60LL + sec;
    const long long cur_s = base_s + static_cast<long long>(std::llround(offset_s));
    long long days = cur_s / 86400LL;
    long long rem = cur_s % 86400LL;
    if (rem < 0) {
        rem += 86400LL;
        --days;
    }
    int oy = 0;
    unsigned om = 0, od = 0;
    civil_from_days(days, oy, om, od);
    const int oh = static_cast<int>(rem / 3600LL);
    const int omin = static_cast<int>((rem % 3600LL) / 60LL);
    const int osec = static_cast<int>(rem % 60LL);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%04d-%02u-%02u_%02d:%02d:%02d",
                  oy, om, od, oh, omin, osec);
    return std::string(buf);
}

bool define_var_float(
    int ncid,
    const char* name,
    int ndims,
    const int* dimids,
    const char* units,
    const char* desc,
    int& varid,
    std::string* err) {
    if (!nc_ok(nc_def_var(ncid, name, NC_FLOAT, ndims, dimids, &varid), name, err)) {
        return false;
    }
    if (units) {
        if (!nc_ok(nc_put_att_text(ncid, varid, "units", std::strlen(units), units), name, err)) {
            return false;
        }
    }
    if (desc) {
        if (!nc_ok(nc_put_att_text(ncid, varid, "description", std::strlen(desc), desc), name, err)) {
            return false;
        }
    }
    return true;
}

bool write_field2d_float(
    int ncid,
    int varid,
    std::size_t frame_idx,
    const Field2D<Real>& f,
    std::vector<float>& scratch,
    const char* name,
    std::string* err) {
    const std::size_t n = f.size();
    scratch.resize(n);
    const Real* __restrict__ p = f.data();
    for (std::size_t i = 0; i < n; ++i) scratch[i] = static_cast<float>(p[i]);
    std::size_t start[3] = {frame_idx, 0, 0};
    std::size_t count[3] = {1, static_cast<std::size_t>(f.ny()), static_cast<std::size_t>(f.nx())};
    return nc_ok(nc_put_vara_float(ncid, varid, start, count, scratch.data()), name, err);
}

bool write_field3d_float(
    int ncid,
    int varid,
    std::size_t frame_idx,
    const Field3D<Real>& f,
    std::vector<float>& scratch,
    const char* name,
    std::string* err) {
    const std::size_t n = f.size();
    scratch.resize(n);
    const Real* __restrict__ p = f.data();
    for (std::size_t i = 0; i < n; ++i) scratch[i] = static_cast<float>(p[i]);
    std::size_t start[4] = {frame_idx, 0, 0, 0};
    std::size_t count[4] = {1,
                            static_cast<std::size_t>(f.nz()),
                            static_cast<std::size_t>(f.ny()),
                            static_cast<std::size_t>(f.nx())};
    return nc_ok(nc_put_vara_float(ncid, varid, start, count, scratch.data()), name, err);
}

template <typename FieldT>
bool check_array_finite(
    const FieldT& f,
    const char* name,
    int nz,
    int ny,
    int nx,
    std::string& msg) {
    const std::size_t n = f.size();
    const Real* __restrict__ data = f.data();
    std::size_t first_bad = n;

    if (n > 0) {
        auto v = f.view();
        const Real* __restrict__ ptr = v.data();
        Kokkos::parallel_reduce(
            "check_array_finite",
            Kokkos::RangePolicy<ExecSpace>(0, n),
            KOKKOS_LAMBDA(std::size_t idx, std::size_t& lmin) {
                const Real val = ptr[idx];
                if (!Kokkos::isfinite(static_cast<double>(val))) {
                    if (idx < lmin) lmin = idx;
                }
            },
            Kokkos::Min<std::size_t>(first_bad));
    }

    if (first_bad < n) {
        double bad_val = 0.0;
        if constexpr (kIsHostExec) {
            bad_val = static_cast<double>(data[first_bad]);
        } else {
            auto hv = Kokkos::create_mirror_view_and_copy(HostSpace{}, f.view());
            bad_val = static_cast<double>(hv.data()[first_bad]);
        }
        const std::size_t plane = static_cast<std::size_t>(ny) * static_cast<std::size_t>(nx);
        const int k = (nz > 1 && plane > 0) ? static_cast<int>(first_bad / plane) : 0;
        const std::size_t rem = (plane > 0) ? (first_bad % plane) : 0;
        const int j = (nx > 0) ? static_cast<int>(rem / static_cast<std::size_t>(nx)) : 0;
        const int i = (nx > 0) ? static_cast<int>(rem % static_cast<std::size_t>(nx)) : 0;
        std::ostringstream oss;
        oss << name << " non-finite value (" << bad_val
            << ") at (" << k << "," << j << "," << i << ")";
        msg = oss.str();
        return false;
    }
    return true;
}

}  // namespace

bool load_wrfinput(const std::string& path, DomainState& s, std::string* err) {
    int raw_ncid = -1;
    if (!nc_ok(nc_open(path.c_str(), NC_NOWRITE, &raw_ncid), "nc_open(" + path + ")", err)) {
        return false;
    }
    NcHandle nc(raw_ncid);

    // Validate grid dimensions against DomainState
    std::size_t nx = 0, ny = 0, nz = 0;
    if (!get_dim_len_req(nc.id, "west_east", nx, err) ||
        !get_dim_len_req(nc.id, "south_north", ny, err) ||
        !get_dim_len_req(nc.id, "bottom_top", nz, err)) {
        return false;
    }
    if (static_cast<int>(nx) != s.nx ||
        static_cast<int>(ny) != s.ny ||
        static_cast<int>(nz) != s.nz) {
        std::ostringstream oss;
        oss << "Grid dimension mismatch in " << path << ": file has ("
            << nz << "," << ny << "," << nx << "), DomainState expects ("
            << s.nz << "," << s.ny << "," << s.nx << ")";
        return set_err(err, oss.str());
    }

    std::size_t nx_stag = 0, ny_stag = 0, nz_stag = 0, nsoil = 0;
    if (get_dim_len_opt(nc.id, "west_east_stag", nx_stag) && static_cast<int>(nx_stag) != s.nx + 1) {
        return set_err(err, "west_east_stag mismatch in " + path);
    }
    if (get_dim_len_opt(nc.id, "south_north_stag", ny_stag) && static_cast<int>(ny_stag) != s.ny + 1) {
        return set_err(err, "south_north_stag mismatch in " + path);
    }
    if (get_dim_len_opt(nc.id, "bottom_top_stag", nz_stag) && static_cast<int>(nz_stag) != s.nz + 1) {
        return set_err(err, "bottom_top_stag mismatch in " + path);
    }
    if (get_dim_len_opt(nc.id, "soil_layers_stag", nsoil) && static_cast<int>(nsoil) != s.num_soil_layers) {
        return set_err(err, "soil_layers_stag mismatch in " + path);
    }

    // Metadata attributes
    double attr_val = 0.0;
    if (get_global_attr_double_opt(nc.id, "DX", attr_val) && attr_val > 0.0) s.dx = static_cast<Real>(attr_val);
    if (get_global_attr_double_opt(nc.id, "DY", attr_val) && attr_val > 0.0) s.dy = static_cast<Real>(attr_val);
    if (get_global_attr_double_opt(nc.id, "CEN_LAT", attr_val)) s.cen_lat = static_cast<Real>(attr_val);
    if (get_global_attr_double_opt(nc.id, "CEN_LON", attr_val)) s.cen_lon = static_cast<Real>(attr_val);
    read_scalar_real_opt(nc.id, "P_TOP", 0, s.p_top);

    std::string tstr;
    if (read_times_string(nc.id, 0, tstr) || get_global_attr_string_opt(nc.id, "START_DATE", tstr)) {
        s.start_time_str = tstr;
    }

    // Read prognostic, base-state, metric, and static variables (Time index 0)
    if (!read_field3d(nc.id, "U", s.u, 0, true, err) ||
        !read_field3d(nc.id, "V", s.v, 0, true, err) ||
        !read_field3d(nc.id, "W", s.w, 0, true, err) ||
        !read_field3d(nc.id, "PH", s.ph, 0, true, err) ||
        !read_field3d(nc.id, "PHB", s.phb, 0, true, err) ||
        !read_field3d(nc.id, "T", s.t, 0, true, err) ||
        !read_field2d(nc.id, "MU", s.mu, 0, true, err) ||
        !read_field2d(nc.id, "MUB", s.mub, 0, true, err) ||
        !read_field3d(nc.id, "P", s.p, 0, true, err) ||
        !read_field3d(nc.id, "PB", s.pb, 0, true, err) ||
        !read_field3d(nc.id, "QVAPOR", s.qv, 0, true, err) ||
        !read_field2d(nc.id, "HGT", s.hgt, 0, true, err) ||
        !read_field2d(nc.id, "MAPFAC_M", s.msft, 0, true, err) ||
        !read_field2d(nc.id, "MAPFAC_U", s.msfu, 0, true, err) ||
        !read_field2d(nc.id, "MAPFAC_V", s.msfv, 0, true, err) ||
        !read_field2d(nc.id, "F", s.f, 0, true, err) ||
        !read_field2d(nc.id, "E", s.e, 0, true, err) ||
        !read_field1d(nc.id, "ZNU", s.znu, 0, true, err) ||
        !read_field1d(nc.id, "ZNW", s.znw, 0, true, err) ||
        !read_field1d(nc.id, "DNW", s.dnw, 0, true, err) ||
        !read_field1d(nc.id, "DN", s.dn, 0, true, err) ||
        !read_field2d(nc.id, "TSK", s.tsk, 0, true, err) ||
        !read_field3d(nc.id, "TSLB", s.tslb, 0, true, err) ||
        !read_field3d(nc.id, "SMOIS", s.smois, 0, true, err) ||
        !read_field2d(nc.id, "XLAND", s.xland, 0, true, err) ||
        !read_field2d_int(nc.id, "IVGTYP", s.ivgtyp, 0, true, err) ||
        !read_field2d_int(nc.id, "ISLTYP", s.isltyp, 0, true, err)) {
        return false;
    }

    // Optional geolocation, soil layer thickness, and WRF v4 hybrid coordinate coefficients
    s.c1h.fill(static_cast<Real>(1.0));
    s.c2h.zero();
    s.c1f.fill(static_cast<Real>(1.0));
    s.c2f.zero();
    read_field1d(nc.id, "C1H", s.c1h, 0, false, err);
    read_field1d(nc.id, "C2H", s.c2h, 0, false, err);
    read_field1d(nc.id, "C1F", s.c1f, 0, false, err);
    read_field1d(nc.id, "C2F", s.c2f, 0, false, err);
    read_field2d(nc.id, "XLAT", s.xlat, 0, false, err);
    read_field2d(nc.id, "XLONG", s.xlong, 0, false, err);
    read_field1d(nc.id, "DZS", s.dzs, 0, false, err);
    read_field2d(nc.id, "EMISS", s.emiss, 0, false, err);

    // Optional albedo: prefer ALBEDO when populated (> 0.01), fallback to ALBBCK, clamp [0.05, 0.85]
    {
        read_field2d(nc.id, "ALBBCK", s.albedo, 0, false, err);
        int alb_varid = -1;
        if (nc_inq_varid(nc.id, "ALBEDO", &alb_varid) == NC_NOERR) {
            Field2D<Real> alb_tmp(s.ny, s.nx);
            if (read_field2d(nc.id, "ALBEDO", alb_tmp, 0, false, err)) {
                const std::size_t n2 = alb_tmp.size();
                const Real* __restrict__ src = alb_tmp.data();
                Real* __restrict__ dst = s.albedo.data();
                Real max_alb = static_cast<Real>(0.0);
                for (std::size_t idx = 0; idx < n2; ++idx) {
                    if (src[idx] > max_alb) max_alb = src[idx];
                }
                if (max_alb > static_cast<Real>(0.01)) {
                    for (std::size_t idx = 0; idx < n2; ++idx) {
                        if (src[idx] > static_cast<Real>(0.0)) dst[idx] = src[idx];
                    }
                }
            }
        }
        Real* __restrict__ ap = s.albedo.data();
        const std::size_t n2 = s.albedo.size();
        for (std::size_t idx = 0; idx < n2; ++idx) {
            ap[idx] = std::clamp(ap[idx], static_cast<Real>(0.05), static_cast<Real>(0.85));
        }
    }

    // Optional Noah-MP 2D land-surface fields with safe physical clamps
    auto clamp_field2d = [](Field2D<Real>& f, Real lo, Real hi) {
        Real* __restrict__ p = f.data();
        const std::size_t n = f.size();
        for (std::size_t i = 0; i < n; ++i) p[i] = std::clamp(p[i], lo, hi);
    };

    read_field2d(nc.id, "VEGFRA", s.vegfra, 0, false, err);
    clamp_field2d(s.vegfra, static_cast<Real>(0.0), static_cast<Real>(100.0));

    {
        int tmn_varid = -1;
        if (nc_inq_varid(nc.id, "TMN", &tmn_varid) == NC_NOERR) {
            if (!read_field2d(nc.id, "TMN", s.tmn, 0, false, err)) return false;
        } else {
            // Fallback to deepest soil layer temperature (TSLB layer 3)
            for (int j = 0; j < s.ny; ++j) {
                for (int i = 0; i < s.nx; ++i) s.tmn(j, i) = s.tslb(3, j, i);
            }
        }
        clamp_field2d(s.tmn, static_cast<Real>(220.0), static_cast<Real>(330.0));
    }

    read_field2d(nc.id, "CANWAT", s.canwat, 0, false, err);
    clamp_field2d(s.canwat, static_cast<Real>(0.0), static_cast<Real>(2.0));

    read_field2d(nc.id, "LAI", s.lai, 0, false, err);
    clamp_field2d(s.lai, static_cast<Real>(0.05), static_cast<Real>(8.0));

    // Optional hydrometeors (absent in initial real.exe files -> zero)
    bool has_hyd = false;
    if (!read_field3d(nc.id, "QCLOUD", s.qc, 0, false, err, &has_hyd)) return false;
    if (!has_hyd) s.qc.zero();
    if (!read_field3d(nc.id, "QRAIN", s.qr, 0, false, err, &has_hyd)) return false;
    if (!has_hyd) s.qr.zero();
    if (!read_field3d(nc.id, "QICE", s.qi, 0, false, err, &has_hyd)) return false;
    if (!has_hyd) s.qi.zero();
    if (!read_field3d(nc.id, "QSNOW", s.qs, 0, false, err, &has_hyd)) return false;
    if (!has_hyd) s.qs.zero();
    if (!read_field3d(nc.id, "QGRAUP", s.qg, 0, false, err, &has_hyd)) return false;
    if (!has_hyd) s.qg.zero();

    // Optional 2-moment number concentrations (# / kg dry air)
    auto read_or_diag_num = [&](const char* var_name, Field3D<Real>& n_field,
                                const Field3D<Real>& q_field, double rho_x, double d_typ) -> bool {
        bool has_n = false;
        if (!read_field3d(nc.id, var_name, n_field, 0, false, err, &has_n)) return false;
        if (!has_n) {
            constexpr double kPiOver6 = 3.14159265358979323846 / 6.0;
            const double inv_mass = 1.0 / (kPiOver6 * rho_x * d_typ * d_typ * d_typ);
            const Real* __restrict__ qp = q_field.data();
            Real* __restrict__ np = n_field.data();
            const std::size_t n = q_field.size();
            for (std::size_t i = 0; i < n; ++i) {
                const double qv = static_cast<double>(qp[i]);
                np[i] = (qv > 1e-12) ? static_cast<Real>(qv * inv_mass) : static_cast<Real>(0.0);
            }
        }
        return true;
    };
    if (!read_or_diag_num("QNR", s.nr, s.qr, 1000.0, 1.0e-3)) return false;
    if (!read_or_diag_num("QNI", s.ni, s.qi, 500.0, 6.0e-5)) return false;
    if (!read_or_diag_num("QNS", s.ns, s.qs, 100.0, 1.0e-3)) return false;
    if (!read_or_diag_num("QNG", s.ng, s.qg, 400.0, 1.0e-3)) return false;

    // Clamp mixing ratios and number concentrations non-negative
    auto clamp_nonneg = [](Field3D<Real>& q) {
        Real* __restrict__ p = q.data();
        const std::size_t n = q.size();
        for (std::size_t i = 0; i < n; ++i) {
            if (p[i] < static_cast<Real>(0.0)) p[i] = static_cast<Real>(0.0);
        }
    };
    clamp_nonneg(s.qv);
    clamp_nonneg(s.qc);
    clamp_nonneg(s.qr);
    clamp_nonneg(s.qi);
    clamp_nonneg(s.qs);
    clamp_nonneg(s.qg);
    clamp_nonneg(s.nr);
    clamp_nonneg(s.ni);
    clamp_nonneg(s.ns);
    clamp_nonneg(s.ng);

    // Derived vertical reciprocal metrics
    for (int k = 0; k < s.nz; ++k) {
        s.rdnw(k) = (s.dnw(k) != static_cast<Real>(0.0))
                        ? (static_cast<Real>(1.0) / s.dnw(k))
                        : static_cast<Real>(0.0);
        s.rdn(k) = (s.dn(k) != static_cast<Real>(0.0))
                       ? (static_cast<Real>(1.0) / s.dn(k))
                       : static_cast<Real>(0.0);
    }

    // Derived column dry mass and thermodynamic/hydrostatic fields
    const double g = static_cast<double>(phys_const::g);
    const double Rd = static_cast<double>(phys_const::Rd);
    const double Rv = static_cast<double>(phys_const::Rv);
    const double kappa = static_cast<double>(phys_const::kappa);
    const double p0 = static_cast<double>(phys_const::p0);
    const double t_off = static_cast<double>(phys_const::t_base_offset);
    const double rv_over_rd = Rv / Rd;

    for (int j = 0; j < s.ny; ++j) {
        for (int i = 0; i < s.nx; ++i) {
            const double mub_ij = static_cast<double>(s.mub(j, i));
            const double mut_ij = mub_ij + static_cast<double>(s.mu(j, i));
            s.mut(j, i) = static_cast<Real>(mut_ij);

            for (int k = 0; k < s.nz; ++k) {
                const double rdnw_k = static_cast<double>(s.rdnw(k));
                const double dphb = static_cast<double>(s.phb(k + 1, j, i)) -
                                    static_cast<double>(s.phb(k, j, i));
                const double dph = (static_cast<double>(s.ph(k + 1, j, i)) +
                                    static_cast<double>(s.phb(k + 1, j, i))) -
                                   (static_cast<double>(s.ph(k, j, i)) +
                                    static_cast<double>(s.phb(k, j, i)));

                const double pb_k = std::max(1.0, static_cast<double>(s.pb(k, j, i)));
                const double p_full = std::max(1.0, pb_k + static_cast<double>(s.p(k, j, i)));
                const double theta = std::max(50.0, static_cast<double>(s.t(k, j, i)) + t_off);
                const double tk = theta * std::pow(p_full / p0, kappa);
                const double qv_k = static_cast<double>(s.qv(k, j, i));

                const double mub_hyb = static_cast<double>(s.c1h(k)) * mub_ij + static_cast<double>(s.c2h(k));
                const double mut_hyb = static_cast<double>(s.c1h(k)) * mut_ij + static_cast<double>(s.c2h(k));
                double alb_k = (mub_hyb > 1.0 && std::abs(rdnw_k) > 0.0) ? (-dphb * rdnw_k / mub_hyb) : 0.0;
                if (!(alb_k > 0.0 && std::isfinite(alb_k))) {
                    const double tb = theta * std::pow(pb_k / p0, kappa);
                    alb_k = Rd * tb / pb_k;
                }
                double alt_k = (mut_hyb > 1.0 && std::abs(rdnw_k) > 0.0) ? (-dph * rdnw_k / mut_hyb) : 0.0;
                if (!(alt_k > 0.0 && std::isfinite(alt_k))) {
                    alt_k = Rd * tk * (1.0 + rv_over_rd * qv_k) / p_full;
                }

                s.alb(k, j, i) = static_cast<Real>(alb_k);
                s.alt(k, j, i) = static_cast<Real>(alt_k);
                s.al(k, j, i) = static_cast<Real>(alt_k - alb_k);
                s.rho(k, j, i) = static_cast<Real>((1.0 + qv_k) / alt_k);
                s.temp(k, j, i) = static_cast<Real>(tk);
                const double z_mid = 0.5 * ((static_cast<double>(s.ph(k, j, i)) +
                                             static_cast<double>(s.phb(k, j, i))) +
                                            (static_cast<double>(s.ph(k + 1, j, i)) +
                                             static_cast<double>(s.phb(k + 1, j, i)))) / g;
                s.z(k, j, i) = static_cast<Real>(z_mid);
            }

            // Surface pressure, 2-m temperature, and 10-m wind diagnostics
            const double p_low = static_cast<double>(s.pb(0, j, i)) + static_cast<double>(s.p(0, j, i));
            const double dz0 = std::max(0.0, static_cast<double>(s.z(0, j, i)) - static_cast<double>(s.hgt(j, i)));
            const double ps = p_low + static_cast<double>(s.rho(0, j, i)) * g * dz0;
            s.psfc(j, i) = static_cast<Real>(ps > 100.0 ? ps : (static_cast<double>(s.p_top) + mut_ij));
            s.t2(j, i) = static_cast<Real>(0.5 * (static_cast<double>(s.tsk(j, i)) +
                                                  static_cast<double>(s.temp(0, j, i))));
            s.u10(j, i) = static_cast<Real>(0.5) * (s.u(0, j, i) + s.u(0, j, i + 1));
            s.v10(j, i) = static_cast<Real>(0.5) * (s.v(0, j, i) + s.v(0, j + 1, i));
        }
    }

    // Zero tendencies and accumulated fields not always present in wrfinput
    s.ww.zero();
    s.eddy_k.zero();
    s.rainc.zero();
    s.rainnc.zero();
    s.hfx.zero();
    s.qfx.zero();
    s.swdown.zero();
    s.glw.zero();
    s.lw_tend.zero();
    s.sw_tend.zero();
    s.pbl_t_tend.zero();
    s.pbl_u_tend.zero();
    s.pbl_v_tend.zero();
    s.pbl_qv_tend.zero();
    s.cu_t_tend.zero();
    s.cu_qv_tend.zero();
    s.cu_qc_tend.zero();

    // Optional initial fields if present in wrfinput
    read_field2d(nc.id, "PSFC", s.psfc, 0, false, err);
    read_field2d(nc.id, "T2", s.t2, 0, false, err);
    read_field2d(nc.id, "U10", s.u10, 0, false, err);
    read_field2d(nc.id, "V10", s.v10, 0, false, err);
    read_field2d(nc.id, "RAINC", s.rainc, 0, false, err);
    read_field2d(nc.id, "RAINNC", s.rainnc, 0, false, err);
    read_field2d(nc.id, "UST", s.ust, 0, false, err);
    read_field2d(nc.id, "PBLH", s.pblh, 0, false, err);

    s.sim_time_s = 0.0;
    s.sync_all_to_device();
    return true;
}

bool load_wrfbdy(
    const std::string& path,
    BoundaryData& bdy,
    double interval_seconds,
    std::string* err,
    int time_slice) {
    int raw_ncid = -1;
    if (!nc_ok(nc_open(path.c_str(), NC_NOWRITE, &raw_ncid), "nc_open(" + path + ")", err)) {
        return false;
    }
    NcHandle nc(raw_ncid);

    std::size_t n_times = 0, bw = 0, nx = 0, ny = 0, nz = 0;
    if (!get_dim_len_req(nc.id, "Time", n_times, err) ||
        !get_dim_len_req(nc.id, "bdy_width", bw, err) ||
        !get_dim_len_req(nc.id, "west_east", nx, err) ||
        !get_dim_len_req(nc.id, "south_north", ny, err) ||
        !get_dim_len_req(nc.id, "bottom_top", nz, err)) {
        return false;
    }
    if (time_slice < 0 || static_cast<std::size_t>(time_slice) >= n_times) {
        std::ostringstream oss;
        oss << "Requested wrfbdy time_slice=" << time_slice
            << " out of range [0, " << n_times << ")";
        return set_err(err, oss.str());
    }

    const int ibw = static_cast<int>(bw);
    const int inz = static_cast<int>(nz);
    const int iny = static_cast<int>(ny);
    const int inx = static_cast<int>(nx);

    if (!bdy.u.allocated() ||
        bdy.spec_bdy_width != ibw ||
        bdy.nz != inz || bdy.ny != iny || bdy.nx != inx) {
        bdy.spec_bdy_width = ibw;
        bdy.nz = inz;
        bdy.ny = iny;
        bdy.nx = inx;
        bdy.u.allocate(ibw, inz, iny, inx + 1);
        bdy.v.allocate(ibw, inz, iny + 1, inx);
        bdy.w.allocate(ibw, inz + 1, iny, inx);
        bdy.ph.allocate(ibw, inz + 1, iny, inx);
        bdy.t.allocate(ibw, inz, iny, inx);
        bdy.mu.allocate(ibw, iny, inx);
        bdy.qv.allocate(ibw, inz, iny, inx);
    }

    // WRF wrfbdy_d01 NetCDF layout (C row-major order):
    //   _BXS/_BXE/_BTXS/_BTXE: (Time, bdy_width, bottom_top[_stag], south_north[_stag])
    //   _BYS/_BYE/_BTYS/_BTYE: (Time, bdy_width, bottom_top[_stag], west_east[_stag])
    //   MU_*:                  (Time, bdy_width, south_north) / (Time, bdy_width, west_east)
    if (!read_slab3d(nc.id, "U", bdy.u, time_slice, err) ||
        !read_slab3d(nc.id, "V", bdy.v, time_slice, err) ||
        !read_slab3d(nc.id, "W", bdy.w, time_slice, err) ||
        !read_slab3d(nc.id, "PH", bdy.ph, time_slice, err) ||
        !read_slab3d(nc.id, "T", bdy.t, time_slice, err) ||
        !read_slab2d(nc.id, "MU", bdy.mu, time_slice, err) ||
        !read_slab3d(nc.id, "QVAPOR", bdy.qv, time_slice, err)) {
        return false;
    }

    bdy.num_times = static_cast<int>(n_times);
    bdy.current_slice = time_slice;
    bdy.interval_seconds = interval_seconds;
    bdy.slice_start_time_s = static_cast<double>(time_slice) * interval_seconds;
    bdy.loaded = true;
    bdy.sync_to_device();
    return true;
}

bool check_state_finite(const DomainState& s, std::string& msg) {
    msg.clear();
    // Prognostic fields
    if (!check_array_finite(s.u, "u", s.nz, s.ny, s.nx + 1, msg)) return false;
    if (!check_array_finite(s.v, "v", s.nz, s.ny + 1, s.nx, msg)) return false;
    if (!check_array_finite(s.w, "w", s.nz + 1, s.ny, s.nx, msg)) return false;
    if (!check_array_finite(s.ph, "ph", s.nz + 1, s.ny, s.nx, msg)) return false;
    if (!check_array_finite(s.t, "t", s.nz, s.ny, s.nx, msg)) return false;
    if (!check_array_finite(s.mu, "mu", 1, s.ny, s.nx, msg)) return false;
    if (!check_array_finite(s.qv, "qv", s.nz, s.ny, s.nx, msg)) return false;
    if (!check_array_finite(s.qc, "qc", s.nz, s.ny, s.nx, msg)) return false;
    if (!check_array_finite(s.qr, "qr", s.nz, s.ny, s.nx, msg)) return false;
    if (!check_array_finite(s.qi, "qi", s.nz, s.ny, s.nx, msg)) return false;
    if (!check_array_finite(s.qs, "qs", s.nz, s.ny, s.nx, msg)) return false;
    if (!check_array_finite(s.qg, "qg", s.nz, s.ny, s.nx, msg)) return false;
    if (!check_array_finite(s.nr, "nr", s.nz, s.ny, s.nx, msg)) return false;
    if (!check_array_finite(s.ni, "ni", s.nz, s.ny, s.nx, msg)) return false;
    if (!check_array_finite(s.ns, "ns", s.nz, s.ny, s.nx, msg)) return false;
    if (!check_array_finite(s.ng, "ng", s.nz, s.ny, s.nx, msg)) return false;

    // Key diagnostic and land-surface fields
    if (!check_array_finite(s.vegfra, "vegfra", 1, s.ny, s.nx, msg)) return false;
    if (!check_array_finite(s.tmn, "tmn", 1, s.ny, s.nx, msg)) return false;
    if (!check_array_finite(s.canwat, "canwat", 1, s.ny, s.nx, msg)) return false;
    if (!check_array_finite(s.lai, "lai", 1, s.ny, s.nx, msg)) return false;
    if (!check_array_finite(s.mut, "mut", 1, s.ny, s.nx, msg)) return false;
    if (!check_array_finite(s.p, "p", s.nz, s.ny, s.nx, msg)) return false;
    if (!check_array_finite(s.al, "al", s.nz, s.ny, s.nx, msg)) return false;
    if (!check_array_finite(s.alt, "alt", s.nz, s.ny, s.nx, msg)) return false;
    if (!check_array_finite(s.rho, "rho", s.nz, s.ny, s.nx, msg)) return false;
    if (!check_array_finite(s.z, "z", s.nz, s.ny, s.nx, msg)) return false;
    if (!check_array_finite(s.temp, "temp", s.nz, s.ny, s.nx, msg)) return false;
    if (!check_array_finite(s.psfc, "psfc", 1, s.ny, s.nx, msg)) return false;
    if (!check_array_finite(s.t2, "t2", 1, s.ny, s.nx, msg)) return false;
    if (!check_array_finite(s.u10, "u10", 1, s.ny, s.nx, msg)) return false;
    if (!check_array_finite(s.v10, "v10", 1, s.ny, s.nx, msg)) return false;
    if (!check_array_finite(s.tsk, "tsk", 1, s.ny, s.nx, msg)) return false;
    if (!check_array_finite(s.rainc, "rainc", 1, s.ny, s.nx, msg)) return false;
    if (!check_array_finite(s.rainnc, "rainnc", 1, s.ny, s.nx, msg)) return false;
    if (!check_array_finite(s.hfx, "hfx", 1, s.ny, s.nx, msg)) return false;
    if (!check_array_finite(s.qfx, "qfx", 1, s.ny, s.nx, msg)) return false;
    if (!check_array_finite(s.ust, "ust", 1, s.ny, s.nx, msg)) return false;
    if (!check_array_finite(s.pblh, "pblh", 1, s.ny, s.nx, msg)) return false;
    return true;
}

WrfOutWriter::WrfOutWriter(const DomainConfig& cfg, const std::string& output_dir, bool enabled)
    : cfg_(cfg), output_dir_(output_dir), enabled_(enabled) {}

WrfOutWriter::~WrfOutWriter() {
    close();
}

WrfOutWriter::WrfOutWriter(WrfOutWriter&& other) noexcept
    : cfg_(other.cfg_),
      output_dir_(std::move(other.output_dir_)),
      current_path_(std::move(other.current_path_)),
      enabled_(other.enabled_),
      ncid_(other.ncid_),
      frame_in_file_(other.frame_in_file_),
      total_frames_(other.total_frames_),
      var_times_(other.var_times_),
      var_t2_(other.var_t2_),
      var_u10_(other.var_u10_),
      var_v10_(other.var_v10_),
      var_w_(other.var_w_),
      var_t_(other.var_t_),
      var_qv_(other.var_qv_),
      var_qc_(other.var_qc_),
      var_qr_(other.var_qr_),
      var_qi_(other.var_qi_),
      var_qs_(other.var_qs_),
      var_qg_(other.var_qg_),
      var_rainc_(other.var_rainc_),
      var_rainnc_(other.var_rainnc_),
      var_psfc_(other.var_psfc_),
      var_swdown_(other.var_swdown_),
      var_glw_(other.var_glw_),
      var_hfx_(other.var_hfx_),
      var_qfx_(other.var_qfx_),
      var_tsk_(other.var_tsk_),
      var_pblh_(other.var_pblh_) {
    other.ncid_ = -1;
    other.enabled_ = false;
    other.frame_in_file_ = 0;
    other.total_frames_ = 0;
}

WrfOutWriter& WrfOutWriter::operator=(WrfOutWriter&& other) noexcept {
    if (this != &other) {
        close();
        cfg_ = other.cfg_;
        output_dir_ = std::move(other.output_dir_);
        current_path_ = std::move(other.current_path_);
        enabled_ = other.enabled_;
        ncid_ = other.ncid_;
        frame_in_file_ = other.frame_in_file_;
        total_frames_ = other.total_frames_;
        var_times_ = other.var_times_;
        var_t2_ = other.var_t2_;
        var_u10_ = other.var_u10_;
        var_v10_ = other.var_v10_;
        var_w_ = other.var_w_;
        var_t_ = other.var_t_;
        var_qv_ = other.var_qv_;
        var_qc_ = other.var_qc_;
        var_qr_ = other.var_qr_;
        var_qi_ = other.var_qi_;
        var_qs_ = other.var_qs_;
        var_qg_ = other.var_qg_;
        var_rainc_ = other.var_rainc_;
        var_rainnc_ = other.var_rainnc_;
        var_psfc_ = other.var_psfc_;
        var_swdown_ = other.var_swdown_;
        var_glw_ = other.var_glw_;
        var_hfx_ = other.var_hfx_;
        var_qfx_ = other.var_qfx_;
        var_tsk_ = other.var_tsk_;
        var_pblh_ = other.var_pblh_;
        other.ncid_ = -1;
        other.enabled_ = false;
        other.frame_in_file_ = 0;
        other.total_frames_ = 0;
    }
    return *this;
}

void WrfOutWriter::close() {
    if (ncid_ >= 0) {
        nc_close(ncid_);
        ncid_ = -1;
    }
    frame_in_file_ = 0;
}

bool WrfOutWriter::open_next_file(const DomainState& s, double sim_time_s, std::string* err) {
    close();

    const std::string tstr = format_time_str(s.start_time_str, sim_time_s);
    char fname[128];
    std::snprintf(fname, sizeof(fname), "wrfout_d%02d_%s.nc", cfg_.id, tstr.c_str());
    current_path_ = output_dir_.empty() ? std::string(fname) : (output_dir_ + "/" + fname);

    int ncid = -1;
    if (!nc_ok(nc_create(current_path_.c_str(), NC_CLOBBER | NC_64BIT_OFFSET, &ncid),
               "nc_create(" + current_path_ + ")", err)) {
        return false;
    }
    ncid_ = ncid;

    int dim_time = -1, dim_datestr = -1, dim_we = -1, dim_sn = -1, dim_bt = -1, dim_bt_stag = -1;
    if (!nc_ok(nc_def_dim(ncid_, "Time", NC_UNLIMITED, &dim_time), "def Time", err) ||
        !nc_ok(nc_def_dim(ncid_, "DateStrLen", 19, &dim_datestr), "def DateStrLen", err) ||
        !nc_ok(nc_def_dim(ncid_, "west_east", static_cast<std::size_t>(s.nx), &dim_we), "def west_east", err) ||
        !nc_ok(nc_def_dim(ncid_, "south_north", static_cast<std::size_t>(s.ny), &dim_sn), "def south_north", err) ||
        !nc_ok(nc_def_dim(ncid_, "bottom_top", static_cast<std::size_t>(s.nz), &dim_bt), "def bottom_top", err) ||
        !nc_ok(nc_def_dim(ncid_, "bottom_top_stag", static_cast<std::size_t>(s.nz + 1), &dim_bt_stag),
               "def bottom_top_stag", err)) {
        close();
        return false;
    }

    const int dims_time[2] = {dim_time, dim_datestr};
    const int dims_2d[3] = {dim_time, dim_sn, dim_we};
    const int dims_3d[4] = {dim_time, dim_bt, dim_sn, dim_we};
    const int dims_3d_w[4] = {dim_time, dim_bt_stag, dim_sn, dim_we};

    if (!nc_ok(nc_def_var(ncid_, "Times", NC_CHAR, 2, dims_time, &var_times_), "def Times", err) ||
        !define_var_float(ncid_, "T2", 3, dims_2d, "K", "TEMP at 2 M", var_t2_, err) ||
        !define_var_float(ncid_, "U10", 3, dims_2d, "m s-1", "U at 10 M", var_u10_, err) ||
        !define_var_float(ncid_, "V10", 3, dims_2d, "m s-1", "V at 10 M", var_v10_, err) ||
        !define_var_float(ncid_, "W", 4, dims_3d_w, "m s-1", "z-wind component", var_w_, err) ||
        !define_var_float(ncid_, "T", 4, dims_3d, "K", "perturbation potential temperature theta-t0", var_t_, err) ||
        !define_var_float(ncid_, "QVAPOR", 4, dims_3d, "kg kg-1", "Water vapor mixing ratio", var_qv_, err) ||
        !define_var_float(ncid_, "QCLOUD", 4, dims_3d, "kg kg-1", "Cloud water mixing ratio", var_qc_, err) ||
        !define_var_float(ncid_, "QRAIN", 4, dims_3d, "kg kg-1", "Rain water mixing ratio", var_qr_, err) ||
        !define_var_float(ncid_, "QICE", 4, dims_3d, "kg kg-1", "Ice mixing ratio", var_qi_, err) ||
        !define_var_float(ncid_, "QSNOW", 4, dims_3d, "kg kg-1", "Snow mixing ratio", var_qs_, err) ||
        !define_var_float(ncid_, "QGRAUP", 4, dims_3d, "kg kg-1", "Graupel mixing ratio", var_qg_, err) ||
        !define_var_float(ncid_, "RAINC", 3, dims_2d, "mm", "ACCUMULATED TOTAL CUMULUS PRECIPITATION", var_rainc_, err) ||
        !define_var_float(ncid_, "RAINNC", 3, dims_2d, "mm", "ACCUMULATED TOTAL GRID SCALE PRECIPITATION", var_rainnc_, err) ||
        !define_var_float(ncid_, "PSFC", 3, dims_2d, "Pa", "SFC PRESSURE", var_psfc_, err) ||
        !define_var_float(ncid_, "SWDOWN", 3, dims_2d, "W m-2", "DOWNWARD SHORT WAVE FLUX AT GROUND SURFACE", var_swdown_, err) ||
        !define_var_float(ncid_, "GLW", 3, dims_2d, "W m-2", "DOWNWARD LONG WAVE FLUX AT GROUND SURFACE", var_glw_, err) ||
        !define_var_float(ncid_, "HFX", 3, dims_2d, "W m-2", "UPWARD HEAT FLUX AT THE SURFACE", var_hfx_, err) ||
        !define_var_float(ncid_, "QFX", 3, dims_2d, "kg m-2 s-1", "UPWARD MOISTURE FLUX AT THE SURFACE", var_qfx_, err) ||
        !define_var_float(ncid_, "TSK", 3, dims_2d, "K", "SURFACE SKIN TEMPERATURE", var_tsk_, err) ||
        !define_var_float(ncid_, "PBLH", 3, dims_2d, "m", "PBL HEIGHT", var_pblh_, err)) {
        close();
        return false;
    }

    // Global WRF-compatible metadata attributes
    const char* title = "OUTPUT FROM WRF-CPP C++20 REWRITE";
    nc_put_att_text(ncid_, NC_GLOBAL, "TITLE", std::strlen(title), title);
    nc_put_att_text(ncid_, NC_GLOBAL, "START_DATE", s.start_time_str.size(), s.start_time_str.c_str());
    const float dx_f = static_cast<float>(s.dx);
    const float dy_f = static_cast<float>(s.dy);
    const float clat_f = static_cast<float>(s.cen_lat);
    const float clon_f = static_cast<float>(s.cen_lon);
    nc_put_att_float(ncid_, NC_GLOBAL, "DX", NC_FLOAT, 1, &dx_f);
    nc_put_att_float(ncid_, NC_GLOBAL, "DY", NC_FLOAT, 1, &dy_f);
    nc_put_att_float(ncid_, NC_GLOBAL, "CEN_LAT", NC_FLOAT, 1, &clat_f);
    nc_put_att_float(ncid_, NC_GLOBAL, "CEN_LON", NC_FLOAT, 1, &clon_f);
    nc_put_att_int(ncid_, NC_GLOBAL, "GRID_ID", NC_INT, 1, &cfg_.id);
    nc_put_att_int(ncid_, NC_GLOBAL, "PARENT_ID", NC_INT, 1, &cfg_.parent_id);
    nc_put_att_int(ncid_, NC_GLOBAL, "PARENT_GRID_RATIO", NC_INT, 1, &cfg_.parent_grid_ratio);

    if (!nc_ok(nc_enddef(ncid_), "nc_enddef", err)) {
        close();
        return false;
    }

    frame_in_file_ = 0;
    return true;
}

bool WrfOutWriter::write_frame(const DomainState& s, double sim_time_s, std::string* err) {
    if (!enabled_) return true;

    const int max_frames = std::max(1, cfg_.frames_per_outfile);
    if (ncid_ < 0 || frame_in_file_ >= max_frames) {
        if (!open_next_file(s, sim_time_s, err)) return false;
    }

    const std::size_t idx = static_cast<std::size_t>(frame_in_file_);
    const std::string tstr = format_time_str(s.start_time_str, sim_time_s);
    char tbuf[19];
    std::memset(tbuf, ' ', sizeof(tbuf));
    std::memcpy(tbuf, tstr.data(), std::min(tstr.size(), sizeof(tbuf)));
    std::size_t tstart[2] = {idx, 0};
    std::size_t tcount[2] = {1, 19};
    if (!nc_ok(nc_put_vara_text(ncid_, var_times_, tstart, tcount, tbuf), "write Times", err)) {
        return false;
    }

    std::vector<float> scratch;
    if constexpr (!kIsHostExec) {
        DomainState& s_mut = const_cast<DomainState&>(s);
        s_mut.sync_outputs_to_host();
    }
    if (!write_field2d_float(ncid_, var_t2_, idx, s.t2, scratch, "T2", err) ||
        !write_field2d_float(ncid_, var_u10_, idx, s.u10, scratch, "U10", err) ||
        !write_field2d_float(ncid_, var_v10_, idx, s.v10, scratch, "V10", err) ||
        !write_field3d_float(ncid_, var_w_, idx, s.w, scratch, "W", err) ||
        !write_field3d_float(ncid_, var_t_, idx, s.t, scratch, "T", err) ||
        !write_field3d_float(ncid_, var_qv_, idx, s.qv, scratch, "QVAPOR", err) ||
        !write_field3d_float(ncid_, var_qc_, idx, s.qc, scratch, "QCLOUD", err) ||
        !write_field3d_float(ncid_, var_qr_, idx, s.qr, scratch, "QRAIN", err) ||
        !write_field3d_float(ncid_, var_qi_, idx, s.qi, scratch, "QICE", err) ||
        !write_field3d_float(ncid_, var_qs_, idx, s.qs, scratch, "QSNOW", err) ||
        !write_field3d_float(ncid_, var_qg_, idx, s.qg, scratch, "QGRAUP", err) ||
        !write_field2d_float(ncid_, var_rainc_, idx, s.rainc, scratch, "RAINC", err) ||
        !write_field2d_float(ncid_, var_rainnc_, idx, s.rainnc, scratch, "RAINNC", err) ||
        !write_field2d_float(ncid_, var_psfc_, idx, s.psfc, scratch, "PSFC", err) ||
        !write_field2d_float(ncid_, var_swdown_, idx, s.swdown, scratch, "SWDOWN", err) ||
        !write_field2d_float(ncid_, var_glw_, idx, s.glw, scratch, "GLW", err) ||
        !write_field2d_float(ncid_, var_hfx_, idx, s.hfx, scratch, "HFX", err) ||
        !write_field2d_float(ncid_, var_qfx_, idx, s.qfx, scratch, "QFX", err) ||
        !write_field2d_float(ncid_, var_tsk_, idx, s.tsk, scratch, "TSK", err) ||
        !write_field2d_float(ncid_, var_pblh_, idx, s.pblh, scratch, "PBLH", err)) {
        return false;
    }

    nc_sync(ncid_);
    ++frame_in_file_;
    ++total_frames_;
    return true;
}

}  // namespace wrf
