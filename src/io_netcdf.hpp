#pragma once

#include <string>

#include "boundary.hpp"
#include "config.hpp"
#include "state.hpp"

namespace wrf {

/// Load initial atmospheric, terrain, soil, and base-state fields from a WRF `wrfinput_d0X` NetCDF file.
/// Returns true on success; populates `err` on failure if non-null.
bool load_wrfinput(const std::string& path, DomainState& s, std::string* err = nullptr);

/// Load the first time slice of lateral boundary slabs and tendencies from a WRF `wrfbdy_d01` NetCDF file.
/// Returns true on success; populates `err` on failure if non-null.
bool load_wrfbdy(
    const std::string& path,
    BoundaryData& bdy,
    double interval_seconds,
    std::string* err = nullptr,
    int time_slice = 0);

/// Sanity-check all prognostic and key diagnostic fields for NaN/Inf and extreme unphysical values.
/// Returns true when the state is finite and healthy; otherwise false with reason in `msg`.
bool check_state_finite(const DomainState& s, std::string& msg);

/// WRF-compatible NetCDF history writer (`wrfout_d01_*.nc`, `wrfout_d02_*.nc`).
/// Writes variables: T2, U10, V10, W, T, QVAPOR, QCLOUD, QRAIN, QICE, QSNOW, QGRAUP, RAINC, RAINNC, PSFC,
/// SWDOWN, GLW, HFX, QFX, TSK, PBLH.
class WrfOutWriter {
public:
    WrfOutWriter() = default;
    WrfOutWriter(const DomainConfig& cfg, const std::string& output_dir, bool enabled = true);
    ~WrfOutWriter();

    WrfOutWriter(const WrfOutWriter&) = delete;
    WrfOutWriter& operator=(const WrfOutWriter&) = delete;
    WrfOutWriter(WrfOutWriter&& other) noexcept;
    WrfOutWriter& operator=(WrfOutWriter&& other) noexcept;

    /// Append one history frame to the active NetCDF output file (rotating every `frames_per_outfile`).
    bool write_frame(const DomainState& s, double sim_time_s, std::string* err = nullptr);

    /// Close the currently open NetCDF file, if any.
    void close();

    const std::string& current_filepath() const noexcept { return current_path_; }
    int frames_written() const noexcept { return total_frames_; }
    bool enabled() const noexcept { return enabled_; }

private:
    bool open_next_file(const DomainState& s, double sim_time_s, std::string* err);

    DomainConfig cfg_{};
    std::string output_dir_;
    std::string current_path_;
    bool enabled_ = false;
    int ncid_ = -1;
    int frame_in_file_ = 0;
    int total_frames_ = 0;

    // Cached NetCDF variable IDs (valid when ncid_ >= 0)
    int var_times_ = -1;
    int var_t2_ = -1;
    int var_u10_ = -1;
    int var_v10_ = -1;
    int var_w_ = -1;
    int var_t_ = -1;
    int var_qv_ = -1;
    int var_qc_ = -1;
    int var_qr_ = -1;
    int var_qi_ = -1;
    int var_qs_ = -1;
    int var_qg_ = -1;
    int var_rainc_ = -1;
    int var_rainnc_ = -1;
    int var_psfc_ = -1;
    int var_swdown_ = -1;
    int var_glw_ = -1;
    int var_hfx_ = -1;
    int var_qfx_ = -1;
    int var_tsk_ = -1;
    int var_pblh_ = -1;
};

}  // namespace wrf
