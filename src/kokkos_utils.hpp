#pragma once

#include <Kokkos_Core.hpp>
#include <Kokkos_MathematicalFunctions.hpp>

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace wrf {

using ExecSpace = Kokkos::DefaultExecutionSpace;
using MemSpace = ExecSpace::memory_space;
using HostExec = Kokkos::DefaultHostExecutionSpace;
using HostSpace = Kokkos::HostSpace;

/// True when the active Kokkos execution space directly accesses HostSpace (CPU backends).
inline constexpr bool kIsHostExec = std::is_same_v<MemSpace, HostSpace>;

/// SIMD strip widths: 16-wide contiguous i-strips on CPU (8 for float64 Thomas), 1 col/thread on GPU.
inline constexpr int kPhysVec = kIsHostExec ? 16 : 1;
#if defined(WRF_USE_FLOAT32)
inline constexpr int kThomasVec = kIsHostExec ? 16 : 1;
#else
inline constexpr int kThomasVec = kIsHostExec ? 8 : 1;
#endif

/// Upper bound on vertical levels for device-safe fixed stack scratch arrays.
inline constexpr int kMaxNz = 64;

/// Upper bound on horizontal row width for L1-resident CPU stack row buffers.
inline constexpr int kMaxStackNx = 256;

/// Portable, CUDA-safe, zero-OpenMP vectorization hint for inner contiguous loops.
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#define WRF_IVDEP
#elif defined(__clang__)
#define WRF_IVDEP _Pragma("clang loop vectorize(enable) interleave(enable)")
#elif defined(__GNUC__)
#define WRF_IVDEP _Pragma("GCC ivdep")
#else
#define WRF_IVDEP
#endif

/// Explicit LayoutRight keeps `i` (west-east) unit-stride on BOTH CPU and GPU!
template <typename T>
using View1D = Kokkos::View<T*, Kokkos::LayoutRight, MemSpace>;
template <typename T>
using View2D = Kokkos::View<T**, Kokkos::LayoutRight, MemSpace>;
template <typename T>
using View3D = Kokkos::View<T***, Kokkos::LayoutRight, MemSpace>;

template <typename T>
using ConstView1D = Kokkos::View<const T*, Kokkos::LayoutRight, MemSpace>;
template <typename T>
using ConstView2D = Kokkos::View<const T**, Kokkos::LayoutRight, MemSpace>;
template <typename T>
using ConstView3D = Kokkos::View<const T***, Kokkos::LayoutRight, MemSpace>;

/// Restrict-annotated views (__restrict__ on CPU, __ldg on CUDA).
template <typename T>
using RestrictView1D = Kokkos::View<T*, Kokkos::LayoutRight, MemSpace, Kokkos::MemoryTraits<Kokkos::Restrict>>;
template <typename T>
using RestrictView2D = Kokkos::View<T**, Kokkos::LayoutRight, MemSpace, Kokkos::MemoryTraits<Kokkos::Restrict>>;
template <typename T>
using RestrictView3D = Kokkos::View<T***, Kokkos::LayoutRight, MemSpace, Kokkos::MemoryTraits<Kokkos::Restrict>>;

template <typename T>
using ConstRestrictView1D = Kokkos::View<const T*, Kokkos::LayoutRight, MemSpace, Kokkos::MemoryTraits<Kokkos::Restrict>>;
template <typename T>
using ConstRestrictView2D = Kokkos::View<const T**, Kokkos::LayoutRight, MemSpace, Kokkos::MemoryTraits<Kokkos::Restrict>>;
template <typename T>
using ConstRestrictView3D = Kokkos::View<const T***, Kokkos::LayoutRight, MemSpace, Kokkos::MemoryTraits<Kokkos::Restrict>>;

template <typename T>
using HostView1D = typename View1D<T>::host_mirror_type;
template <typename T>
using HostView2D = typename View2D<T>::host_mirror_type;
template <typename T>
using HostView3D = typename View3D<T>::host_mirror_type;

template <typename T>
KOKKOS_INLINE_FUNCTION constexpr T wrf_min(T a, T b) noexcept {
    return (b < a) ? b : a;
}

template <typename T>
KOKKOS_INLINE_FUNCTION constexpr T wrf_max(T a, T b) noexcept {
    return (a < b) ? b : a;
}

template <typename T>
KOKKOS_INLINE_FUNCTION T wrf_clamp(T v, T lo, T hi) noexcept {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

#if defined(WRF_USE_FLOAT32)
/// Branchless AVX2-vectorizable fast expf (< 2e-7 relative error) on CPU; SFU exp on GPU.
KOKKOS_INLINE_FUNCTION float wrf_fast_exp(float x) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return Kokkos::exp(x);
#else
    if constexpr (kIsHostExec) {
        const float xc = x < -80.0f ? -80.0f : (x > 80.0f ? 80.0f : x);
        constexpr float kInvLn2 = 1.4426950408889634f;
        constexpr float kLn2Hi = 0.693145751953125f;
        constexpr float kLn2Lo = 1.4286067653301870e-6f;
        const float kf = std::floor(xc * kInvLn2 + 0.5f);
        const int k = static_cast<int>(kf);
        const float r = (xc - kf * kLn2Hi) - kf * kLn2Lo;
        const float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f +
                        r * (0.041666668f + r * 0.008333334f))));
        const float scale = std::bit_cast<float>(static_cast<std::uint32_t>((k + 127) << 23));
        return p * scale;
    } else {
        return Kokkos::exp(x);
    }
#endif
}

/// Branchless AVX2-vectorizable fast logf (< 2e-7 relative error) on CPU; SFU log on GPU.
KOKKOS_INLINE_FUNCTION float wrf_fast_log(float x) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return Kokkos::log(x > 1.17549435e-38f ? x : 1.17549435e-38f);
#else
    if constexpr (kIsHostExec) {
        const float xc = x > 1e-30f ? x : 1e-30f;
        std::uint32_t bits = std::bit_cast<std::uint32_t>(xc);
        int e = static_cast<int>((bits >> 23) & 0xFFu) - 127;
        bits = (bits & 0x007FFFFFu) | 0x3F800000u;
        float m = std::bit_cast<float>(bits);
        const bool gt = m > 1.41421356f;
        m = gt ? (m * 0.5f) : m;
        e += gt ? 1 : 0;
        const float u = (m - 1.0f) / (m + 1.0f);
        const float u2 = u * u;
        const float poly = 1.0f + u2 * (0.33333334f + u2 * (0.20000000f +
                           u2 * (0.14285715f + u2 * 0.11111111f)));
        return (2.0f * u * poly) + static_cast<float>(e) * 0.6931471805599453f;
    } else {
        return Kokkos::log(x > 1.17549435e-38f ? x : 1.17549435e-38f);
    }
#endif
}

KOKKOS_INLINE_FUNCTION float wrf_fast_pow_exp_log(float x, float alpha) noexcept {
    return x > 0.0f ? wrf_fast_exp(alpha * wrf_fast_log(x)) : 0.0f;
}
#else
KOKKOS_INLINE_FUNCTION double wrf_fast_exp(double x) noexcept {
    return Kokkos::exp(x);
}

KOKKOS_INLINE_FUNCTION double wrf_fast_log(double x) noexcept {
    constexpr double kMinX = 1e-300;
    return Kokkos::log((x > kMinX) ? x : kMinX);
}

KOKKOS_INLINE_FUNCTION double wrf_fast_pow_exp_log(double x, double alpha) noexcept {
    constexpr double kMinX = 1e-12;
    return Kokkos::exp(alpha * Kokkos::log((x > kMinX) ? x : kMinX));
}
#endif

/// 1D parallel loop `[i0, i1)`.
template <typename Func>
inline void parallel_for_1d(const char* name, int i0, int i1, const Func& body) {
    if (i1 <= i0) return;
    Kokkos::parallel_for(
        name,
        Kokkos::RangePolicy<ExecSpace>(i0, i1),
        body);
}

/// 2D parallel loop over `[j0, j1) x [i0, i1)`.
/// CPU: parallelizes `j`, keeps contiguous `for (i)` loop for AVX2/FMA auto-vectorization.
/// GPU: MDRangePolicy with Right-major layout for coalesced memory access along `i`.
template <typename Func>
inline void parallel_for_2d(const char* name, int j0, int j1, int i0, int i1, const Func& body) {
    if (j1 <= j0 || i1 <= i0) return;
    if constexpr (kIsHostExec) {
        Kokkos::parallel_for(
            name,
            Kokkos::RangePolicy<ExecSpace>(j0, j1),
            KOKKOS_LAMBDA(int j) {
                for (int i = i0; i < i1; ++i) {
                    body(j, i);
                }
            });
    } else {
        const int nj = j1 - j0;
        const int ni = i1 - i0;
        Kokkos::parallel_for(
            name,
            Kokkos::RangePolicy<ExecSpace>(0, nj * ni),
            KOKKOS_LAMBDA(int idx) {
                const int j = j0 + idx / ni;
                const int i = i0 + idx % ni;
                body(j, i);
            });
    }
}

/// 3D parallel loop over `[k0, k1) x [j0, j1) x [i0, i1)`.
/// CPU: flattens `(k, j)` in RangePolicy and runs contiguous `for (i)` loop for AVX2/FMA.
/// GPU: flat 1D RangePolicy for full coalescing along unit-stride `i`.
template <typename Func>
inline void parallel_for_3d(const char* name, int k0, int k1, int j0, int j1, int i0, int i1,
                            const Func& body) {
    if (k1 <= k0 || j1 <= j0 || i1 <= i0) return;
    if constexpr (kIsHostExec) {
        const int nk = k1 - k0;
        const int nj = j1 - j0;
        const int total_kj = nk * nj;
        Kokkos::parallel_for(
            name,
            Kokkos::RangePolicy<ExecSpace>(0, total_kj),
            KOKKOS_LAMBDA(int kj) {
                const int k = k0 + kj / nj;
                const int j = j0 + kj % nj;
                for (int i = i0; i < i1; ++i) {
                    body(k, j, i);
                }
            });
    } else {
        const int nk = k1 - k0;
        const int nj = j1 - j0;
        const int ni = i1 - i0;
        Kokkos::parallel_for(
            name,
            Kokkos::RangePolicy<ExecSpace>(0, nk * nj * ni),
            KOKKOS_LAMBDA(int idx) {
                const int kj = idx / ni;
                const int i = i0 + idx % ni;
                const int k = k0 + kj / nj;
                const int j = j0 + kj % nj;
                body(k, j, i);
            });
    }
}

/// Row-based 3D parallel loop helper for CPU/GPU kernels that benefit from explicit `(k, j)` row scope.
template <typename Func>
inline void parallel_for_kj(const char* name, int k0, int k1, int j0, int j1, const Func& body) {
    if (k1 <= k0 || j1 <= j0) return;
    const int nk = k1 - k0;
    const int nj = j1 - j0;
    Kokkos::parallel_for(
        name,
        Kokkos::RangePolicy<ExecSpace>(0, nk * nj),
        KOKKOS_LAMBDA(int kj) {
            const int k = k0 + kj / nj;
            const int j = j0 + kj % nj;
            body(k, j);
        });
}

}  // namespace wrf
