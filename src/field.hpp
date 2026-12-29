#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <new>
#include <utility>

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace wrf {

#ifdef WRF_USE_FLOAT32
using Real = float;
#else
using Real = double;
#endif

/// Cache-line alignment (bytes) for SIMD-friendly contiguous field allocations.
inline constexpr std::size_t kFieldAlignment = 64;
/// Threshold above which Linux allocations request Transparent Huge Pages (MADV_HUGEPAGE).
inline constexpr std::size_t kHugepageThreshold = 2ULL * 1024ULL * 1024ULL;

/// 64-byte aligned contiguous RAII storage for Kokkos-inspired field views.
/// On Linux, allocations >= 2 MiB use anonymous mmap + MADV_HUGEPAGE to reduce TLB misses.
template <typename T>
class AlignedBuffer {
public:
    AlignedBuffer() = default;

    explicit AlignedBuffer(std::size_t n) : size_(n) {
        if (size_ > 0) allocate(size_, true);
    }

    ~AlignedBuffer() { release(); }

    AlignedBuffer(const AlignedBuffer& other) : size_(other.size_) {
        if (size_ > 0) {
            allocate(size_, false);
            std::memcpy(data_, other.data_, size_ * sizeof(T));
        }
    }

    AlignedBuffer& operator=(const AlignedBuffer& other) {
        if (this == &other) return *this;
        if (size_ != other.size_) {
            AlignedBuffer tmp(other);
            swap(tmp);
        } else if (size_ > 0) {
            std::memcpy(data_, other.data_, size_ * sizeof(T));
        }
        return *this;
    }

    AlignedBuffer(AlignedBuffer&& other) noexcept
        : data_(other.data_), size_(other.size_), used_mmap_(other.used_mmap_) {
        other.data_ = nullptr;
        other.size_ = 0;
        other.used_mmap_ = false;
    }

    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            release();
            data_ = other.data_;
            size_ = other.size_;
            used_mmap_ = other.used_mmap_;
            other.data_ = nullptr;
            other.size_ = 0;
            other.used_mmap_ = false;
        }
        return *this;
    }

    void resize(std::size_t n) {
        if (n == size_) return;
        release();
        size_ = n;
        if (size_ > 0) allocate(size_, true);
    }

    void swap(AlignedBuffer& other) noexcept {
        std::swap(data_, other.data_);
        std::swap(size_, other.size_);
        std::swap(used_mmap_, other.used_mmap_);
    }

    T* data() noexcept { return data_; }
    const T* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }

private:
    void allocate(std::size_t n, bool zero_init) {
        const std::size_t bytes = n * sizeof(T);
#if defined(__linux__)
        if (bytes >= kHugepageThreshold) {
            void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p != MAP_FAILED) {
#if defined(MADV_HUGEPAGE)
                (void)::madvise(p, bytes, MADV_HUGEPAGE);
#endif
                data_ = static_cast<T*>(p);
                used_mmap_ = true;
                return;  // Anonymous mmap pages are guaranteed zero-filled by kernel.
            }
        }
#endif
        data_ = static_cast<T*>(::operator new(bytes, std::align_val_t{kFieldAlignment}));
        used_mmap_ = false;
        if (zero_init) std::memset(data_, 0, bytes);
    }

    void release() noexcept {
        if (data_) {
#if defined(__linux__)
            if (used_mmap_) {
                ::munmap(data_, size_ * sizeof(T));
            } else {
                ::operator delete(data_, std::align_val_t{kFieldAlignment});
            }
#else
            ::operator delete(data_, std::align_val_t{kFieldAlignment});
#endif
            data_ = nullptr;
            size_ = 0;
            used_mmap_ = false;
        }
    }

    T* data_ = nullptr;
    std::size_t size_ = 0;
    bool used_mmap_ = false;
};

/// Contiguous 1D aligned array (used for vertical coordinate arrays, soil layers).
template <typename T>
class Field1D {
public:
    Field1D() = default;
    explicit Field1D(int n) : buf_(static_cast<std::size_t>(n)), n_(n) {
        assert(n >= 0);
    }

    void resize(int n) {
        assert(n >= 0);
        n_ = n;
        buf_.resize(static_cast<std::size_t>(n));
    }

    T& operator()(int i) noexcept {
#ifndef NDEBUG
        assert(i >= 0 && i < n_);
#endif
        return buf_.data()[i];
    }

    const T& operator()(int i) const noexcept {
#ifndef NDEBUG
        assert(i >= 0 && i < n_);
#endif
        return buf_.data()[i];
    }

    void fill(T value) noexcept {
        T* __restrict__ p = buf_.data();
        const int n = n_;
        for (int i = 0; i < n; ++i) p[i] = value;
    }

    void zero() noexcept {
        if (buf_.size() > 0) std::memset(buf_.data(), 0, buf_.size() * sizeof(T));
    }

    void copy_from(const Field1D& other) {
        assert(n_ == other.n_);
        if (buf_.size() > 0) {
            std::memcpy(buf_.data(), other.buf_.data(), buf_.size() * sizeof(T));
        }
    }

    void swap(Field1D& other) noexcept {
        buf_.swap(other.buf_);
        std::swap(n_, other.n_);
    }

    T* data() noexcept { return buf_.data(); }
    const T* data() const noexcept { return buf_.data(); }
    int size() const noexcept { return n_; }
    bool empty() const noexcept { return n_ == 0; }

private:
    AlignedBuffer<T> buf_;
    int n_ = 0;
};

/// Contiguous 2D aligned field with layout (j, i), where i (west-east) is unit-stride.
template <typename T>
class Field2D {
public:
    Field2D() = default;
    Field2D(int ny, int nx)
        : buf_(static_cast<std::size_t>(ny) * static_cast<std::size_t>(nx)),
          ny_(ny),
          nx_(nx) {
        assert(ny >= 0 && nx >= 0);
    }

    void resize(int ny, int nx) {
        assert(ny >= 0 && nx >= 0);
        if (ny == ny_ && nx == nx_) return;
        ny_ = ny;
        nx_ = nx;
        buf_.resize(static_cast<std::size_t>(ny) * static_cast<std::size_t>(nx));
    }

    T& operator()(int j, int i) noexcept {
#ifndef NDEBUG
        assert(j >= 0 && j < ny_ && i >= 0 && i < nx_);
#endif
        return buf_.data()[static_cast<std::size_t>(j) * nx_ + i];
    }

    const T& operator()(int j, int i) const noexcept {
#ifndef NDEBUG
        assert(j >= 0 && j < ny_ && i >= 0 && i < nx_);
#endif
        return buf_.data()[static_cast<std::size_t>(j) * nx_ + i];
    }

    T* row_ptr(int j) noexcept {
#ifndef NDEBUG
        assert(j >= 0 && j < ny_);
#endif
        return buf_.data() + static_cast<std::size_t>(j) * nx_;
    }

    const T* row_ptr(int j) const noexcept {
#ifndef NDEBUG
        assert(j >= 0 && j < ny_);
#endif
        return buf_.data() + static_cast<std::size_t>(j) * nx_;
    }

    void fill(T value) noexcept {
        T* __restrict__ p = buf_.data();
        const std::size_t n = buf_.size();
        for (std::size_t idx = 0; idx < n; ++idx) p[idx] = value;
    }

    void zero() noexcept {
        if (buf_.size() > 0) std::memset(buf_.data(), 0, buf_.size() * sizeof(T));
    }

    void copy_from(const Field2D& other) {
        assert(ny_ == other.ny_ && nx_ == other.nx_);
        if (buf_.size() > 0) {
            std::memcpy(buf_.data(), other.buf_.data(), buf_.size() * sizeof(T));
        }
    }

    void swap(Field2D& other) noexcept {
        buf_.swap(other.buf_);
        std::swap(ny_, other.ny_);
        std::swap(nx_, other.nx_);
    }

    T* data() noexcept { return buf_.data(); }
    const T* data() const noexcept { return buf_.data(); }
    int ny() const noexcept { return ny_; }
    int nx() const noexcept { return nx_; }
    std::size_t size() const noexcept { return buf_.size(); }
    bool empty() const noexcept { return buf_.size() == 0; }

private:
    AlignedBuffer<T> buf_;
    int ny_ = 0;
    int nx_ = 0;
};

/// Contiguous 3D aligned field with layout (k, j, i), where i (west-east) is unit-stride.
/// Index formula: idx = (static_cast<size_t>(k) * ny + j) * nx + i.
template <typename T>
class Field3D {
public:
    Field3D() = default;
    Field3D(int nz, int ny, int nx)
        : buf_(static_cast<std::size_t>(nz) * static_cast<std::size_t>(ny) *
               static_cast<std::size_t>(nx)),
          nz_(nz),
          ny_(ny),
          nx_(nx),
          plane_stride_(static_cast<std::size_t>(ny) * static_cast<std::size_t>(nx)) {
        assert(nz >= 0 && ny >= 0 && nx >= 0);
    }

    void resize(int nz, int ny, int nx) {
        assert(nz >= 0 && ny >= 0 && nx >= 0);
        if (nz == nz_ && ny == ny_ && nx == nx_) return;
        nz_ = nz;
        ny_ = ny;
        nx_ = nx;
        plane_stride_ = static_cast<std::size_t>(ny) * static_cast<std::size_t>(nx);
        buf_.resize(static_cast<std::size_t>(nz) * plane_stride_);
    }

    T& operator()(int k, int j, int i) noexcept {
#ifndef NDEBUG
        assert(k >= 0 && k < nz_ && j >= 0 && j < ny_ && i >= 0 && i < nx_);
#endif
        return buf_.data()[static_cast<std::size_t>(k) * plane_stride_ +
                           static_cast<std::size_t>(j) * nx_ + i];
    }

    const T& operator()(int k, int j, int i) const noexcept {
#ifndef NDEBUG
        assert(k >= 0 && k < nz_ && j >= 0 && j < ny_ && i >= 0 && i < nx_);
#endif
        return buf_.data()[static_cast<std::size_t>(k) * plane_stride_ +
                           static_cast<std::size_t>(j) * nx_ + i];
    }

    T* plane_ptr(int k) noexcept {
#ifndef NDEBUG
        assert(k >= 0 && k < nz_);
#endif
        return buf_.data() + static_cast<std::size_t>(k) * plane_stride_;
    }

    const T* plane_ptr(int k) const noexcept {
#ifndef NDEBUG
        assert(k >= 0 && k < nz_);
#endif
        return buf_.data() + static_cast<std::size_t>(k) * plane_stride_;
    }

    T* row_ptr(int k, int j) noexcept {
#ifndef NDEBUG
        assert(k >= 0 && k < nz_ && j >= 0 && j < ny_);
#endif
        return buf_.data() + static_cast<std::size_t>(k) * plane_stride_ +
               static_cast<std::size_t>(j) * nx_;
    }

    const T* row_ptr(int k, int j) const noexcept {
#ifndef NDEBUG
        assert(k >= 0 && k < nz_ && j >= 0 && j < ny_);
#endif
        return buf_.data() + static_cast<std::size_t>(k) * plane_stride_ +
               static_cast<std::size_t>(j) * nx_;
    }

    void fill(T value) noexcept {
        T* __restrict__ p = buf_.data();
        const std::size_t n = buf_.size();
        for (std::size_t idx = 0; idx < n; ++idx) p[idx] = value;
    }

    void zero() noexcept {
        if (buf_.size() > 0) std::memset(buf_.data(), 0, buf_.size() * sizeof(T));
    }

    void copy_from(const Field3D& other) {
        assert(nz_ == other.nz_ && ny_ == other.ny_ && nx_ == other.nx_);
        if (buf_.size() > 0) {
            std::memcpy(buf_.data(), other.buf_.data(), buf_.size() * sizeof(T));
        }
    }

    void swap(Field3D& other) noexcept {
        buf_.swap(other.buf_);
        std::swap(nz_, other.nz_);
        std::swap(ny_, other.ny_);
        std::swap(nx_, other.nx_);
        std::swap(plane_stride_, other.plane_stride_);
    }

    T* data() noexcept { return buf_.data(); }
    const T* data() const noexcept { return buf_.data(); }
    int nz() const noexcept { return nz_; }
    int ny() const noexcept { return ny_; }
    int nx() const noexcept { return nx_; }
    std::size_t plane_stride() const noexcept { return plane_stride_; }
    std::size_t size() const noexcept { return buf_.size(); }
    bool empty() const noexcept { return buf_.size() == 0; }

private:
    AlignedBuffer<T> buf_;
    int nz_ = 0;
    int ny_ = 0;
    int nx_ = 0;
    std::size_t plane_stride_ = 0;
};

/// Non-owning strided row/view helpers for zero-allocation kernels.
inline std::size_t idx2(int j, int i, int nx) noexcept {
    return static_cast<std::size_t>(j) * static_cast<std::size_t>(nx) +
           static_cast<std::size_t>(i);
}

inline std::size_t idx3(int k, int j, int i, int ny, int nx) noexcept {
    return (static_cast<std::size_t>(k) * static_cast<std::size_t>(ny) +
            static_cast<std::size_t>(j)) *
               static_cast<std::size_t>(nx) +
           static_cast<std::size_t>(i);
}

}  // namespace wrf
