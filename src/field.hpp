#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <utility>

#include "kokkos_utils.hpp"

namespace wrf {

#ifdef WRF_USE_FLOAT32
using Real = float;
#else
using Real = double;
#endif

/// Contiguous 1D Kokkos-backed field (vertical eta coords, soil thicknesses).
/// Copy constructor/assignment perform a deep copy (preserving value semantics).
template <typename T>
class Field1D {
public:
    Field1D() = default;
    explicit Field1D(int n) : n_(n) {
        assert(n >= 0);
        if (n > 0) allocate(n);
    }

    Field1D(const Field1D& other) : n_(other.n_) {
        if (n_ > 0) {
            allocate(n_);
            Kokkos::deep_copy(view_, other.view_);
            if constexpr (!kIsHostExec) {
                Kokkos::deep_copy(host_, view_);
            }
        }
    }

    Field1D& operator=(const Field1D& other) {
        if (this == &other) return *this;
        if (n_ != other.n_) {
            Field1D tmp(other);
            swap(tmp);
        } else if (n_ > 0) {
            Kokkos::deep_copy(view_, other.view_);
            if constexpr (!kIsHostExec) {
                Kokkos::deep_copy(host_, view_);
            }
        }
        return *this;
    }

    Field1D(Field1D&&) noexcept = default;
    Field1D& operator=(Field1D&&) noexcept = default;

    void resize(int n) {
        assert(n >= 0);
        if (n == n_) return;
        n_ = n;
        if (n > 0) {
            allocate(n);
        } else {
            view_ = View1D<T>{};
            host_ = HostView1D<T>{};
        }
    }

    T& operator()(int i) noexcept {
#ifndef NDEBUG
        assert(i >= 0 && i < n_);
#endif
        return host_(i);
    }

    const T& operator()(int i) const noexcept {
#ifndef NDEBUG
        assert(i >= 0 && i < n_);
#endif
        return host_(i);
    }

    void fill(T value) {
        if (n_ > 0) {
            Kokkos::deep_copy(view_, value);
            if constexpr (!kIsHostExec) {
                Kokkos::deep_copy(host_, value);
            }
        }
    }

    void zero() { fill(T{0}); }

    void copy_from(const Field1D& other) {
        assert(n_ == other.n_);
        if (n_ > 0) {
            Kokkos::deep_copy(view_, other.view_);
            if constexpr (!kIsHostExec) {
                Kokkos::deep_copy(host_, view_);
            }
        }
    }

    void sync_to_device() {
        if constexpr (!kIsHostExec) {
            if (n_ > 0) Kokkos::deep_copy(view_, host_);
        }
    }

    void sync_to_host() {
        if constexpr (!kIsHostExec) {
            if (n_ > 0) Kokkos::deep_copy(host_, view_);
        }
    }

    void swap(Field1D& other) noexcept {
        std::swap(view_, other.view_);
        std::swap(host_, other.host_);
        std::swap(n_, other.n_);
    }

    View1D<T> view() noexcept { return view_; }
    ConstView1D<T> view() const noexcept { return view_; }
    ConstView1D<T> const_view() const noexcept { return view_; }
    HostView1D<T> host_view() noexcept { return host_; }
    HostView1D<const T> host_view() const noexcept { return host_; }

    T* data() noexcept { return host_.data(); }
    const T* data() const noexcept { return host_.data(); }
    int size() const noexcept { return n_; }
    bool empty() const noexcept { return n_ == 0; }

private:
    void allocate(int n) {
        view_ = View1D<T>("wrf_f1d", static_cast<std::size_t>(n));
        host_ = Kokkos::create_mirror_view(view_);
    }

    View1D<T> view_;
    HostView1D<T> host_;
    int n_ = 0;
};

/// Contiguous 2D Kokkos-backed field with layout (j, i), where i (west-east) is unit-stride.
/// Copy constructor/assignment perform a deep copy (preserving value semantics).
template <typename T>
class Field2D {
public:
    Field2D() = default;
    Field2D(int ny, int nx) : ny_(ny), nx_(nx) {
        assert(ny >= 0 && nx >= 0);
        if (ny > 0 && nx > 0) allocate(ny, nx);
    }

    Field2D(const Field2D& other) : ny_(other.ny_), nx_(other.nx_) {
        if (ny_ > 0 && nx_ > 0) {
            allocate(ny_, nx_);
            Kokkos::deep_copy(view_, other.view_);
            if constexpr (!kIsHostExec) {
                Kokkos::deep_copy(host_, view_);
            }
        }
    }

    Field2D& operator=(const Field2D& other) {
        if (this == &other) return *this;
        if (ny_ != other.ny_ || nx_ != other.nx_) {
            Field2D tmp(other);
            swap(tmp);
        } else if (ny_ > 0 && nx_ > 0) {
            Kokkos::deep_copy(view_, other.view_);
            if constexpr (!kIsHostExec) {
                Kokkos::deep_copy(host_, view_);
            }
        }
        return *this;
    }

    Field2D(Field2D&&) noexcept = default;
    Field2D& operator=(Field2D&&) noexcept = default;

    void resize(int ny, int nx) {
        assert(ny >= 0 && nx >= 0);
        if (ny == ny_ && nx == nx_) return;
        ny_ = ny;
        nx_ = nx;
        if (ny > 0 && nx > 0) {
            allocate(ny, nx);
        } else {
            view_ = View2D<T>{};
            host_ = HostView2D<T>{};
        }
    }

    T& operator()(int j, int i) noexcept {
#ifndef NDEBUG
        assert(j >= 0 && j < ny_ && i >= 0 && i < nx_);
#endif
        return host_(j, i);
    }

    const T& operator()(int j, int i) const noexcept {
#ifndef NDEBUG
        assert(j >= 0 && j < ny_ && i >= 0 && i < nx_);
#endif
        return host_(j, i);
    }

    T* row_ptr(int j) noexcept {
#ifndef NDEBUG
        assert(j >= 0 && j < ny_);
#endif
        return host_.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(nx_);
    }

    const T* row_ptr(int j) const noexcept {
#ifndef NDEBUG
        assert(j >= 0 && j < ny_);
#endif
        return host_.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(nx_);
    }

    void fill(T value) {
        if (size() > 0) {
            Kokkos::deep_copy(view_, value);
            if constexpr (!kIsHostExec) {
                Kokkos::deep_copy(host_, value);
            }
        }
    }

    void zero() { fill(T{0}); }

    void copy_from(const Field2D& other) {
        assert(ny_ == other.ny_ && nx_ == other.nx_);
        if (size() > 0) {
            Kokkos::deep_copy(view_, other.view_);
            if constexpr (!kIsHostExec) {
                Kokkos::deep_copy(host_, view_);
            }
        }
    }

    void sync_to_device() {
        if constexpr (!kIsHostExec) {
            if (size() > 0) Kokkos::deep_copy(view_, host_);
        }
    }

    void sync_to_host() {
        if constexpr (!kIsHostExec) {
            if (size() > 0) Kokkos::deep_copy(host_, view_);
        }
    }

    void swap(Field2D& other) noexcept {
        std::swap(view_, other.view_);
        std::swap(host_, other.host_);
        std::swap(ny_, other.ny_);
        std::swap(nx_, other.nx_);
    }

    View2D<T> view() noexcept { return view_; }
    ConstView2D<T> view() const noexcept { return view_; }
    ConstView2D<T> const_view() const noexcept { return view_; }
    HostView2D<T> host_view() noexcept { return host_; }
    HostView2D<const T> host_view() const noexcept { return host_; }

    T* data() noexcept { return host_.data(); }
    const T* data() const noexcept { return host_.data(); }
    int ny() const noexcept { return ny_; }
    int nx() const noexcept { return nx_; }
    std::size_t size() const noexcept {
        return static_cast<std::size_t>(ny_) * static_cast<std::size_t>(nx_);
    }
    bool empty() const noexcept { return size() == 0; }

private:
    void allocate(int ny, int nx) {
        view_ = View2D<T>("wrf_f2d", static_cast<std::size_t>(ny), static_cast<std::size_t>(nx));
        host_ = Kokkos::create_mirror_view(view_);
    }

    View2D<T> view_;
    HostView2D<T> host_;
    int ny_ = 0;
    int nx_ = 0;
};

/// Contiguous 3D Kokkos-backed field with layout (k, j, i), where i (west-east) is unit-stride.
/// Copy constructor/assignment perform a deep copy (preserving value semantics).
template <typename T>
class Field3D {
public:
    Field3D() = default;
    Field3D(int nz, int ny, int nx)
        : nz_(nz),
          ny_(ny),
          nx_(nx),
          plane_stride_(static_cast<std::size_t>(ny) * static_cast<std::size_t>(nx)) {
        assert(nz >= 0 && ny >= 0 && nx >= 0);
        if (nz > 0 && ny > 0 && nx > 0) allocate(nz, ny, nx);
    }

    Field3D(const Field3D& other)
        : nz_(other.nz_),
          ny_(other.ny_),
          nx_(other.nx_),
          plane_stride_(other.plane_stride_) {
        if (size() > 0) {
            allocate(nz_, ny_, nx_);
            Kokkos::deep_copy(view_, other.view_);
            if constexpr (!kIsHostExec) {
                Kokkos::deep_copy(host_, view_);
            }
        }
    }

    Field3D& operator=(const Field3D& other) {
        if (this == &other) return *this;
        if (nz_ != other.nz_ || ny_ != other.ny_ || nx_ != other.nx_) {
            Field3D tmp(other);
            swap(tmp);
        } else if (size() > 0) {
            Kokkos::deep_copy(view_, other.view_);
            if constexpr (!kIsHostExec) {
                Kokkos::deep_copy(host_, view_);
            }
        }
        return *this;
    }

    Field3D(Field3D&&) noexcept = default;
    Field3D& operator=(Field3D&&) noexcept = default;

    void resize(int nz, int ny, int nx) {
        assert(nz >= 0 && ny >= 0 && nx >= 0);
        if (nz == nz_ && ny == ny_ && nx == nx_) return;
        nz_ = nz;
        ny_ = ny;
        nx_ = nx;
        plane_stride_ = static_cast<std::size_t>(ny) * static_cast<std::size_t>(nx);
        if (nz > 0 && ny > 0 && nx > 0) {
            allocate(nz, ny, nx);
        } else {
            view_ = View3D<T>{};
            host_ = HostView3D<T>{};
        }
    }

    T& operator()(int k, int j, int i) noexcept {
#ifndef NDEBUG
        assert(k >= 0 && k < nz_ && j >= 0 && j < ny_ && i >= 0 && i < nx_);
#endif
        return host_(k, j, i);
    }

    const T& operator()(int k, int j, int i) const noexcept {
#ifndef NDEBUG
        assert(k >= 0 && k < nz_ && j >= 0 && j < ny_ && i >= 0 && i < nx_);
#endif
        return host_(k, j, i);
    }

    T* plane_ptr(int k) noexcept {
#ifndef NDEBUG
        assert(k >= 0 && k < nz_);
#endif
        return host_.data() + static_cast<std::size_t>(k) * plane_stride_;
    }

    const T* plane_ptr(int k) const noexcept {
#ifndef NDEBUG
        assert(k >= 0 && k < nz_);
#endif
        return host_.data() + static_cast<std::size_t>(k) * plane_stride_;
    }

    T* row_ptr(int k, int j) noexcept {
#ifndef NDEBUG
        assert(k >= 0 && k < nz_ && j >= 0 && j < ny_);
#endif
        return host_.data() + static_cast<std::size_t>(k) * plane_stride_ +
               static_cast<std::size_t>(j) * static_cast<std::size_t>(nx_);
    }

    const T* row_ptr(int k, int j) const noexcept {
#ifndef NDEBUG
        assert(k >= 0 && k < nz_ && j >= 0 && j < ny_);
#endif
        return host_.data() + static_cast<std::size_t>(k) * plane_stride_ +
               static_cast<std::size_t>(j) * static_cast<std::size_t>(nx_);
    }

    void fill(T value) {
        if (size() > 0) {
            Kokkos::deep_copy(view_, value);
            if constexpr (!kIsHostExec) {
                Kokkos::deep_copy(host_, value);
            }
        }
    }

    void zero() { fill(T{0}); }

    void copy_from(const Field3D& other) {
        assert(nz_ == other.nz_ && ny_ == other.ny_ && nx_ == other.nx_);
        if (size() > 0) {
            Kokkos::deep_copy(view_, other.view_);
            if constexpr (!kIsHostExec) {
                Kokkos::deep_copy(host_, view_);
            }
        }
    }

    void sync_to_device() {
        if constexpr (!kIsHostExec) {
            if (size() > 0) Kokkos::deep_copy(view_, host_);
        }
    }

    void sync_to_host() {
        if constexpr (!kIsHostExec) {
            if (size() > 0) Kokkos::deep_copy(host_, view_);
        }
    }

    void swap(Field3D& other) noexcept {
        std::swap(view_, other.view_);
        std::swap(host_, other.host_);
        std::swap(nz_, other.nz_);
        std::swap(ny_, other.ny_);
        std::swap(nx_, other.nx_);
        std::swap(plane_stride_, other.plane_stride_);
    }

    View3D<T> view() noexcept { return view_; }
    ConstView3D<T> view() const noexcept { return view_; }
    ConstView3D<T> const_view() const noexcept { return view_; }
    HostView3D<T> host_view() noexcept { return host_; }
    HostView3D<const T> host_view() const noexcept { return host_; }

    T* data() noexcept { return host_.data(); }
    const T* data() const noexcept { return host_.data(); }
    int nz() const noexcept { return nz_; }
    int ny() const noexcept { return ny_; }
    int nx() const noexcept { return nx_; }
    std::size_t plane_stride() const noexcept { return plane_stride_; }
    std::size_t size() const noexcept { return static_cast<std::size_t>(nz_) * plane_stride_; }
    bool empty() const noexcept { return size() == 0; }

private:
    void allocate(int nz, int ny, int nx) {
        view_ = View3D<T>("wrf_f3d", static_cast<std::size_t>(nz),
                          static_cast<std::size_t>(ny), static_cast<std::size_t>(nx));
        host_ = Kokkos::create_mirror_view(view_);
    }

    View3D<T> view_;
    HostView3D<T> host_;
    int nz_ = 0;
    int ny_ = 0;
    int nx_ = 0;
    std::size_t plane_stride_ = 0;
};

/// Non-owning strided row/view helpers for zero-allocation kernels.
KOKKOS_INLINE_FUNCTION std::size_t idx2(int j, int i, int nx) noexcept {
    return static_cast<std::size_t>(j) * static_cast<std::size_t>(nx) +
           static_cast<std::size_t>(i);
}

KOKKOS_INLINE_FUNCTION std::size_t idx3(int k, int j, int i, int ny, int nx) noexcept {
    return (static_cast<std::size_t>(k) * static_cast<std::size_t>(ny) +
            static_cast<std::size_t>(j)) *
               static_cast<std::size_t>(nx) +
           static_cast<std::size_t>(i);
}

}  // namespace wrf
