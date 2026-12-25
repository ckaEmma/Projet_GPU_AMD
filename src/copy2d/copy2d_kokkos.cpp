#include <cstddef>
#include <Kokkos_Core.hpp>
#include "copy2d.h"

using HostConstView2D = Kokkos::View<const float**, Kokkos::LayoutRight, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
using HostView2D      = Kokkos::View<float**, Kokkos::LayoutRight, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
using DeviceView2D    = Kokkos::View<float**, Kokkos::LayoutRight>;

// Parallélisme 2D coalescé 
void copy2d_kokkos_v1_baseline(float* src_matrix, float* dst_matrix, size_t M, size_t N) {
    HostConstView2D h_src(src_matrix, M, N);
    HostView2D      h_dst(dst_matrix, M, N);

    DeviceView2D d_src(Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_src"), M, N);
    DeviceView2D d_dst(Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_dst"), M, N);

    Kokkos::deep_copy(d_src, h_src);

    using Policy2D = Kokkos::MDRangePolicy<
        Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>,
        Kokkos::IndexType<size_t>>;

    Kokkos::parallel_for(
        "copy2d_kokkos_v1_baseline",
        Policy2D({0, 0}, {M, N}),
        KOKKOS_LAMBDA(const size_t i, const size_t j) {
            d_dst(i, j) = d_src(i, j);
        }
    );
    Kokkos::fence();

    Kokkos::deep_copy(h_dst, d_dst);
}

// Parallélisme 1D sur les lignes uniquement (accès non coalescés sur GPU)
void copy2d_kokkos_v2_uncoalesced(float* src_matrix, float* dst_matrix, size_t M, size_t N) {
    HostConstView2D h_src(src_matrix, M, N);
    HostView2D      h_dst(dst_matrix, M, N);

    DeviceView2D d_src(Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_src"), M, N);
    DeviceView2D d_dst(Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_dst"), M, N);

    Kokkos::deep_copy(d_src, h_src);

    Kokkos::parallel_for(
        "copy2d_kokkos_v2_uncoalesced",
        Kokkos::RangePolicy<>(0, M),
        KOKKOS_LAMBDA(const size_t i) {
            for (size_t j = 0; j < N; ++j) {
                d_dst(i, j) = d_src(i, j);
            }
        }
    );
    Kokkos::fence();

    Kokkos::deep_copy(h_dst, d_dst);
}

// Parallélisme 1D aplati sur M * N éléments contigus
void copy2d_kokkos_v3_flat(float* src_matrix, float* dst_matrix, size_t M, size_t N) {
    const size_t total = M * N;

    Kokkos::View<const float*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> h_src(src_matrix, total);
    Kokkos::View<float*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>       h_dst(dst_matrix, total);

    Kokkos::View<float*> d_src(Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_src_1d"), total);
    Kokkos::View<float*> d_dst(Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_dst_1d"), total);

    Kokkos::deep_copy(d_src, h_src);

    Kokkos::parallel_for(
        "copy2d_kokkos_v3_flat",
        Kokkos::RangePolicy<size_t>(0, total),
        KOKKOS_LAMBDA(const size_t idx) {
            d_dst(idx) = d_src(idx);
        }
    );
    Kokkos::fence();

    Kokkos::deep_copy(h_dst, d_dst);
}