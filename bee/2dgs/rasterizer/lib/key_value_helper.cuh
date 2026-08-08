#pragma once

#include <cuda_runtime.h>
#include <cstdint>

using SortKey = uint64_t;
using SortValue = uint32_t;

__host__ __device__ __forceinline__ uint32_t item_camera_id(uint32_t item_id, uint32_t n_gaussians)
{
    return item_id / n_gaussians;
}

__host__ __device__ __forceinline__ uint32_t item_gaussian_id(uint32_t item_id, uint32_t n_gaussians)
{
    return item_id % n_gaussians;
}

__host__ __device__ __forceinline__ uint32_t make_global_tile_id(uint32_t camera_id, uint32_t local_tile_id, uint32_t n_tiles_per_camera)
{
    return camera_id * n_tiles_per_camera + local_tile_id;
}

__device__ __forceinline__ SortKey make_sort_key(uint32_t global_tile_id, float positive_depth)
{
    uint32_t const depth_bits = __float_as_uint(positive_depth);
    return (static_cast<uint64_t>(global_tile_id) << 32) | static_cast<uint64_t>(depth_bits);
}

__host__ __device__ __forceinline__ uint32_t key_global_tile_id(SortKey key)
{
    return static_cast<uint32_t>(key >> 32);
}
