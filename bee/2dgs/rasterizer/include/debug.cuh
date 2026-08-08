#pragma once

#include <cuda_runtime.h>
#include <cstdint>

// Define RASTERIZER_DEBUG at compile time to enable expensive consistency checks.
enum GaussianActivityBit : uint32_t
{
    gaussian_projected_bit = 1u << 0,
    gaussian_image_aabb_overlap_bit = 1u << 1,
    gaussian_tile_inserted_bit = 1u << 2,
    gaussian_reached_before_termination_bit = 1u << 3,
    gaussian_pixel_bbox_reached_bit = 1u << 4,
    gaussian_valid_intersection_bit = 1u << 5,
    gaussian_support_passed_bit = 1u << 6,
    gaussian_alpha_passed_bit = 1u << 7,
    gaussian_contributed_bit = 1u << 8
};

__device__ __forceinline__ void mark_gaussian_activity(uint32_t *__restrict__ activity_flags, uint32_t gaussian_id, uint32_t activity_bit)
{
    if (activity_flags != nullptr) atomicOr(activity_flags + gaussian_id, activity_bit);
}
