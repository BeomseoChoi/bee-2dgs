#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cmath>

#include "vec.cuh"
#include "mat.cuh"

__device__ __forceinline__ mat3 quat_to_rotmat(vec4 const &__restrict__ q)
{
    float w = q[0];
    float x = q[1];
    float y = q[2];
    float z = q[3];

    float const norm_sq = w * w + x * x + y * y + z * z;
    if (!(norm_sq > 1e-12f) || !isfinite(norm_sq))
    {
        return mat3::identity();
    }

    float const inv_norm = rsqrtf(norm_sq);

    w *= inv_norm;
    x *= inv_norm;
    y *= inv_norm;
    z *= inv_norm;

    float const xx = x * x;
    float const yy = y * y;
    float const zz = z * z;

    float const xy = x * y;
    float const xz = x * z;
    float const yz = y * z;

    float const wx = w * x;
    float const wy = w * y;
    float const wz = w * z;

    float R[9];
    R[0] = 1.0f - 2.0f * (yy + zz);
    R[1] = 2.0f * (xy - wz);
    R[2] = 2.0f * (xz + wy);

    R[3] = 2.0f * (xy + wz);
    R[4] = 1.0f - 2.0f * (xx + zz);
    R[5] = 2.0f * (yz - wx);

    R[6] = 2.0f * (xz - wy);
    R[7] = 2.0f * (yz + wx);
    R[8] = 1.0f - 2.0f * (xx + yy);

    return mat3(R);
}

__device__ __forceinline__ float sigmoid(float value)
{
    if (value >= 0.0f)
    {
        float const exp_neg = __expf(-value);
        return 1.0f / (1.0f + exp_neg);
    }

    float const exp_pos = __expf(value);
    return exp_pos / (1.0f + exp_pos);
}

__device__ __forceinline__ float clamp_01(float value)
{
    return fminf(fmaxf(value, 0.0f), 1.0f);
}

__device__ __forceinline__ float clamp_01_derivative(float value)
{
    return value > 0.0f && value < 1.0f ? 1.0f : 0.0f;
}

__device__ __forceinline__ bool make_world_ray_direction(
    float pixel_x, 
    float pixel_y, 
    float focal_length_x, 
    float focal_length_y, 
    float principal_x, 
    float principal_y,
    mat3 const &R_c2w, 
    vec3 *out_direction_world)
{
    if (!(focal_length_x > 0.0f) || !(focal_length_y > 0.0f)) return false;

    vec3 const direction_camera_unnormalized{(pixel_x - principal_x) / focal_length_x, (pixel_y - principal_y) / focal_length_y, 1.0f};
    float const camera_norm_squared = dot(direction_camera_unnormalized, direction_camera_unnormalized);
    if (!(camera_norm_squared > 0.0f) || !isfinite(camera_norm_squared)) return false;

    vec3 const direction_camera = rsqrtf(camera_norm_squared) * direction_camera_unnormalized;
    vec3 const direction_world = R_c2w * direction_camera;
    float const world_norm_squared = dot(direction_world, direction_world);
    if (!(world_norm_squared > 0.0f) || !isfinite(world_norm_squared)) return false;

    *out_direction_world = rsqrtf(world_norm_squared) * direction_world;
    return true;
}

template <typename T>
__host__ __device__ constexpr T ceil_div(T a, T b)
{
    return (a + b - 1) / b;
}
