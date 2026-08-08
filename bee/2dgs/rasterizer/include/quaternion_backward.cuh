#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <type_traits>

#include "vec.cuh"
#include "mat.cuh"

/*
Scalar-first quaternion convention:
    q = [w, x, y, z]

grad_rotation is row-major and represents dL / dR.
*/
__device__ __forceinline__ vec4 rotation_matrix_to_unit_quaternion_gradient(mat3 const &grad_rotation, vec4 const &q)
{
    float const w = q[0];
    float const x = q[1];
    float const y = q[2];
    float const z = q[3];
    float const g00 = grad_rotation(0, 0);
    float const g01 = grad_rotation(0, 1);
    float const g02 = grad_rotation(0, 2);
    float const g10 = grad_rotation(1, 0);
    float const g11 = grad_rotation(1, 1);
    float const g12 = grad_rotation(1, 2);
    float const g20 = grad_rotation(2, 0);
    float const g21 = grad_rotation(2, 1);
    float const g22 = grad_rotation(2, 2);
    float const grad_w = 2.0f * ((g10 - g01) * z + (g02 - g20) * y + (g21 - g12) * x);
    float const grad_x = 2.0f * ((g01 + g10) * y + (g02 + g20) * z + (g21 - g12) * w - 2.0f * (g11 + g22) * x);
    float const grad_y = 2.0f * ((g01 + g10) * x + (g02 - g20) * w + (g12 + g21) * z - 2.0f * (g00 + g22) * y);
    float const grad_z = 2.0f * ((g10 - g01) * w + (g02 + g20) * x + (g12 + g21) * y - 2.0f * (g00 + g11) * z);
    return vec4{grad_w, grad_x, grad_y, grad_z};
}

/*
Converts a gradient with respect to q_unit into a gradient with respect to
q_raw when q_unit = q_raw / ||q_raw||.

Run this after all pixel gradients have accumulated into grad_quat_unit.
*/
__global__ void normalized_quaternion_backward_kernel(
    int n_gaussians, 
    float const *__restrict__ quat_raw_arr, 
    float const *__restrict__ grad_quat_unit_arr,
    float *__restrict__ out_grad_quat_raw_arr)
{
    int const gaussian_id = blockIdx.x * blockDim.x + threadIdx.x;

    if (gaussian_id >= n_gaussians)
    {
        return;
    }

    float const *quat_raw = quat_raw_arr + static_cast<std::size_t>(gaussian_id) * 4;
    float const *grad_unit = grad_quat_unit_arr + static_cast<std::size_t>(gaussian_id) * 4;
    float *grad_raw = out_grad_quat_raw_arr + static_cast<std::size_t>(gaussian_id) * 4;
    vec4 const raw{quat_raw};
    vec4 const grad_q_unit{grad_unit};
    float const norm_squared = dot(raw, raw);

    if (!(norm_squared > 1e-20f) || !isfinite(norm_squared))
    {
        grad_raw[0] = 0.0f;
        grad_raw[1] = 0.0f;
        grad_raw[2] = 0.0f;
        grad_raw[3] = 0.0f;
        return;
    }

    float const inverse_norm = rsqrtf(norm_squared);
    vec4 const unit = inverse_norm * raw;
    float const parallel = dot(unit, grad_q_unit);
    vec4 const projected = inverse_norm * (grad_q_unit - parallel * unit);
    grad_raw[0] = projected[0];
    grad_raw[1] = projected[1];
    grad_raw[2] = projected[2];
    grad_raw[3] = projected[3];
}
