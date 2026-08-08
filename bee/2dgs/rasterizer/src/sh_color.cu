#include <cuda_runtime.h>
#include <cstddef>
#include <cmath>

#include "vec.cuh"
#include "sh_basis.cuh"
#include "sh_color.cuh"

__global__ void make_sh_colors_kernel(
    int n_gaussians, 
    int n_cameras, 
    int max_sh_degree, 
    int active_sh_degree, 
    float const *__restrict__ xyz_arr,
    float const *__restrict__ camera_origin_arr, 
    float const *__restrict__ sh_coeff_arr, 
    float *__restrict__ out_sh_color_arr)
{
    int const item_id = blockIdx.x * blockDim.x + threadIdx.x;
    int const n_items = n_cameras * n_gaussians;

    if (item_id >= n_items)
    {
        return;
    }

    int const camera_id = item_id / n_gaussians;
    int const gaussian_id = item_id % n_gaussians;
    int const n_coefficients = (active_sh_degree + 1) * (active_sh_degree + 1);

    vec3 const center_world{xyz_arr + static_cast<std::size_t>(gaussian_id) * 3};
    vec3 const camera_origin_world{camera_origin_arr + static_cast<std::size_t>(camera_id) * 3};
    vec3 const direction_unnormalized = camera_origin_world - center_world;
    float const norm_squared = dot(direction_unnormalized, direction_unnormalized);
    float *output_color = out_sh_color_arr + static_cast<std::size_t>(item_id) * 3;

    if (!(norm_squared > 1e-20f) || !isfinite(norm_squared))
    {
        output_color[0] = 0.0f;
        output_color[1] = 0.0f;
        output_color[2] = 0.0f;
        return;
    }

    vec3 const direction = rsqrtf(norm_squared) * direction_unnormalized;
    float basis[16];
    evaluate_sh_basis(direction, active_sh_degree, basis);
    float red = 0.0f;
    float green = 0.0f;
    float blue = 0.0f;

    int const n_max_coefficients = (max_sh_degree + 1) * (max_sh_degree + 1);
    for (int coefficient_id = 0; coefficient_id < n_coefficients; ++coefficient_id)
    {
        float const basis_value = basis[coefficient_id];
        float const *coefficient = sh_coeff_arr + (static_cast<std::size_t>(gaussian_id) * n_max_coefficients + coefficient_id) * 3;
        red += coefficient[0] * basis_value;
        green += coefficient[1] * basis_value;
        blue += coefficient[2] * basis_value;
    }

    output_color[0] = fmaxf(red + 0.5f, 0.0f);
    output_color[1] = fmaxf(green + 0.5f, 0.0f);
    output_color[2] = fmaxf(blue + 0.5f, 0.0f);
}
