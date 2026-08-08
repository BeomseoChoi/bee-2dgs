#pragma once

#include <cuda_runtime.h>

__global__ void make_sh_colors_kernel(
    int n_gaussians, 
    int n_cameras, 
    int max_sh_degree, 
    int active_sh_degree, 
    float const *__restrict__ xyz_arr,
    float const *__restrict__ camera_origin_arr, 
    float const *__restrict__ sh_coeff_arr, 
    float *__restrict__ out_sh_color_arr);
