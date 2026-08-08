#pragma once

#include <cuda_runtime.h>

#include "config.h"
#include "key_value_helper.cuh"

void launch_rasterize_gaussian2d_forward(
    rasterizer_constants const &config, 
    int n_gaussians, 
    float const *xyz_arr, 
    float const *quat_arr, 
    float const *scale_arr,
    float const *sh_color_arr, 
    float const *opacity_arr, 
    int n_cameras, 
    float const *R_c2w_arr, 
    float const *t_c2w_arr,
    float const *focal_length_x_arr, 
    float const *focal_length_y_arr, 
    float const *principal_x_arr, 
    float const *principal_y_arr,
    float const *background, 
    int4 const *bbox_arr, 
    uint2 const *tile_range_arr, 
    SortValue const *sorted_values, 
    float *out_rgb_map,
    float *out_final_transmittance, 
    float *out_normal_map, 
    float *out_depth_denominator, 
    float *out_depth_numerator,
    float *out_depth_second_moment, 
    uint32_t *out_processed_end, 
    uint32_t *out_n_contributors, 
    uint32_t *gaussian_activity_flags,
    cudaStream_t stream);
