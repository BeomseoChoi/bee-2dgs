#pragma once

#include <cuda_runtime.h>

#include "config.h"
#include "key_value_helper.cuh"

void launch_rasterize_gaussian2d_backward(
    int n_gaussians, 
    int n_cameras, 
    int max_sh_degree, 
    int active_sh_degree, 
    float const *xyz_arr, 
    float const *quat_unit_arr,
    float const *scale_arr, 
    float const *sh_coeff_arr, 
    float const *opacity_arr, 
    float const *R_c2w_arr, 
    float const *t_c2w_arr,
    float const *focal_length_x_arr, 
    float const *focal_length_y_arr, 
    float const *principal_x_arr, 
    float const *principal_y_arr,
    int4 const *bbox_arr, 
    uint2 const *tile_range_arr, 
    SortValue const *sorted_values, 
    float const *background,
    float const *final_transmittance_arr, 
    uint32_t const *processed_end_arr, 
    uint32_t const *n_contributors_arr,
    float const *grad_out_rgb_map, 
    float const *grad_out_normal_map, 
    float const *grad_out_depth_denominator,
    float const *grad_out_depth_numerator, 
    float const *grad_out_depth_second_moment, 
    rasterizer_constants const &config,
    float *out_grad_xyz_arr, 
    float *out_grad_quat_unit_arr, 
    float *out_grad_log_scale_arr, 
    float *out_grad_sh_coeff_arr,
    float *out_grad_opacity_arr, 
    float *out_grad_ndc_xy_arr, 
    cudaStream_t stream);
