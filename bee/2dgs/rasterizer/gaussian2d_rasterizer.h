#pragma once

#include <cuda_runtime_api.h>
#include <cstdint>

struct RasterizeForwardWorkspace;
struct rasterizer_constants;

RasterizeForwardWorkspace *rasterize_gaussian2d_forward(
    rasterizer_constants const &config, 
    int n_gaussians, 
    float const *__restrict__ xyz_arr, 
    float const *__restrict__ quat_arr,
    float const *__restrict__ scale_arr, 
    float const *__restrict__ sh_coeff_arr, 
    int max_sh_degree, 
    int active_sh_degree,
    float const *__restrict__ opacity_arr, 
    int n_cameras, 
    float const *__restrict__ R_c2w_arr, 
    float const *__restrict__ t_c2w_arr,
    float const *__restrict__ focal_length_x_arr, 
    float const *__restrict__ focal_length_y_arr,
    float const *__restrict__ principal_x_arr, 
    float const *__restrict__ principal_y_arr, 
    float const *__restrict__ background,
    float *__restrict__ out_rgb_map, 
    float *__restrict__ out_final_transmittance, 
    float *__restrict__ out_normal_map,
    float *__restrict__ out_depth_denominator, 
    float *__restrict__ out_depth_numerator, 
    float *__restrict__ out_depth_second_moment,
    int *__restrict__ out_radius_arr, 
    uint32_t *__restrict__ out_processed_end, 
    uint32_t *__restrict__ out_n_contributors,
    uint32_t *__restrict__ gaussian_activity_flags, 
    cudaStream_t stream);

void rasterize_gaussian2d_backward(
    rasterizer_constants const &config, 
    int n_gaussians, 
    float const *__restrict__ xyz_arr, 
    float const *__restrict__ quat_raw_arr,
    float const *__restrict__ quat_unit_arr, 
    float const *__restrict__ scale_arr, 
    float const *__restrict__ sh_coeff_arr,
    int max_sh_degree, 
    int active_sh_degree, 
    float const *__restrict__ opacity_arr, 
    int n_cameras,
    float const *__restrict__ R_c2w_arr, 
    float const *__restrict__ t_c2w_arr, 
    float const *__restrict__ focal_length_x_arr,
    float const *__restrict__ focal_length_y_arr, 
    float const *__restrict__ principal_x_arr,
    float const *__restrict__ principal_y_arr, 
    RasterizeForwardWorkspace const *workspace, 
    float const *__restrict__ background,
    float const *__restrict__ final_transmittance_arr, 
    uint32_t const *__restrict__ processed_end_arr,
    uint32_t const *__restrict__ n_contributors_arr, 
    float const *__restrict__ grad_out_rgb_map,
    float const *__restrict__ grad_out_normal_map, 
    float const *__restrict__ grad_out_depth_denominator,
    float const *__restrict__ grad_out_depth_numerator, 
    float const *__restrict__ grad_out_depth_second_moment,
    float *__restrict__ out_grad_xyz_arr, 
    float *__restrict__ out_grad_quat_raw_arr, 
    float *__restrict__ out_grad_log_scale_arr,
    float *__restrict__ out_grad_sh_coeff_arr, 
    float *__restrict__ out_grad_opacity_arr, 
    float *__restrict__ out_grad_ndc_xy_arr,
    cudaStream_t stream);

void release_rasterize_gaussian2d_workspace(
    RasterizeForwardWorkspace *workspace, 
    cudaStream_t stream);

void is_in_frustum(
    rasterizer_constants const &config, 
    int n_gaussians, 
    float const *__restrict__ xyz_arr, 
    float const *__restrict__ quat_arr,
    float const *__restrict__ scale_arr, 
    int n_cameras, 
    float const *__restrict__ R_c2w_arr, 
    float const *__restrict__ t_c2w_arr,
    float const *__restrict__ focal_length_x_arr, 
    float const *__restrict__ focal_length_y_arr,
    float const *__restrict__ principal_x_arr, 
    float const *__restrict__ principal_y_arr, 
    uint32_t *__restrict__ activity_flags,
    cudaStream_t stream);

void draw_lines(
    int n_lines, 
    float const *__restrict__ starts, 
    float const *__restrict__ ends, 
    float const *__restrict__ view_projection,
    int width, 
    int height, 
    float const *__restrict__ color, 
    float *__restrict__ framebuffer, 
    cudaStream_t stream);
