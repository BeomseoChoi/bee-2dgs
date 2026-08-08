#include <cuda_runtime_api.h>
#include <pybind11/pybind11.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "utils.h"
// #include "point_rasterizer.h"
#include "../gaussian2d_rasterizer.h"
#include "../include/config.h"

namespace py = pybind11;

class CudaDeviceGuard
{
public:
    explicit CudaDeviceGuard(int device)
    {
        cuda_check(cudaGetDevice(&_previous_device), "cudaGetDevice");
        cuda_check(cudaSetDevice(device), "cudaSetDevice");
    }

    ~CudaDeviceGuard()
    {
        cudaSetDevice(_previous_device);
    }

private:
    int _previous_device = 0;
};

void require_pointer(std::uint64_t pointer, char const *name)
{
    if (pointer == 0)
    {
        throw std::runtime_error(std::string(name) + " must not be null");
    }
}

rasterizer_constants make_config(py::object const & python_config)
{
    rasterizer_constants config{
        .width = python_config.attr("width").cast<std::int32_t>(),
        .height = python_config.attr("height").cast<std::int32_t>(),
        .channels = python_config.attr("channels").cast<std::int32_t>(),
        .tile_width = python_config.attr("tile_width").cast<std::int32_t>(),
        .tile_height = python_config.attr("tile_height").cast<std::int32_t>(),
        .opacity_is_logit = python_config.attr("opacity_is_logit").cast<bool>(),
        .retain_workspace = python_config.attr("retain_workspace").cast<bool>(),
        .near_plane = python_config.attr("near_plane").cast<float>(),
        .support_tau = python_config.attr("support_tau").cast<float>(),
        .filter_sigma = python_config.attr("filter_sigma").cast<float>(),
        .inverse_filter_sigma_squared = python_config.attr("inverse_filter_sigma_squared").cast<float>(),
        .epsilon_denominator = python_config.attr("epsilon_denominator").cast<float>(),
        .alpha_max = python_config.attr("alpha_max").cast<float>(),
        .epsilon_alpha = python_config.attr("epsilon_alpha").cast<float>(),
        .minimum_transmittance = python_config.attr("minimum_transmittance").cast<float>()
    };
    config.throw_if_invalid();
    
    return config;
}

std::uint64_t rasterize_gaussian2d_forward_ptr(
    py::object const & python_config,
    int n_gaussians,
    std::uint64_t xyz_ptr,
    std::uint64_t quat_unit_ptr,
    std::uint64_t scale_ptr,
    std::uint64_t sh_coeff_ptr,
    int max_sh_degree,
    int active_sh_degree,
    std::uint64_t opacity_ptr,
    int n_cameras,
    std::uint64_t R_c2w_ptr,
    std::uint64_t t_c2w_ptr,
    std::uint64_t focal_length_x_ptr,
    std::uint64_t focal_length_y_ptr,
    std::uint64_t principal_x_ptr,
    std::uint64_t principal_y_ptr,
    std::uint64_t background_ptr,
    std::uint64_t out_rgb_map_ptr,
    std::uint64_t out_final_transmittance_ptr,
    std::uint64_t out_normal_map_ptr,
    std::uint64_t out_depth_denominator_ptr,
    std::uint64_t out_depth_numerator_ptr,
    std::uint64_t out_depth_second_moment_ptr,
    std::uint64_t out_radius_ptr,
    std::uint64_t out_processed_end_ptr,
    std::uint64_t out_n_contributors_ptr,
    std::uint64_t gaussian_activity_flags_ptr,
    int device,
    std::uint64_t stream_ptr)
{
    rasterizer_constants config = make_config(python_config);

    if (n_gaussians <= 0) throw std::runtime_error("n_gaussians must be greater than 0");
    if (n_cameras <= 0) throw std::runtime_error("n_cameras must be greater than 0");
    if (active_sh_degree < 0 || active_sh_degree > 3) throw std::runtime_error("active_sh_degree must be in [0, 3]");
    
    require_pointer(xyz_ptr, "xyz_ptr");
    require_pointer(quat_unit_ptr, "quat_unit_ptr");
    require_pointer(scale_ptr, "scale_ptr");
    require_pointer(sh_coeff_ptr, "sh_coeff_ptr");
    require_pointer(opacity_ptr, "opacity_ptr");
    require_pointer(R_c2w_ptr, "R_c2w_ptr");
    require_pointer(t_c2w_ptr, "t_c2w_ptr");
    require_pointer(focal_length_x_ptr, "focal_length_x_ptr");
    require_pointer(focal_length_y_ptr, "focal_length_y_ptr");
    require_pointer(principal_x_ptr, "principal_x_ptr");
    require_pointer(principal_y_ptr, "principal_y_ptr");
    require_pointer(background_ptr, "background_ptr");
    require_pointer(out_rgb_map_ptr, "out_rgb_map_ptr");
    require_pointer(out_final_transmittance_ptr, "out_final_transmittance_ptr");
    require_pointer(out_normal_map_ptr,"out_normal_map_ptr");
    require_pointer(out_depth_denominator_ptr,"out_depth_denominator_ptr");
    require_pointer(out_depth_numerator_ptr,"out_depth_numerator_ptr");
    require_pointer(out_depth_second_moment_ptr,"out_depth_second_moment_ptr");
    require_pointer(out_radius_ptr,"out_radius_ptr");
    require_pointer(out_processed_end_ptr, "out_processed_end_ptr");
    require_pointer(out_n_contributors_ptr, "out_n_contributors_ptr");

    CudaDeviceGuard const guard(device);

    RasterizeForwardWorkspace *workspace = rasterize_gaussian2d_forward(
        config,
        n_gaussians, 
        reinterpret_cast<float const *>(xyz_ptr), 
        reinterpret_cast<float const *>(quat_unit_ptr), 
        reinterpret_cast<float const *>(scale_ptr), 
        reinterpret_cast<float const *>(sh_coeff_ptr), 
        max_sh_degree,
        active_sh_degree, 
        reinterpret_cast<float const *>(opacity_ptr), 
        n_cameras, 
        reinterpret_cast<float const *>(R_c2w_ptr), 
        reinterpret_cast<float const *>(t_c2w_ptr), 
        reinterpret_cast<float const *>(focal_length_x_ptr), 
        reinterpret_cast<float const *>(focal_length_y_ptr), 
        reinterpret_cast<float const *>(principal_x_ptr), 
        reinterpret_cast<float const *>(principal_y_ptr), 
        reinterpret_cast<float const *>(background_ptr), 
        reinterpret_cast<float *>(out_rgb_map_ptr), 
        reinterpret_cast<float *>(out_final_transmittance_ptr), 
        reinterpret_cast<float *>(out_normal_map_ptr),
        reinterpret_cast<float *>(out_depth_denominator_ptr),
        reinterpret_cast<float *>(out_depth_numerator_ptr),
        reinterpret_cast<float *>(out_depth_second_moment_ptr),
        reinterpret_cast<int *>(out_radius_ptr),
        reinterpret_cast<uint32_t *>(out_processed_end_ptr), 
        reinterpret_cast<uint32_t *>(out_n_contributors_ptr),
        gaussian_activity_flags_ptr == 0 ? nullptr : reinterpret_cast<uint32_t *>(gaussian_activity_flags_ptr),
        reinterpret_cast<cudaStream_t>(stream_ptr));
    cuda_check(cudaPeekAtLastError(), "rasterize_gaussian2d_forward");
    
    return reinterpret_cast<std::uint64_t>(workspace);
}

void rasterize_gaussian2d_backward_ptr(
    py::object const & python_config,

    int n_gaussians,
    std::uint64_t xyz_ptr,
    std::uint64_t quat_raw_ptr,
    std::uint64_t quat_unit_ptr,
    std::uint64_t scale_ptr,
    std::uint64_t sh_coeff_ptr,
    int max_sh_degree,
    int active_sh_degree,
    std::uint64_t opacity_ptr,
    
    int n_cameras,
    std::uint64_t R_c2w_ptr,
    std::uint64_t t_c2w_ptr,
    std::uint64_t focal_length_x_ptr,
    std::uint64_t focal_length_y_ptr,
    std::uint64_t principal_x_ptr,
    std::uint64_t principal_y_ptr,

    std::uint64_t workspace_ptr,
    
    std::uint64_t background_ptr,
    std::uint64_t final_transmittance_ptr,
    std::uint64_t processed_end_ptr,
    std::uint64_t n_contributors_ptr,
    
    std::uint64_t grad_out_rgb_ptr,
    std::uint64_t grad_out_normal_map_ptr,
    std::uint64_t grad_out_depth_denominator_ptr,
    std::uint64_t grad_out_depth_numerator_ptr,
    std::uint64_t grad_out_depth_second_moment_ptr,

    std::uint64_t out_grad_xyz_ptr,
    std::uint64_t out_grad_quat_raw_ptr,
    std::uint64_t out_grad_log_scale_ptr,
    std::uint64_t out_grad_sh_coeff_ptr,
    std::uint64_t out_grad_opacity_ptr,
    std::uint64_t out_grad_ndc_xy_ptr,
    int device,
    std::uint64_t stream_ptr)
{
    rasterizer_constants config = make_config(python_config);

    require_pointer(workspace_ptr, "workspace_ptr");
    require_pointer(xyz_ptr, "xyz_ptr");
    require_pointer(quat_raw_ptr, "quat_raw_ptr");
    require_pointer(quat_unit_ptr, "quat_unit_ptr");
    require_pointer(scale_ptr, "scale_ptr");
    require_pointer(sh_coeff_ptr, "sh_coeff_ptr");
    require_pointer(opacity_ptr, "opacity_ptr");
    require_pointer(R_c2w_ptr, "R_c2w_ptr");
    require_pointer(t_c2w_ptr, "t_c2w_ptr");
    require_pointer(focal_length_x_ptr, "focal_length_x_ptr");
    require_pointer(focal_length_y_ptr, "focal_length_y_ptr");
    require_pointer(principal_x_ptr, "principal_x_ptr");
    require_pointer(principal_y_ptr, "principal_y_ptr");
    require_pointer(background_ptr, "background_ptr");
    require_pointer(final_transmittance_ptr, "final_transmittance_ptr");
    require_pointer(processed_end_ptr, "processed_end_ptr");
    require_pointer(n_contributors_ptr, "n_contributors_ptr");
    require_pointer(grad_out_rgb_ptr, "grad_out_rgb_ptr");
    require_pointer(grad_out_normal_map_ptr, "grad_out_normal_map_ptr");
    require_pointer(grad_out_depth_denominator_ptr, "grad_out_depth_denominator_ptr");
    require_pointer(grad_out_depth_numerator_ptr, "grad_out_depth_numerator_ptr");
    require_pointer(grad_out_depth_second_moment_ptr, "grad_out_depth_second_moment_ptr");
    require_pointer(out_grad_xyz_ptr, "out_grad_xyz_ptr");
    require_pointer(out_grad_quat_raw_ptr, "out_grad_quat_raw_ptr");
    require_pointer(out_grad_log_scale_ptr, "out_grad_log_scale_ptr");
    require_pointer(out_grad_sh_coeff_ptr, "out_grad_sh_coeff_ptr");
    require_pointer(out_grad_opacity_ptr, "out_grad_opacity_ptr");
    require_pointer(out_grad_ndc_xy_ptr, "out_grad_ndc_xy_ptr");
    
    CudaDeviceGuard const guard(device);
    auto *workspace = reinterpret_cast<RasterizeForwardWorkspace *>(workspace_ptr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    
    rasterize_gaussian2d_backward(
        config,
        n_gaussians, 
        reinterpret_cast<float const *>(xyz_ptr), 
        reinterpret_cast<float const *>(quat_raw_ptr), 
        reinterpret_cast<float const *>(quat_unit_ptr), 
        reinterpret_cast<float const *>(scale_ptr), 
        reinterpret_cast<float const *>(sh_coeff_ptr), 
        max_sh_degree,
        active_sh_degree, 
        reinterpret_cast<float const *>(opacity_ptr), 
        n_cameras, 
        reinterpret_cast<float const *>(R_c2w_ptr), 
        reinterpret_cast<float const *>(t_c2w_ptr), 
        reinterpret_cast<float const *>(focal_length_x_ptr), 
        reinterpret_cast<float const *>(focal_length_y_ptr), 
        reinterpret_cast<float const *>(principal_x_ptr), 
        reinterpret_cast<float const *>(principal_y_ptr), 
        workspace, 
        reinterpret_cast<float const *>(background_ptr), 
        reinterpret_cast<float const *>(final_transmittance_ptr), 
        reinterpret_cast<uint32_t const *>(processed_end_ptr), 
        reinterpret_cast<uint32_t const *>(n_contributors_ptr), 
        reinterpret_cast<float const *>(grad_out_rgb_ptr), 
        reinterpret_cast<float const *>(grad_out_normal_map_ptr),
        reinterpret_cast<float const *>(grad_out_depth_denominator_ptr),
        reinterpret_cast<float const *>(grad_out_depth_numerator_ptr),
        reinterpret_cast<float const *>(grad_out_depth_second_moment_ptr),
        reinterpret_cast<float *>(out_grad_xyz_ptr), 
        reinterpret_cast<float *>(out_grad_quat_raw_ptr), 
        reinterpret_cast<float *>(out_grad_log_scale_ptr), 
        reinterpret_cast<float *>(out_grad_sh_coeff_ptr), 
        reinterpret_cast<float *>(out_grad_opacity_ptr), 
        reinterpret_cast<float *>(out_grad_ndc_xy_ptr),
        stream);
    release_rasterize_gaussian2d_workspace(workspace, stream);
    cuda_check(cudaPeekAtLastError(), "rasterize_gaussian2d_backward");
}

void release_gaussian2d_workspace_ptr(std::uint64_t workspace_ptr, int device, std::uint64_t stream_ptr)
{
    if (workspace_ptr == 0)
    {
        return;
    }

    CudaDeviceGuard const guard(device);
    release_rasterize_gaussian2d_workspace(reinterpret_cast<RasterizeForwardWorkspace *>(workspace_ptr), reinterpret_cast<cudaStream_t>(stream_ptr));
}

void is_in_frustum_ptr(
    py::object const & python_config,
    int n_gaussians,
    std::uint64_t xyz_ptr,
    std::uint64_t quat_ptr,
    std::uint64_t scale_ptr,
    int n_cameras,
    std::uint64_t R_c2w_ptr,
    std::uint64_t t_c2w_ptr,
    std::uint64_t focal_length_x_ptr,
    std::uint64_t focal_length_y_ptr,
    std::uint64_t principal_x_ptr,
    std::uint64_t principal_y_ptr,
    std::uint64_t gaussian_activity_flags_ptr,
    int device,
    std::uint64_t stream_ptr)
{
    rasterizer_constants config = make_config(python_config);
    
    require_pointer(xyz_ptr, "xyz_ptr");
    require_pointer(quat_ptr, "quat_ptr");
    require_pointer(scale_ptr, "scale_ptr");
    require_pointer(R_c2w_ptr, "R_c2w_ptr");
    require_pointer(t_c2w_ptr, "t_c2w_ptr");
    require_pointer(focal_length_x_ptr, "focal_length_x_ptr");
    require_pointer(focal_length_y_ptr, "focal_length_y_ptr");
    require_pointer(principal_x_ptr, "principal_x_ptr");
    require_pointer(principal_y_ptr, "principal_y_ptr");
    
    CudaDeviceGuard const guard(device);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    
    is_in_frustum(
        config,
        n_gaussians,
        reinterpret_cast<float const *>(xyz_ptr),
        reinterpret_cast<float const *>(quat_ptr),
        reinterpret_cast<float const *>(scale_ptr),
        n_cameras,
        reinterpret_cast<float const *>(R_c2w_ptr),
        reinterpret_cast<float const *>(t_c2w_ptr),
        reinterpret_cast<float const *>(focal_length_x_ptr),
        reinterpret_cast<float const *>(focal_length_y_ptr),
        reinterpret_cast<float const *>(principal_x_ptr),
        reinterpret_cast<float const *>(principal_y_ptr),
        reinterpret_cast<uint32_t *>(gaussian_activity_flags_ptr),
        stream
    );
}

void draw_lines_ptr(
    int n_lines,
    std::uint64_t starts_ptr,
    std::uint64_t ends_ptr,
    std::uint64_t VP_ptr,
    int width,
    int height,
    std::uint64_t color_ptr,
    std::uint64_t framebuffer_ptr,
    int device,
    std::uint64_t stream_ptr)
{
    if (n_lines <= 0 || width <= 0 || height <= 0)
    {
        return;
    }

    require_pointer(starts_ptr, "starts_ptr");
    require_pointer(ends_ptr, "ends_ptr");
    require_pointer(VP_ptr, "VP_ptr");
    require_pointer(color_ptr, "color_ptr");
    require_pointer(framebuffer_ptr, "framebuffer_ptr");

    CudaDeviceGuard const guard(device);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    
    draw_lines(
        n_lines,
        reinterpret_cast<float const *>(starts_ptr),
        reinterpret_cast<float const *>(ends_ptr),
        reinterpret_cast<float const *>(VP_ptr),
        width,
        height,
        reinterpret_cast<float const *>(color_ptr),
        reinterpret_cast<float*>(framebuffer_ptr),
        stream);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("rasterize_gaussian2d_forward", &rasterize_gaussian2d_forward_ptr, "Forward rasterization returning an opaque backward workspace");
    m.def("rasterize_gaussian2d_backward", &rasterize_gaussian2d_backward_ptr, "Backward rasterization consuming the forward workspace");
    m.def("release_gaussian2d_workspace", &release_gaussian2d_workspace_ptr, "Release an unused forward workspace");
    m.def("is_in_frustum", &is_in_frustum_ptr, "Indices of gaussians at least in a view frustum");
    m.def("draw_lines", &draw_lines_ptr, "Draw lines");
}
