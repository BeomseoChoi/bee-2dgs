#include <cstddef>
#include <cstdint>
#include <cmath>

#include "config.h"
#include "utils.h"
#include "../gaussian2d_rasterizer.h"

#include "utils.cuh"
#include "vec.cuh"
#include "mat.cuh"
#include "key_value_helper.cuh"
#include "sh_basis.cuh"
#include "quaternion_backward.cuh"
#include "rasterize_workspace.cuh"
#include "rasterize_backward.cuh"

struct BackwardPairState
{
    vec3 tangent_0_world;
    vec3 tangent_1_world;
    vec3 normal_world;

    vec3 center_from_camera;

    float denominator;
    float numerator;
    float tau;

    vec3 center_relative;
    float eta_0;
    float eta_1;

    // bool local_valid;
    bool local_wins;

    float delta_local_squared;
    float delta_screen_squared;
    float delta_squared;

    vec3 gaussian_center_cam;
    float inverse_center_depth;

    float gaussian_center_screen_x;
    float gaussian_center_screen_y;

    float delta_screen_x;
    float delta_screen_y;

    float weight;
    float beta;
    float alpha_unclamped;
    float alpha;
};

__device__ __forceinline__ bool replay_gaussian_pair(
    float pixel_x, 
    float pixel_y, 
    float focal_length_x, 
    float focal_length_y, 
    float principal_x, 
    float principal_y,
    mat3 const &R_c2w, 
    vec3 const &camera_origin_world, 
    vec3 const &ray_direction_world, 
    vec3 const &gaussian_center_world,
    mat3 const &R_gaussian, 
    float const *scale, 
    float opacity_parameter, 
    bool opacity_is_logit, 
    float epsilon_denominator,
    float support_tau, 
    float alpha_max, 
    float epsilon_alpha, 
    rasterizer_constants const &config, 
    BackwardPairState *out_state)
{
    float const scale_0 = scale[0];
    float const scale_1 = scale[1];

    float constexpr minimum_scale = 1e-8f;

    if (!(scale_0 > minimum_scale) || !(scale_1 > minimum_scale) || !isfinite(scale_0) || !isfinite(scale_1))
    {
        return false;
    }

    BackwardPairState state{};

    state.tangent_0_world = R_gaussian.column(0);
    state.tangent_1_world = R_gaussian.column(1);
    state.normal_world = R_gaussian.column(2);

    state.center_from_camera = gaussian_center_world - camera_origin_world;

    mat3 const R_w2c = R_c2w.transpose();

    state.gaussian_center_cam = R_w2c * state.center_from_camera;

    float const center_depth = state.gaussian_center_cam[2];

    if (!(center_depth > config.near_plane) || !isfinite(center_depth))
    {
        return false;
    }

    state.inverse_center_depth = 1.0f / center_depth;
    state.gaussian_center_screen_x = focal_length_x * state.gaussian_center_cam[0] * state.inverse_center_depth + principal_x;
    state.gaussian_center_screen_y = focal_length_y * state.gaussian_center_cam[1] * state.inverse_center_depth + principal_y;
    if (!isfinite(state.gaussian_center_screen_x) || !isfinite(state.gaussian_center_screen_y))
    {
        return false;
    }

    state.delta_screen_x = pixel_x - state.gaussian_center_screen_x;
    state.delta_screen_y = pixel_y - state.gaussian_center_screen_y;
    state.delta_screen_squared =
        config.inverse_filter_sigma_squared *
        (state.delta_screen_x * state.delta_screen_x + state.delta_screen_y * state.delta_screen_y);
    if (!(state.delta_screen_squared >= 0.0f) || !isfinite(state.delta_screen_squared))
    {
        return false;
    }

    state.denominator = dot(state.normal_world, ray_direction_world);
    if (fabsf(state.denominator) <= epsilon_denominator || !isfinite(state.denominator))
    {
        return false;
    }

    state.numerator = dot(state.normal_world, state.center_from_camera);
    state.tau = state.numerator / state.denominator;
    if (!(state.tau > 0.0f) || !isfinite(state.tau))
    {
        return false;
    }

    vec3 const hit_world = camera_origin_world + state.tau * ray_direction_world;
    state.center_relative = hit_world - gaussian_center_world;
    state.eta_0 = dot(state.tangent_0_world, state.center_relative);
    state.eta_1 = dot(state.tangent_1_world, state.center_relative);

    float const inverse_scale_0 = 1.0f / scale_0;
    float const inverse_scale_1 = 1.0f / scale_1;
    float const normalized_eta_0 = state.eta_0 * inverse_scale_0;
    float const normalized_eta_1 = state.eta_1 * inverse_scale_1;

    state.delta_local_squared = normalized_eta_0 * normalized_eta_0 + normalized_eta_1 * normalized_eta_1;
    if (!(state.delta_local_squared >= 0.0f) || !isfinite(state.delta_local_squared))
    {
        return false;
    }

    state.local_wins = state.delta_local_squared <= state.delta_screen_squared;
    state.delta_squared = state.local_wins ? state.delta_local_squared : state.delta_screen_squared;
    if (state.delta_squared > support_tau)
    {
        return false;
    }

    state.weight = __expf(-0.5f * state.delta_squared);
    state.beta = opacity_is_logit ? sigmoid(opacity_parameter) : clamp_01(opacity_parameter);
    state.alpha_unclamped = state.beta * state.weight;
    state.alpha = fminf(state.alpha_unclamped, alpha_max);
    if (!(state.alpha >= epsilon_alpha) || !isfinite(state.alpha))
    {
        return false;
    }

    *out_state = state;
    return true;
}

__device__ __forceinline__ vec3 evaluate_sh_color_backward(
    int gaussian_id, 
    int max_sh_degree, 
    int active_sh_degree, 
    vec3 const &camera_origin_world, 
    vec3 const &gaussian_center_world,
    float const *__restrict__ sh_coeff_arr, 
    vec3 const &grad_color, 
    vec3 *out_color, 
    float *__restrict__ out_grad_sh_coeff_arr)
{
    int const n_coefficients = (active_sh_degree + 1) * (active_sh_degree + 1);
    vec3 const direction_unnormalized = camera_origin_world - gaussian_center_world;
    float const distance_squared = dot(direction_unnormalized, direction_unnormalized);

    if (!(distance_squared > 1e-20f) || !isfinite(distance_squared))
    {
        *out_color = vec3{0.0f, 0.0f, 0.0f};
        return vec3{0.0f, 0.0f, 0.0f};
    }

    int const n_max_coefficients = (max_sh_degree + 1) * (max_sh_degree + 1);
    float const inverse_distance = rsqrtf(distance_squared);
    vec3 const direction = inverse_distance * direction_unnormalized;
    float basis[16];
    evaluate_sh_basis(direction, active_sh_degree, basis);
    vec3 pre_color{0.0f, 0.0f, 0.0f};

    for (int coefficient_id = 0; coefficient_id < n_coefficients; ++coefficient_id)
    {
        float const *coefficient = sh_coeff_arr + (static_cast<std::size_t>(gaussian_id) * n_max_coefficients + coefficient_id) * 3;
        pre_color[0] += coefficient[0] * basis[coefficient_id];
        pre_color[1] += coefficient[1] * basis[coefficient_id];
        pre_color[2] += coefficient[2] * basis[coefficient_id];
    }

    vec3 const color{fmaxf(pre_color[0] + 0.5f, 0.0f), fmaxf(pre_color[1] + 0.5f, 0.0f), fmaxf(pre_color[2] + 0.5f, 0.0f)};
    vec3 const grad_pre_color{
        pre_color[0] + 0.5f > 0.0f ? grad_color[0] : 0.0f,
        pre_color[1] + 0.5f > 0.0f ? grad_color[1] : 0.0f,
        pre_color[2] + 0.5f > 0.0f ? grad_color[2] : 0.0f};

    float grad_basis[16]{};

    for (int coefficient_id = 0; coefficient_id < n_coefficients; ++coefficient_id)
    {
        float const *coefficient = sh_coeff_arr + (static_cast<std::size_t>(gaussian_id) * n_max_coefficients + coefficient_id) * 3;
        float *grad_coefficient = out_grad_sh_coeff_arr + (static_cast<std::size_t>(gaussian_id) * n_max_coefficients + coefficient_id) * 3;
        atomicAdd(grad_coefficient + 0, grad_pre_color[0] * basis[coefficient_id]);
        atomicAdd(grad_coefficient + 1, grad_pre_color[1] * basis[coefficient_id]);
        atomicAdd(grad_coefficient + 2, grad_pre_color[2] * basis[coefficient_id]);
        grad_basis[coefficient_id] = coefficient[0] * grad_pre_color[0] + coefficient[1] * grad_pre_color[1] +
            coefficient[2] * grad_pre_color[2];
    }
    constexpr float C1 = SH::C1;
    constexpr float C2_0 = SH::C2_0;
    constexpr float C2_1 = SH::C2_1;
    constexpr float C2_2 = SH::C2_2;
    constexpr float C2_3 = SH::C2_3;
    constexpr float C2_4 = SH::C2_4;
    constexpr float C3_0 = SH::C3_0;
    constexpr float C3_1 = SH::C3_1;
    constexpr float C3_2 = SH::C3_2;
    constexpr float C3_3 = SH::C3_3;
    constexpr float C3_4 = SH::C3_4;
    constexpr float C3_5 = SH::C3_5;
    constexpr float C3_6 = SH::C3_6;
    
    float const x = direction[0];
    float const y = direction[1];
    float const z = direction[2];
    float const xx = x * x;
    float const yy = y * y;
    float const zz = z * z;
    vec3 grad_direction{0.0f, 0.0f, 0.0f};

    if (active_sh_degree >= 1)
    {
        grad_direction[1] += -C1 * grad_basis[1];
        grad_direction[2] += C1 * grad_basis[2];
        grad_direction[0] += -C1 * grad_basis[3];
    }

    if (active_sh_degree >= 2)
    {
        grad_direction[0] += C2_0 * y * grad_basis[4];
        grad_direction[1] += C2_0 * x * grad_basis[4];
        grad_direction[1] += C2_1 * z * grad_basis[5];
        grad_direction[2] += C2_1 * y * grad_basis[5];
        grad_direction[0] += -2.0f * C2_2 * x * grad_basis[6];
        grad_direction[1] += -2.0f * C2_2 * y * grad_basis[6];
        grad_direction[2] += 4.0f * C2_2 * z * grad_basis[6];
        grad_direction[0] += C2_3 * z * grad_basis[7];
        grad_direction[2] += C2_3 * x * grad_basis[7];
        grad_direction[0] += 2.0f * C2_4 * x * grad_basis[8];
        grad_direction[1] += -2.0f * C2_4 * y * grad_basis[8];
    }

    if (active_sh_degree >= 3)
    {
        // basis[9] =
        // C3_0 * y * (3*x^2 - y^2)
        grad_direction[0] += 6.0f * C3_0 * x * y * grad_basis[9];
        grad_direction[1] += 3.0f * C3_0 * (xx - yy) * grad_basis[9];

        // basis[10] = C3_1 * x*y*z
        grad_direction[0] += C3_1 * y * z * grad_basis[10];
        grad_direction[1] += C3_1 * x * z * grad_basis[10];
        grad_direction[2] += C3_1 * x * y * grad_basis[10];

        // basis[11] =
        // C3_2 * y * (4*z^2 - x^2 - y^2)
        grad_direction[0] += -2.0f * C3_2 * x * y * grad_basis[11];
        grad_direction[1] += C3_2 * (4.0f * zz - xx - 3.0f * yy ) * grad_basis[11];
        grad_direction[2] += 8.0f * C3_2 * y * z * grad_basis[11];

        // basis[12] =
        // C3_3 * z * (2*z^2 - 3*x^2 - 3*y^2)
        grad_direction[0] += -6.0f * C3_3 * x * z * grad_basis[12];
        grad_direction[1] += -6.0f * C3_3 * y * z * grad_basis[12];
        grad_direction[2] += 3.0f * C3_3 * (2.0f * zz - xx - yy ) * grad_basis[12];

        // basis[13] =
        // C3_4 * x * (4*z^2 - x^2 - y^2)
        grad_direction[0] += C3_4 * (4.0f * zz - 3.0f * xx - yy) * grad_basis[13];
        grad_direction[1] += -2.0f * C3_4 * x * y * grad_basis[13];
        grad_direction[2] += 8.0f * C3_4 * x * z * grad_basis[13];

        // basis[14] = C3_5 * z * (x^2 - y^2)
        grad_direction[0] += 2.0f * C3_5 * x * z * grad_basis[14];
        grad_direction[1] += -2.0f * C3_5 * y * z * grad_basis[14];
        grad_direction[2] += C3_5 * (xx - yy) * grad_basis[14];

        // basis[15] =
        // C3_6 * x * (x^2 - 3*y^2)
        grad_direction[0] += 3.0f * C3_6 * (xx - yy) * grad_basis[15];
        grad_direction[1] += -6.0f * C3_6 * x * y * grad_basis[15];
    }

    float const parallel = dot(direction, grad_direction);
    vec3 const grad_direction_unnormalized = inverse_distance * (grad_direction - parallel * direction);
    *out_color = color;
    return -grad_direction_unnormalized;
}


__global__ void rasterize_gaussian2d_backward_kernel(
    int n_gaussians, 
    int n_cameras, 
    int max_sh_degree, 
    int active_sh_degree, 
    float const *__restrict__ xyz_arr,
    float const *__restrict__ quat_unit_arr, 
    float const *__restrict__ scale_arr, 
    float const *__restrict__ sh_coeff_arr,
    float const *__restrict__ opacity_arr, 
    float const *__restrict__ R_c2w_arr, 
    float const *__restrict__ t_c2w_arr,
    float const *__restrict__ focal_length_x_arr, 
    float const *__restrict__ focal_length_y_arr,
    float const *__restrict__ principal_x_arr, 
    float const *__restrict__ principal_y_arr, 
    int4 const *__restrict__ bbox_arr,
    uint2 const *__restrict__ tile_range_arr, 
    SortValue const *__restrict__ sorted_values, 
    float const *__restrict__ background,
    float const *__restrict__ final_transmittance_arr, 
    uint32_t const *__restrict__ processed_end_arr,
    uint32_t const *__restrict__ n_contributors_arr, 
    float const *__restrict__ grad_out_rgb_map,
    float const *__restrict__ grad_out_normal_map, 
    float const *__restrict__ grad_out_depth_denominator,
    float const *__restrict__ grad_out_depth_numerator, 
    float const *__restrict__ grad_out_depth_second_moment,
    rasterizer_constants const &config, 
    float *__restrict__ out_grad_xyz_arr, 
    float *__restrict__ out_grad_quat_unit_arr,
    float *__restrict__ out_grad_log_scale_arr, 
    float *__restrict__ out_grad_sh_coeff_arr, 
    float *__restrict__ out_grad_opacity_arr,
    float *__restrict__ out_grad_ndc_xy_arr)
{
    int const pixel_x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    int const pixel_y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    int const camera_id = static_cast<int>(blockIdx.z);

    if (pixel_x >= config.width || pixel_y >= config.height || camera_id >= n_cameras)
    {
        return;
    }

    int const n_tiles_x = static_cast<int>(gridDim.x);
    int const n_tiles_y = static_cast<int>(gridDim.y);
    int const n_tiles_per_camera = n_tiles_x * n_tiles_y;

    int const local_tile_id = static_cast<int>(blockIdx.y) * n_tiles_x + static_cast<int>(blockIdx.x);
    int const global_tile_id = camera_id * n_tiles_per_camera + local_tile_id;
    uint2 const range = tile_range_arr[global_tile_id];
    uint32_t const begin = range.x;

    std::size_t const pixel_id = 
        (static_cast<std::size_t>(camera_id) * static_cast<std::size_t>(config.height) +
        static_cast<std::size_t>(pixel_y)) * static_cast<std::size_t>(config.width) + static_cast<std::size_t>(pixel_x);

        uint32_t const saved_processed_end = processed_end_arr[pixel_id];
    uint32_t const processed_end = saved_processed_end < range.y ? saved_processed_end : range.y;

    if (processed_end <= begin)
    {
        return;
    }

    mat3 const R_c2w{R_c2w_arr + static_cast<std::size_t>(camera_id) * 9};
    vec3 const camera_origin_world{t_c2w_arr + static_cast<std::size_t>(camera_id) * 3};
    vec3 ray_direction_world;

    bool const ray_is_valid = make_world_ray_direction(
        static_cast<float>(pixel_x) + 0.5f, 
        static_cast<float>(pixel_y) + 0.5f, 
        focal_length_x_arr[camera_id],
        focal_length_y_arr[camera_id], 
        principal_x_arr[camera_id], 
        principal_y_arr[camera_id], 
        R_c2w, 
        &ray_direction_world);

    if (!ray_is_valid)
    {
        return;
    }

    vec3 grad_pixel{0.0f, 0.0f, 0.0f};

    if (grad_out_rgb_map != nullptr)
    {
        float const *grad_rgb = grad_out_rgb_map + pixel_id * static_cast<std::size_t>(config.channels);
        grad_pixel[0] = grad_rgb[0];
        grad_pixel[1] = grad_rgb[1];
        grad_pixel[2] = grad_rgb[2];
    }

    vec3 grad_normal_pixel{0.0f, 0.0f, 0.0f};

    if (grad_out_normal_map != nullptr)
    {
        float const *grad_normal = grad_out_normal_map + pixel_id * 3;
        grad_normal_pixel[0] = grad_normal[0];
        grad_normal_pixel[1] = grad_normal[1];
        grad_normal_pixel[2] = grad_normal[2];
    }

    float const grad_A = grad_out_depth_denominator != nullptr ? grad_out_depth_denominator[pixel_id] : 0.0f;
    float const grad_M1 = grad_out_depth_numerator != nullptr ? grad_out_depth_numerator[pixel_id] : 0.0f;
    float const grad_M2 = grad_out_depth_second_moment != nullptr ? grad_out_depth_second_moment[pixel_id] : 0.0f;

    vec3 const background_color{background};
    float grad_transmittance_after = dot(grad_pixel, background_color);
    float transmittance_after = final_transmittance_arr[pixel_id];
    uint32_t reverse_active_count = 0;

    float const epsilon_denominator = config.epsilon_denominator;
    float const alpha_max = config.alpha_max;
    float const epsilon_alpha = config.epsilon_alpha;

    for (uint32_t reverse_index = processed_end; reverse_index > begin; --reverse_index)
    {
        uint32_t const candidate_index = reverse_index - 1;
        uint32_t const item_id = sorted_values[candidate_index];
        uint32_t const gaussian_id = item_gaussian_id(item_id, static_cast<uint32_t>(n_gaussians));

#ifdef RASTERIZER_DEBUG
        uint32_t const candidate_camera_id = item_camera_id(item_id, static_cast<uint32_t>(n_gaussians));

        if (candidate_camera_id != static_cast<uint32_t>(camera_id))
        {
            asm("trap;");
        }
#endif

        if (gaussian_id >= static_cast<uint32_t>(n_gaussians))
        {
            continue;
        }

        int4 const bbox = bbox_arr[item_id];

        if (pixel_x < bbox.x || pixel_x >= bbox.z || pixel_y < bbox.y || pixel_y >= bbox.w)
        {
            continue;
        }

        float const *xyz = xyz_arr + static_cast<std::size_t>(gaussian_id) * 3;
        float const *quat = quat_unit_arr + static_cast<std::size_t>(gaussian_id) * 4;
        float const *scale = scale_arr + static_cast<std::size_t>(gaussian_id) * 2;
        vec3 const gaussian_center_world{xyz};
        vec4 const q_unit{quat};
        mat3 R_gaussian = quat_to_rotmat(q_unit);

        BackwardPairState state;
        bool const active = replay_gaussian_pair(
            static_cast<float>(pixel_x) + 0.5f, 
            static_cast<float>(pixel_y) + 0.5f, 
            focal_length_x_arr[camera_id],
            focal_length_y_arr[camera_id], 
            principal_x_arr[camera_id], 
            principal_y_arr[camera_id], 
            R_c2w, 
            camera_origin_world,
            ray_direction_world, 
            gaussian_center_world, 
            R_gaussian, 
            scale, 
            opacity_arr[gaussian_id], 
            config.opacity_is_logit,
            epsilon_denominator, 
            config.support_tau, 
            alpha_max, 
            epsilon_alpha, 
            config, 
            &state);

        if (!active)
        {
            continue;
        }

        float const one_minus_alpha = 1.0f - state.alpha;
        float const transmittance_before = transmittance_after / one_minus_alpha;
        float const contribution = transmittance_before * state.alpha;
        float const tau_squared = state.tau * state.tau;

        vec3 const grad_color = contribution * grad_pixel;
        vec3 color;
        vec3 const grad_center_color = evaluate_sh_color_backward(
            static_cast<int>(gaussian_id), 
            max_sh_degree, 
            active_sh_degree, 
            camera_origin_world, 
            gaussian_center_world,
            sh_coeff_arr, 
            grad_color, 
            &color, 
            out_grad_sh_coeff_arr);

        vec3 grad_center_geometry{0.0f, 0.0f, 0.0f};
        float const contribution_payload = 
            dot(grad_pixel, color) + 
            dot(grad_normal_pixel, state.normal_world) + 
            grad_A + grad_M1 * state.tau + grad_M2 * tau_squared;
        
        float const grad_alpha = transmittance_before * (contribution_payload - grad_transmittance_after);
        float const grad_transmittance_before = state.alpha * contribution_payload + one_minus_alpha * grad_transmittance_after;

        float const grad_alpha_unclamped = state.alpha_unclamped < alpha_max ? grad_alpha : 0.0f;
        float const grad_beta = state.weight * grad_alpha_unclamped;
        float const grad_weight = state.beta * grad_alpha_unclamped;
        float const grad_delta_squared = -0.5f * state.weight * grad_weight;

        vec3 grad_tangent_0{0.0f, 0.0f, 0.0f};
        vec3 grad_tangent_1{0.0f, 0.0f, 0.0f};
        vec3 grad_normal = contribution * grad_normal_pixel;
        float grad_tau = contribution * (grad_M1 + 2.0f * state.tau * grad_M2);
        float grad_log_scale_0 = 0.0f;
        float grad_log_scale_1 = 0.0f;

        if (state.local_wins)
        {
            float const inverse_scale_0_squared = 1.0f / (scale[0] * scale[0]);
            float const inverse_scale_1_squared = 1.0f / (scale[1] * scale[1]);
            float const grad_eta_0 = 2.0f * grad_delta_squared * state.eta_0 * inverse_scale_0_squared;
            float const grad_eta_1 = 2.0f * grad_delta_squared * state.eta_1 * inverse_scale_1_squared;

            grad_log_scale_0 = -2.0f * grad_delta_squared * state.eta_0 * state.eta_0 * inverse_scale_0_squared;
            grad_log_scale_1 = -2.0f * grad_delta_squared * state.eta_1 * state.eta_1 * inverse_scale_1_squared;

            vec3 const grad_center_relative = grad_eta_0 * state.tangent_0_world + grad_eta_1 * state.tangent_1_world;
            grad_tau += dot(grad_center_relative, ray_direction_world);
            grad_center_geometry += -grad_center_relative;
            grad_tangent_0 += grad_eta_0 * state.center_relative;
            grad_tangent_1 += grad_eta_1 * state.center_relative;
        }
        else
        {
            float const inverse_filter_sigma_squared = config.inverse_filter_sigma_squared;
            float const grad_center_screen_x = -2.0f * inverse_filter_sigma_squared * state.delta_screen_x * grad_delta_squared;
            float const grad_center_screen_y = -2.0f * inverse_filter_sigma_squared * state.delta_screen_y * grad_delta_squared;
            float const center_camera_x = state.gaussian_center_cam[0];
            float const center_camera_y = state.gaussian_center_cam[1];
            float const inverse_z = state.inverse_center_depth;
            float const inverse_z_squared = inverse_z * inverse_z;
            vec3 grad_center_camera;

            grad_center_camera[0] = grad_center_screen_x * focal_length_x_arr[camera_id] * inverse_z;
            grad_center_camera[1] = grad_center_screen_y * focal_length_y_arr[camera_id] * inverse_z;
            grad_center_camera[2] = -grad_center_screen_x * focal_length_x_arr[camera_id] * center_camera_x * inverse_z_squared -
                grad_center_screen_y * focal_length_y_arr[camera_id] * center_camera_y * inverse_z_squared;
            grad_center_geometry += R_c2w * grad_center_camera;
        }

        float const grad_numerator = grad_tau / state.denominator;
        float const grad_denominator = -grad_tau * state.numerator / (state.denominator * state.denominator);
        grad_center_geometry += grad_numerator * state.normal_world;
        grad_normal += grad_numerator * state.center_from_camera + grad_denominator * ray_direction_world;
 
        mat3 const R_w2c = R_c2w.transpose();
        vec3 const grad_center_geometry_camera = R_w2c * grad_center_geometry;
        float const center_depth = state.gaussian_center_cam[2];

        float const grad_ndc_x = grad_center_geometry_camera[0] * center_depth / focal_length_x_arr[camera_id] *
            (0.5f * static_cast<float>(config.width));

        float const grad_ndc_y = -grad_center_geometry_camera[1] * center_depth / focal_length_y_arr[camera_id] *
            (0.5f * static_cast<float>(config.height));

        std::size_t const camera_gaussian_id = static_cast<std::size_t>(camera_id) * static_cast<std::size_t>(n_gaussians) +
            static_cast<std::size_t>(gaussian_id);

        float *grad_ndc_xy = out_grad_ndc_xy_arr + camera_gaussian_id * 2;
        atomicAdd(grad_ndc_xy + 0, grad_ndc_x);
        atomicAdd(grad_ndc_xy + 1, grad_ndc_y);


        mat3 grad_rotation;
        grad_rotation(0, 0) = grad_tangent_0[0];
        grad_rotation(1, 0) = grad_tangent_0[1];
        grad_rotation(2, 0) = grad_tangent_0[2];
        grad_rotation(0, 1) = grad_tangent_1[0];
        grad_rotation(1, 1) = grad_tangent_1[1];
        grad_rotation(2, 1) = grad_tangent_1[2];
        grad_rotation(0, 2) = grad_normal[0];
        grad_rotation(1, 2) = grad_normal[1];
        grad_rotation(2, 2) = grad_normal[2];

        vec4 const grad_quat_unit = rotation_matrix_to_unit_quaternion_gradient(grad_rotation, q_unit);
        float const grad_opacity_parameter = config.opacity_is_logit ? grad_beta * state.beta * (1.0f - state.beta) :
            grad_beta * clamp_01_derivative(opacity_arr[gaussian_id]);

        float *grad_xyz = out_grad_xyz_arr + static_cast<std::size_t>(gaussian_id) * 3;
        float *grad_quat = out_grad_quat_unit_arr + static_cast<std::size_t>(gaussian_id) * 4;
        float *grad_log_scale = out_grad_log_scale_arr + static_cast<std::size_t>(gaussian_id) * 2;

        vec3 const grad_center = grad_center_color + grad_center_geometry;

        atomicAdd(grad_xyz + 0, grad_center[0]);
        atomicAdd(grad_xyz + 1, grad_center[1]);
        atomicAdd(grad_xyz + 2, grad_center[2]);
        atomicAdd(grad_quat + 0, grad_quat_unit[0]);
        atomicAdd(grad_quat + 1, grad_quat_unit[1]);
        atomicAdd(grad_quat + 2, grad_quat_unit[2]);
        atomicAdd(grad_quat + 3, grad_quat_unit[3]);
        atomicAdd(grad_log_scale + 0, grad_log_scale_0);
        atomicAdd(grad_log_scale + 1, grad_log_scale_1);
        atomicAdd(out_grad_opacity_arr + gaussian_id, grad_opacity_parameter);

        grad_transmittance_after = grad_transmittance_before;
        transmittance_after = transmittance_before;
        ++reverse_active_count;
    }

#ifdef RASTERIZER_DEBUG
    if (n_contributors_arr != nullptr && reverse_active_count != n_contributors_arr[pixel_id])
    {
        asm("trap;");
    }
#endif
}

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
    cudaStream_t stream)
{
    if (n_gaussians <= 0 || n_cameras <= 0 || active_sh_degree < 0 || active_sh_degree > 3) 
    {
        return;
    }
    config.throw_if_invalid();

    dim3 const block(static_cast<unsigned int>(config.tile_width), static_cast<unsigned int>(config.tile_height), 1);
    dim3 const grid(
        static_cast<unsigned int>((config.width + config.tile_width - 1) / config.tile_width),
        static_cast<unsigned int>((config.height + config.tile_height - 1) / config.tile_height),
        static_cast<unsigned int>(n_cameras));
    rasterize_gaussian2d_backward_kernel<<<grid, block, 0, stream>>>(
        n_gaussians, 
        n_cameras, 
        max_sh_degree, 
        active_sh_degree, 
        xyz_arr, 
        quat_unit_arr, 
        scale_arr, 
        sh_coeff_arr, 
        opacity_arr,
        R_c2w_arr, 
        t_c2w_arr, 
        focal_length_x_arr, 
        focal_length_y_arr, 
        principal_x_arr, 
        principal_y_arr, 
        bbox_arr, 
        tile_range_arr,
        sorted_values, 
        background, 
        final_transmittance_arr, 
        processed_end_arr, 
        n_contributors_arr, 
        grad_out_rgb_map,
        grad_out_normal_map, 
        grad_out_depth_denominator, 
        grad_out_depth_numerator, 
        grad_out_depth_second_moment, 
        config,
        out_grad_xyz_arr, 
        out_grad_quat_unit_arr, 
        out_grad_log_scale_arr, 
        out_grad_sh_coeff_arr, 
        out_grad_opacity_arr,
        out_grad_ndc_xy_arr);
}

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
    cudaStream_t stream)
{
    if (workspace == nullptr || 
        n_gaussians <= 0 || 
        n_cameras <= 0 || 
        active_sh_degree < 0 || 
        active_sh_degree > 3 ||
        max_sh_degree < 0 || 
        max_sh_degree > 3 || 
        active_sh_degree > max_sh_degree)
    {
        return;
    }

    int const n_max_coefficients = (max_sh_degree + 1) * (max_sh_degree + 1);
    std::size_t const xyz_bytes = static_cast<std::size_t>(n_gaussians) * 3 * sizeof(float);
    std::size_t const quat_bytes = static_cast<std::size_t>(n_gaussians) * 4 * sizeof(float);
    std::size_t const scale_bytes = static_cast<std::size_t>(n_gaussians) * 2 * sizeof(float);
    std::size_t const sh_bytes = static_cast<std::size_t>(n_gaussians) * n_max_coefficients * 3 * sizeof(float);
    std::size_t const opacity_bytes = static_cast<std::size_t>(n_gaussians) * sizeof(float);
    std::size_t const ndc_bytes = static_cast<std::size_t>(n_cameras) * static_cast<std::size_t>(n_gaussians) * 2 * sizeof(float);
    float *grad_quat_unit_arr = nullptr;

    CUDA_CHECK(cudaMemsetAsync(out_grad_xyz_arr, 0, xyz_bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(out_grad_quat_raw_arr, 0, quat_bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(out_grad_log_scale_arr, 0, scale_bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(out_grad_sh_coeff_arr, 0, sh_bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(out_grad_opacity_arr, 0, opacity_bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(out_grad_ndc_xy_arr, 0, ndc_bytes, stream));
    CUDA_CHECK(cudaMallocAsync(&grad_quat_unit_arr, quat_bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(grad_quat_unit_arr, 0, quat_bytes, stream));

    launch_rasterize_gaussian2d_backward(
        n_gaussians, 
        n_cameras, 
        max_sh_degree, 
        active_sh_degree, 
        xyz_arr, 
        quat_unit_arr, 
        scale_arr, 
        sh_coeff_arr, 
        opacity_arr,
        R_c2w_arr, 
        t_c2w_arr, 
        focal_length_x_arr, 
        focal_length_y_arr, 
        principal_x_arr, 
        principal_y_arr, 
        workspace->bbox_arr,
        workspace->tile_range_arr, 
        workspace->sorted_values, 
        background, 
        final_transmittance_arr, 
        processed_end_arr,
        n_contributors_arr, 
        grad_out_rgb_map, 
        grad_out_normal_map, 
        grad_out_depth_denominator, 
        grad_out_depth_numerator,
        grad_out_depth_second_moment, 
        config, 
        out_grad_xyz_arr, 
        grad_quat_unit_arr, 
        out_grad_log_scale_arr, 
        out_grad_sh_coeff_arr,
        out_grad_opacity_arr, 
        out_grad_ndc_xy_arr, 
        stream);
    CUDA_CHECK(cudaPeekAtLastError());

    constexpr int threads = 256;
    int const blocks = (n_gaussians + threads - 1) / threads;
    normalized_quaternion_backward_kernel<<<blocks, threads, 0, stream>>>(n_gaussians, quat_raw_arr, grad_quat_unit_arr, out_grad_quat_raw_arr);
    CUDA_CHECK(cudaPeekAtLastError());
    cuda_free_async(grad_quat_unit_arr, stream);
}

