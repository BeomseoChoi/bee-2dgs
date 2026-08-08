#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <new>

#include "config.h"
#include "utils.h"
#include "../gaussian2d_rasterizer.h"

#include "utils.cuh"
#include "debug.cuh"
#include "vec.cuh"
#include "mat.cuh"

#include "key_value_helper.cuh"
#include "sh_color.cuh"
#include "rasterize_workspace.cuh"

#include "rasterize_forward.cuh"

__device__ __forceinline__ bool compute_AABB_by_covariance(
    float const *__restrict__ xyz,
    mat3 const &R_gaussian,
    float const *__restrict__ scale,
    mat3 const &R_c2w,
    float const *__restrict__ t_c2w,
    float focal_length_x,
    float focal_length_y,
    float principal_x,
    float principal_y,
    int image_width,
    int image_height,
    float support_tau,
    float filter_sigma,
    uint32_t *__restrict__ activity_flags,
    uint32_t gaussian_id,
    int *out_radius,
    int4 *out_bbox,
    float *out_depth);

__global__ void check_overlapped_kernel(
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
    int width,
    int height,
    float support_tau,
    float filter_sigma,
    uint32_t *__restrict__ activity_flags);

void destroy_rasterize_workspace(RasterizeForwardWorkspace *workspace, cudaStream_t stream)
{
    if (workspace == nullptr)
    {
        return;
    }
    cuda_free_async(workspace->sorted_values, stream);
    cuda_free_async(workspace->tile_range_arr, stream);
    cuda_free_async(workspace->bbox_arr, stream);
    delete workspace;
}

void release_rasterize_gaussian2d_workspace(RasterizeForwardWorkspace *workspace, cudaStream_t stream)
{
    destroy_rasterize_workspace(workspace, stream);
}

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
    cudaStream_t stream)
{
    if (n_gaussians <= 0 || n_cameras <= 0)
    {
        return;
    }
    config.throw_if_invalid();

    constexpr int linear_threads = 256;
    int const n_items = n_cameras * n_gaussians;
    int const item_blocks = ceil_div(n_items, linear_threads);

    int const width = config.width;
    int const height = config.height;
    float const support_tau = config.support_tau;
    float const filter_sigma = config.filter_sigma;

    check_overlapped_kernel<<<item_blocks, linear_threads, 0, stream>>>(
        n_gaussians,
        xyz_arr,
        quat_arr,
        scale_arr,
        n_cameras,
        R_c2w_arr,
        t_c2w_arr,
        focal_length_x_arr,
        focal_length_y_arr,
        principal_x_arr,
        principal_y_arr,
        width,
        height,
        support_tau,
        filter_sigma,
        activity_flags);
    CUDA_CHECK(cudaPeekAtLastError());
}

__global__ void check_overlapped_kernel(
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
    int width,
    int height,
    float support_tau,
    float filter_sigma,
    uint32_t *__restrict__ activity_flags)
{
    int const item_id = blockIdx.x * blockDim.x + threadIdx.x;
    int const n_items = n_cameras * n_gaussians;

    if (item_id >= n_items)
    {
        return;
    }

    int const camera_id = item_id / n_gaussians;
    int const gaussian_id = item_id % n_gaussians;

    float const *xyz = xyz_arr + static_cast<std::size_t>(gaussian_id) * 3;
    float const *quat = quat_arr + static_cast<std::size_t>(gaussian_id) * 4;
    float const *scale = scale_arr + static_cast<std::size_t>(gaussian_id) * 2;

    float const *R_c2w = R_c2w_arr + static_cast<std::size_t>(camera_id) * 9;
    float const *t_c2w = t_c2w_arr + static_cast<std::size_t>(camera_id) * 3;
    float const focal_length_x = focal_length_x_arr[camera_id];
    float const focal_length_y = focal_length_y_arr[camera_id];
    float const principal_x = principal_x_arr[camera_id];
    float const principal_y = principal_y_arr[camera_id];

    [[maybe_unused]]
    bool const valid = compute_AABB_by_covariance(
        xyz,
        quat_to_rotmat(vec4(quat)),
        scale,
        mat3(R_c2w),
        t_c2w,
        focal_length_x,
        focal_length_y,
        principal_x,
        principal_y,
        width,
        height,
        support_tau,
        filter_sigma,
        activity_flags,
        static_cast<uint32_t>(gaussian_id),
        nullptr,
        nullptr,
        nullptr);
}

__device__ __forceinline__ bool compute_AABB_by_covariance(
    float const *__restrict__ xyz,
    mat3 const &R_gaussian,
    float const *__restrict__ scale,
    mat3 const &R_c2w,
    float const *__restrict__ t_c2w,
    float focal_length_x,
    float focal_length_y,
    float principal_x,
    float principal_y,
    int image_width,
    int image_height,
    float support_tau,
    float filter_sigma,
    uint32_t *__restrict__ activity_flags,
    uint32_t gaussian_id,
    int *out_radius,
    int4 *out_bbox,
    float *out_depth)
{
    mat3 const R_w2c = R_c2w.transpose();
    vec3 const camera_position_world{t_c2w};
    vec3 const center_world{xyz};
    vec3 const center_cam = R_w2c * (center_world - camera_position_world);
    float const x = center_cam[0];
    float const y = center_cam[1];
    float const z = center_cam[2];
    constexpr float near_z = 1e-5f;

    if (!(z > near_z) || !isfinite(z))
    {
        return false;
    }

    mark_gaussian_activity(activity_flags, gaussian_id, gaussian_projected_bit);

    vec3 const tangent_0_cam = R_w2c * (scale[0] * R_gaussian.column(0));
    vec3 const tangent_1_cam = R_w2c * (scale[1] * R_gaussian.column(1));

    float const inv_z = 1.0f / z;
    float const inv_z2 = inv_z * inv_z;

    vec3 const J_0{focal_length_x * inv_z, 0.0f, -focal_length_x * x * inv_z2};
    vec3 const J_1{0.0f, focal_length_y * inv_z, -focal_length_y * y * inv_z2};

    vec2 const tangent_0_screen{dot(J_0, tangent_0_cam), dot(J_1, tangent_0_cam)};
    vec2 const tangent_1_screen{dot(J_0, tangent_1_cam), dot(J_1, tangent_1_cam)};

    float const cov_xx = tangent_0_screen[0] * tangent_0_screen[0] + tangent_1_screen[0] * tangent_1_screen[0];
    float const cov_yy = tangent_0_screen[1] * tangent_0_screen[1] + tangent_1_screen[1] * tangent_1_screen[1];

    if (!(cov_xx >= 0.0f) || !(cov_yy >= 0.0f) || !isfinite(cov_xx) || !isfinite(cov_yy))
    {
        return false;
    }

    float const center_screen_x = focal_length_x * x * inv_z + principal_x;
    float const center_screen_y = focal_length_y * y * inv_z + principal_y;

    float const local_extent_x = sqrtf(support_tau * fmaxf(cov_xx, 0.0f));
    float const local_extent_y = sqrtf(support_tau * fmaxf(cov_yy, 0.0f));
    float const filter_extent = sqrtf(support_tau) * filter_sigma;

    float const extent_x = fmaxf(local_extent_x, filter_extent);
    float const extent_y = fmaxf(local_extent_y, filter_extent);

    int xmin = static_cast<int>(floorf(center_screen_x - extent_x));
    int ymin = static_cast<int>(floorf(center_screen_y - extent_y));
    int xmax = static_cast<int>(ceilf(center_screen_x + extent_x)) + 1;
    int ymax = static_cast<int>(ceilf(center_screen_y + extent_y)) + 1;

    xmin = max(0, min(xmin, image_width));
    ymin = max(0, min(ymin, image_height));
    xmax = max(0, min(xmax, image_width));
    ymax = max(0, min(ymax, image_height));

    if (xmin >= xmax || ymin >= ymax)
    {
        return false;
    }

    mark_gaussian_activity(activity_flags, gaussian_id, gaussian_image_aabb_overlap_bit);

    int const radius = static_cast<int>(ceilf(fmaxf(extent_x, extent_y)));
    if (out_radius)
    {
        *out_radius = radius;
    }
    if (out_bbox)
    {
        *out_bbox = make_int4(xmin, ymin, xmax, ymax);
    }

    if (out_depth)
    {
        *out_depth = z;
    }

    return true;
}

__global__ void make_bboxes_kernel(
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
    int width,
    int height,
    int tile_width,
    int tile_height,
    float support_tau,
    float filter_sigma,
    int *__restrict__ out_radius,
    int4 *__restrict__ out_bboxes,
    uint32_t *__restrict__ out_n_tiles,
    float *__restrict__ out_depths,
    uint32_t *__restrict__ activity_flags)
{
    int const item_id = blockIdx.x * blockDim.x + threadIdx.x;
    int const n_items = n_cameras * n_gaussians;

    if (item_id >= n_items)
    {
        return;
    }

    int const camera_id = item_id / n_gaussians;
    int const gaussian_id = item_id % n_gaussians;

    float const *xyz = xyz_arr + static_cast<std::size_t>(gaussian_id) * 3;
    float const *quat = quat_arr + static_cast<std::size_t>(gaussian_id) * 4;
    float const *scale = scale_arr + static_cast<std::size_t>(gaussian_id) * 2;

    float const *R_c2w = R_c2w_arr + static_cast<std::size_t>(camera_id) * 9;
    float const *t_c2w = t_c2w_arr + static_cast<std::size_t>(camera_id) * 3;
    float const focal_length_x = focal_length_x_arr[camera_id];
    float const focal_length_y = focal_length_y_arr[camera_id];
    float const principal_x = principal_x_arr[camera_id];
    float const principal_y = principal_y_arr[camera_id];

    int radius = 0;
    int4 bbox = make_int4(0, 0, 0, 0);
    float depth = 0.0f;

    bool const valid = compute_AABB_by_covariance(
        xyz, quat_to_rotmat(vec4(quat)),
        scale,
        mat3(R_c2w),
        t_c2w,
        focal_length_x,
        focal_length_y,
        principal_x,
        principal_y,
        width,
        height,
        support_tau,
        filter_sigma,
        activity_flags,
        static_cast<uint32_t>(gaussian_id),
        &radius,
        &bbox,
        &depth);

    if (!valid)
    {
        out_radius = 0;
        out_bboxes[item_id] = make_int4(0, 0, 0, 0);
        out_n_tiles[item_id] = 0;
        out_depths[item_id] = 0.0f;
        return;
    }

    int const min_tile_x = bbox.x / tile_width;
    int const max_tile_x = (bbox.z - 1) / tile_width;
    int const min_tile_y = bbox.y / tile_height;
    int const max_tile_y = (bbox.w - 1) / tile_height;
    int const n_tiles_x = max_tile_x - min_tile_x + 1;
    int const n_tiles_y = max_tile_y - min_tile_y + 1;

    out_radius[item_id] = radius;
    out_bboxes[item_id] = bbox;
    out_n_tiles[item_id] = static_cast<uint32_t>(n_tiles_x * n_tiles_y);
    out_depths[item_id] = depth;
}

__global__ void get_total_keys_kernel(
    uint32_t const *__restrict__ offsets,
    uint32_t const *__restrict__ counts,
    int n_items,
    uint32_t *__restrict__ out_n_keys)
{
    if (blockIdx.x != 0 || threadIdx.x != 0)
    {
        return;
    }

    if (n_items <= 0)
    {
        *out_n_keys = 0;
        return;
    }

    int const last = n_items - 1;
    *out_n_keys = offsets[last] + counts[last];
}

__global__ void make_keys_values_kernel(
    int n_gaussians,
    int n_cameras,
    int4 const *__restrict__ bboxes,
    float const *__restrict__ depths,
    int tile_width,
    int tile_height,
    int n_tiles_x,
    int n_tiles_per_camera,
    uint32_t const *__restrict__ offsets,
    uint32_t const *__restrict__ tile_counts,
    SortKey *__restrict__ out_keys,
    SortValue *__restrict__ out_values,
    uint32_t *__restrict__ activity_flags)
{
    uint32_t const item_id = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t const n_items = static_cast<uint32_t>(n_cameras) * static_cast<uint32_t>(n_gaussians);

    if (item_id >= n_items || tile_counts[item_id] == 0)
    {
        return;
    }

    uint32_t const camera_id = item_camera_id(item_id, static_cast<uint32_t>(n_gaussians));
    int4 const bbox = bboxes[item_id];
    int const min_tile_x = bbox.x / tile_width;
    int const max_tile_x = (bbox.z - 1) / tile_width;
    int const min_tile_y = bbox.y / tile_height;
    int const max_tile_y = (bbox.w - 1) / tile_height;
    float const depth = depths[item_id];

    if (!(depth >= 0.0f) || !isfinite(depth))
    {
        return;
    }

    uint32_t write_index = offsets[item_id];

    for (int tile_y = min_tile_y; tile_y <= max_tile_y; ++tile_y)
    {
        for (int tile_x = min_tile_x; tile_x <= max_tile_x; ++tile_x)
        {
            uint32_t const local_tile_id = static_cast<uint32_t>(tile_y * n_tiles_x + tile_x);
            uint32_t const global_tile_id = make_global_tile_id(camera_id, local_tile_id, static_cast<uint32_t>(n_tiles_per_camera));
            out_keys[write_index] = make_sort_key(global_tile_id, depth);
            out_values[write_index] = item_id;
            ++write_index;
        }
    }

    mark_gaussian_activity(activity_flags, item_gaussian_id(item_id, static_cast<uint32_t>(n_gaussians)), gaussian_tile_inserted_bit);

#ifdef RASTERIZER_DEBUG
    if (write_index != offsets[item_id] + tile_counts[item_id])
    {
        asm("trap;");
    }
#endif
}

__global__ void make_tile_ranges_kernel(uint32_t n_keys, SortKey const *__restrict__ sorted_keys, uint2 *__restrict__ tile_ranges)
{
    uint32_t const index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= n_keys)
    {
        return;
    }

    uint32_t const tile_id = key_global_tile_id(sorted_keys[index]);
    uint32_t const previous_tile_id = index == 0 ? 0xFFFFFFFFu : key_global_tile_id(sorted_keys[index - 1]);
    uint32_t const next_tile_id = index + 1 >= n_keys ? 0xFFFFFFFFu : key_global_tile_id(sorted_keys[index + 1]);

    if (tile_id != previous_tile_id)
    {
        tile_ranges[tile_id].x = index;
    }

    if (tile_id != next_tile_id)
    {
        tile_ranges[tile_id].y = index + 1;
    }
}

__global__ void reset_forward_metadata_kernel(
    int n_pixels,
    float *__restrict__ out_final_transmittance,
    uint32_t *__restrict__ out_processed_end,
    uint32_t *__restrict__ out_n_contributors)
{
    int const pixel_id = blockIdx.x * blockDim.x + threadIdx.x;

    if (pixel_id >= n_pixels)
    {
        return;
    }

    if (out_final_transmittance != nullptr)
    {
        out_final_transmittance[pixel_id] = 1.0f;
    }

    if (out_processed_end != nullptr)
    {
        out_processed_end[pixel_id] = 0;
    }

    if (out_n_contributors != nullptr)
    {
        out_n_contributors[pixel_id] = 0;
    }
}

void exclusive_scan_u32(uint32_t const *input, uint32_t *output, int n_items, cudaStream_t stream)
{
    void *temporary_storage = nullptr;
    std::size_t temporary_storage_bytes = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, temporary_storage_bytes, input, output, n_items, stream));
    CUDA_CHECK(cudaMallocAsync(&temporary_storage, temporary_storage_bytes, stream));
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(temporary_storage, temporary_storage_bytes, input, output, n_items, stream));
    cuda_free_async(temporary_storage, stream);
}

void radix_sort_pairs(
    SortKey const *keys_in, SortKey *keys_out, SortValue const *values_in, SortValue *values_out, int n_keys, cudaStream_t stream)
{
    void *temporary_storage = nullptr;
    std::size_t temporary_storage_bytes = 0;
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
        nullptr,
        temporary_storage_bytes,
        keys_in,
        keys_out,
        values_in,
        values_out,
        n_keys,
        0,
        64,
        stream));

    CUDA_CHECK(cudaMallocAsync(&temporary_storage, temporary_storage_bytes, stream));

    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
        temporary_storage,
        temporary_storage_bytes,
        keys_in,
        keys_out,
        values_in,
        values_out,
        n_keys,
        0,
        64,
        stream));

    cuda_free_async(temporary_storage, stream);
}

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
    cudaStream_t stream)
{
    if (n_gaussians <= 0 ||
        n_cameras <= 0 ||
        max_sh_degree < 0 ||
        max_sh_degree > 3 ||
        active_sh_degree < 0 ||
        active_sh_degree > max_sh_degree ||
        config.width <= 0 ||
        config.height <= 0 ||
        config.channels != 3 ||
        config.tile_width <= 0 ||
        config.tile_height <= 0 ||
        config.tile_width * config.tile_height > 1024)
    {
        return nullptr;
    }

    constexpr int linear_threads = 256;
    int const n_items = n_cameras * n_gaussians;
    int const n_pixels = n_cameras * config.width * config.height;

    int const n_tiles_x = ceil_div(config.width, config.tile_width);
    int const n_tiles_y = ceil_div(config.height, config.tile_height);
    int const n_tiles_per_camera = n_tiles_x * n_tiles_y;
    int const n_global_tiles = n_cameras * n_tiles_per_camera;

    int const item_blocks = ceil_div(n_items, linear_threads);
    int const pixel_blocks = ceil_div(n_pixels, linear_threads);

    int4 *bbox_arr = nullptr;
    uint32_t *n_tiles_arr = nullptr;
    float *depth_arr = nullptr;
    uint32_t *offset_arr = nullptr;
    uint32_t *n_keys_device = nullptr;
    SortKey *key_arr_unsorted = nullptr;
    SortKey *key_arr_sorted = nullptr;
    SortValue *value_arr_unsorted = nullptr;
    SortValue *value_arr_sorted = nullptr;
    uint2 *tile_range_arr = nullptr;
    float *sh_color_arr = nullptr;

    auto cleanup = [&]()
    {
        cuda_free_async(sh_color_arr, stream);
        cuda_free_async(tile_range_arr, stream);
        cuda_free_async(value_arr_sorted, stream);
        cuda_free_async(value_arr_unsorted, stream);
        cuda_free_async(key_arr_sorted, stream);
        cuda_free_async(key_arr_unsorted, stream);
        cuda_free_async(n_keys_device, stream);
        cuda_free_async(offset_arr, stream);
        cuda_free_async(depth_arr, stream);
        cuda_free_async(n_tiles_arr, stream);
        cuda_free_async(bbox_arr, stream);
    };

    reset_channel_map_kernel<<<pixel_blocks, linear_threads, 0, stream>>>(
        background,
        config.width,
        config.height * n_cameras,
        config.channels,
        out_rgb_map);

    CUDA_CHECK(cudaMallocAsync(&bbox_arr, static_cast<std::size_t>(n_items) * sizeof(int4), stream));
    CUDA_CHECK(cudaMallocAsync(&n_tiles_arr, static_cast<std::size_t>(n_items) * sizeof(uint32_t), stream));
    CUDA_CHECK(cudaMallocAsync(&depth_arr, static_cast<std::size_t>(n_items) * sizeof(float), stream));
    CUDA_CHECK(cudaMallocAsync(&offset_arr, static_cast<std::size_t>(n_items) * sizeof(uint32_t), stream));
    CUDA_CHECK(cudaMallocAsync(&n_keys_device, sizeof(uint32_t), stream));
    CUDA_CHECK(cudaMallocAsync(&sh_color_arr, static_cast<std::size_t>(n_items) * 3 * sizeof(float), stream));
    CUDA_CHECK(cudaMallocAsync(&tile_range_arr, static_cast<std::size_t>(n_global_tiles) * sizeof(uint2), stream));
    CUDA_CHECK(cudaMemsetAsync(tile_range_arr, 0, static_cast<std::size_t>(n_global_tiles) * sizeof(uint2), stream));

    make_sh_colors_kernel<<<item_blocks, linear_threads, 0, stream>>>(
        n_gaussians,
        n_cameras,
        max_sh_degree,
        active_sh_degree,
        xyz_arr,
        t_c2w_arr,
        sh_coeff_arr,
        sh_color_arr);
    CUDA_CHECK(cudaPeekAtLastError());

    make_bboxes_kernel<<<item_blocks, linear_threads, 0, stream>>>(
        n_gaussians,
        xyz_arr,
        quat_arr,
        scale_arr,
        n_cameras,
        R_c2w_arr,
        t_c2w_arr,
        focal_length_x_arr,
        focal_length_y_arr,
        principal_x_arr,
        principal_y_arr,
        config.width,
        config.height,
        config.tile_width,
        config.tile_height,
        config.support_tau,
        config.filter_sigma,
        out_radius_arr,
        bbox_arr,
        n_tiles_arr,
        depth_arr,
        gaussian_activity_flags);
    CUDA_CHECK(cudaPeekAtLastError());

    exclusive_scan_u32(n_tiles_arr, offset_arr, n_items, stream);

    get_total_keys_kernel<<<1, 1, 0, stream>>>(offset_arr, n_tiles_arr, n_items, n_keys_device);
    CUDA_CHECK(cudaPeekAtLastError());

    uint32_t n_keys_host = 0;
    CUDA_CHECK(cudaMemcpyAsync(&n_keys_host, n_keys_device, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    if (n_keys_host > static_cast<uint32_t>(INT_MAX))
    {
        std::fprintf(stderr, "rasterize_gaussian2d_forward: key count exceeds CUB int range: %u\n", n_keys_host);
        cleanup();
        return nullptr;
    }

    if (n_keys_host > 0)
    {
        std::size_t const key_bytes = static_cast<std::size_t>(n_keys_host) * sizeof(SortKey);
        std::size_t const value_bytes = static_cast<std::size_t>(n_keys_host) * sizeof(SortValue);
        CUDA_CHECK(cudaMallocAsync(&key_arr_unsorted, key_bytes, stream));
        CUDA_CHECK(cudaMallocAsync(&key_arr_sorted, key_bytes, stream));
        CUDA_CHECK(cudaMallocAsync(&value_arr_unsorted, value_bytes, stream));
        CUDA_CHECK(cudaMallocAsync(&value_arr_sorted, value_bytes, stream));
        make_keys_values_kernel<<<item_blocks, linear_threads, 0, stream>>>(
            n_gaussians,
            n_cameras,
            bbox_arr,
            depth_arr,
            config.tile_width,
            config.tile_height,
            n_tiles_x,
            n_tiles_per_camera,
            offset_arr,
            n_tiles_arr,
            key_arr_unsorted,
            value_arr_unsorted,
            gaussian_activity_flags);
        CUDA_CHECK(cudaPeekAtLastError());

#ifdef RASTERIZER_DEBUG
        CUDA_CHECK(cudaStreamSynchronize(stream));
#endif

        radix_sort_pairs(key_arr_unsorted,
                         key_arr_sorted,
                         value_arr_unsorted,
                         value_arr_sorted,
                         static_cast<int>(n_keys_host),
                         stream);

        int const range_blocks = ceil_div(static_cast<int>(n_keys_host), linear_threads);
        make_tile_ranges_kernel<<<range_blocks, linear_threads, 0, stream>>>(n_keys_host, key_arr_sorted, tile_range_arr);
        CUDA_CHECK(cudaPeekAtLastError());

        launch_rasterize_gaussian2d_forward(
            config,
            n_gaussians,
            xyz_arr,
            quat_arr,
            scale_arr,
            sh_color_arr,
            opacity_arr,
            n_cameras,
            R_c2w_arr,
            t_c2w_arr,
            focal_length_x_arr,
            focal_length_y_arr,
            principal_x_arr,
            principal_y_arr,
            background,
            bbox_arr,
            tile_range_arr,
            value_arr_sorted,
            out_rgb_map,
            out_final_transmittance,
            out_normal_map,
            out_depth_denominator,
            out_depth_numerator,
            out_depth_second_moment,
            out_processed_end,
            out_n_contributors,
            gaussian_activity_flags,
            stream);
        CUDA_CHECK(cudaPeekAtLastError());
    }
    else
    {
        reset_forward_metadata_kernel<<<pixel_blocks, linear_threads, 0, stream>>>(
            n_pixels,
            out_final_transmittance,
            out_processed_end,
            out_n_contributors);
        CUDA_CHECK(cudaPeekAtLastError());
    }

    RasterizeForwardWorkspace *workspace = nullptr;

    if (config.retain_workspace)
    {
        workspace = new (std::nothrow) RasterizeForwardWorkspace;
        if (workspace == nullptr)
        {
            cleanup();
            return nullptr;
        }
        workspace->bbox_arr = bbox_arr;
        workspace->tile_range_arr = tile_range_arr;
        workspace->sorted_values = value_arr_sorted;
        workspace->n_keys = n_keys_host;
        workspace->n_tiles_x = n_tiles_x;
        workspace->n_tiles_y = n_tiles_y;
        workspace->n_tiles_per_camera = n_tiles_per_camera;
        bbox_arr = nullptr;
        tile_range_arr = nullptr;
        value_arr_sorted = nullptr;
    }

    cleanup();
    return workspace;
}

__device__ __forceinline__ bool evaluate_gaussian_at_pixel(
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
    float inverse_filter_sigma_squared, 
    float support_tau, 
    float alpha_max, 
    float epsilon_alpha, 
    float near_plane,
    uint32_t *__restrict__ activity_flags, 
    uint32_t gaussian_id, 
    float *out_tau, 
    float *out_alpha)
{
    float const scale_0 = scale[0];
    float const scale_1 = scale[1];
    constexpr float minimum_scale = 1e-8f;

    if (!(scale_0 > minimum_scale) || !(scale_1 > minimum_scale) || !isfinite(scale_0) || !isfinite(scale_1))
    {
        return false;
    }

    vec3 const tangent_0_world = R_gaussian.column(0);
    vec3 const tangent_1_world = R_gaussian.column(1);
    vec3 const normal_world = R_gaussian.column(2);
    vec3 const center_from_camera = gaussian_center_world - camera_origin_world;

    float const denominator = dot(normal_world, ray_direction_world);
    if (fabsf(denominator) <= epsilon_denominator || !isfinite(denominator))
    {
        return false;
    }

    float const tau = dot(normal_world, center_from_camera) / denominator;
    if (!(tau > 0.0f) || !isfinite(tau))
    {
        return false;
    }

    mark_gaussian_activity(activity_flags, gaussian_id, gaussian_valid_intersection_bit);

    vec3 const hit_world = camera_origin_world + tau * ray_direction_world;
    vec3 const center_relative = hit_world - gaussian_center_world;
    float const eta_0 = dot(tangent_0_world, center_relative);
    float const eta_1 = dot(tangent_1_world, center_relative);

    float const delta_local_squared = eta_0 * eta_0 / (scale_0 * scale_0) + eta_1 * eta_1 / (scale_1 * scale_1);

    if (!(delta_local_squared >= 0.0f) || !isfinite(delta_local_squared))
    {
        return false;
    }

    mat3 const R_w2c = R_c2w.transpose();
    vec3 const gaussian_center_cam = R_w2c * (gaussian_center_world - camera_origin_world);
    if (!(gaussian_center_cam[2] > near_plane) || !isfinite(gaussian_center_cam[2]))
    {
        return false;
    }

    float const inverse_z = 1.0f / gaussian_center_cam[2];
    float const gaussian_center_screen_x = focal_length_x * gaussian_center_cam[0] * inverse_z + principal_x;
    float const gaussian_center_screen_y = focal_length_y * gaussian_center_cam[1] * inverse_z + principal_y;

    float const delta_screen_x = pixel_x - gaussian_center_screen_x;
    float const delta_screen_y = pixel_y - gaussian_center_screen_y;

    float const delta_screen_squared = inverse_filter_sigma_squared * (delta_screen_x * delta_screen_x + delta_screen_y * delta_screen_y);
    if (!(delta_screen_squared >= 0.0f) || !isfinite(delta_screen_squared))
    {
        return false;
    }

    float const delta_squared = fminf(delta_local_squared, delta_screen_squared);
    if (delta_squared > support_tau)
    {
        return false;
    }

    mark_gaussian_activity(activity_flags, gaussian_id, gaussian_support_passed_bit);

    float const weight = __expf(-0.5f * delta_squared);
    float const beta = opacity_is_logit ? sigmoid(opacity_parameter) : clamp_01(opacity_parameter);
    float const alpha = fminf(beta * weight, alpha_max);

    if (!(alpha >= epsilon_alpha) || !isfinite(alpha))
    {
        return false;
    }

    mark_gaussian_activity(activity_flags, gaussian_id, gaussian_alpha_passed_bit);

    *out_tau = tau;
    *out_alpha = alpha;
    return true;
}

__global__ void rasterize_gaussian2d_forward_kernel(
    int n_gaussians, 
    float const *__restrict__ xyz_arr, 
    float const *__restrict__ quat_arr, 
    float const *__restrict__ scale_arr,
    float const *__restrict__ sh_color_arr, 
    float const *__restrict__ opacity_arr, 
    bool opacity_is_logit, 
    int n_cameras,
    float const *__restrict__ R_c2w_arr, 
    float const *__restrict__ t_c2w_arr, 
    float const *__restrict__ focal_length_x_arr,
    float const *__restrict__ focal_length_y_arr, 
    float const *__restrict__ principal_x_arr,
    float const *__restrict__ principal_y_arr, 
    int width, 
    int height, 
    int channels, 
    float const *__restrict__ background,
    int4 const *__restrict__ bbox_arr, 
    uint2 const *__restrict__ tile_range_arr, 
    SortValue const *__restrict__ sorted_values,
    float epsilon_denominator, 
    float inverse_filter_sigma_squared, 
    float support_tau, 
    float alpha_max, 
    float epsilon_alpha,
    float minimum_transmittance, 
    float near_plane, 
    float *__restrict__ out_rgb_map, 
    float *__restrict__ out_final_transmittance,
    float *__restrict__ out_normal_map, 
    float *__restrict__ out_depth_denominator, 
    float *__restrict__ out_depth_numerator,
    float *__restrict__ out_depth_second_moment, 
    uint32_t *__restrict__ out_processed_end,
    uint32_t *__restrict__ out_n_contributors, 
    uint32_t *__restrict__ gaussian_activity_flags)
{
    int const pixel_x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    int const pixel_y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    int const camera_id = static_cast<int>(blockIdx.z);

    if (pixel_x >= width || pixel_y >= height || camera_id >= n_cameras)
    {
        return;
    }

    std::size_t const pixel_id = (static_cast<std::size_t>(camera_id) * static_cast<std::size_t>(height) +
                                  static_cast<std::size_t>(pixel_y)) * static_cast<std::size_t>(width) +
                                 static_cast<std::size_t>(pixel_x);

    float const pixel_center_x = static_cast<float>(pixel_x) + 0.5f;
    float const pixel_center_y = static_cast<float>(pixel_y) + 0.5f;

    int const n_tiles_x = static_cast<int>(gridDim.x);
    int const n_tiles_y = static_cast<int>(gridDim.y);
    int const n_tiles_per_camera = n_tiles_x * n_tiles_y;
    int const local_tile_id = static_cast<int>(blockIdx.y) * n_tiles_x + static_cast<int>(blockIdx.x);
    int const global_tile_id = camera_id * n_tiles_per_camera + local_tile_id;

    uint2 const range = tile_range_arr[global_tile_id];
    uint32_t const begin = range.x;
    uint32_t const end = range.y;

    mat3 const R_c2w{R_c2w_arr + static_cast<std::size_t>(camera_id) * 9};
    vec3 const camera_origin_world{t_c2w_arr + static_cast<std::size_t>(camera_id) * 3};
    float const focal_length_x = focal_length_x_arr[camera_id];
    float const focal_length_y = focal_length_y_arr[camera_id];
    float const principal_x = principal_x_arr[camera_id];
    float const principal_y = principal_y_arr[camera_id];

    vec3 ray_direction_world;
    bool const ray_is_valid = make_world_ray_direction(
        pixel_center_x, 
        pixel_center_y, 
        focal_length_x, 
        focal_length_y, 
        principal_x, 
        principal_y, 
        R_c2w, 
        &ray_direction_world);

    float transmittance = 1.0f;

    float accumulated_red = 0.0f;
    float accumulated_green = 0.0f;
    float accumulated_blue = 0.0f;

    float accumulated_normal_x = 0.0f;
    float accumulated_normal_y = 0.0f;
    float accumulated_normal_z = 0.0f;

    float depth_numerator = 0.0f;
    float depth_denominator = 0.0f;
    float depth_second_moment = 0.0f;

    uint32_t processed_end = begin;
    uint32_t n_contributors = 0;

    if (ray_is_valid)
    {
        for (uint32_t candidate_index = begin; candidate_index < end; ++candidate_index)
        {
            processed_end = candidate_index + 1;
            uint32_t const item_id = sorted_values[candidate_index];
            uint32_t const candidate_camera_id = item_camera_id(item_id, static_cast<uint32_t>(n_gaussians));
            uint32_t const gaussian_id = item_gaussian_id(item_id, static_cast<uint32_t>(n_gaussians));

#ifdef RASTERIZER_DEBUG
            if (candidate_camera_id != static_cast<uint32_t>(camera_id))
            {
                asm("trap;");
            }
#endif

            if (gaussian_id >= static_cast<uint32_t>(n_gaussians))
            {
                continue;
            }

            mark_gaussian_activity(gaussian_activity_flags, gaussian_id, gaussian_reached_before_termination_bit);

            int4 const bbox = bbox_arr[item_id];
            if (pixel_x < bbox.x || pixel_x >= bbox.z || pixel_y < bbox.y || pixel_y >= bbox.w)
            {
                continue;
            }

            mark_gaussian_activity(gaussian_activity_flags, gaussian_id, gaussian_pixel_bbox_reached_bit);

            float const *xyz = xyz_arr + static_cast<std::size_t>(gaussian_id) * 3;
            float const *quat = quat_arr + static_cast<std::size_t>(gaussian_id) * 4;
            float const *scale = scale_arr + static_cast<std::size_t>(gaussian_id) * 2;
            vec3 const gaussian_center_world{xyz};
            mat3 R_gaussian = quat_to_rotmat(vec4(quat));

            float tau = 0.0f;
            float alpha = 0.0f;
            bool const contributes = evaluate_gaussian_at_pixel(
                pixel_center_x, 
                pixel_center_y, 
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
                opacity_is_logit, 
                epsilon_denominator,
                inverse_filter_sigma_squared, 
                support_tau, 
                alpha_max, 
                epsilon_alpha, 
                near_plane, 
                gaussian_activity_flags,
                gaussian_id, 
                &tau, 
                &alpha);

            if (!contributes)
            {
                continue;
            }

            float const contribution = transmittance * alpha;

            if (contribution >= 1e-8f)
            {
                mark_gaussian_activity(gaussian_activity_flags, gaussian_id, gaussian_contributed_bit);
            }

            float const *rgb = sh_color_arr + static_cast<std::size_t>(item_id) * 3;
            accumulated_red += contribution * rgb[0];
            accumulated_green += contribution * rgb[1];
            accumulated_blue += contribution * rgb[2];

            vec3 const normal_world = R_gaussian.column(2);
            accumulated_normal_x += contribution * normal_world[0];
            accumulated_normal_y += contribution * normal_world[1];
            accumulated_normal_z += contribution * normal_world[2];

            float const tau_squared = tau * tau;
            depth_denominator += contribution;
            depth_numerator += contribution * tau;
            depth_second_moment += contribution * tau_squared;

            transmittance *= 1.0f - alpha;
            ++n_contributors;

            if (transmittance < minimum_transmittance)
            {
                break;
            }
        }
    }

    accumulated_red += transmittance * background[0];
    accumulated_green += transmittance * background[1];
    accumulated_blue += transmittance * background[2];

    float *output_pixel = out_rgb_map + pixel_id * static_cast<std::size_t>(channels);
    output_pixel[0] = accumulated_red;
    output_pixel[1] = accumulated_green;
    output_pixel[2] = accumulated_blue;

    float *normal_output = out_normal_map + pixel_id * 3;
    normal_output[0] = accumulated_normal_x;
    normal_output[1] = accumulated_normal_y;
    normal_output[2] = accumulated_normal_z;

    if (out_final_transmittance != nullptr)
    {
        out_final_transmittance[pixel_id] = transmittance;
    }

    if (out_depth_denominator != nullptr)
    {
        out_depth_denominator[pixel_id] = depth_denominator;
    }

    if (out_depth_numerator != nullptr)
    {
        out_depth_numerator[pixel_id] = depth_numerator;
    }

    if (out_depth_second_moment != nullptr)
    {
        out_depth_second_moment[pixel_id] = depth_second_moment;
    }

    if (out_processed_end != nullptr)
    {
        out_processed_end[pixel_id] = processed_end;
    }

    if (out_n_contributors != nullptr)
    {
        out_n_contributors[pixel_id] = n_contributors;
    }
}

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
    cudaStream_t stream)
{
    if (n_gaussians <= 0 || n_cameras <= 0)
    {
        return;
    }

    config.throw_if_invalid();
    int const width = config.width;
    int const height = config.height;
    int const channels = config.channels;
    int const tile_width = config.tile_width;
    int const tile_height = config.tile_height;
    bool const opacity_is_logit = config.opacity_is_logit;
    float const epsilon_denominator = config.epsilon_denominator;
    float const inverse_filter_sigma_squared = config.inverse_filter_sigma_squared;
    float const support_tau = config.support_tau;
    float const alpha_max = config.alpha_max;
    float const epsilon_alpha = config.epsilon_alpha;
    float const minimum_transmittance = config.minimum_transmittance;
    float const near_plane = config.near_plane;

    dim3 const block(static_cast<unsigned int>(tile_width), static_cast<unsigned int>(tile_height), 1);

    dim3 const grid(
        static_cast<unsigned int>((width + tile_width - 1) / tile_width),
        static_cast<unsigned int>((height + tile_height - 1) / tile_height), static_cast<unsigned int>(n_cameras));

    rasterize_gaussian2d_forward_kernel<<<grid, block, 0, stream>>>(
        n_gaussians, 
        xyz_arr, 
        quat_arr, 
        scale_arr, 
        sh_color_arr, 
        opacity_arr, 
        opacity_is_logit, 
        n_cameras, 
        R_c2w_arr, 
        t_c2w_arr,
        focal_length_x_arr, 
        focal_length_y_arr, 
        principal_x_arr, 
        principal_y_arr, 
        width, 
        height, 
        channels, 
        background, 
        bbox_arr,
        tile_range_arr, 
        sorted_values, 
        epsilon_denominator, 
        inverse_filter_sigma_squared, 
        support_tau, 
        alpha_max, 
        epsilon_alpha,
        minimum_transmittance, 
        near_plane, 
        out_rgb_map, 
        out_final_transmittance, 
        out_normal_map, 
        out_depth_denominator,
        out_depth_numerator, 
        out_depth_second_moment, 
        out_processed_end, 
        out_n_contributors, 
        gaussian_activity_flags);
}
