#include <cassert>
#include <cmath>
#include <cstdint>

#include "utils.h"
#include "../gaussian2d_rasterizer.h"

#include "utils.cuh"
#include "vec.cuh"
#include "mat.cuh"
#include "line.cuh"

struct IntersectionResult
{
    int32_t value;

    __device__ static IntersectionResult inside() { return {INT32_MAX}; }
    __device__ static IntersectionResult outside() { return {INT32_MIN}; }
    __device__ static IntersectionResult intersecting() { return {0}; }
    __device__ bool is_inside() const { return value > 0; }
    __device__ bool is_outside() const { return value < 0; }
    __device__ bool is_intersecting() const { return value == 0; }
};

__device__ __forceinline__ IntersectionResult find_intersection(
    vec4 const &p0, vec4 const &p1, vec4 const &plane, float &t0, float &t1)
{
    float const x0 = dot(plane, p0);
    float const x1 = dot(plane, p1);
    bool const in0 = x0 >= 0.0f;
    bool const in1 = x1 >= 0.0f;
    if (in0 && in1)
    {
        return IntersectionResult::inside();
    }
    if (!in0 && !in1)
    {
        return IntersectionResult::outside();
    }

    float const t = x0 / (x0 - x1);
    if (!in0)
    {
        t0 = fmaxf(t0, t);
    }
    else
    {
        t1 = fminf(t1, t);
    }
    if (t0 > t1)
    {
        return IntersectionResult::outside();
    }
    return IntersectionResult::intersecting();
}

__device__ __forceinline__ bool clip_to_ndc(vec4 const &clip, vec3 &ndc)
{
    constexpr float near_epsilon = 1e-6f;
    if (clip[3] <= near_epsilon)
        return false;

    float const inverse_w = 1.0f / clip[3];
    ndc = vec3(clip[0] * inverse_w, clip[1] * inverse_w, clip[2] * inverse_w);
    return true;
}

__device__ __forceinline__ bool ndc_to_screen(vec3 const &ndc, float width, float height, vec2 &screen)
{
    constexpr float epsilon = 1e-5f;
    float ndc_x = ndc[0];
    float ndc_y = ndc[1];
    if (!isfinite(ndc_x) || !isfinite(ndc_y))
    {
        return false;
    }
    if (ndc_x < -1.0f - epsilon || ndc_x > 1.0f + epsilon || ndc_y < -1.0f - epsilon || ndc_y > 1.0f + epsilon)
    {
        return false;
    }

    ndc_x = fminf(1.0f, fmaxf(-1.0f, ndc_x));
    ndc_y = fminf(1.0f, fmaxf(-1.0f, ndc_y));
    screen[0] = (width - 1.0f) * (ndc_x + 1.0f) * 0.5f;
    screen[1] = (height - 1.0f) * (1.0f - ndc_y) * 0.5f;
    return true;
}

__device__ void draw_line(
    vec2 const &start_screen, vec2 const &end_screen, int width, int height, vec3 const &color, vec3 *__restrict__ framebuffer)
{
    float const dx = end_screen[0] - start_screen[0];
    float const dy = end_screen[1] - start_screen[1];
    int const steps = static_cast<int>(ceilf(fmaxf(fabsf(dx), fabsf(dy))));
    float x = start_screen[0];
    float y = start_screen[1];

    if (steps <= 0)
    {
        int const px = __float2int_rn(x);
        int const py = __float2int_rn(y);
        bool const inside = static_cast<unsigned int>(px) < static_cast<unsigned int>(width) &&
                            static_cast<unsigned int>(py) < static_cast<unsigned int>(height);
        if (inside)
        {
            framebuffer[py * width + px] = color;
        }
        return;
    }

    float const inverse_steps = 1.0f / static_cast<float>(steps);
    float const step_x = dx * inverse_steps;
    float const step_y = dy * inverse_steps;
    for (int step = 0; step <= steps; ++step)
    {
        int const px = __float2int_rn(x);
        int const py = __float2int_rn(y);
        bool const inside = static_cast<unsigned int>(px) < static_cast<unsigned int>(width) &&
                            static_cast<unsigned int>(py) < static_cast<unsigned int>(height);
        if (inside)
        {
            framebuffer[py * width + px] = color;
        }
        x += step_x;
        y += step_y;
    }
}

__global__ void draw_lines_kernel(
    int n_lines,
    vec3 const *__restrict__ starts,
    vec3 const *__restrict__ ends,
    mat4 const *__restrict__ view_projection,
    int width,
    int height,
    vec3 const *__restrict__ color,
    vec3 *__restrict__ framebuffer)
{
    int const line_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (line_index >= n_lines)
    {
        return;
    }

    auto homogeneous_position = [](vec3 const &value) -> vec4
    { return vec4(value[0], value[1], value[2], 1.0f); };
    vec4 const start_clip = *view_projection * homogeneous_position(starts[line_index]);
    vec4 const end_clip = *view_projection * homogeneous_position(ends[line_index]);
    vec4 const planes[6] = {
        vec4{1, 0, 0, 1}, vec4{-1, 0, 0, 1}, vec4{0, 1, 0, 1},
        vec4{0, -1, 0, 1}, vec4{0, 0, 1, 0}, vec4{0, 0, -1, 1}};

    float t0 = 0.0f;
    float t1 = 1.0f;
    for (int plane_index = 0; plane_index < 6; ++plane_index)
    {
        IntersectionResult const result = find_intersection(start_clip, end_clip, planes[plane_index], t0, t1);
        if (result.is_outside())
        {
            return;
        }
        assert(result.is_inside() || result.is_intersecting());
    }

    vec4 const delta_clip = end_clip - start_clip;
    vec3 start_ndc;
    vec3 end_ndc;
    if (!clip_to_ndc(start_clip + t0 * delta_clip, start_ndc) || !clip_to_ndc(start_clip + t1 * delta_clip, end_ndc))
    {
        return;
    }

    vec2 start_screen;
    vec2 end_screen;
    bool const start_valid = ndc_to_screen(start_ndc, static_cast<float>(width), static_cast<float>(height), start_screen);
    bool const end_valid = ndc_to_screen(end_ndc, static_cast<float>(width), static_cast<float>(height), end_screen);
    if (!start_valid || !end_valid)
    {
        return;
    }
    draw_line(start_screen, end_screen, width, height, *color, framebuffer);
}

void draw_lines(
    int n_lines,
    float const *__restrict__ starts,
    float const *__restrict__ ends,
    float const *__restrict__ view_projection,
    int width,
    int height,
    float const *__restrict__ color,
    float *__restrict__ framebuffer,
    cudaStream_t stream)
{
    if (n_lines <= 0 || width <= 0 || height <= 0)
    {
        return;
    }

    constexpr int threads = 256;
    int const blocks = ceil_div(n_lines, threads);
    draw_lines_kernel<<<blocks, threads, 0, stream>>>(
        n_lines, 
        reinterpret_cast<vec3 const *>(starts), 
        reinterpret_cast<vec3 const *>(ends),
        reinterpret_cast<mat4 const *>(view_projection), 
        width, 
        height, 
        reinterpret_cast<vec3 const *>(color),
        reinterpret_cast<vec3 *>(framebuffer));
        
    CUDA_CHECK(cudaPeekAtLastError());
}
