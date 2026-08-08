#pragma once

#include <cstdint>
#include <stdexcept>
#include <type_traits>

struct rasterizer_constants
{
    std::int32_t width;
    std::int32_t height;
    std::int32_t channels;
    std::int32_t tile_width;
    std::int32_t tile_height;
    bool opacity_is_logit;
    bool retain_workspace;

    float near_plane;
    float support_tau;
    float filter_sigma;
    float inverse_filter_sigma_squared;

    float epsilon_denominator;
    float alpha_max;
    float epsilon_alpha;
    float minimum_transmittance;

    void throw_if_invalid() const
    {
        if (width <= 0 || height <= 0)
        {
            throw std::runtime_error("width and height must be greater than 0");
        }
        if (channels != 3)
        {
            throw std::runtime_error("channels must be 3");
        }
        if (tile_width <= 0 || tile_height <= 0 || tile_width * tile_height > 1024)
        {
            throw std::runtime_error("invalid CUDA tile dimensions");
        }
        if (!(near_plane > 0.0f))
        {
            throw std::runtime_error("near_plane must be greater than 0");
        }
        if (!(support_tau > 0.0f) || !(filter_sigma > 0.0f) || !(inverse_filter_sigma_squared > 0.0f))
        {
            throw std::runtime_error("filter parameters must be greater than 0");
        }
        if (!(epsilon_denominator > 0.0f) || !(epsilon_alpha >= 0.0f))
        {
            throw std::runtime_error("epsilon values must be valid");
        }
        if (!(alpha_max > 0.0f && alpha_max < 1.0f) || !(minimum_transmittance >= 0.0f && minimum_transmittance <= 1.0f))
        {
            throw std::runtime_error("alpha/transmittance thresholds are invalid");
        }
    }
};

static_assert(std::is_standard_layout_v<rasterizer_constants>);
static_assert(std::is_trivially_copyable_v<rasterizer_constants>);
