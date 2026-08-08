#pragma once

#include <cuda_runtime.h>
#include <cstdint>

#include "key_value_helper.cuh"

struct RasterizeForwardWorkspace
{
    int4 *bbox_arr = nullptr;
    uint2 *tile_range_arr = nullptr;
    SortValue *sorted_values = nullptr;
    uint32_t n_keys = 0;
    int n_tiles_x = 0;
    int n_tiles_y = 0;
    int n_tiles_per_camera = 0;
};

void destroy_rasterize_workspace(RasterizeForwardWorkspace *workspace, cudaStream_t stream);
