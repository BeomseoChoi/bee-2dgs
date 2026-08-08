#pragma once

#include <cuda_runtime.h>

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
