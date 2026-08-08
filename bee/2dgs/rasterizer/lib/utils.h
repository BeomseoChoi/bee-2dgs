#pragma once

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

inline void cuda_check(cudaError_t error, char const *expression)
{
    if (error == cudaSuccess) return;
    std::fprintf(stderr, "CUDA error: %s\n  at: %s\n", cudaGetErrorString(error), expression);
    std::abort();
}

#define CUDA_CHECK(expression) cuda_check((expression), #expression)

template <typename T>
inline void cuda_free_async(T *&pointer, cudaStream_t stream)
{
    if (pointer == nullptr) return;
    CUDA_CHECK(cudaFreeAsync(pointer, stream));
    pointer = nullptr;
}

__global__ void reset_channel_map_kernel(
    float const *__restrict__ value_arr, int width, int height, int channels, float *__restrict__ out_map);
