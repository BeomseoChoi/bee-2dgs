#include "utils.h"

__global__ void reset_channel_map_kernel(
    float const *__restrict__ value_arr, int width, int height, int channels, float *__restrict__ out_map)
{
    int const pixel_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int const n_pixels = width * height;

    if (n_pixels <= pixel_idx)
    {
        return;
    }

    int const out_idx = pixel_idx * channels;

    for (int c = 0; c < channels; ++c)
    {
        out_map[out_idx + c] = value_arr[c];
    }
}
