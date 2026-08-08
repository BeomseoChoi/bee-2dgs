#pragma once

#include <cuda_runtime.h>

#include "vec.cuh"

struct SH
{
    static constexpr float C0 = 0.28209479177387814f;
    static constexpr float C1 = 0.4886025119029199f;
    static constexpr float C2_0 = 1.0925484305920792f;
    static constexpr float C2_1 = -1.0925484305920792f;
    static constexpr float C2_2 = 0.31539156525252005f;
    static constexpr float C2_3 = -1.0925484305920792f;
    static constexpr float C2_4 = 0.5462742152960396f;
    static constexpr float C3_0 = -0.5900435899266435f;
    static constexpr float C3_1 = 2.890611442640554f;
    static constexpr float C3_2 = -0.4570457994644658f;
    static constexpr float C3_3 = 0.3731763325901154f;
    static constexpr float C3_4 = -0.4570457994644658f;
    static constexpr float C3_5 = 1.445305721320277f;
    static constexpr float C3_6 = -0.5900435899266435f;

};

__device__ __forceinline__ void evaluate_sh_basis(vec3 const &direction, int degree, float *basis)
{
    constexpr float C0 = SH::C0;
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

    basis[0] = C0;

    if (degree < 1)
    {
        return;
    }

    basis[1] = -C1 * y;
    basis[2] = C1 * z;
    basis[3] = -C1 * x;

    if (degree < 2)
    {
        return;
    }

    float const xx = x * x;
    float const yy = y * y;
    float const zz = z * z;
    float const xy = x * y;
    float const yz = y * z;
    float const xz = x * z;

    basis[4] = C2_0 * xy;
    basis[5] = C2_1 * yz;
    basis[6] = C2_2 * (2.0f * zz - xx - yy);
    basis[7] = C2_3 * xz;
    basis[8] = C2_4 * (xx - yy);

    if (degree < 3)
    {
        return;
    }

    basis[9] = C3_0 * y * (3.0f * xx - yy);
    basis[10] = C3_1 * xy * z;
    basis[11] = C3_2 * y * (4.0f * zz - xx - yy);
    basis[12] = C3_3 * z * (2.0f * zz - 3.0f * xx - 3.0f * yy);
    basis[13] = C3_4 * x * (4.0f * zz - xx - yy);
    basis[14] = C3_5 * z * (xx - yy);
    basis[15] = C3_6 * x * (xx - 3.0f * yy);
}
