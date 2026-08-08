#pragma once

#include <cstddef>
#include <type_traits>

/*
Matrix convention
-----------------
1. Column-vector convention:
       y = M * x

2. Row-major storage:
       M(row, col) is stored at _data[row * N + col]

3. Contiguous rows:
       the i-th row begins at &_data[i * N]

4. Strided columns:
       the i-th column contains
       _data[row * N + i] for row in [0, N)

Note: in row-major storage, i * N is the beginning of row i,
not column i.
*/

template <std::size_t N>
struct vec;  // Compatible with a vec<N> providing operator[].

template <std::size_t N>
struct mat
{
    static_assert(N > 0, "mat dimension must be greater than zero");

    using value_type = float;

    static constexpr std::size_t dim  = N;
    static constexpr std::size_t size = N * N;

    float _data[size]{};

    __host__ __device__ __forceinline__
    constexpr mat() {}

    // Load N*N row-major values from contiguous memory.
    __host__ __device__ __forceinline__
    explicit mat(const float* src)
    {
        #pragma unroll
        for (std::size_t i = 0; i < size; ++i)
            _data[i] = src[i];
    }

    __host__ __device__ __forceinline__
    static mat identity()
    {
        mat result;

        #pragma unroll
        for (std::size_t i = 0; i < N; ++i)
            result(i, i) = 1.0f;

        return result;
    }

    // Flat row-major access.
    __host__ __device__ __forceinline__
    float& operator[](std::size_t index)
    {
        return _data[index];
    }

    __host__ __device__ __forceinline__
    const float& operator[](std::size_t index) const
    {
        return _data[index];
    }

    // Matrix element access.
    __host__ __device__ __forceinline__
    float& operator()(std::size_t row, std::size_t col)
    {
        return _data[row * N + col];
    }

    __host__ __device__ __forceinline__
    const float& operator()(std::size_t row, std::size_t col) const
    {
        return _data[row * N + col];
    }

    __host__ __device__ __forceinline__
    float* data()
    {
        return _data;
    }

    __host__ __device__ __forceinline__
    const float* data() const
    {
        return _data;
    }

    // Pointer to the first element of a contiguous row.
    __host__ __device__ __forceinline__
    float* row_data(std::size_t row)
    {
        return &_data[row * N];
    }

    __host__ __device__ __forceinline__
    const float* row_data(std::size_t row) const
    {
        return &_data[row * N];
    }

    __host__ __device__ __forceinline__
    vec<N> row(std::size_t row_index) const
    {
        vec<N> result{};

        #pragma unroll
        for (std::size_t col = 0; col < N; ++col)
            result[col] = (*this)(row_index, col);

        return result;
    }

    __host__ __device__ __forceinline__
    vec<N> column(std::size_t col_index) const
    {
        vec<N> result{};

        #pragma unroll
        for (std::size_t row_index = 0; row_index < N; ++row_index)
            result[row_index] = (*this)(row_index, col_index);

        return result;
    }

    __host__ __device__ __forceinline__
    mat transpose() const
    {
        mat result;

        #pragma unroll
        for (std::size_t row = 0; row < N; ++row)
        {
            #pragma unroll
            for (std::size_t col = 0; col < N; ++col)
                result(row, col) = (*this)(col, row);
        }

        return result;
    }

    __host__ __device__ __forceinline__
    mat& transpose_in_place()
    {
        #pragma unroll
        for (std::size_t row = 0; row < N; ++row)
        {
            #pragma unroll
            for (std::size_t col = row + 1; col < N; ++col)
            {
                const float temp = (*this)(row, col);
                (*this)(row, col) = (*this)(col, row);
                (*this)(col, row) = temp;
            }
        }

        return *this;
    }

    __host__ __device__ __forceinline__
    mat operator-() const
    {
        mat result;

        #pragma unroll
        for (std::size_t i = 0; i < size; ++i)
            result[i] = -_data[i];

        return result;
    }

    __host__ __device__ __forceinline__
    mat& operator+=(const mat& rhs)
    {
        #pragma unroll
        for (std::size_t i = 0; i < size; ++i)
            _data[i] += rhs[i];

        return *this;
    }

    __host__ __device__ __forceinline__
    mat& operator-=(const mat& rhs)
    {
        #pragma unroll
        for (std::size_t i = 0; i < size; ++i)
            _data[i] -= rhs[i];

        return *this;
    }

    __host__ __device__ __forceinline__
    mat& operator*=(float scalar)
    {
        #pragma unroll
        for (std::size_t i = 0; i < size; ++i)
            _data[i] *= scalar;

        return *this;
    }

    __host__ __device__ __forceinline__
    mat& operator/=(float scalar)
    {
        const float inv = 1.0f / scalar;

        #pragma unroll
        for (std::size_t i = 0; i < size; ++i)
            _data[i] *= inv;

        return *this;
    }
};

// Matrix addition.
template <std::size_t N>
__host__ __device__ __forceinline__
mat<N> operator+(mat<N> lhs, const mat<N>& rhs)
{
    lhs += rhs;
    return lhs;
}

// Matrix subtraction.
template <std::size_t N>
__host__ __device__ __forceinline__
mat<N> operator-(mat<N> lhs, const mat<N>& rhs)
{
    lhs -= rhs;
    return lhs;
}

// Scalar multiplication.
template <std::size_t N>
__host__ __device__ __forceinline__
mat<N> operator*(mat<N> matrix, float scalar)
{
    matrix *= scalar;
    return matrix;
}

template <std::size_t N>
__host__ __device__ __forceinline__
mat<N> operator*(float scalar, mat<N> matrix)
{
    matrix *= scalar;
    return matrix;
}

// Scalar division.
template <std::size_t N>
__host__ __device__ __forceinline__
mat<N> operator/(mat<N> matrix, float scalar)
{
    matrix /= scalar;
    return matrix;
}

// Matrix-matrix multiplication for column-vector convention:
// result = lhs * rhs.
template <std::size_t N>
__host__ __device__ __forceinline__
mat<N> operator*(const mat<N>& lhs, const mat<N>& rhs)
{
    mat<N> result;

    #pragma unroll
    for (std::size_t row = 0; row < N; ++row)
    {
        #pragma unroll
        for (std::size_t col = 0; col < N; ++col)
        {
            float sum = 0.0f;

            #pragma unroll
            for (std::size_t k = 0; k < N; ++k)
                sum += lhs(row, k) * rhs(k, col);

            result(row, col) = sum;
        }
    }

    return result;
}

// Matrix-column-vector multiplication:
// result = matrix * vector.
template <std::size_t N>
__host__ __device__ __forceinline__
vec<N> operator*(const mat<N>& matrix, const vec<N>& vector)
{
    vec<N> result{};

    #pragma unroll
    for (std::size_t row = 0; row < N; ++row)
    {
        float sum = 0.0f;

        #pragma unroll
        for (std::size_t col = 0; col < N; ++col)
            sum += matrix(row, col) * vector[col];

        result[row] = sum;
    }

    return result;
}

// Compute transpose(matrix) * vector without materializing the transpose.
template <std::size_t N>
__host__ __device__ __forceinline__
vec<N> transpose_mul(const mat<N>& matrix, const vec<N>& vector)
{
    vec<N> result{};

    #pragma unroll
    for (std::size_t col = 0; col < N; ++col)
    {
        float sum = 0.0f;

        #pragma unroll
        for (std::size_t row = 0; row < N; ++row)
            sum += matrix(row, col) * vector[row];

        result[col] = sum;
    }

    return result;
}

using mat2 = mat<2>;
using mat3 = mat<3>;
using mat4 = mat<4>;

static_assert(std::is_trivially_copyable_v<mat2>);
static_assert(std::is_trivially_copyable_v<mat3>);
static_assert(std::is_trivially_copyable_v<mat4>);

static_assert(sizeof(mat2) == 4  * sizeof(float));
static_assert(sizeof(mat3) == 9  * sizeof(float));
static_assert(sizeof(mat4) == 16 * sizeof(float));
