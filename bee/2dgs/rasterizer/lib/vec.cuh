#pragma once
#include <cstddef>
#include <cmath>
#include <type_traits>

template <std::size_t N>
struct mat;

template <std::size_t N>
struct vec
{
    static_assert(N > 0, "vec size must be greater than zero");
    float _data[N];

    // Zero-initialize.
    __host__ __device__ __forceinline__
    constexpr vec() : _data{} {}

    // Fill every component with the same value.
    __host__ __device__ __forceinline__
    explicit constexpr vec(float value)
    {
        #pragma unroll
        for (std::size_t i = 0; i < N; ++i)
            _data[i] = value;
    }

    // Copy values from a float pointer.
    __host__ __device__ __forceinline__
    explicit vec(const float* ptr)
    {
        #pragma unroll
        for (std::size_t i = 0; i < N; ++i)
            _data[i] = ptr[i];
    }
    template <
        typename... Args,
        std::enable_if_t<sizeof...(Args) == N, int> = 0
    >
    __host__ __device__ __forceinline__
    constexpr vec(Args... values)
        : _data{static_cast<float>(values)...}
    {
    }

    __host__ __device__ __forceinline__
    float& operator[](std::size_t i)
    {
        return _data[i];
    }

    __host__ __device__ __forceinline__
    const float& operator[](std::size_t i) const
    {
        return _data[i];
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

    // Unary minus: b = -a
    __host__ __device__ __forceinline__
    vec operator-() const
    {
        vec result;

        #pragma unroll
        for (std::size_t i = 0; i < N; ++i)
            result._data[i] = -_data[i];

        return result;
    }

    // In-place negation.
    __host__ __device__ __forceinline__
    vec& negate()
    {
        #pragma unroll
        for (std::size_t i = 0; i < N; ++i)
            _data[i] = -_data[i];

        return *this;
    }

    __host__ __device__ __forceinline__
    vec& operator+=(const vec& other)
    {
        #pragma unroll
        for (std::size_t i = 0; i < N; ++i)
            _data[i] += other._data[i];

        return *this;
    }

    __host__ __device__ __forceinline__
    vec& operator-=(const vec& other)
    {
        #pragma unroll
        for (std::size_t i = 0; i < N; ++i)
            _data[i] -= other._data[i];

        return *this;
    }

    __host__ __device__ __forceinline__
    vec& operator*=(float scalar)
    {
        #pragma unroll
        for (std::size_t i = 0; i < N; ++i)
            _data[i] *= scalar;

        return *this;
    }

    __host__ __device__ __forceinline__
    vec& operator/=(float scalar)
    {
        const float inv = 1.0f / scalar;

        #pragma unroll
        for (std::size_t i = 0; i < N; ++i)
            _data[i] *= inv;

        return *this;
    }

    __host__ __device__ __forceinline__
    float squared_norm() const
    {
        float result = 0.0f;

        #pragma unroll
        for (std::size_t i = 0; i < N; ++i)
            result += _data[i] * _data[i];

        return result;
    }

    __host__ __device__ __forceinline__
    float norm() const
    {
        return sqrtf(squared_norm());
    }
};

using vec2 = vec<2>;
using vec3 = vec<3>;
using vec4 = vec<4>;

template <std::size_t N>
__host__ __device__ __forceinline__
vec<N> operator+(vec<N> lhs, const vec<N>& rhs)
{
    lhs += rhs;
    return lhs;
}

template <std::size_t N>
__host__ __device__ __forceinline__
vec<N> operator-(vec<N> lhs, const vec<N>& rhs)
{
    lhs -= rhs;
    return lhs;
}

template <std::size_t N>
__host__ __device__ __forceinline__
vec<N> operator*(vec<N> value, float scalar)
{
    value *= scalar;
    return value;
}

template <std::size_t N>
__host__ __device__ __forceinline__
vec<N> operator*(float scalar, vec<N> value)
{
    value *= scalar;
    return value;
}

template <std::size_t N>
__host__ __device__ __forceinline__
vec<N> operator/(vec<N> value, float scalar)
{
    value /= scalar;
    return value;
}

template <std::size_t N>
__host__ __device__ __forceinline__
float dot(const vec<N>& a, const vec<N>& b)
{
    float result = 0.0f;

    #pragma unroll
    for (std::size_t i = 0; i < N; ++i)
        result += a[i] * b[i];

    return result;
}

template <std::size_t N>
__host__ __device__ __forceinline__
mat<N> projection(vec<N> const &a)
{
    mat<N> result{};

    #pragma unroll
    for (std::size_t row = 0; row < N; ++row)
    {
        #pragma unroll
        for (std::size_t col = 0; col < N; ++col)
        {
            result(row, col) = a[row] * a[col];
        }
    }

    return result;
}

__host__ __device__ __forceinline__
vec3 cross3(const vec3 a, const vec3 b)
{
    return vec3(a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]);
}

static_assert(std::is_trivially_copyable_v<vec3>);
static_assert(sizeof(vec3) == 3 * sizeof(float));
