// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_OMP_COMPONENTS_ATOMIC_HPP_
#define GKO_OMP_COMPONENTS_ATOMIC_HPP_

#if !defined(__NVCOMPILER) && _OPENMP >= 201811
#define GKO_ATOMIC_UPDATE_RELAXED _Pragma("omp atomic update relaxed")
#define GKO_ATOMIC_WRITE_RELAXED _Pragma("omp atomic write relaxed")
#define GKO_ATOMIC_WRITE_RELEASE _Pragma("omp atomic write release")
#define GKO_ATOMIC_READ_RELAXED _Pragma("omp atomic read relaxed")
#define GKO_ATOMIC_READ_ACQUIRE _Pragma("omp atomic read acquire")
#else
// NVHPC doesn't support OpenMP's memory order clauses, see:
// https://docs.nvidia.com/hpc-sdk/compilers/hpc-compilers-user-guide/index.html#openmp-subset
#define GKO_ATOMIC_UPDATE_RELAXED _Pragma("omp atomic update")
#define GKO_ATOMIC_WRITE_RELAXED _Pragma("omp atomic write")
#define GKO_ATOMIC_WRITE_RELEASE _Pragma("omp atomic write")
#define GKO_ATOMIC_READ_RELAXED _Pragma("omp atomic read")
#define GKO_ATOMIC_READ_ACQUIRE _Pragma("omp atomic read")
#endif


#include <type_traits>

#include <ginkgo/core/base/math.hpp>
#include <ginkgo/core/base/types.hpp>


namespace gko {
namespace kernels {
namespace omp {


template <typename ValueType,
          std::enable_if_t<!is_complex<ValueType>()>* = nullptr>
void atomic_add(ValueType& out, ValueType val)
{
    GKO_ATOMIC_UPDATE_RELAXED
    out += val;
}

template <typename ValueType,
          std::enable_if_t<is_complex<ValueType>()>* = nullptr>
void atomic_add(ValueType& out, ValueType val)
{
    // The C++ standard explicitly allows casting complex<double>* to double*
    // [complex.numbers.general]
    auto values = reinterpret_cast<gko::remove_complex<ValueType>*>(&out);
    atomic_add(values[0], real(val));
    atomic_add(values[1], imag(val));
}


template <typename ResultType, typename ValueType>
inline ResultType copy_cast(const ValueType& val)
{
    static_assert(
        sizeof(ValueType) == sizeof(ResultType) &&
            std::alignment_of_v<ResultType> == std::alignment_of_v<ValueType>,
        "only copy the same alignment and size type");
    ResultType res;
    std::memcpy(&res, &val, sizeof(ValueType));
    return res;
}


// OpenMP has no atomic update for 16-bit floating point types
template <>
inline void atomic_add(float16& out, float16 val)
{
#pragma omp critical
    {
        out += val;
    }
}


template <>
inline void atomic_add(bfloat16& out, bfloat16 val)
{
#pragma omp critical
    {
        out += val;
    }
}


// There is an error in Clang 17 which prevents us from merging the
// implementation of double and float. The compiler will throw an error if the
// templated version is implemented. GCC doesn't throw an error.
inline void store_relaxed(double* addr, double val)
{
    GKO_ATOMIC_WRITE_RELAXED
    *addr = val;
}

inline void store_relaxed(float* addr, float val)
{
    GKO_ATOMIC_WRITE_RELAXED
    *addr = val;
}

inline void store_relaxed(int32* addr, int32 val)
{
    GKO_ATOMIC_WRITE_RELAXED
    *addr = val;
}

inline void store_relaxed(int64* addr, int64 val)
{
    GKO_ATOMIC_WRITE_RELAXED
    *addr = val;
}

inline void store_relaxed(float16* addr, float16 val)
{
    auto uint_addr = copy_cast<uint16_t*>(addr);
    auto uint_val = copy_cast<uint16_t>(val);
    GKO_ATOMIC_WRITE_RELAXED
    *uint_addr = uint_val;
}

inline void store_relaxed(bfloat16* addr, bfloat16 val)
{
    auto uint_addr = copy_cast<uint16_t*>(addr);
    auto uint_val = copy_cast<uint16_t>(val);
    GKO_ATOMIC_WRITE_RELAXED
    *uint_addr = uint_val;
}

template <typename T>
inline void store_relaxed(std::complex<T>* addr, std::complex<T> val)
{
    auto values = reinterpret_cast<T*>(addr);
    store_relaxed(values + 0, real(val));
    store_relaxed(values + 1, imag(val));
}


// Same issue as with the store_helper
inline float load_relaxed(float* addr)
{
    float val;
    GKO_ATOMIC_READ_RELAXED
    val = *addr;
    return val;
}

inline double load_relaxed(double* addr)
{
    double val;
    GKO_ATOMIC_READ_RELAXED
    val = *addr;
    return val;
}

inline int32 load_relaxed(int32* addr)
{
    int32 val;
    GKO_ATOMIC_READ_RELAXED
    val = *addr;
    return val;
}

inline int64 load_relaxed(int64* addr)
{
    int64 val;
    GKO_ATOMIC_READ_RELAXED
    val = *addr;
    return val;
}

inline float16 load_relaxed(float16* addr)
{
    uint16_t uint_val;
    auto uint_addr = copy_cast<uint16_t*>(addr);
    GKO_ATOMIC_READ_RELAXED
    uint_val = *uint_addr;
    return copy_cast<float16>(uint_val);
}

inline bfloat16 load_relaxed(bfloat16* addr)
{
    uint16_t uint_val;
    auto uint_addr = copy_cast<uint16_t*>(addr);
    GKO_ATOMIC_READ_RELAXED
    uint_val = *uint_addr;
    return copy_cast<bfloat16>(uint_val);
}

template <typename T>
inline std::complex<T> load_relaxed(std::complex<T>* addr)
{
    auto values = reinterpret_cast<T*>(addr);
    return {load_relaxed(values + 0), load_relaxed(values + 1)};
}


template <typename ValueType>
ValueType load_acquire(const ValueType& val)
{
    ValueType out{};
    GKO_ATOMIC_READ_ACQUIRE
    out = val;
    return out;
}


template <typename ValueType, typename ValueType2>
void store_release(ValueType& out, ValueType2 val)
{
    GKO_ATOMIC_WRITE_RELEASE
    out = ValueType(val);
}


}  // namespace omp
}  // namespace kernels
}  // namespace gko


#endif  // GKO_OMP_COMPONENTS_ATOMIC_HPP_
