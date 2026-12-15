// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_HIP_COMPONENTS_MEMORY_HIP_HPP_
#define GKO_HIP_COMPONENTS_MEMORY_HIP_HPP_


#include <cstring>
#include <type_traits>

#include <ginkgo/core/base/math.hpp>

#include "common/cuda_hip/base/types.hpp"


namespace gko {
namespace kernels {
namespace hip {


/**
 * Used to map primitive types to an equivalently-sized/aligned type that can be
 * used in atomic intrinsics.
 */
template <typename T>
struct gcc_atomic_intrinsic_type_map {};


template <>
struct gcc_atomic_intrinsic_type_map<int32> {
    using type = int32;
};


template <>
struct gcc_atomic_intrinsic_type_map<float> {
    using type = int32;
};


template <>
struct gcc_atomic_intrinsic_type_map<int64> {
    using type = int64;
};


template <>
struct gcc_atomic_intrinsic_type_map<double> {
    using type = int64;
};


template <>
struct gcc_atomic_intrinsic_type_map<vendor_bf16> {
    using type = int16;
};


template <>
struct gcc_atomic_intrinsic_type_map<__half> {
    using type = int16;
};


// These intrinsics are described in
// https://github.com/llvm/llvm-project/pull/72280. The usage of them can be
// found in clang/test/Sema/scoped-atomic-ops.c in the LLVM source code.

#define HIP_ATOMIC_LOAD(in_ptr, out_ptr, memorder, scope) \
    __scoped_atomic_load(in_ptr, out_ptr, memorder, scope)
#define HIP_ATOMIC_STORE(ptr, value_ptr, memorder, scope) \
    __scoped_atomic_store(ptr, value_ptr, memorder, scope)
#define HIP_SCOPE_GPU __MEMORY_SCOPE_DEVICE
#define HIP_SCOPE_THREADBLOCK __MEMORY_SCOPE_WRKGRP


/**
 * Loads a value from memory using an atomic operation.
 *
 * @tparam memorder  The GCC memory ordering type
 * (https://gcc.gnu.org/onlinedocs/gcc/_005f_005fatomic-Builtins.html) to use
 * for this atomic operation.
 * @tparam scope  The visibility of this operation, i.e. which threads may have
 * written to this memory location before. HIP_SCOPE_GPU means that we want to
 * observe writes from all threads on this device, HIP_SCOPE_THREADBLOCK means
 * we want to observe only writes from within the same threadblock.
 */
template <int memorder, int scope, typename ValueType>
__device__ __forceinline__ ValueType load_generic(const ValueType* ptr)
{
    using atomic_type = typename gcc_atomic_intrinsic_type_map<ValueType>::type;
    static_assert(sizeof(atomic_type) == sizeof(ValueType), "invalid map");
    static_assert(alignof(atomic_type) == alignof(ValueType), "invalid map");
    atomic_type cast_value;
    HIP_ATOMIC_LOAD(reinterpret_cast<const atomic_type*>(ptr), &cast_value,
                    memorder, scope);
    ValueType result{};
    memcpy(&result, &cast_value, sizeof(ValueType));
    return result;
}


/**
 * Stores a value to memory using an atomic operation.
 *
 * @tparam memorder  The GCC memory ordering type
 * (https://gcc.gnu.org/onlinedocs/gcc/_005f_005fatomic-Builtins.html) to use
 * for this atomic operation.
 * @tparam scope  The visibility of this operation, i.e. which threads may
 * observe the write to this memory location. HIP_SCOPE_GPU means that we want
 * to all threads on this device to observe it, HIP_SCOPE_THREADBLOCK means we
 * want only threads within the same threadblock to observe it.
 */
template <int memorder, int scope, typename ValueType>
__device__ __forceinline__ void store_generic(ValueType* ptr, ValueType value)
{
    using atomic_type = typename gcc_atomic_intrinsic_type_map<ValueType>::type;
    static_assert(sizeof(atomic_type) == sizeof(ValueType), "invalid map");
    static_assert(alignof(atomic_type) == alignof(ValueType), "invalid map");
    atomic_type cast_value{};
    memcpy(&cast_value, &value, sizeof(ValueType));
    HIP_ATOMIC_STORE(reinterpret_cast<atomic_type*>(ptr), &cast_value, memorder,
                     scope);
}


template <typename ValueType, typename AddType>
__device__ __forceinline__ ValueType atomic_add_relaxed(ValueType* ptr,
                                                        AddType value)
{
    return __scoped_atomic_fetch_add(ptr, value, __ATOMIC_RELAXED,
                                     HIP_SCOPE_GPU);
}


template <typename ValueType>
__device__ __forceinline__ ValueType atomic_min_relaxed(ValueType* ptr,
                                                        ValueType value)
{
    return __scoped_atomic_fetch_min(ptr, value, __ATOMIC_RELAXED,
                                     HIP_SCOPE_GPU);
}


template <typename ValueType>
__device__ __forceinline__ ValueType atomic_max_relaxed(ValueType* ptr,
                                                        ValueType value)
{
    return __scoped_atomic_fetch_max(ptr, value, __ATOMIC_RELAXED,
                                     HIP_SCOPE_GPU);
}


template <typename ValueType>
__device__ __forceinline__ ValueType atomic_cas_relaxed(ValueType* ptr,
                                                        ValueType old_val,
                                                        ValueType new_val)
{
    __scoped_atomic_compare_exchange_n(ptr, &old_val, new_val, false,
                                       __ATOMIC_RELAXED, __ATOMIC_RELAXED,
                                       HIP_SCOPE_GPU);
    return old_val;
}


template <typename ValueType>
__device__ __forceinline__ ValueType atomic_cas_relaxed_local(ValueType* ptr,
                                                              ValueType old_val,
                                                              ValueType new_val)
{
    // no special optimization available for threadblock-local atomic CAS
    return atomic_cas_relaxed(ptr, old_val, new_val);
}


template <typename ValueType>
__device__ __forceinline__ ValueType load_relaxed(const ValueType* ptr)
{
    return load_generic<__ATOMIC_RELAXED, HIP_SCOPE_GPU>(ptr);
}


template <typename ValueType>
__device__ __forceinline__ ValueType load_relaxed_shared(const ValueType* ptr)
{
    return load_generic<__ATOMIC_RELAXED, HIP_SCOPE_THREADBLOCK>(ptr);
}


template <typename ValueType>
__device__ __forceinline__ ValueType load_relaxed_local(const ValueType* ptr)
{
    return load_generic<__ATOMIC_RELAXED, HIP_SCOPE_THREADBLOCK>(ptr);
}


template <typename ValueType>
__device__ __forceinline__ ValueType load_acquire(const ValueType* ptr)
{
    return load_generic<__ATOMIC_ACQUIRE, HIP_SCOPE_GPU>(ptr);
}


template <typename ValueType>
__device__ __forceinline__ ValueType load_acquire_shared(const ValueType* ptr)
{
    return load_generic<__ATOMIC_ACQUIRE, HIP_SCOPE_THREADBLOCK>(ptr);
}


template <typename ValueType>
__device__ __forceinline__ ValueType load_acquire_local(const ValueType* ptr)
{
    return load_generic<__ATOMIC_ACQUIRE, HIP_SCOPE_THREADBLOCK>(ptr);
}


template <typename ValueType>
__device__ __forceinline__ void store_relaxed(ValueType* ptr, ValueType value)
{
    store_generic<__ATOMIC_RELAXED, HIP_SCOPE_GPU>(ptr, value);
}


template <typename ValueType>
__device__ __forceinline__ void store_relaxed_shared(ValueType* ptr,
                                                     ValueType value)
{
    store_generic<__ATOMIC_RELAXED, HIP_SCOPE_THREADBLOCK>(ptr, value);
}


template <typename ValueType>
__device__ __forceinline__ void store_relaxed_local(ValueType* ptr,
                                                    ValueType value)
{
    store_generic<__ATOMIC_RELAXED, HIP_SCOPE_THREADBLOCK>(ptr, value);
}


template <typename ValueType>
__device__ __forceinline__ void store_release(ValueType* ptr, ValueType value)
{
    store_generic<__ATOMIC_RELEASE, HIP_SCOPE_GPU>(ptr, value);
}


template <typename ValueType>
__device__ __forceinline__ void store_release_shared(ValueType* ptr,
                                                     ValueType value)
{
    store_generic<__ATOMIC_RELEASE, HIP_SCOPE_THREADBLOCK>(ptr, value);
}


template <typename ValueType>
__device__ __forceinline__ void store_release_local(ValueType* ptr,
                                                    ValueType value)
{
    store_generic<__ATOMIC_RELEASE, HIP_SCOPE_THREADBLOCK>(ptr, value);
}


template <typename ValueType>
__device__ __forceinline__ thrust::complex<ValueType> load_relaxed(
    const thrust::complex<ValueType>* ptr)
{
    auto real_ptr = reinterpret_cast<const ValueType*>(ptr);
    auto real = load_relaxed(real_ptr);
    auto imag = load_relaxed(real_ptr + 1);
    return {real, imag};
}


template <typename ValueType>
__device__ __forceinline__ thrust::complex<ValueType> load_relaxed_shared(
    const thrust::complex<ValueType>* ptr)
{
    auto real_ptr = reinterpret_cast<const ValueType*>(ptr);
    auto real = load_relaxed_shared(real_ptr);
    auto imag = load_relaxed_shared(real_ptr + 1);
    return {real, imag};
}


template <typename ValueType>
__device__ __forceinline__ thrust::complex<ValueType> load_relaxed_local(
    const thrust::complex<ValueType>* ptr)
{
    auto real_ptr = reinterpret_cast<const ValueType*>(ptr);
    auto real = load_relaxed_local(real_ptr);
    auto imag = load_relaxed_local(real_ptr + 1);
    return {real, imag};
}


template <typename ValueType>
__device__ __forceinline__ void store_relaxed(thrust::complex<ValueType>* ptr,
                                              thrust::complex<ValueType> value)
{
    auto real_ptr = reinterpret_cast<ValueType*>(ptr);
    store_relaxed(real_ptr, value.real());
    store_relaxed(real_ptr + 1, value.imag());
}


template <typename ValueType>
__device__ __forceinline__ void store_relaxed_shared(
    thrust::complex<ValueType>* ptr, thrust::complex<ValueType> value)
{
    auto real_ptr = reinterpret_cast<ValueType*>(ptr);
    store_relaxed_shared(real_ptr, value.real());
    store_relaxed_shared(real_ptr + 1, value.imag());
}


template <typename ValueType>
__device__ __forceinline__ void store_relaxed_local(
    thrust::complex<ValueType>* ptr, thrust::complex<ValueType> value)
{
    auto real_ptr = reinterpret_cast<ValueType*>(ptr);
    store_relaxed_local(real_ptr, value.real());
    store_relaxed_local(real_ptr + 1, value.imag());
}


#undef HIP_ATOMIC_LOAD
#undef HIP_ATOMIC_STORE
#undef HIP_SCOPE_GPU
#undef HIP_SCOPE_THREADBLOCK


}  // namespace hip
}  // namespace kernels
}  // namespace gko

#endif  // GKO_HIP_COMPONENTS_MEMORY_HIP_HPP_
