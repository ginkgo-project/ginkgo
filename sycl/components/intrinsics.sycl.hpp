// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_SYCL_COMPONENTS_INTRINSICS_SYCL_HPP_
#define GKO_SYCL_COMPONENTS_INTRINSICS_SYCL_HPP_


#include <sycl/sycl.hpp>

#include <ginkgo/core/base/types.hpp>

#include "sycl/base/dpct.hpp"


namespace gko {
namespace kernels {
namespace sycl {


/**
 * @internal
 * Returns the number of set bits in the given mask.
 */
__dpct_inline__ int popcnt(uint32 mask) { return ::sycl::popcount(mask); }

/** @copydoc popcnt */
__dpct_inline__ int popcnt(uint64 mask) { return ::sycl::popcount(mask); }


/**
 * @internal
 * Returns the (1-based!) index of the first set bit in the given mask,
 * starting from the least significant bit.
 *
 * @note can not use length - clz because subgroup size is not always 32 or 64
 */
__dpct_inline__ int ffs(uint32 mask)
{
    return (mask == 0) ? 0 : (::sycl::ctz(mask) + 1);
}

/** @copydoc ffs */
__dpct_inline__ int ffs(uint64 mask)
{
    return (mask == 0) ? 0 : (::sycl::ctz(mask) + 1);
}


/**
 * @internal
 * Returns the number of zero bits before the first set bit in the given mask,
 * starting from the most significant bit.
 */
__dpct_inline__ int clz(uint32 mask) { return ::sycl::clz(mask); }

/** @copydoc clz */
__dpct_inline__ int clz(uint64 mask) { return ::sycl::clz(mask); }


}  // namespace sycl
}  // namespace kernels
}  // namespace gko


#endif  // GKO_SYCL_COMPONENTS_INTRINSICS_SYCL_HPP_
