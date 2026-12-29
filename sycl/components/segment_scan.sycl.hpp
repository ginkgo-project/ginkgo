// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_SYCL_COMPONENTS_SEGMENT_SCAN_SYCL_HPP_
#define GKO_SYCL_COMPONENTS_SEGMENT_SCAN_SYCL_HPP_


#include <sycl/sycl.hpp>

#include "sycl/base/dim3.sycl.hpp"
#include "sycl/base/dpct.hpp"
#include "sycl/components/cooperative_groups.sycl.hpp"


namespace gko {
namespace kernels {
namespace sycl {


/**
 * @internal
 *
 * Compute a segment scan using add operation (+) of a subgroup_size. Each
 * segment performs suffix sum. Works on the source array and returns whether
 * the thread is the first element of its segment with same `ind`.
 */
template <unsigned subgroup_size, typename ValueType, typename IndexType>
__dpct_inline__ bool segment_scan(
    const group::thread_block_tile<subgroup_size>& group, const IndexType ind,
    ValueType* __restrict__ val)
{
    bool head = true;
#pragma unroll
    for (int i = 1; i < subgroup_size; i <<= 1) {
        const IndexType add_ind = group.shfl_up(ind, i);
        ValueType add_val = zero<ValueType>();
        if (add_ind == ind && group.thread_rank() >= i) {
            add_val = *val;
            if (i == 1) {
                head = false;
            }
        }
        add_val = group.shfl_down(add_val, i);
        if (group.thread_rank() < subgroup_size - i) {
            *val += add_val;
        }
    }
    return head;
}


}  // namespace sycl
}  // namespace kernels
}  // namespace gko


#endif  // GKO_SYCL_COMPONENTS_SEGMENT_SCAN_SYCL_HPP_
