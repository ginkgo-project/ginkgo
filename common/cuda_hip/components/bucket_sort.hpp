// SPDX-FileCopyrightText: 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_COMMON_CUDA_HIP_COMPONENTS_BUCKET_SORT_HPP_
#define GKO_COMMON_CUDA_HIP_COMPONENTS_BUCKET_SORT_HPP_


#include <algorithm>
#include <array>
#include <limits>
#include <memory>

#include <ginkgo/core/base/array.hpp>
#include <ginkgo/core/base/exception.hpp>

#include "common/cuda_hip/base/config.hpp"
#include "common/cuda_hip/components/atomic.hpp"
#include "common/cuda_hip/components/cooperative_groups.hpp"
#include "core/components/prefix_sum_kernels.hpp"


namespace gko {
namespace kernels {
namespace GKO_DEVICE_NAMESPACE {
namespace detail {


// The two passes must visit exactly the same elements in each block.
template <bool scatter, int num_buckets, typename CounterType,
          typename IndexType, typename InputIterator, typename OutputIterator,
          typename BucketOp>
__global__ void bucket_sort_pass(size_type size, InputIterator input,
                                 OutputIterator output, BucketOp bucket,
                                 IndexType* counts)
{
    __shared__ CounterType local[num_buckets];
    const size_type stride = gridDim.x;
    for (auto b = threadIdx.x; b < num_buckets; b += blockDim.x) {
        local[b] = scatter ? counts[b * stride + blockIdx.x] : 0;
        if (scatter && blockIdx.x == 0) {
            // Gather the first block's starts for a single copy to the host.
            counts[num_buckets * stride + b] = local[b];
        }
    }
    group::this_thread_block().sync();

    for (size_type i = size_type{blockIdx.x} * blockDim.x + threadIdx.x;
         i < size; i += stride * blockDim.x) {
        const auto value = input[i];
        const auto pos = atomic_add(local + bucket(value), CounterType{1});
        if constexpr (scatter) {
            output[pos] = value;
        }
    }
    if constexpr (!scatter) {
        group::this_thread_block().sync();
        for (auto b = threadIdx.x; b < num_buckets; b += blockDim.x) {
            counts[b * stride + blockIdx.x] = local[b];
        }
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            counts[num_buckets * stride] = 0;
        }
    }
}


}  // namespace detail


/**
 * @internal
 * Group [begin, end) into a disjoint output range using a deterministic
 * device projection to [0, num_buckets). Both ranges must support random
 * access. Order within a bucket is unspecified. Returns the start of each
 * bucket and the end of the last bucket on the host. The projection must
 * support concurrent calls. Workspace must be separate from both ranges
 * and reside on the same executor.
 */
template <int num_buckets, typename IndexType, typename InputIterator,
          typename OutputIterator, typename BucketOp>
std::array<IndexType, num_buckets + 1> bucket_sort(
    std::shared_ptr<const DefaultExecutor> exec, InputIterator begin,
    InputIterator end, OutputIterator output, BucketOp bucket,
    array<IndexType>& workspace)
{
    static_assert(num_buckets > 0 && num_buckets <= config::max_block_size);
    GKO_ASSERT_SUPPORTED_INDEX_TYPE;
    std::array<IndexType, num_buckets + 1> offsets{};
    if (begin == end) {
        return offsets;
    }
    const auto size = static_cast<size_type>(end - begin);
    if (size > std::numeric_limits<IndexType>::max()) {
        throw OverflowError(__FILE__, __LINE__, "IndexType");
    }
    // Bound the histogram storage independently of the input size.
    constexpr auto block_size = 256;
    const auto blocks = std::min<size_type>(
        1 + (size - 1) / block_size, 16 * exec->get_num_multiprocessor());
    const auto num_counts = blocks * num_buckets;
    if (workspace.get_size() < num_counts + num_buckets) {
        workspace.resize_and_reset(num_counts + num_buckets);
    }
    auto counts = workspace.get_data();
    const auto stream = exec->get_stream();
    const auto launch = [&](auto counter) {
        using counter_type = decltype(counter);
        detail::bucket_sort_pass<false, num_buckets, counter_type>
            <<<blocks, block_size, 0, stream>>>(size, begin, output, bucket,
                                                counts);
        // One scan in bucket-major order assigns disjoint output intervals to
        // all blocks and buckets. Reuse the total slot for the gather.
        components::prefix_sum_nonnegative(exec, counts, num_counts + 1);
        detail::bucket_sort_pass<true, num_buckets, counter_type>
            <<<blocks, block_size, 0, stream>>>(size, begin, output, bucket,
                                                counts);
    };
    // Avoid contended 64-bit shared atomics when every position fits in
    // 32 bits, even if the caller requested 64-bit offsets.
    if (size <= std::numeric_limits<uint32>::max()) {
        launch(0u);
    } else {
        launch(0ull);
    }
    exec->get_host()->copy_from(exec, num_buckets, counts + num_counts,
                                offsets.data());
    offsets.back() = size;
    return offsets;
}


}  // namespace GKO_DEVICE_NAMESPACE
}  // namespace kernels
}  // namespace gko


#endif  // GKO_COMMON_CUDA_HIP_COMPONENTS_BUCKET_SORT_HPP_
