// SPDX-FileCopyrightText: 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_OMP_COMPONENTS_BUCKET_SORT_HPP_
#define GKO_OMP_COMPONENTS_BUCKET_SORT_HPP_


#include <algorithm>
#include <array>
#include <limits>
#include <memory>

#include <omp.h>

#include <ginkgo/core/base/array.hpp>
#include <ginkgo/core/base/exception.hpp>


namespace gko {
namespace kernels {
namespace omp {


/**
 * @internal
 * Group [begin, end) into a disjoint output range using a deterministic
 * projection to [0, num_buckets). Both ranges must support random access.
 * Returns the start of each bucket and the end of the last bucket.
 * Callers should not rely on the order within a bucket across backends.
 * The projection must support concurrent calls. Workspace must be separate
 * from both ranges and reside on the same executor.
 */
template <int num_buckets, typename IndexType, typename InputIterator,
          typename OutputIterator, typename BucketOp>
std::array<IndexType, num_buckets + 1> bucket_sort(
    std::shared_ptr<const OmpExecutor>, InputIterator begin, InputIterator end,
    OutputIterator output, BucketOp bucket, array<IndexType>& workspace)
{
    static_assert(num_buckets > 0);
    GKO_ASSERT_SUPPORTED_INDEX_TYPE;
    std::array<IndexType, num_buckets + 1> offsets{};
    if (begin == end) {
        return offsets;
    }
    const auto size = static_cast<size_type>(end - begin);
    if (size > std::numeric_limits<IndexType>::max()) {
        throw OverflowError(__FILE__, __LINE__, "IndexType");
    }
    // Limit the team for small ranges and keep hot counters on separate
    // cache lines even when the workspace is not cache-line aligned.
    constexpr auto grain_size = 4096;
    const auto num_threads = static_cast<int>(std::min<size_type>(
        omp_get_max_threads(), 1 + (size - 1) / grain_size));
    constexpr auto stride = num_buckets + 64 / sizeof(IndexType);
    if (workspace.get_size() < num_threads * stride) {
        workspace.resize_and_reset(num_threads * stride);
    }
    auto counts = workspace.get_data();
#pragma omp parallel num_threads(num_threads)
    {
        auto local = counts + omp_get_thread_num() * stride;
        std::fill_n(local, num_buckets, IndexType{});
        // Identical static schedules give each thread the same elements in
        // both passes, even if the runtime grants fewer threads than requested.
#pragma omp for schedule(static)
        for (size_type i = 0; i < size; ++i) {
            const auto& value = begin[i];
            ++local[bucket(value)];
        }

#pragma omp single
        {
            IndexType next{};
            for (int b = 0; b < num_buckets; ++b) {
                for (int t = 0; t < omp_get_num_threads(); ++t) {
                    auto& count = counts[t * stride + b];
                    const auto length = count;
                    count = next;
                    next += length;
                }
                offsets[b + 1] = next;
            }
        }

#pragma omp for schedule(static)
        for (size_type i = 0; i < size; ++i) {
            const auto& value = begin[i];
            output[local[bucket(value)]++] = value;
        }
    }
    return offsets;
}


}  // namespace omp
}  // namespace kernels
}  // namespace gko


#endif  // GKO_OMP_COMPONENTS_BUCKET_SORT_HPP_
