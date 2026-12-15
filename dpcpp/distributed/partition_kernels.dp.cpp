// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include <ginkgo/config.hpp>

#if !GKO_SYCL_ACPP
#include <oneapi/dpl/algorithm>
#include <oneapi/dpl/iterator>
#endif

#include "core/distributed/partition_kernels.hpp"

#include "common/unified/base/kernel_launch.hpp"
#include "core/components/fill_array_kernels.hpp"
#if GKO_SYCL_ACPP
#include "dpcpp/base/host_fallback.hpp"
#else
#include "dpcpp/base/onedpl.hpp"
#endif
#include "dpcpp/components/atomic.dp.hpp"


namespace gko {
namespace kernels {
namespace dpcpp {
namespace partition {
namespace kernel {


template <typename LocalIndexType, typename GlobalIndexType>
void setup_sizes_ids_permutation(
    std::shared_ptr<const DefaultExecutor> exec, size_type num_ranges,
    comm_index_type num_parts, const GlobalIndexType* range_offsets,
    const comm_index_type* range_parts, array<LocalIndexType>& range_sizes,
    array<comm_index_type>& part_ids, array<GlobalIndexType>& permutation)
{
    run_kernel(
        exec,
        [] GKO_KERNEL(auto i, auto num_ranges, auto num_parts,
                      auto range_offsets, auto range_parts, auto range_sizes,
                      auto part_ids, auto permutation) {
            if (i == 0) {
                // set sentinel value at the end
                part_ids[num_ranges] = num_parts;
            }
            range_sizes[i] = range_offsets[i + 1] - range_offsets[i];
            part_ids[i] = range_parts[i];
            permutation[i] = static_cast<GlobalIndexType>(i);
        },
        num_ranges, num_ranges, num_parts, range_offsets, range_parts,
        range_sizes, part_ids, permutation);
}


template <typename LocalIndexType, typename GlobalIndexType>
void compute_part_sizes_and_starting_indices(
    std::shared_ptr<const DefaultExecutor> exec, size_type num_ranges,
    const array<LocalIndexType>& range_sizes,
    const array<comm_index_type>& part_ids,
    const array<GlobalIndexType>& permutation, LocalIndexType* starting_indices,
    LocalIndexType* part_sizes)
{
    run_kernel(
        exec,
        [] GKO_KERNEL(auto i, auto grouped_starting_indices,
                      auto grouped_part_ids, auto orig_idxs,
                      auto starting_indices, auto part_sizes) {
            auto prev_part = i > 0 ? grouped_part_ids[i - 1]
                                   : invalid_index<comm_index_type>();
            auto cur_part = grouped_part_ids[i];
            auto next_part =
                grouped_part_ids[i + 1];  // last element has to be num_parts
            if (cur_part != next_part) {
                part_sizes[cur_part] = grouped_starting_indices[i];
            }
            // write result shifted by one entry to get exclusive prefix sum
            starting_indices[orig_idxs[i]] =
                prev_part == cur_part ? grouped_starting_indices[i - 1]
                                      : LocalIndexType{};
        },
        num_ranges, range_sizes, part_ids, permutation, starting_indices,
        part_sizes);
}


}  // namespace kernel


#if GKO_SYCL_ACPP
// no oneDPL: partition setup runs on the host


template <typename LocalIndexType, typename GlobalIndexType>
void build_starting_indices(std::shared_ptr<const DefaultExecutor> exec,
                            const GlobalIndexType* range_offsets,
                            const comm_index_type* range_parts,
                            size_type num_ranges, comm_index_type num_parts,
                            comm_index_type& num_empty_parts,
                            LocalIndexType* starting_indices,
                            LocalIndexType* part_sizes)
{
    using namespace host_fallback;
    std::vector<LocalIndexType> sizes(num_parts, zero<LocalIndexType>());
    if (num_ranges > 0) {
        const auto offsets = to_host(exec, range_offsets, num_ranges + 1);
        const auto parts = to_host(exec, range_parts, num_ranges);
        std::vector<LocalIndexType> starts(num_ranges);
        for (size_type i = 0; i < num_ranges; i++) {
            starts[i] = sizes[parts[i]];
            sizes[parts[i]] +=
                static_cast<LocalIndexType>(offsets[i + 1] - offsets[i]);
        }
        to_device(exec, starts, starting_indices);
    }
    to_device(exec, sizes, part_sizes);
    num_empty_parts = static_cast<comm_index_type>(
        std::count(sizes.begin(), sizes.end(), zero<LocalIndexType>()));
}

GKO_INSTANTIATE_FOR_EACH_LOCAL_GLOBAL_INDEX_TYPE(
    GKO_DECLARE_PARTITION_BUILD_STARTING_INDICES);


void build_ranges_by_part(std::shared_ptr<const DefaultExecutor> exec,
                          const int* range_parts, size_type num_ranges,
                          int num_parts, array<size_type>& range_ids,
                          array<int64>& sizes)
{
    using namespace host_fallback;
    const auto parts = to_host(exec, range_parts, num_ranges);
    std::vector<size_type> ids(num_ranges);
    std::iota(ids.begin(), ids.end(), size_type{});
    std::stable_sort(ids.begin(), ids.end(),
                     [&](auto a, auto b) { return parts[a] < parts[b]; });
    std::vector<int64> counts(num_parts, 0);
    for (const auto pid : parts) {
        counts[pid]++;
    }
    range_ids.resize_and_reset(num_ranges);
    sizes.resize_and_reset(num_parts);
    to_device(exec, ids, range_ids.get_data());
    to_device(exec, counts, sizes.get_data());
}


#else  // GKO_SYCL_ACPP


template <typename LocalIndexType, typename GlobalIndexType>
void build_starting_indices(std::shared_ptr<const DefaultExecutor> exec,
                            const GlobalIndexType* range_offsets,
                            const comm_index_type* range_parts,
                            size_type num_ranges, comm_index_type num_parts,
                            comm_index_type& num_empty_parts,
                            LocalIndexType* starting_indices,
                            LocalIndexType* part_sizes)
{
    if (num_ranges > 0) {
        auto policy = onedpl_policy(exec);

        array<LocalIndexType> range_sizes{exec, num_ranges};
        // num_parts sentinel at the end
        array<comm_index_type> tmp_part_ids{exec, num_ranges + 1};
        array<GlobalIndexType> permutation{exec, num_ranges};
        // set part_sizes to 0 in case of empty parts
        components::fill_array(exec, part_sizes, num_parts,
                               zero<LocalIndexType>());

        kernel::setup_sizes_ids_permutation(
            exec, num_ranges, num_parts, range_offsets, range_parts,
            range_sizes, tmp_part_ids, permutation);

        auto tmp_part_id_ptr = tmp_part_ids.get_data();
        auto range_sizes_ptr = range_sizes.get_data();
        auto sort_it = oneapi::dpl::make_zip_iterator(
            tmp_part_id_ptr, range_sizes_ptr, permutation.get_data());
        // group range_sizes by part ID
        oneapi::dpl::stable_sort(policy, sort_it, sort_it + num_ranges,
                                 [](const auto t_a, const auto t_b) {
                                     return std::get<0>(t_a) < std::get<0>(t_b);
                                 });
        // compute inclusive prefix sum for each part
        oneapi::dpl::inclusive_scan_by_segment(
            policy, tmp_part_id_ptr, tmp_part_id_ptr + num_ranges,
            range_sizes_ptr, range_sizes_ptr);
        // write back the results
        kernel::compute_part_sizes_and_starting_indices(
            exec, num_ranges, range_sizes, tmp_part_ids, permutation,
            starting_indices, part_sizes);
        num_empty_parts =
            oneapi::dpl::count(policy, part_sizes, part_sizes + num_parts, 0);
    } else {
        num_empty_parts = num_parts;
    }
}

GKO_INSTANTIATE_FOR_EACH_LOCAL_GLOBAL_INDEX_TYPE(
    GKO_DECLARE_PARTITION_BUILD_STARTING_INDICES);


void build_ranges_by_part(std::shared_ptr<const DefaultExecutor> exec,
                          const int* range_parts, size_type num_ranges,
                          int num_parts, array<size_type>& range_ids,
                          array<int64>& sizes)
{
    auto policy = onedpl_policy(exec);

    range_ids.resize_and_reset(num_ranges);
    auto range_ids_ptr = range_ids.get_data();
    components::fill_seq_array(exec, range_ids_ptr, num_ranges);

    oneapi::dpl::stable_sort(policy, range_ids_ptr, range_ids_ptr + num_ranges,
                             [range_parts](const auto rid_a, const auto rid_b) {
                                 return range_parts[rid_a] < range_parts[rid_b];
                             });

    sizes.resize_and_reset(num_parts);
    auto sizes_ptr = sizes.get_data();
    oneapi::dpl::fill_n(policy, sizes_ptr, num_parts, 0);
    oneapi::dpl::for_each_n(policy, range_parts, num_ranges,
                            [sizes_ptr](const size_type pid) {
                                atomic_add(sizes_ptr + pid, int64(1));
                            });
}


#endif  // GKO_SYCL_ACPP


}  // namespace partition
}  // namespace dpcpp
}  // namespace kernels
}  // namespace gko
