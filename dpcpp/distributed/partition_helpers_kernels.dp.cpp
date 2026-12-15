// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include <ginkgo/config.hpp>

#if GKO_SYCL_ACPP
#include "dpcpp/base/host_fallback.hpp"
#else
#include <oneapi/dpl/algorithm>
#include <oneapi/dpl/execution>
#include <oneapi/dpl/iterator>
#endif

#include "core/distributed/partition_helpers_kernels.hpp"


namespace gko {
namespace kernels {
namespace dpcpp {
namespace partition_helpers {

struct stride {
#if ONEDPL_VERSION_MAJOR >= 2022 && ONEDPL_VERSION_MINOR >= 1
    template <typename Index>
    Index operator()(const Index& i) const
    {
        return i * 2;
    }
#else
    // Some older version require [] while some require (), so I added both
    template <typename Index>
    Index operator[](const Index& i) const
    {
        return i * 2;
    }

    template <typename Index>
    Index operator()(const Index& i) const
    {
        return i * 2;
    }
#endif
};

template <typename GlobalIndexType>
void sort_by_range_start(std::shared_ptr<const DefaultExecutor> exec,
                         array<GlobalIndexType>& range_start_ends,
                         array<distributed::comm_index_type>& part_ids)
{
#if GKO_SYCL_ACPP
    // no oneDPL: sort on the host
    using namespace host_fallback;
    const auto num_ranges = range_start_ends.get_size() / 2;
    const auto start_ends =
        to_host(exec, range_start_ends.get_const_data(), 2 * num_ranges);
    const auto pids = to_host(exec, part_ids.get_const_data(), num_ranges);
    std::vector<size_type> perm(num_ranges);
    std::iota(perm.begin(), perm.end(), size_type{});
    std::stable_sort(perm.begin(), perm.end(), [&](auto a, auto b) {
        return start_ends[2 * a] < start_ends[2 * b];
    });
    std::vector<GlobalIndexType> sorted_start_ends(2 * num_ranges);
    for (size_type i = 0; i < num_ranges; i++) {
        sorted_start_ends[2 * i] = start_ends[2 * perm[i]];
        sorted_start_ends[2 * i + 1] = start_ends[2 * perm[i] + 1];
    }
    to_device(exec, sorted_start_ends, range_start_ends.get_data());
    to_device(exec, permute(pids, perm), part_ids.get_data());
#else
    auto policy =
        oneapi::dpl::execution::make_device_policy(*exec->get_queue());
    auto num_ranges = range_start_ends.get_size() / 2;

    auto start_it = oneapi::dpl::make_permutation_iterator(
        range_start_ends.get_data(), stride{});
    auto end_it = oneapi::dpl::make_permutation_iterator(
        range_start_ends.get_data() + 1, stride{});

    // older versions of oneDPL have a bug when sorting permutation iterators
#if ONEDPL_VERSION_MAJOR >= 2022 && ONEDPL_VERSION_MINOR >= 1
    auto zip_it =
        oneapi::dpl::make_zip_iterator(start_it, end_it, part_ids.get_data());
    std::stable_sort(policy, zip_it, zip_it + num_ranges, [](auto a, auto b) {
        return std::get<0>(a) < std::get<0>(b);
    });
#else
    array<GlobalIndexType> starts(exec, num_ranges);
    array<GlobalIndexType> ends(exec, num_ranges);

    std::copy(policy, start_it, start_it + num_ranges, starts.get_data());
    std::copy(policy, end_it, end_it + num_ranges, ends.get_data());

    auto zip_it = oneapi::dpl::make_zip_iterator(
        starts.get_data(), ends.get_data(), part_ids.get_data());
    std::stable_sort(policy, zip_it, zip_it + num_ranges, [](auto a, auto b) {
        return std::get<0>(a) < std::get<0>(b);
    });

    std::copy(policy, starts.get_data(), starts.get_data() + num_ranges,
              start_it);
    std::copy(policy, ends.get_data(), ends.get_data() + num_ranges, end_it);
#endif
#endif  // GKO_SYCL_ACPP
}

GKO_INSTANTIATE_FOR_EACH_INDEX_TYPE(
    GKO_DECLARE_PARTITION_HELPERS_SORT_BY_RANGE_START);


}  // namespace partition_helpers
}  // namespace dpcpp
}  // namespace kernels
}  // namespace gko
