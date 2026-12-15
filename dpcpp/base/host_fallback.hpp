// SPDX-FileCopyrightText: 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_DPCPP_BASE_HOST_FALLBACK_HPP_
#define GKO_DPCPP_BASE_HOST_FALLBACK_HPP_


#include <algorithm>
#include <numeric>
#include <vector>

#include <ginkgo/core/base/executor.hpp>


namespace gko {
namespace kernels {
namespace dpcpp {
namespace host_fallback {


/**
 * @internal
 * Helpers for the AdaptiveCpp build, which has no oneDPL: setup-time kernels
 * that need sorting or segmented reductions copy their data to the host, run
 * the standard algorithms there and copy the result back.
 */
template <typename T>
std::vector<T> to_host(std::shared_ptr<const DpcppExecutor> exec,
                       const T* device_ptr, size_type n)
{
    std::vector<T> result(n);
    if (n > 0) {
        exec->get_host()->copy_from(exec, n, device_ptr, result.data());
    }
    return result;
}


template <typename T>
void to_device(std::shared_ptr<const DpcppExecutor> exec,
               const std::vector<T>& host, T* device_ptr)
{
    if (!host.empty()) {
        exec->copy_from(exec->get_host(), host.size(), host.data(),
                        device_ptr);
    }
}


/** Permutation that stably sorts the entries by (row, col). */
template <typename IndexType>
std::vector<size_type> row_major_permutation(const std::vector<IndexType>& rows,
                                             const std::vector<IndexType>& cols)
{
    std::vector<size_type> perm(rows.size());
    std::iota(perm.begin(), perm.end(), size_type{});
    std::stable_sort(perm.begin(), perm.end(), [&](auto a, auto b) {
        return rows[a] < rows[b] || (rows[a] == rows[b] && cols[a] < cols[b]);
    });
    return perm;
}


template <typename T>
std::vector<T> permute(const std::vector<T>& in,
                       const std::vector<size_type>& perm)
{
    std::vector<T> out(in.size());
    for (size_type i = 0; i < perm.size(); i++) {
        out[i] = in[perm[i]];
    }
    return out;
}


}  // namespace host_fallback
}  // namespace dpcpp
}  // namespace kernels
}  // namespace gko


#endif  // GKO_DPCPP_BASE_HOST_FALLBACK_HPP_
