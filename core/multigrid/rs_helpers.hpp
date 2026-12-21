// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_CORE_MULTIGRID_RS_HELPERS_HPP_
#define GKO_CORE_MULTIGRID_RS_HELPERS_HPP_


#include <algorithm>
#include <memory>

#include <ginkgo/core/base/array.hpp>
#include <ginkgo/core/base/executor.hpp>
#include <ginkgo/core/base/types.hpp>


namespace gko {
namespace multigrid {
namespace rs {


/**
 * Runs the first pass of the Ruge-Stueben C/F splitting on host-resident data.
 *
 * Row i strongly depends on column j if the entry (i, j) is strong. Isolated
 * points, without strong connections in either direction, become F-points
 * that interpolate from no point. The measure of a point starts as the number
 * of points that strongly depend on it. Then, until no point is undecided:
 * - the undecided point with the largest measure becomes a C-point c,
 * - the undecided points that strongly depend on c become F-points,
 * - each new F-point raises the measure of the undecided points it strongly
 *   depends on, since it needs one of them as a C-point to interpolate from,
 * - c lowers the measure of the undecided points it strongly depends on,
 *   since it no longer needs them.
 * So the measure of an undecided point is the number of undecided points
 * that strongly depend on it, plus twice the number of F-points that do, and
 * every F-point that is not isolated strongly depends on at least one C-point.
 * Points with measure zero are picked last, so they become C-points unless
 * they became F-points before. Among points with equal measure, the one whose
 * measure changed last is picked; before any change, the one with the
 * smallest row index.
 *
 * All the pointers must be accessible on the host.
 *
 * Ruge, J. W., & Stueben, K. (1987). Algebraic multigrid, Multigrid Methods
 * (Vol. 3, pp. 73–130). Society for Industrial and Applied Mathematics.
 *
 * @param host_exec  executor owning the host memory used for scratch space
 * @param num_rows  the number of rows of the system matrix
 * @param row_ptrs  the row pointers of the system matrix
 * @param col_idxs  the column indices of the system matrix
 * @param is_strong  the strength-of-connection mask, one entry per stored
 *                   element of the system matrix
 * @param lambda  overwritten with the final measure of each point
 * @param cf_marker  the resulting C/F marker, overwritten with 1 = C-point,
 *                   -1 = F-point
 */
template <typename IndexType>
void greedy_cf_splitting(std::shared_ptr<const Executor> host_exec,
                         size_type num_rows, const IndexType* row_ptrs,
                         const IndexType* col_idxs, const bool* is_strong,
                         IndexType* lambda, IndexType* cf_marker)
{
    constexpr IndexType invalid = -1;
    const auto n = static_cast<IndexType>(num_rows);

    std::fill_n(cf_marker, num_rows, IndexType{0});
    if (n == 0) {
        return;
    }

    // count the points that strongly depend on each point, which is its
    // initial measure, then list them (the transposed strength pattern)
    std::fill_n(lambda, num_rows, IndexType{0});
    for (IndexType nz = 0; nz < row_ptrs[n]; ++nz) {
        if (is_strong[nz]) {
            ++lambda[col_idxs[nz]];
        }
    }
    array<IndexType> dependent_ptrs_array(host_exec, num_rows + 1);
    array<IndexType> fill_positions(host_exec, num_rows);
    auto dependent_ptrs = dependent_ptrs_array.get_data();
    auto fill = fill_positions.get_data();
    dependent_ptrs[0] = 0;
    for (IndexType row = 0; row < n; ++row) {
        dependent_ptrs[row + 1] = dependent_ptrs[row] + lambda[row];
        fill[row] = dependent_ptrs[row];
    }
    array<IndexType> dependents_array(
        host_exec, static_cast<size_type>(dependent_ptrs[n]));
    auto dependents = dependents_array.get_data();
    for (IndexType row = 0; row < n; ++row) {
        for (auto nz = row_ptrs[row]; nz < row_ptrs[row + 1]; ++nz) {
            if (is_strong[nz]) {
                dependents[fill[col_idxs[nz]]++] = row;
            }
        }
    }

    // a measure only grows when a point depending on it becomes an F-point,
    // and each of these points does so at most once, so no measure exceeds
    // twice the largest initial measure. Each bucket holds the undecided
    // points with that measure, as a doubly linked list.
    const auto max_lambda = *std::max_element(lambda, lambda + n);
    array<IndexType> bucket_heads(host_exec,
                                  2 * static_cast<size_type>(max_lambda) + 1);
    array<IndexType> next_rows(host_exec, num_rows);
    array<IndexType> prev_rows(host_exec, num_rows);
    auto heads = bucket_heads.get_data();
    auto next = next_rows.get_data();
    auto prev = prev_rows.get_data();
    std::fill_n(heads, bucket_heads.get_size(), invalid);

    const auto link = [&](IndexType row) {
        const auto bucket = lambda[row];
        prev[row] = invalid;
        next[row] = heads[bucket];
        if (heads[bucket] != invalid) {
            prev[heads[bucket]] = row;
        }
        heads[bucket] = row;
    };
    const auto unlink = [&](IndexType row) {
        if (prev[row] != invalid) {
            next[prev[row]] = next[row];
        } else {
            heads[lambda[row]] = next[row];
        }
        if (next[row] != invalid) {
            prev[next[row]] = prev[row];
        }
    };

    // an isolated point has no strong connection in either direction: it
    // needs no C-point to interpolate from and no point needs it as one, so
    // it becomes an F-point with an empty row in P. The updates below only
    // follow strong connections, so they never reach it.
    const auto is_isolated = [&](IndexType row) {
        if (lambda[row] != 0) {
            return false;
        }
        for (auto nz = row_ptrs[row]; nz < row_ptrs[row + 1]; ++nz) {
            if (is_strong[nz]) {
                return false;
            }
        }
        return true;
    };
    // linking from the last row makes each bucket start with its smallest row
    for (auto row = n - 1; row >= 0; --row) {
        if (is_isolated(row)) {
            cf_marker[row] = -1;
        } else {
            link(row);
        }
    }

    auto top = max_lambda;
    while (true) {
        while (top >= 0 && heads[top] == invalid) {
            --top;
        }
        if (top < 0) {
            break;
        }
        const auto c_point = heads[top];
        unlink(c_point);
        cf_marker[c_point] = 1;

        for (auto dep = dependent_ptrs[c_point];
             dep < dependent_ptrs[c_point + 1]; ++dep) {
            const auto f_point = dependents[dep];
            if (cf_marker[f_point] != 0) {
                continue;
            }
            unlink(f_point);
            cf_marker[f_point] = -1;

            for (auto nz = row_ptrs[f_point]; nz < row_ptrs[f_point + 1];
                 ++nz) {
                const auto neighbor = col_idxs[nz];
                if (!is_strong[nz] || cf_marker[neighbor] != 0) {
                    continue;
                }
                unlink(neighbor);
                ++lambda[neighbor];
                link(neighbor);
                top = std::max(top, lambda[neighbor]);
            }
        }

        for (auto nz = row_ptrs[c_point]; nz < row_ptrs[c_point + 1]; ++nz) {
            const auto neighbor = col_idxs[nz];
            if (!is_strong[nz] || cf_marker[neighbor] != 0) {
                continue;
            }
            // c_point depended on neighbor and was undecided until now, so it
            // still counted towards its measure, which therefore stays >= 0
            unlink(neighbor);
            --lambda[neighbor];
            link(neighbor);
        }
    }
}


}  // namespace rs
}  // namespace multigrid
}  // namespace gko


#endif  // GKO_CORE_MULTIGRID_RS_HELPERS_HPP_
