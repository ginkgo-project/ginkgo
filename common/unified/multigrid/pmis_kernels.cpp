// SPDX-FileCopyrightText: 2025 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "core/multigrid/pmis_kernels.hpp"

#include <ginkgo/core/base/array.hpp>
#include <ginkgo/core/base/math.hpp>
#include <ginkgo/core/matrix/csr.hpp>
#include <ginkgo/core/matrix/sparsity_csr.hpp>

#include "common/unified/base/kernel_launch.hpp"
#include "common/unified/base/kernel_launch_reduction.hpp"
#include "core/base/array_access.hpp"
#include "core/components/prefix_sum_kernels.hpp"


namespace gko {
namespace kernels {
namespace GKO_DEVICE_NAMESPACE {
/**
 * @brief The Pmis namespace.
 *
 */
namespace pmis {


// the number of threads working on the same row
constexpr int width = 32;


template <typename ValueType, typename IndexType>
void compute_row_maxabs(std::shared_ptr<const DefaultExecutor> exec,
                        const matrix::Csr<ValueType, IndexType>* csr,
                        bool has_diagonal,
                        remove_complex<ValueType>* row_maxabs)
{
    run_kernel_row_reduction(
        exec,
        [] GKO_KERNEL(auto row, auto tid, auto has_diagonal, auto prev_maxabs,
                      auto row_ptrs, auto col_idxs, auto values) {
            // seeded from the previous value so a second call extends the
            // maximum. Reading the output is safe: run_kernel_row_reduction
            // writes it only in its final pass
            auto maxabs = prev_maxabs[row];
            for (auto idx = tid + row_ptrs[row]; idx < row_ptrs[row + 1];
                 idx += width) {
                if (has_diagonal && row == col_idxs[idx]) {
                    continue;
                }
                maxabs = gko::max(maxabs, abs(values[idx]));
            }
            return maxabs;
        },
        GKO_KERNEL_REDUCE_MAX(remove_complex<ValueType>), row_maxabs, 1,
        dim<2>{csr->get_size()[0], width}, has_diagonal, row_maxabs,
        csr->get_const_row_ptrs(), csr->get_const_col_idxs(),
        csr->get_const_values());
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_PMIS_COMPUTE_ROW_MAXABS_KERNEL);


// one thread per row, so the matrix is read once for all three scalars
template <typename ValueType, typename IndexType>
void compute_row_scales(std::shared_ptr<const DefaultExecutor> exec,
                        const matrix::Csr<ValueType, IndexType>* csr,
                        bool has_diagonal, remove_complex<ValueType>* neg_scale,
                        remove_complex<ValueType>* row_sum,
                        remove_complex<ValueType>* diag_real)
{
    run_kernel(
        exec,
        [] GKO_KERNEL(auto row, auto has_diagonal, auto row_ptrs, auto col_idxs,
                      auto values, auto neg_scale, auto row_sum,
                      auto diag_real) {
            auto sum = row_sum[row];
            auto diag = diag_real[row];
            auto max_neg = zero(diag);
            auto max_pos = zero(diag);
            for (auto idx = row_ptrs[row]; idx < row_ptrs[row + 1]; idx++) {
                const auto val = real(values[idx]);
                sum += val;
                if (has_diagonal && col_idxs[idx] == row) {
                    diag = val;
                    continue;
                }
                max_neg = gko::max(max_neg, -val);
                max_pos = gko::max(max_pos, val);
            }
            diag_real[row] = diag;
            neg_scale[row] =
                gko::max(neg_scale[row], diag < zero(diag) ? max_pos : max_neg);
            row_sum[row] = sum;
        },
        csr->get_size()[0], has_diagonal, csr->get_const_row_ptrs(),
        csr->get_const_col_idxs(), csr->get_const_values(), neg_scale, row_sum,
        diag_real);
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_PMIS_COMPUTE_ROW_SCALES_KERNEL);


template <typename ValueType, typename IndexType>
void compute_strong_dep_row(std::shared_ptr<const DefaultExecutor> exec,
                            const matrix::Csr<ValueType, IndexType>* csr,
                            bool has_diagonal,
                            const remove_complex<ValueType>* neg_scale,
                            const remove_complex<ValueType>* row_sum,
                            const remove_complex<ValueType>* diag_real,
                            remove_complex<ValueType> strength_threshold,
                            remove_complex<ValueType> max_row_sum,
                            IndexType* sparsity_rows)
{
    run_kernel_row_reduction(
        exec,
        [] GKO_KERNEL(auto row, auto tid, auto has_diagonal, auto neg_scale,
                      auto row_sum, auto diag_real, auto strength_threshold,
                      auto max_row_sum, auto row_ptrs, auto col_idxs,
                      auto values) {
            auto count = zero<IndexType>();
            // all `width` threads of a row see the same condition
            if (kernels::pmis::row_is_fully_summed(row_sum[row], diag_real[row],
                                                   max_row_sum)) {
                return count;
            }
            for (auto idx = tid + row_ptrs[row]; idx < row_ptrs[row + 1];
                 idx += width) {
                if (has_diagonal && row == col_idxs[idx]) {
                    continue;
                }
                if (kernels::pmis::is_strong_dep(values[idx], diag_real[row],
                                                 neg_scale[row],
                                                 strength_threshold)) {
                    count++;
                }
            }
            return count;
        },
        GKO_KERNEL_REDUCE_SUM(IndexType), sparsity_rows, 1,
        dim<2>{csr->get_size()[0], width}, has_diagonal, neg_scale, row_sum,
        diag_real, strength_threshold, max_row_sum, csr->get_const_row_ptrs(),
        csr->get_const_col_idxs(), csr->get_const_values());
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_PMIS_COMPUTE_STRONG_DEP_ROW_KERNEL);


template <typename ValueType, typename IndexType>
void compute_strong_dep(std::shared_ptr<const DefaultExecutor> exec,
                        const matrix::Csr<ValueType, IndexType>* csr,
                        bool has_diagonal,
                        const remove_complex<ValueType>* neg_scale,
                        const remove_complex<ValueType>* row_sum,
                        const remove_complex<ValueType>* diag_real,
                        remove_complex<ValueType> strength_threshold,
                        remove_complex<ValueType> max_row_sum,
                        matrix::SparsityCsr<ValueType, IndexType>* strong_dep)
{
    // we handle this by one thread per row. It might get improved if we use a
    // warp with popcount and prefix for a row.
    run_kernel(
        exec,
        [] GKO_KERNEL(auto row, auto has_diagonal, auto neg_scale, auto row_sum,
                      auto diag_real, auto strength_threshold, auto max_row_sum,
                      auto row_ptrs, auto col_idxs, auto values,
                      auto dep_row_ptrs, auto dep_col_idxs) {
            if (kernels::pmis::row_is_fully_summed(row_sum[row], diag_real[row],
                                                   max_row_sum)) {
                return;
            }
            auto d_idx = dep_row_ptrs[row];
            for (auto idx = row_ptrs[row]; idx < row_ptrs[row + 1]; idx++) {
                const auto col = col_idxs[idx];
                if (has_diagonal && row == col) {
                    continue;
                }
                if (kernels::pmis::is_strong_dep(values[idx], diag_real[row],
                                                 neg_scale[row],
                                                 strength_threshold)) {
                    dep_col_idxs[d_idx] = col;
                    d_idx++;
                }
            }
        },
        csr->get_size()[0], has_diagonal, neg_scale, row_sum, diag_real,
        strength_threshold, max_row_sum, csr->get_const_row_ptrs(),
        csr->get_const_col_idxs(), csr->get_const_values(),
        strong_dep->get_const_row_ptrs(), strong_dep->get_col_idxs());
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_PMIS_COMPUTE_STRONG_DEP_KERNEL);


template <typename ValueType, typename LocalIndexType, typename GlobalIndexType>
void initialize_weight_and_status(std::shared_ptr<const DefaultExecutor> exec,
                                  size_type num, const LocalIndexType* counts,
                                  const GlobalIndexType* global_idx,
                                  ValueType* weight, int* status)
{
    run_kernel(
        exec,
        [] GKO_KERNEL(auto row, auto counts, auto global_idx, auto weight,
                      auto status) {
            using type = device_type<ValueType>;
            const auto count = counts[row];
            status[row] = (count == zero(count) ? kernels::pmis::fine
                                                : kernels::pmis::unassigned);
            const auto draw = kernels::pmis::random_weight_from_index(
                static_cast<uint64>(global_idx[row]));
            // scaled by an exact power of two, see the reference kernel
            weight[row] =
                static_cast<type>(draw * 0.5f + static_cast<float>(count));
        },
        num, counts, global_idx, weight, status);
}

GKO_INSTANTIATE_FOR_EACH_NON_COMPLEX_VALUE_AND_LOCAL_GLOBAL_INDEX_TYPE(
    GKO_DECLARE_PMIS_INITIALIZE_WEIGHT_AND_STATUS_KERNEL);


template <typename ValueType, typename LocalIndexType, typename GlobalIndexType>
void classify_select(
    std::shared_ptr<const DefaultExecutor> exec,
    const remove_complex<ValueType>* weight, const GlobalIndexType* global_idx,
    LocalIndexType col_offset,
    const matrix::SparsityCsr<ValueType, LocalIndexType>* strong_dep,
    const int* status, int* new_status)
{
    static_assert(kernels::pmis::unassigned < kernels::pmis::coarse,
                  "we use min reduction to mark local maximum as coarse");
    // seeded from new_status so a second call can only downgrade; see
    // compute_row_maxabs for why reading the reduction output is safe
    run_kernel_row_reduction(
        exec,
        [] GKO_KERNEL(auto row, auto tid, auto col_offset, auto status,
                      auto new_status, auto weight, auto global_idx,
                      auto row_ptrs, auto col_idxs) {
            if (status[row] != kernels::pmis::unassigned ||
                new_status[row] != kernels::pmis::coarse) {
                return new_status[row];
            }
            for (auto idx = tid + row_ptrs[row]; idx < row_ptrs[row + 1];
                 idx += width) {
                const auto col = col_offset + col_idxs[idx];
                if (status[col] == kernels::pmis::unassigned &&
                    device_std::tie(weight[col], global_idx[col]) >
                        device_std::tie(weight[row], global_idx[row])) {
                    return kernels::pmis::unassigned;
                }
            }
            return kernels::pmis::coarse;
        },
        [] GKO_KERNEL(auto a, auto b) { return a < b ? a : b; } /* minimum */,
        [] GKO_KERNEL(auto a) { return a; }, kernels::pmis::coarse, new_status,
        1, dim<2>{strong_dep->get_size()[0], width}, col_offset, status,
        new_status, weight, global_idx, strong_dep->get_const_row_ptrs(),
        strong_dep->get_const_col_idxs());
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_LOCAL_GLOBAL_INDEX_TYPE(
    GKO_DECLARE_PMIS_CLASSIFY_SELECT_KERNEL);


template <typename ValueType, typename IndexType>
void classify_mark_fine(
    std::shared_ptr<const DefaultExecutor> exec, IndexType col_offset,
    const matrix::SparsityCsr<ValueType, IndexType>* strong_dep,
    int* new_status)
{
    // TODO: using warp vote function if implement in native way.
    static_assert(kernels::pmis::fine > kernels::pmis::unassigned,
                  "we use max reduction to mark new fine by any strong coarse");
    run_kernel_row_reduction(
        exec,
        [] GKO_KERNEL(auto row, auto tid, auto col_offset, auto new_status,
                      auto row_ptrs, auto col_idxs) {
            if (new_status[row] != kernels::pmis::unassigned) {
                return new_status[row];
            }
            for (auto idx = tid + row_ptrs[row]; idx < row_ptrs[row + 1];
                 idx += width) {
                // we will only update new_status from -1 to 0 or keep -1, so
                // grabbing this value is fine no matter if it is updated or
                // not.
                if (new_status[col_offset + col_idxs[idx]] ==
                    kernels::pmis::coarse) {
                    return kernels::pmis::fine;
                }
            }
            return kernels::pmis::unassigned;
        },
        [] GKO_KERNEL(auto a, auto b) { return a > b ? a : b; } /* maximum */,
        [] GKO_KERNEL(auto a) { return a; }, kernels::pmis::unassigned,
        new_status, 1, dim<2>{strong_dep->get_size()[0], width}, col_offset,
        new_status, strong_dep->get_const_row_ptrs(),
        strong_dep->get_const_col_idxs());
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_PMIS_CLASSIFY_MARK_FINE_KERNEL);


void classify_seed(std::shared_ptr<const DefaultExecutor> exec, size_type num,
                   const int* status, int* new_status)
{
    run_kernel(
        exec,
        [] GKO_KERNEL(auto row, auto status, auto new_status) {
            new_status[row] = (status[row] == kernels::pmis::unassigned)
                                  ? kernels::pmis::coarse
                                  : status[row];
        },
        num, status, new_status);
}


void count_unassigned(std::shared_ptr<const DefaultExecutor> exec,
                      size_type num, const int* status,
                      size_type* num_unassigned)
{
    array<size_type> d_result(exec, 1);
    run_kernel_reduction(
        exec,
        [] GKO_KERNEL(auto i, auto status) {
            return static_cast<size_type>(status[i] ==
                                          kernels::pmis::unassigned);
        },
        GKO_KERNEL_REDUCE_SUM(size_type), d_result.get_data(), num, status);
    *num_unassigned = get_element(d_result, 0);
}


template <typename ValueType, typename IndexType>
void direct_interpolation_row_count(
    std::shared_ptr<const DefaultExecutor> exec, IndexType col_offset,
    const matrix::SparsityCsr<ValueType, IndexType>* strong_dep,
    const int* status, IndexType* prolong_row_count)
{
    // seeded from prolong_row_count so a second call adds to the first
    run_kernel_row_reduction(
        exec,
        [] GKO_KERNEL(auto row, auto tid, auto col_offset, auto prev_count,
                      auto status, auto row_ptrs, auto col_idxs) {
            // the caller seeds the coarse row's identity entry
            auto count = tid == 0 ? prev_count[row] : zero<IndexType>();
            if (status[row] == kernels::pmis::coarse) {
                return count;
            }
            for (auto idx = tid + row_ptrs[row]; idx < row_ptrs[row + 1];
                 idx += width) {
                if (status[col_offset + col_idxs[idx]] ==
                    kernels::pmis::coarse) {
                    count++;
                }
            }
            return count;
        },
        GKO_KERNEL_REDUCE_SUM(IndexType), prolong_row_count, 1,
        dim<2>{strong_dep->get_size()[0], width}, col_offset, prolong_row_count,
        status, strong_dep->get_const_row_ptrs(),
        strong_dep->get_const_col_idxs());
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_DIRECT_INTERPOLATION_ROW_COUNT);


template <typename LocalIndexType, typename GlobalIndexType>
void coarse_global_index(std::shared_ptr<const DefaultExecutor> exec,
                         size_type num, GlobalIndexType offset,
                         const int* status, const LocalIndexType* coarse_map,
                         GlobalIndexType* coarse_global)
{
    run_kernel(
        exec,
        [] GKO_KERNEL(auto i, auto offset, auto status, auto coarse_map,
                      auto coarse_global) {
            using global_index_type = decltype(offset);
            coarse_global[i] =
                status[i] == kernels::pmis::coarse
                    ? offset + static_cast<global_index_type>(coarse_map[i])
                    : invalid_index<global_index_type>();
        },
        num, offset, status, coarse_map, coarse_global);
}

GKO_INSTANTIATE_FOR_EACH_LOCAL_GLOBAL_INDEX_TYPE(
    GKO_DECLARE_PMIS_COARSE_GLOBAL_INDEX);


// run_kernel maps its arguments to device types, but does not map the
// members of a struct
template <typename ValueType, typename IndexType>
kernels::pmis::interpolation_workspace<device_type<ValueType>, IndexType>
as_device_workspace(
    kernels::pmis::interpolation_workspace<ValueType, IndexType> ws)
{
    return {as_device_type(ws.neg),
            as_device_type(ws.neg_divisor),
            as_device_type(ws.pos),
            as_device_type(ws.diag),
            ws.enable,
            ws.cursor};
}


template <typename ValueType, typename IndexType>
void direct_interpolation_accumulate(
    std::shared_ptr<const DefaultExecutor> exec,
    const matrix::Csr<ValueType, IndexType>* csr, bool has_diagonal,
    IndexType col_offset, const remove_complex<ValueType>* neg_scale,
    const remove_complex<ValueType>* row_sum,
    const remove_complex<ValueType>* diag_real,
    const remove_complex<ValueType> strength_threshold,
    const remove_complex<ValueType> max_row_sum, const int* status,
    kernels::pmis::interpolation_workspace<ValueType, IndexType> ws)
{
    run_kernel(
        exec,
        [] GKO_KERNEL(auto row, auto has_diagonal, auto col_offset,
                      auto neg_scale, auto row_sum, auto diag_real,
                      auto strength_threshold, auto max_row_sum, auto status,
                      auto row_ptrs, auto col_idxs, auto values, auto ws) {
            if (status[row] == kernels::pmis::coarse) {
                return;
            }
            // no interpolation entry, but the emit pass still reads the sums
            if (kernels::pmis::row_is_fully_summed(row_sum[row], diag_real[row],
                                                   max_row_sum)) {
                return;
            }
            for (auto idx = row_ptrs[row]; idx < row_ptrs[row + 1]; idx++) {
                const auto val = values[idx];
                const auto col = col_idxs[idx];
                if (has_diagonal && col == row) {
                    ws.diag[row] = val;
                    continue;
                }
                if (!kernels::pmis::opposes_diagonal(val, diag_real[row])) {
                    ws.pos[row] += val;
                    continue;
                }
                ws.neg[row] += val;
                if (status[col_offset + col] == kernels::pmis::coarse &&
                    kernels::pmis::is_strong_dep(val, diag_real[row],
                                                 neg_scale[row],
                                                 strength_threshold)) {
                    ws.neg_divisor[row] += val;
                    ws.enable[row] = 1;
                }
            }
        },
        csr->get_size()[0], has_diagonal, col_offset, neg_scale, row_sum,
        diag_real, strength_threshold, max_row_sum, status,
        csr->get_const_row_ptrs(), csr->get_const_col_idxs(),
        csr->get_const_values(), as_device_workspace(ws));
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_DIRECT_INTERPOLATION_ACCUMULATE);


template <typename ValueType, typename IndexType>
void direct_interpolation_emit(
    std::shared_ptr<const DefaultExecutor> exec,
    const matrix::Csr<ValueType, IndexType>* csr, bool has_diagonal,
    IndexType col_offset, const remove_complex<ValueType>* neg_scale,
    const remove_complex<ValueType>* row_sum,
    const remove_complex<ValueType>* diag_real,
    const remove_complex<ValueType> strength_threshold,
    const remove_complex<ValueType> max_row_sum, const int* status,
    kernels::pmis::interpolation_workspace<ValueType, IndexType> ws,
    IndexType* prolong_col_idxs, ValueType* prolong_values)
{
    run_kernel(
        exec,
        [] GKO_KERNEL(auto row, auto has_diagonal, auto col_offset,
                      auto neg_scale, auto row_sum, auto diag_real,
                      auto strength_threshold, auto max_row_sum, auto status,
                      auto row_ptrs, auto col_idxs, auto values, auto ws,
                      auto prolong_col_idxs, auto prolong_values) {
            if (status[row] == kernels::pmis::coarse) {
                return;
            }
            if (kernels::pmis::row_is_fully_summed(row_sum[row], diag_real[row],
                                                   max_row_sum)) {
                return;
            }
            if (!ws.enable[row]) {
                return;
            }
            for (auto idx = row_ptrs[row]; idx < row_ptrs[row + 1]; idx++) {
                const auto val = values[idx];
                const auto col = col_idxs[idx];
                if ((has_diagonal && col == row) ||
                    !kernels::pmis::is_strong_dep(val, diag_real[row],
                                                  neg_scale[row],
                                                  strength_threshold) ||
                    status[col_offset + col] != kernels::pmis::coarse) {
                    continue;
                }
                prolong_col_idxs[ws.cursor[row]] = col_offset + col;
                prolong_values[ws.cursor[row]] = kernels::pmis::direct_weight(
                    val, ws.neg[row], ws.neg_divisor[row], ws.pos[row],
                    ws.diag[row]);
                ws.cursor[row]++;
            }
        },
        csr->get_size()[0], has_diagonal, col_offset, neg_scale, row_sum,
        diag_real, strength_threshold, max_row_sum, status,
        csr->get_const_row_ptrs(), csr->get_const_col_idxs(),
        csr->get_const_values(), as_device_workspace(ws), prolong_col_idxs,
        prolong_values);
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_DIRECT_INTERPOLATION_EMIT);


template <typename ValueType, typename IndexType>
void direct_interpolation_fill_coarse_rows(
    std::shared_ptr<const DefaultExecutor> exec, size_type num_rows,
    const int* status, const IndexType* prolong_row_ptrs,
    IndexType* prolong_col_idxs, ValueType* prolong_values)
{
    run_kernel(
        exec,
        [] GKO_KERNEL(auto row, auto status, auto prolong_row_ptrs,
                      auto prolong_col_idxs, auto prolong_values) {
            if (status[row] == kernels::pmis::coarse) {
                const auto idx = prolong_row_ptrs[row];
                prolong_col_idxs[idx] = row;
                prolong_values[idx] = one<device_type<ValueType>>();
            }
        },
        num_rows, status, prolong_row_ptrs, prolong_col_idxs, prolong_values);
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_DIRECT_INTERPOLATION_FILL_COARSE_ROWS);


// random access a_{row, col} by binary search
template <typename IndexType, typename ValueType>
GKO_ATTRIBUTES GKO_INLINE ValueType lookup_value(const IndexType* row_ptrs,
                                                 const IndexType* col_idxs,
                                                 const ValueType* values,
                                                 IndexType row, IndexType col)
{
    auto begin = row_ptrs[row];
    auto end = row_ptrs[row + 1];
    while (begin < end) {
        const auto mid = begin + (end - begin) / 2;
        if (col_idxs[mid] < col) {
            begin = mid + 1;
        } else {
            end = mid;
        }
    }
    return (begin < row_ptrs[row + 1] && col_idxs[begin] == col)
               ? values[begin]
               : zero<ValueType>();
}


// Classical interpolation, one thread per row; see the reference kernel
template <typename ValueType, typename IndexType>
void classical_interpolation_row_count(
    std::shared_ptr<const DefaultExecutor> exec,
    const matrix::Csr<ValueType, IndexType>* csr,
    const remove_complex<ValueType>* neg_scale,
    const remove_complex<ValueType>* row_sum,
    const remove_complex<ValueType>* diag_real,
    const remove_complex<ValueType> strength_threshold,
    const remove_complex<ValueType> max_row_sum, const int* status,
    IndexType* prolong_row_count)
{
    run_kernel(
        exec,
        [] GKO_KERNEL(auto row, auto neg_scale, auto row_sum, auto diag_real,
                      auto strength_threshold, auto max_row_sum, auto status,
                      auto row_ptrs, auto col_idxs, auto values,
                      auto prolong_row_count) {
            if (status[row] == kernels::pmis::coarse) {
                prolong_row_count[row] = one<IndexType>();
                return;
            }
            auto count = zero<IndexType>();
            if (!kernels::pmis::row_is_fully_summed(
                    row_sum[row], diag_real[row], max_row_sum)) {
                for (auto idx = row_ptrs[row]; idx < row_ptrs[row + 1]; idx++) {
                    const auto col = col_idxs[idx];
                    if (col == row) {
                        continue;
                    }
                    if (kernels::pmis::is_strong_dep(
                            values[idx], diag_real[row], neg_scale[row],
                            strength_threshold) &&
                        status[col] == kernels::pmis::coarse) {
                        count++;
                    }
                }
            }
            prolong_row_count[row] = count;
        },
        csr->get_size()[0], neg_scale, row_sum, diag_real, strength_threshold,
        max_row_sum, status, csr->get_const_row_ptrs(),
        csr->get_const_col_idxs(), csr->get_const_values(), prolong_row_count);
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_CLASSICAL_INTERPOLATION_ROW_COUNT);


template <typename ValueType, typename IndexType>
void classical_interpolation_fill(
    std::shared_ptr<const DefaultExecutor> exec,
    const matrix::Csr<ValueType, IndexType>* csr,
    const remove_complex<ValueType>* row_maxabs,
    const remove_complex<ValueType>* neg_scale,
    const remove_complex<ValueType>* row_sum,
    const remove_complex<ValueType>* diag_real,
    const remove_complex<ValueType> strength_threshold,
    const remove_complex<ValueType> max_row_sum, const int* status,
    const IndexType* coarse_map, const IndexType* prolong_row_ptrs,
    IndexType* prolong_col_idxs, ValueType* prolong_values)
{
    // built host-side: not device-constructible for gko::half
    const remove_complex<ValueType> stability_factor{0.1};
    const remove_complex<ValueType> absolute_gate_factor{1e-3};
    run_kernel(
        exec,
        [] GKO_KERNEL(auto row, auto row_maxabs, auto neg_scale, auto row_sum,
                      auto diag_real, auto strength_threshold, auto max_row_sum,
                      auto stability_factor, auto absolute_gate_factor,
                      auto status, auto coarse_map, auto row_ptrs,
                      auto col_idxs, auto values, auto prolong_row_ptrs,
                      auto prolong_col_idxs, auto prolong_values) {
            using value_type = device_type<ValueType>;
            using index_type = device_type<IndexType>;
            const auto out_begin = prolong_row_ptrs[row];
            const auto out_end = prolong_row_ptrs[row + 1];
            if (status[row] == kernels::pmis::coarse) {
                prolong_col_idxs[out_begin] = coarse_map[row];
                prolong_values[out_begin] = one<value_type>();
                return;
            }
            const auto max_abs = row_maxabs[row];
            if (kernels::pmis::row_is_fully_summed(row_sum[row], diag_real[row],
                                                   max_row_sum)) {
                return;
            }

            const auto row_idx = static_cast<index_type>(row);
            const auto diag =
                lookup_value(row_ptrs, col_idxs, values, row_idx, row_idx);

            // pass 1: each strong C-neighbour starts its slot with a_ij
            auto weak_sum = zero<value_type>();
            auto out_idx = out_begin;
            for (auto idx = row_ptrs[row]; idx < row_ptrs[row + 1]; idx++) {
                const auto col = col_idxs[idx];
                const auto val = values[idx];
                if (col == row) {
                    continue;
                }
                if (kernels::pmis::is_strong_dep(val, diag_real[row],
                                                 neg_scale[row],
                                                 strength_threshold)) {
                    if (status[col] == kernels::pmis::coarse) {
                        prolong_col_idxs[out_idx] = col;
                        prolong_values[out_idx] = val;
                        out_idx++;
                    }
                } else {
                    weak_sum += val;
                }
            }
            auto denominator = diag + weak_sum;

            // pass 2: distribute each strong F-neighbour's coupling
            for (auto idx = row_ptrs[row]; idx < row_ptrs[row + 1]; idx++) {
                const auto col = col_idxs[idx];
                const auto val = values[idx];
                if (col == row ||
                    !kernels::pmis::is_strong_dep(val, diag_real[row],
                                                  neg_scale[row],
                                                  strength_threshold) ||
                    status[col] == kernels::pmis::coarse) {
                    continue;
                }
                const auto k = col;
                const auto a_ik = val;
                auto s_k = zero<value_type>();
                for (auto o = out_begin; o < out_end; o++) {
                    const auto a_km = lookup_value(row_ptrs, col_idxs, values,
                                                   k, prolong_col_idxs[o]);
                    if (!kernels::pmis::opposes_diagonal(a_km, diag_real[k])) {
                        continue;  // wrong-signed a_km, excluded from s_k
                    }
                    s_k += a_km;
                }
                // nowhere to distribute a_ik: lump it and treat k as weak
                if (s_k == zero(s_k)) {
                    denominator += a_ik;
                    continue;
                }
                for (auto o = out_begin; o < out_end; o++) {
                    const auto a_km = lookup_value(row_ptrs, col_idxs, values,
                                                   k, prolong_col_idxs[o]);
                    if (!kernels::pmis::opposes_diagonal(a_km, diag_real[k])) {
                        continue;
                    }
                    prolong_values[o] += a_ik * a_km / s_k;
                }
            }

            // the denominator has to keep diag's sign and a tenth of its
            // magnitude
            const auto stable =
                ((real(denominator) >= zero(real(denominator))) ==
                 (real(diag) >= zero(real(diag)))) &&
                abs(denominator) >= stability_factor * abs(diag);
            // otherwise fall back to direct interpolation
            auto neg = zero<value_type>();
            auto neg_divisor = zero<value_type>();
            auto pos = zero<value_type>();
            if (!stable) {
                for (auto idx = row_ptrs[row]; idx < row_ptrs[row + 1]; idx++) {
                    const auto col = col_idxs[idx];
                    if (col == row) {
                        continue;
                    }
                    const auto val = values[idx];
                    if (!kernels::pmis::opposes_diagonal(val, diag_real[row])) {
                        pos += val;
                        continue;
                    }
                    neg += val;
                    if (status[col] == kernels::pmis::coarse &&
                        kernels::pmis::is_strong_dep(val, diag_real[row],
                                                     neg_scale[row],
                                                     strength_threshold)) {
                        neg_divisor += val;
                    }
                }
            }
            const auto final_denominator = stable ? denominator : diag + pos;

            // absolute gate: the relative check can pass with a tiny divisor
            const auto too_small =
                abs(final_denominator) < absolute_gate_factor * max_abs;
            for (auto o = out_begin; o < out_end; o++) {
                const auto j = prolong_col_idxs[o];
                prolong_col_idxs[o] = coarse_map[j];
                if (too_small) {
                    prolong_values[o] = zero<value_type>();
                } else if (stable) {
                    prolong_values[o] = -prolong_values[o] / final_denominator;
                } else {
                    prolong_values[o] = kernels::pmis::direct_weight(
                        lookup_value(row_ptrs, col_idxs, values, row_idx, j),
                        neg, neg_divisor, pos, diag);
                }
            }
        },
        csr->get_size()[0], row_maxabs, neg_scale, row_sum, diag_real,
        strength_threshold, max_row_sum, stability_factor, absolute_gate_factor,
        status, coarse_map, csr->get_const_row_ptrs(),
        csr->get_const_col_idxs(), csr->get_const_values(), prolong_row_ptrs,
        prolong_col_idxs, prolong_values);
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_CLASSICAL_INTERPOLATION_FILL);


// Extended+i interpolation, one thread per row; see the reference kernel.
// The row's output range holds the sorted Chat_i as scratch.


// smallest member of Chat_row greater than `prev`, or -1
template <typename IndexType, typename ValueType, typename RealType>
GKO_ATTRIBUTES GKO_INLINE IndexType ext_i_next_extended_c(
    const IndexType* row_ptrs, const IndexType* col_idxs,
    const ValueType* values, const RealType* neg_scale, const RealType* row_sum,
    const RealType* diag_real, RealType strength_threshold,
    RealType max_row_sum, const int* status, IndexType row, IndexType prev)
{
    auto best = -one<IndexType>();
    if (kernels::pmis::row_is_fully_summed(row_sum[row], diag_real[row],
                                           max_row_sum)) {
        return best;
    }
    for (auto idx = row_ptrs[row]; idx < row_ptrs[row + 1]; idx++) {
        const auto col = col_idxs[idx];
        if (col == row ||
            !kernels::pmis::is_strong_dep(values[idx], diag_real[row],
                                          neg_scale[row], strength_threshold)) {
            continue;
        }
        if (status[col] == kernels::pmis::coarse) {
            if (col > prev && (best < zero<IndexType>() || col < best)) {
                best = col;
            }
            continue;
        }
        const auto k = col;
        if (kernels::pmis::row_is_fully_summed(row_sum[k], diag_real[k],
                                               max_row_sum)) {
            continue;
        }
        for (auto idx2 = row_ptrs[k]; idx2 < row_ptrs[k + 1]; idx2++) {
            const auto col2 = col_idxs[idx2];
            if (col2 == k || status[col2] != kernels::pmis::coarse ||
                !kernels::pmis::is_strong_dep(values[idx2], diag_real[k],
                                              neg_scale[k],
                                              strength_threshold)) {
                continue;
            }
            if (col2 > prev && (best < zero<IndexType>() || col2 < best)) {
                best = col2;
            }
        }
    }
    return best;
}


// position of `node` in cols[begin, end), or -1
template <typename IndexType>
GKO_ATTRIBUTES GKO_INLINE IndexType ext_i_slot_of(const IndexType* cols,
                                                  IndexType begin,
                                                  IndexType end, IndexType node)
{
    auto lo = begin;
    auto hi = end;
    while (lo < hi) {
        const auto mid = lo + (hi - lo) / 2;
        if (cols[mid] < node) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return (lo < end && cols[lo] == node) ? lo : -one<IndexType>();
}


template <typename ValueType, typename IndexType>
void ext_i_interpolation_row_count(
    std::shared_ptr<const DefaultExecutor> exec,
    const matrix::Csr<ValueType, IndexType>* csr, size_type num_rows,
    const remove_complex<ValueType>* neg_scale,
    const remove_complex<ValueType>* row_sum,
    const remove_complex<ValueType>* diag_real,
    const remove_complex<ValueType> strength_threshold,
    const remove_complex<ValueType> max_row_sum, const int* status,
    IndexType* prolong_row_count)
{
    run_kernel(
        exec,
        [] GKO_KERNEL(auto row, auto neg_scale, auto row_sum, auto diag_real,
                      auto strength_threshold, auto max_row_sum, auto status,
                      auto row_ptrs, auto col_idxs, auto values,
                      auto prolong_row_count) {
            using index_type = device_type<IndexType>;
            if (status[row] == kernels::pmis::coarse) {
                prolong_row_count[row] = one<index_type>();
                return;
            }
            const auto row_idx = static_cast<index_type>(row);
            auto count = zero<index_type>();
            auto prev = -one<index_type>();
            while (true) {
                const auto next = ext_i_next_extended_c(
                    row_ptrs, col_idxs, values, neg_scale, row_sum, diag_real,
                    strength_threshold, max_row_sum, status, row_idx, prev);
                if (next < zero<index_type>()) {
                    break;
                }
                count++;
                prev = next;
            }
            prolong_row_count[row] = count;
        },
        num_rows, neg_scale, row_sum, diag_real, strength_threshold,
        max_row_sum, status, csr->get_const_row_ptrs(),
        csr->get_const_col_idxs(), csr->get_const_values(), prolong_row_count);
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_EXT_I_INTERPOLATION_ROW_COUNT);


template <typename ValueType, typename IndexType>
void ext_i_interpolation_fill(
    std::shared_ptr<const DefaultExecutor> exec,
    const matrix::Csr<ValueType, IndexType>* csr, size_type num_rows,
    const remove_complex<ValueType>* row_maxabs,
    const remove_complex<ValueType>* neg_scale,
    const remove_complex<ValueType>* row_sum,
    const remove_complex<ValueType>* diag_real,
    const remove_complex<ValueType> strength_threshold,
    const remove_complex<ValueType> max_row_sum, const int* status,
    const IndexType* coarse_map, const IndexType* prolong_row_ptrs,
    IndexType* prolong_col_idxs, ValueType* prolong_values)
{
    // built host-side: not device-constructible for gko::half
    const remove_complex<ValueType> stability_factor{0.1};
    const remove_complex<ValueType> absolute_gate_factor{1e-3};
    run_kernel(
        exec,
        [] GKO_KERNEL(auto row, auto row_maxabs, auto neg_scale, auto row_sum,
                      auto diag_real, auto strength_threshold, auto max_row_sum,
                      auto stability_factor, auto absolute_gate_factor,
                      auto status, auto coarse_map, auto row_ptrs,
                      auto col_idxs, auto values, auto prolong_row_ptrs,
                      auto prolong_col_idxs, auto prolong_values) {
            using value_type = device_type<ValueType>;
            using index_type = device_type<IndexType>;
            const auto out_begin = prolong_row_ptrs[row];
            const auto out_end = prolong_row_ptrs[row + 1];
            if (status[row] == kernels::pmis::coarse) {
                prolong_col_idxs[out_begin] = coarse_map[row];
                prolong_values[out_begin] = one<value_type>();
                return;
            }
            if (out_begin >= out_end) {
                return;
            }
            const auto i = static_cast<index_type>(row);

            // rebuild Chat_i, ascending, in the row's output range
            {
                auto prev = -one<index_type>();
                for (auto o = out_begin; o < out_end; o++) {
                    prev = ext_i_next_extended_c(row_ptrs, col_idxs, values,
                                                 neg_scale, row_sum, diag_real,
                                                 strength_threshold,
                                                 max_row_sum, status, i, prev);
                    prolong_col_idxs[o] = prev;
                    prolong_values[o] = zero<value_type>();
                }
            }

            // the diagonal need not be the row's first entry
            const auto diag = lookup_value(row_ptrs, col_idxs, values, i, i);
            auto d = diag;

            for (auto idx = row_ptrs[i]; idx < row_ptrs[i + 1]; idx++) {
                const auto j = col_idxs[idx];
                const auto a_ij = values[idx];
                if (j == i) {
                    continue;
                }
                const auto slot =
                    ext_i_slot_of(prolong_col_idxs, out_begin, out_end, j);
                if (slot >= zero<index_type>()) {
                    prolong_values[slot] += a_ij;
                    continue;
                }
                const bool is_strong_f_neighbour =
                    status[j] != kernels::pmis::coarse &&
                    kernels::pmis::is_strong_dep(
                        a_ij, diag_real[i], neg_scale[i], strength_threshold);
                if (!is_strong_f_neighbour) {
                    // weak, or a C-point outside Chat_i: lump onto the diagonal
                    d += a_ij;
                    continue;
                }
                const auto k = j;
                const auto a_ik = a_ij;
                // sign of a_kk, not a_ii
                const auto sgn_k = diag_real[k] < zero(diag_real[k])
                                       ? -one(diag_real[k])
                                       : one(diag_real[k]);
                auto admissible = [&](index_type m, value_type a_km) {
                    return m != k &&
                           (m == i ||
                            ext_i_slot_of(prolong_col_idxs, out_begin, out_end,
                                          m) >= zero<index_type>()) &&
                           sgn_k * real(a_km) < zero(real(a_km));
                };
                auto sigma_k = zero<value_type>();
                for (auto idx2 = row_ptrs[k]; idx2 < row_ptrs[k + 1]; idx2++) {
                    if (admissible(col_idxs[idx2], values[idx2])) {
                        sigma_k += values[idx2];
                    }
                }
                if (sigma_k == zero(sigma_k)) {
                    // nowhere to distribute a_ik: treat k as weak
                    d += a_ik;
                    continue;
                }
                const auto tau_k = a_ik / sigma_k;
                for (auto idx2 = row_ptrs[k]; idx2 < row_ptrs[k + 1]; idx2++) {
                    const auto m = col_idxs[idx2];
                    const auto a_km = values[idx2];
                    if (!admissible(m, a_km)) {
                        continue;
                    }
                    if (m == i) {
                        // the "+i" term
                        d += tau_k * a_km;
                    } else {
                        prolong_values[ext_i_slot_of(prolong_col_idxs,
                                                     out_begin, out_end, m)] +=
                            tau_k * a_km;
                    }
                }
            }

            // the denominator has to keep diag's sign and a tenth of its
            // magnitude
            const auto stable = ((real(d) >= zero(real(d))) ==
                                 (real(diag) >= zero(real(diag)))) &&
                                abs(d) >= stability_factor * abs(diag);
            // otherwise fall back to direct interpolation
            auto neg = zero<value_type>();
            auto neg_divisor = zero<value_type>();
            auto pos = zero<value_type>();
            if (!stable) {
                for (auto idx = row_ptrs[i]; idx < row_ptrs[i + 1]; idx++) {
                    const auto col = col_idxs[idx];
                    const auto val = values[idx];
                    if (col == i) {
                        continue;
                    }
                    if (!kernels::pmis::opposes_diagonal(val, diag_real[i])) {
                        pos += val;
                        continue;
                    }
                    neg += val;
                    if (status[col] == kernels::pmis::coarse &&
                        kernels::pmis::is_strong_dep(val, diag_real[i],
                                                     neg_scale[i],
                                                     strength_threshold)) {
                        neg_divisor += val;
                    }
                }
                for (auto o = out_begin; o < out_end; o++) {
                    prolong_values[o] = zero<value_type>();
                }
                for (auto idx = row_ptrs[i]; idx < row_ptrs[i + 1]; idx++) {
                    const auto col = col_idxs[idx];
                    const auto val = values[idx];
                    if (col != i && status[col] == kernels::pmis::coarse &&
                        kernels::pmis::is_strong_dep(val, diag_real[i],
                                                     neg_scale[i],
                                                     strength_threshold)) {
                        prolong_values[ext_i_slot_of(prolong_col_idxs,
                                                     out_begin, out_end, col)] =
                            kernels::pmis::direct_weight(val, neg, neg_divisor,
                                                         pos, diag);
                    }
                }
            }
            const auto final_denominator = stable ? d : diag + pos;

            // d can cancel, so the gate is relative to row_maxabs
            const auto usable = abs(final_denominator) >=
                                absolute_gate_factor * row_maxabs[row];
            for (auto o = out_begin; o < out_end; o++) {
                prolong_col_idxs[o] = coarse_map[prolong_col_idxs[o]];
                if (!usable) {
                    prolong_values[o] = zero<value_type>();
                } else if (stable) {
                    prolong_values[o] = -prolong_values[o] / d;
                }
            }
        },
        num_rows, row_maxabs, neg_scale, row_sum, diag_real, strength_threshold,
        max_row_sum, stability_factor, absolute_gate_factor, status, coarse_map,
        csr->get_const_row_ptrs(), csr->get_const_col_idxs(),
        csr->get_const_values(), prolong_row_ptrs, prolong_col_idxs,
        prolong_values);
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_EXT_I_INTERPOLATION_FILL);


// a plain function, so it is found inside a GKO_KERNEL lambda
GKO_ATTRIBUTES GKO_INLINE size_type truncated_row_nnz(size_type row_nnz,
                                                      size_type p_max_elmts)
{
    return row_nnz < p_max_elmts ? row_nnz : p_max_elmts;
}


template <typename IndexType>
void truncate_interpolation_row_count(
    std::shared_ptr<const DefaultExecutor> exec, size_type num_rows,
    size_type p_max_elmts, const IndexType* in_row_ptrs,
    IndexType* out_row_ptrs)
{
    run_kernel(
        exec,
        [] GKO_KERNEL(auto row, auto p_max_elmts, auto in_row_ptrs,
                      auto out_row_ptrs) {
            using index_type = device_type<IndexType>;
            const auto row_nnz =
                static_cast<size_type>(in_row_ptrs[row + 1] - in_row_ptrs[row]);
            out_row_ptrs[row] = static_cast<index_type>(
                truncated_row_nnz(row_nnz, p_max_elmts));
        },
        num_rows, p_max_elmts, in_row_ptrs, out_row_ptrs);
}

GKO_INSTANTIATE_FOR_EACH_INDEX_TYPE(
    GKO_DECLARE_TRUNCATE_INTERPOLATION_ROW_COUNT);


template <typename ValueType, typename IndexType, typename ColIndexType>
void truncate_interpolation_fill(std::shared_ptr<const DefaultExecutor> exec,
                                 size_type num_rows, size_type p_max_elmts,
                                 const IndexType* in_row_ptrs,
                                 const ColIndexType* in_col_idxs,
                                 const ValueType* in_values,
                                 const IndexType* out_row_ptrs,
                                 ColIndexType* out_col_idxs,
                                 ValueType* out_values)
{
    run_kernel(
        exec,
        [] GKO_KERNEL(auto row, auto p_max_elmts, auto in_row_ptrs,
                      auto in_col_idxs, auto in_values, auto out_row_ptrs,
                      auto out_col_idxs, auto out_values) {
            using value_type = device_type<ValueType>;
            const auto begin = in_row_ptrs[row];
            const auto end = in_row_ptrs[row + 1];
            const auto row_nnz = static_cast<size_type>(end - begin);
            const auto out_begin = out_row_ptrs[row];
            // hard bound: with a NaN every comparison is false and every rank 0
            const auto out_end = out_row_ptrs[row + 1];
            auto out_idx = out_begin;
            if (truncated_row_nnz(row_nnz, p_max_elmts) == row_nnz) {
                for (auto idx = begin; idx < end; idx++, out_idx++) {
                    out_col_idxs[out_idx] = in_col_idxs[idx];
                    out_values[out_idx] = in_values[idx];
                }
                return;
            }
            auto original_row_sum = zero<value_type>();
            for (auto idx = begin; idx < end; idx++) {
                original_row_sum += in_values[idx];
            }
            // keep a position if fewer than p_max_elmts others outrank it
            auto kept_sum = zero<value_type>();
            for (auto idx = begin; idx < end; idx++) {
                const auto abs_val = abs(in_values[idx]);
                auto rank = zero(p_max_elmts);
                for (auto idx2 = begin; idx2 < end; idx2++) {
                    if (idx2 == idx) {
                        continue;
                    }
                    const auto abs_val2 = abs(in_values[idx2]);
                    if (abs_val2 > abs_val ||
                        (abs_val2 == abs_val &&
                         in_col_idxs[idx2] < in_col_idxs[idx])) {
                        rank++;
                    }
                }
                if (rank < p_max_elmts && out_idx < out_end) {
                    out_col_idxs[out_idx] = in_col_idxs[idx];
                    out_values[out_idx] = in_values[idx];
                    kept_sum += in_values[idx];
                    out_idx++;
                }
            }
            if (kept_sum != zero(kept_sum)) {
                const auto scale = original_row_sum / kept_sum;
                for (auto o = out_begin; o < out_idx; o++) {
                    out_values[o] *= scale;
                }
            }
        },
        num_rows, p_max_elmts, in_row_ptrs, in_col_idxs, in_values,
        out_row_ptrs, out_col_idxs, out_values);
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_LOCAL_GLOBAL_INDEX_TYPE(
    GKO_DECLARE_TRUNCATE_INTERPOLATION_FILL);


}  // namespace pmis
}  // namespace GKO_DEVICE_NAMESPACE
}  // namespace kernels
}  // namespace gko
