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
    return {as_device_type(ws.pos),  as_device_type(ws.pos_divisor),
            as_device_type(ws.neg),  as_device_type(ws.neg_divisor),
            as_device_type(ws.diag), ws.enable_pos,
            ws.enable_neg,           ws.cursor};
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
                const bool is_coarse =
                    status[col_offset + col] == kernels::pmis::coarse;
                const bool is_strong = kernels::pmis::is_strong_dep(
                    val, diag_real[row], neg_scale[row], strength_threshold);
                if (!kernels::pmis::opposes_diagonal(val, diag_real[row])) {
                    ws.pos[row] += val;
                    if (is_coarse && is_strong) {
                        ws.pos_divisor[row] += val;
                        ws.enable_pos[row] = 1;
                    }
                } else {
                    ws.neg[row] += val;
                    if (is_coarse && is_strong) {
                        ws.neg_divisor[row] += val;
                        ws.enable_neg[row] = 1;
                    }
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
            if (!ws.enable_pos[row] && !ws.enable_neg[row]) {
                return;
            }
            const auto alpha = safe_divide(ws.neg[row], ws.neg_divisor[row]);
            const auto beta = safe_divide(ws.pos[row], ws.pos_divisor[row]);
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
                if (!kernels::pmis::opposes_diagonal(val, diag_real[row]) &&
                    ws.enable_pos[row]) {
                    prolong_col_idxs[ws.cursor[row]] = col_offset + col;
                    prolong_values[ws.cursor[row]] = -beta * val / ws.diag[row];
                    ws.cursor[row]++;
                }
                if (kernels::pmis::opposes_diagonal(val, diag_real[row]) &&
                    ws.enable_neg[row]) {
                    prolong_col_idxs[ws.cursor[row]] = col_offset + col;
                    prolong_values[ws.cursor[row]] =
                        -alpha * val / ws.diag[row];
                    ws.cursor[row]++;
                }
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


template <typename ValueType, typename IndexType>
void truncate_interpolation_fill(std::shared_ptr<const DefaultExecutor> exec,
                                 size_type num_rows, size_type p_max_elmts,
                                 const IndexType* in_row_ptrs,
                                 const IndexType* in_col_idxs,
                                 const ValueType* in_values,
                                 const IndexType* out_row_ptrs,
                                 IndexType* out_col_idxs, ValueType* out_values)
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
                        (abs_val2 == abs_val && idx2 < idx)) {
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

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_TRUNCATE_INTERPOLATION_FILL);


}  // namespace pmis
}  // namespace GKO_DEVICE_NAMESPACE
}  // namespace kernels
}  // namespace gko
