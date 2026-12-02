// SPDX-FileCopyrightText: 2025 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "core/multigrid/pmis_kernels.hpp"

#include <algorithm>
#include <memory>
#include <tuple>
#include <vector>

#include <ginkgo/core/base/exception_helpers.hpp>
#include <ginkgo/core/base/math.hpp>
#include <ginkgo/core/base/types.hpp>
#include <ginkgo/core/matrix/csr.hpp>
#include <ginkgo/core/matrix/sparsity_csr.hpp>

namespace gko {
namespace kernels {
namespace reference {
/**
 * @brief The PMIS solver namespace.
 *
 */
namespace pmis {


template <typename ValueType, typename IndexType>
void compute_row_maxabs(std::shared_ptr<const DefaultExecutor> exec,
                        const matrix::Csr<ValueType, IndexType>* csr,
                        bool has_diagonal,
                        remove_complex<ValueType>* row_maxabs)
{
    const auto nrow = csr->get_size()[0];
    const auto row_ptrs = csr->get_const_row_ptrs();
    const auto col_idxs = csr->get_const_col_idxs();
    const auto vals = csr->get_const_values();

    for (IndexType row = 0; row < nrow; row++) {
        // accumulates, so that a second call on the off-diagonal block
        // extends the maximum
        auto max_abs = row_maxabs[row];
        for (auto idx = row_ptrs[row]; idx < row_ptrs[row + 1]; idx++) {
            if (has_diagonal && col_idxs[idx] == row) {
                continue;
            }
            max_abs = std::max(max_abs, abs(vals[idx]));
        }
        row_maxabs[row] = max_abs;
    }
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_PMIS_COMPUTE_ROW_MAXABS_KERNEL);


template <typename ValueType, typename IndexType>
void compute_row_scales(std::shared_ptr<const DefaultExecutor> exec,
                        const matrix::Csr<ValueType, IndexType>* csr,
                        bool has_diagonal, remove_complex<ValueType>* neg_scale,
                        remove_complex<ValueType>* row_sum,
                        remove_complex<ValueType>* diag_real)
{
    using real_type = remove_complex<ValueType>;
    const auto nrow = csr->get_size()[0];
    const auto row_ptrs = csr->get_const_row_ptrs();
    const auto col_idxs = csr->get_const_col_idxs();
    const auto vals = csr->get_const_values();

    for (IndexType row = 0; row < nrow; row++) {
        auto sum = row_sum[row];
        auto diag = diag_real[row];
        auto max_neg = zero<real_type>();
        auto max_pos = zero<real_type>();
        for (auto idx = row_ptrs[row]; idx < row_ptrs[row + 1]; idx++) {
            const auto val = real(vals[idx]);
            sum += val;
            if (has_diagonal && col_idxs[idx] == row) {
                diag = val;
                continue;
            }
            max_neg = std::max(max_neg, -val);
            max_pos = std::max(max_pos, val);
        }
        diag_real[row] = diag;
        neg_scale[row] = std::max(neg_scale[row],
                                  diag < zero<real_type>() ? max_pos : max_neg);
        row_sum[row] = sum;
    }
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
    const auto nrow = csr->get_size()[0];
    const auto row_ptrs = csr->get_const_row_ptrs();
    const auto col_idxs = csr->get_const_col_idxs();
    const auto vals = csr->get_const_values();

    for (IndexType row = 0; row < nrow; row++) {
        if (kernels::pmis::row_is_fully_summed(row_sum[row], diag_real[row],
                                               max_row_sum)) {
            sparsity_rows[row] = zero<IndexType>();
            continue;
        }
        IndexType count = 0;
        for (auto idx = row_ptrs[row]; idx < row_ptrs[row + 1]; idx++) {
            if (has_diagonal && col_idxs[idx] == row) {
                continue;
            }

            if (kernels::pmis::is_strong_dep(vals[idx], diag_real[row],
                                             neg_scale[row],
                                             strength_threshold)) {
                count++;
            }
        }
        sparsity_rows[row] = count;
    }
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
    const auto vals = csr->get_const_values();
    for (IndexType row = 0; row < csr->get_size()[0]; row++) {
        auto s_idx = strong_dep->get_const_row_ptrs()[row];
        if (kernels::pmis::row_is_fully_summed(row_sum[row], diag_real[row],
                                               max_row_sum)) {
            continue;
        }
        for (auto idx = csr->get_const_row_ptrs()[row];
             idx < csr->get_const_row_ptrs()[row + 1]; idx++) {
            if (has_diagonal && csr->get_const_col_idxs()[idx] == row) {
                continue;
            }
            if (kernels::pmis::is_strong_dep(vals[idx], diag_real[row],
                                             neg_scale[row],
                                             strength_threshold)) {
                strong_dep->get_col_idxs()[s_idx] =
                    csr->get_const_col_idxs()[idx];
                s_idx++;
            }
        }
    }
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_PMIS_COMPUTE_STRONG_DEP_KERNEL);


template <typename ValueType, typename LocalIndexType, typename GlobalIndexType>
void initialize_weight_and_status(std::shared_ptr<const DefaultExecutor> exec,
                                  size_type num, const LocalIndexType* counts,
                                  const GlobalIndexType* global_idx,
                                  ValueType* weight, int* status)
{
    for (size_type row = 0; row < num; row++) {
        const auto count = counts[row];
        status[row] =
            (count == zero<LocalIndexType>() ? kernels::pmis::fine
                                             : kernels::pmis::unassigned);
        const auto draw = kernels::pmis::random_weight_from_index(
            static_cast<uint64>(global_idx[row]));
        // Scaled below 1: a narrow weight type could otherwise round the
        // draw up to 1 and shift the node by a whole in-degree. An exact power
        // of two, so fusing the multiply-add gives the same value as not
        // fusing.
        weight[row] =
            static_cast<ValueType>(draw * 0.5f + static_cast<float>(count));
    }
}

GKO_INSTANTIATE_FOR_EACH_NON_COMPLEX_VALUE_AND_LOCAL_GLOBAL_INDEX_TYPE(
    GKO_DECLARE_PMIS_INITIALIZE_WEIGHT_AND_STATUS_KERNEL);


template <typename IndexType>
void add_at_indices(std::shared_ptr<const DefaultExecutor> exec, size_type num,
                    const IndexType* idxs, const IndexType* values,
                    IndexType* out)
{
    for (size_type i = 0; i < num; i++) {
        out[idxs[i]] += values ? values[i] : IndexType{1};
    }
}

GKO_INSTANTIATE_FOR_EACH_INDEX_TYPE(GKO_DECLARE_PMIS_ADD_AT_INDICES);


template <typename ValueType, typename LocalIndexType, typename GlobalIndexType>
void classify_select(
    std::shared_ptr<const DefaultExecutor> exec,
    const remove_complex<ValueType>* weight, const GlobalIndexType* global_idx,
    LocalIndexType col_offset,
    const matrix::SparsityCsr<ValueType, LocalIndexType>* strong_dep,
    const int* status, int* new_status)
{
    const auto nrows = static_cast<LocalIndexType>(strong_dep->get_size()[0]);
    const auto row_ptrs = strong_dep->get_const_row_ptrs();
    const auto col_idxs = strong_dep->get_const_col_idxs();

    for (LocalIndexType row = 0; row < nrows; row++) {
        // already decided, or already downgraded by the other block
        if (status[row] != kernels::pmis::unassigned ||
            new_status[row] != kernels::pmis::coarse) {
            continue;
        }
        for (auto idx = row_ptrs[row]; idx < row_ptrs[row + 1]; idx++) {
            const auto col = col_offset + col_idxs[idx];
            if (status[col] == kernels::pmis::unassigned &&
                std::tie(weight[col], global_idx[col]) >
                    std::tie(weight[row], global_idx[row])) {
                new_status[row] = kernels::pmis::unassigned;
                break;
            }
        }
    }
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_LOCAL_GLOBAL_INDEX_TYPE(
    GKO_DECLARE_PMIS_CLASSIFY_SELECT_KERNEL);


template <typename ValueType, typename IndexType>
void classify_mark_fine(
    std::shared_ptr<const DefaultExecutor> exec, IndexType col_offset,
    const matrix::SparsityCsr<ValueType, IndexType>* strong_dep,
    int* new_status)
{
    const auto nrows = static_cast<IndexType>(strong_dep->get_size()[0]);
    const auto row_ptrs = strong_dep->get_const_row_ptrs();
    const auto col_idxs = strong_dep->get_const_col_idxs();

    for (IndexType row = 0; row < nrows; row++) {
        if (new_status[row] != kernels::pmis::unassigned) {
            continue;
        }
        for (auto idx = row_ptrs[row]; idx < row_ptrs[row + 1]; idx++) {
            if (new_status[col_offset + col_idxs[idx]] ==
                kernels::pmis::coarse) {
                new_status[row] = kernels::pmis::fine;
                break;
            }
        }
    }
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_PMIS_CLASSIFY_MARK_FINE_KERNEL);


void classify_seed(std::shared_ptr<const DefaultExecutor> exec, size_type num,
                   const int* status, int* new_status)
{
    for (size_type row = 0; row < num; row++) {
        new_status[row] = (status[row] == kernels::pmis::unassigned)
                              ? kernels::pmis::coarse
                              : status[row];
    }
}


void count_unassigned(std::shared_ptr<const DefaultExecutor> exec,
                      size_type num, const int* status,
                      size_type* num_unassigned)
{
    size_type ans = 0;
    for (size_type i = 0; i < num; i++) {
        if (status[i] == kernels::pmis::unassigned) {
            ans++;
        }
    }
    *num_unassigned = ans;
}


template <typename ValueType, typename IndexType>
void direct_interpolation_row_count(
    std::shared_ptr<const DefaultExecutor> exec, IndexType col_offset,
    const matrix::SparsityCsr<ValueType, IndexType>* strong_dep,
    const int* status, IndexType* prolong_row_count)
{
    const auto row_ptrs = strong_dep->get_const_row_ptrs();
    const auto col_idxs = strong_dep->get_const_col_idxs();
    for (size_type row = 0; row < strong_dep->get_size()[0]; row++) {
        // the caller seeds the coarse row's identity entry
        if (status[row] == kernels::pmis::coarse) {
            continue;
        }
        IndexType num = 0;
        for (auto idx = row_ptrs[row]; idx < row_ptrs[row + 1]; idx++) {
            if (status[col_offset + col_idxs[idx]] == kernels::pmis::coarse) {
                num++;
            }
        }
        prolong_row_count[row] += num;
    }
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_DIRECT_INTERPOLATION_ROW_COUNT);


template <typename LocalIndexType, typename GlobalIndexType>
void coarse_global_index(std::shared_ptr<const DefaultExecutor> exec,
                         size_type num, GlobalIndexType offset,
                         const int* status, const LocalIndexType* coarse_map,
                         GlobalIndexType* coarse_global)
{
    for (size_type i = 0; i < num; ++i) {
        coarse_global[i] =
            status[i] == kernels::pmis::coarse
                ? offset + static_cast<GlobalIndexType>(coarse_map[i])
                : invalid_index<GlobalIndexType>();
    }
}

GKO_INSTANTIATE_FOR_EACH_LOCAL_GLOBAL_INDEX_TYPE(
    GKO_DECLARE_PMIS_COARSE_GLOBAL_INDEX);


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
    const auto values = csr->get_const_values();
    const auto col_idxs = csr->get_const_col_idxs();
    const auto row_ptrs = csr->get_const_row_ptrs();
    for (size_type row = 0; row < csr->get_size()[0]; row++) {
        if (status[row] == kernels::pmis::coarse) {
            continue;
        }
        // no strong dependence, so no interpolation entry, matching
        // compute_strong_dep{,_row} and direct_interpolation_row_count
        if (kernels::pmis::row_is_fully_summed(row_sum[row], diag_real[row],
                                               max_row_sum)) {
            continue;
        }
        for (auto idx = row_ptrs[row]; idx < row_ptrs[row + 1]; idx++) {
            const auto val = values[idx];
            const auto col = col_idxs[idx];
            if (has_diagonal && col == static_cast<IndexType>(row)) {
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
    }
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
    const auto values = csr->get_const_values();
    const auto col_idxs = csr->get_const_col_idxs();
    const auto row_ptrs = csr->get_const_row_ptrs();
    for (size_type row = 0; row < csr->get_size()[0]; row++) {
        if (status[row] == kernels::pmis::coarse) {
            continue;
        }
        if (kernels::pmis::row_is_fully_summed(row_sum[row], diag_real[row],
                                               max_row_sum)) {
            continue;
        }
        if (!ws.enable_pos[row] && !ws.enable_neg[row]) {
            continue;
        }
        const auto alpha = safe_divide(ws.neg[row], ws.neg_divisor[row]);
        const auto beta = safe_divide(ws.pos[row], ws.pos_divisor[row]);
        for (auto idx = row_ptrs[row]; idx < row_ptrs[row + 1]; idx++) {
            const auto val = values[idx];
            const auto col = col_idxs[idx];
            if ((has_diagonal && col == static_cast<IndexType>(row)) ||
                !kernels::pmis::is_strong_dep(
                    val, diag_real[row], neg_scale[row], strength_threshold) ||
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
                prolong_values[ws.cursor[row]] = -alpha * val / ws.diag[row];
                ws.cursor[row]++;
            }
        }
    }
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_DIRECT_INTERPOLATION_EMIT);


template <typename ValueType, typename IndexType>
void direct_interpolation_fill_coarse_rows(
    std::shared_ptr<const DefaultExecutor> exec, size_type num_rows,
    const int* status, const IndexType* prolong_row_ptrs,
    IndexType* prolong_col_idxs, ValueType* prolong_values)
{
    for (size_type row = 0; row < num_rows; row++) {
        if (status[row] == kernels::pmis::coarse) {
            const auto idx = prolong_row_ptrs[row];
            prolong_col_idxs[idx] = static_cast<IndexType>(row);
            prolong_values[idx] = one<ValueType>();
        }
    }
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_DIRECT_INTERPOLATION_FILL_COARSE_ROWS);


namespace {


GKO_INLINE size_type truncated_row_nnz(size_type row_nnz, size_type p_max_elmts)
{
    return std::min(row_nnz, p_max_elmts);
}


}  // namespace


template <typename IndexType>
void truncate_interpolation_row_count(
    std::shared_ptr<const DefaultExecutor> exec, size_type num_rows,
    size_type p_max_elmts, const IndexType* in_row_ptrs,
    IndexType* out_row_ptrs)
{
    for (size_type row = 0; row < num_rows; row++) {
        const auto row_nnz =
            static_cast<size_type>(in_row_ptrs[row + 1] - in_row_ptrs[row]);
        out_row_ptrs[row] =
            static_cast<IndexType>(truncated_row_nnz(row_nnz, p_max_elmts));
    }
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
    std::vector<size_type> order;
    for (size_type row = 0; row < num_rows; row++) {
        const auto begin = in_row_ptrs[row];
        const auto end = in_row_ptrs[row + 1];
        const auto row_nnz = static_cast<size_type>(end - begin);
        auto out_idx = out_row_ptrs[row];
        if (truncated_row_nnz(row_nnz, p_max_elmts) == row_nnz) {
            for (auto idx = begin; idx < end; idx++, out_idx++) {
                out_col_idxs[out_idx] = in_col_idxs[idx];
                out_values[out_idx] = in_values[idx];
            }
            continue;
        }
        // rank by descending |value|, ties by position
        order.resize(row_nnz);
        for (size_type i = 0; i < row_nnz; i++) {
            order[i] = i;
        }
        std::partial_sort(
            order.begin(),
            order.begin() + static_cast<std::ptrdiff_t>(p_max_elmts),
            order.end(), [&](size_type a, size_type b) {
                const auto abs_a =
                    abs(in_values[begin + static_cast<IndexType>(a)]);
                const auto abs_b =
                    abs(in_values[begin + static_cast<IndexType>(b)]);
                return abs_a > abs_b || (abs_a == abs_b && a < b);
            });
        order.resize(p_max_elmts);
        // restore ascending column order for the spgemm
        std::sort(order.begin(), order.end());

        auto original_row_sum = zero<ValueType>();
        for (auto idx = begin; idx < end; idx++) {
            original_row_sum += in_values[idx];
        }
        auto kept_sum = zero<ValueType>();
        for (const auto local : order) {
            kept_sum += in_values[begin + static_cast<IndexType>(local)];
        }
        const auto scale = kept_sum == zero<ValueType>()
                               ? one<ValueType>()
                               : original_row_sum / kept_sum;
        for (const auto local : order) {
            const auto idx = begin + static_cast<IndexType>(local);
            out_col_idxs[out_idx] = in_col_idxs[idx];
            out_values[out_idx] = in_values[idx] * scale;
            out_idx++;
        }
    }
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_TRUNCATE_INTERPOLATION_FILL);


}  // namespace pmis
}  // namespace reference
}  // namespace kernels
}  // namespace gko
