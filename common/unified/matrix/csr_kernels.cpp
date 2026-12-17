// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "core/matrix/csr_kernels.hpp"

#include <algorithm>

#include <ginkgo/core/base/math.hpp>

#include "common/unified/base/kernel_launch.hpp"
#include "core/components/prefix_sum_kernels.hpp"


namespace gko {
namespace kernels {
namespace GKO_DEVICE_NAMESPACE {
/**
 * @brief The Csr matrix format namespace.
 *
 */
namespace csr {


template <typename ValueType, typename IndexType, typename RowPtrType>
void inv_col_permute(
    std::shared_ptr<const DefaultExecutor> exec, const IndexType* perm,
    matrix::view::csr<const ValueType, const IndexType, const RowPtrType> orig,
    matrix::view::csr<ValueType, IndexType, RowPtrType> col_permuted)
{
    auto num_rows = orig.size[0];
    auto nnz = orig.num_stored_elements;
    auto size = std::max(num_rows + 1, nnz);
    run_kernel(
        exec,
        [] GKO_KERNEL(auto tid, auto num_rows, auto num_nonzeros,
                      auto permutation, auto in_row_ptrs, auto in_col_idxs,
                      auto in_vals, auto out_row_ptrs, auto out_col_idxs,
                      auto out_vals) {
            if (tid < num_nonzeros) {
                out_col_idxs[tid] = permutation[in_col_idxs[tid]];
                out_vals[tid] = in_vals[tid];
            }
            if (tid <= num_rows) {
                out_row_ptrs[tid] = in_row_ptrs[tid];
            }
        },
        size, num_rows, nnz, perm, orig.row_ptrs, orig.col_idxs, orig.values,
        col_permuted.row_ptrs, col_permuted.col_idxs, col_permuted.values);
}

GKO_INSTANTIATE_FOR_EACH_VALUE_INDEX_AND_ROW_PTR_TYPE(
    GKO_DECLARE_CSR_INV_COL_PERMUTE_KERNEL);


template <typename ValueType, typename IndexType, typename RowPtrType>
void inv_col_scale_permute(
    std::shared_ptr<const DefaultExecutor> exec, const ValueType* scale,
    const IndexType* perm,
    matrix::view::csr<const ValueType, const IndexType, const RowPtrType> orig,
    matrix::view::csr<ValueType, IndexType, RowPtrType> col_permuted)
{
    auto num_rows = orig.size[0];
    auto nnz = orig.num_stored_elements;
    auto size = std::max(num_rows + 1, nnz);
    run_kernel(
        exec,
        [] GKO_KERNEL(auto tid, auto num_rows, auto num_nonzeros, auto scale,
                      auto permutation, auto in_row_ptrs, auto in_col_idxs,
                      auto in_vals, auto out_row_ptrs, auto out_col_idxs,
                      auto out_vals) {
            if (tid < num_nonzeros) {
                const auto out_col = permutation[in_col_idxs[tid]];
                out_col_idxs[tid] = out_col;
                out_vals[tid] = in_vals[tid] / scale[out_col];
            }
            if (tid <= num_rows) {
                out_row_ptrs[tid] = in_row_ptrs[tid];
            }
        },
        size, num_rows, nnz, scale, perm, orig.row_ptrs, orig.col_idxs,
        orig.values, col_permuted.row_ptrs, col_permuted.col_idxs,
        col_permuted.values);
}

GKO_INSTANTIATE_FOR_EACH_VALUE_INDEX_AND_ROW_PTR_TYPE(
    GKO_DECLARE_CSR_INV_COL_SCALE_PERMUTE_KERNEL);


template <typename ValueType, typename IndexType, typename RowPtrType>
void scale(std::shared_ptr<const DefaultExecutor> exec,
           matrix::view::dense<const ValueType> alpha,
           matrix::view::csr<ValueType, IndexType, RowPtrType> x)
{
    run_kernel(
        exec,
        [] GKO_KERNEL(auto nnz, auto alpha, auto x) { x[nnz] *= alpha[0]; },
        x.num_stored_elements, alpha.values, x.values);
}

GKO_INSTANTIATE_FOR_EACH_VALUE_INDEX_AND_ROW_PTR_TYPE(
    GKO_DECLARE_CSR_SCALE_KERNEL);


template <typename ValueType, typename IndexType, typename RowPtrType>
void inv_scale(std::shared_ptr<const DefaultExecutor> exec,
               matrix::view::dense<const ValueType> alpha,
               matrix::view::csr<ValueType, IndexType, RowPtrType> x)
{
    run_kernel(
        exec,
        [] GKO_KERNEL(auto nnz, auto alpha, auto x) { x[nnz] /= alpha[0]; },
        x.num_stored_elements, alpha.values, x.values);
}

GKO_INSTANTIATE_FOR_EACH_VALUE_INDEX_AND_ROW_PTR_TYPE(
    GKO_DECLARE_CSR_INV_SCALE_KERNEL);


template <typename ValueType, typename IndexType, typename RowPtrType>
void convert_to_sellp(
    std::shared_ptr<const DefaultExecutor> exec,
    matrix::view::csr<const ValueType, const IndexType, const RowPtrType>
        matrix,
    matrix::view::sellp<ValueType, IndexType> output)
{
    run_kernel(
        exec,
        [] GKO_KERNEL(auto row, auto in_cols, auto in_values, auto row_ptrs,
                      auto slice_size, auto slice_sets, auto cols,
                      auto values) {
            const auto row_begin = row_ptrs[row];
            const auto row_end = row_ptrs[row + 1];
            const auto slice = row / slice_size;
            const auto local_row = row % slice_size;
            const auto slice_begin = slice_sets[slice];
            const auto slice_end = slice_sets[slice + 1];
            const auto slice_length = slice_end - slice_begin;
            auto out_idx = slice_begin * slice_size + local_row;
            for (auto i = row_begin; i < row_begin + slice_length; i++) {
                cols[out_idx] =
                    i < row_end ? in_cols[i] : invalid_index<IndexType>();
                values[out_idx] =
                    i < row_end ? in_values[i] : zero(values[out_idx]);
                out_idx += slice_size;
            }
        },
        output.size[0], matrix.col_idxs, matrix.values, matrix.row_ptrs,
        output.slice_size, output.slice_sets, output.col_idxs, output.values);
}

GKO_INSTANTIATE_FOR_EACH_VALUE_INDEX_AND_ROW_PTR_TYPE(
    GKO_DECLARE_CSR_CONVERT_TO_SELLP_KERNEL);


template <typename ValueType, typename IndexType, typename RowPtrType>
void convert_to_ell(
    std::shared_ptr<const DefaultExecutor> exec,
    matrix::view::csr<const ValueType, const IndexType, const RowPtrType>
        matrix,
    matrix::view::ell<ValueType, IndexType> output)
{
    run_kernel(
        exec,
        [] GKO_KERNEL(auto row, auto in_cols, auto in_values, auto row_ptrs,
                      auto ell_length, auto ell_stride, auto cols,
                      auto values) {
            const auto row_begin = row_ptrs[row];
            const auto row_end = row_ptrs[row + 1];
            auto out_idx = row;
            for (auto i = row_begin; i < row_begin + ell_length; i++) {
                cols[out_idx] =
                    i < row_end ? in_cols[i] : invalid_index<IndexType>();
                values[out_idx] =
                    i < row_end ? in_values[i] : zero(values[out_idx]);
                out_idx += ell_stride;
            }
        },
        output.size[0], matrix.col_idxs, matrix.values, matrix.row_ptrs,
        output.num_stored_elements_per_row, output.stride, output.col_idxs,
        output.values);
}

GKO_INSTANTIATE_FOR_EACH_VALUE_INDEX_AND_ROW_PTR_TYPE(
    GKO_DECLARE_CSR_CONVERT_TO_ELL_KERNEL);


template <typename ValueType, typename IndexType, typename RowPtrType>
void convert_to_hybrid(
    std::shared_ptr<const DefaultExecutor> exec,
    matrix::view::csr<const ValueType, const IndexType, const RowPtrType>
        source,
    const int64* coo_row_ptrs,
    matrix::view::hybrid<ValueType, IndexType> result)
{
    run_kernel(
        exec,
        [] GKO_KERNEL(auto row, auto row_ptrs, auto cols, auto vals,
                      auto ell_stride, auto ell_max_nnz, auto ell_cols,
                      auto ell_vals, auto coo_row_ptrs, auto coo_row_idxs,
                      auto coo_col_idxs, auto coo_vals) {
            const auto row_begin = row_ptrs[row];
            const auto row_size = row_ptrs[row + 1] - row_begin;
            for (int64 i = 0; i < ell_max_nnz; i++) {
                const auto out_idx = row + ell_stride * i;
                const auto in_idx = i + row_begin;
                const bool use = i < row_size;
                ell_cols[out_idx] =
                    use ? cols[in_idx] : invalid_index<IndexType>();
                ell_vals[out_idx] =
                    use ? vals[in_idx] : zero(ell_vals[out_idx]);
            }
            const auto coo_begin = coo_row_ptrs[row];
            for (int64 i = ell_max_nnz; i < row_size; i++) {
                const auto in_idx = i + row_begin;
                const auto out_idx =
                    coo_begin + i - static_cast<int64>(ell_max_nnz);
                coo_row_idxs[out_idx] = row;
                coo_col_idxs[out_idx] = cols[in_idx];
                coo_vals[out_idx] = vals[in_idx];
            }
        },
        source.size[0], source.row_ptrs, source.col_idxs, source.values,
        result.ell_part.stride, result.ell_part.num_stored_elements_per_row,
        result.ell_part.col_idxs, result.ell_part.values, coo_row_ptrs,
        result.coo_part.row_idxs, result.coo_part.col_idxs,
        result.coo_part.values);
}

GKO_INSTANTIATE_FOR_EACH_VALUE_INDEX_AND_ROW_PTR_TYPE(
    GKO_DECLARE_CSR_CONVERT_TO_HYBRID_KERNEL);


template <typename IndexType, typename RowPtrType>
void compute_load_balance_srow(std::shared_ptr<const DefaultExecutor> exec,
                               const RowPtrType* row_ptrs, size_type num_rows,
                               size_type num_stored_elements, int warp_size,
                               array<IndexType>& srow)
{
    const auto num_warps = static_cast<int64>(srow.get_size());
    const auto num_lines =
        num_stored_elements > 0
            ? ceildiv(static_cast<int64>(num_stored_elements), warp_size)
            : int64{1};
    run_kernel(
        exec,
        [] GKO_KERNEL(auto warp, auto row_ptrs, auto num_rows, auto num_lines,
                      auto num_warps, auto warp_size, auto srow) {
            // the first stored element processed by this warp, this needs to
            // match get_warp_start_idx in the load-balance SpMV kernel
            const auto start = warp * num_lines / num_warps * warp_size;
            // the starting row is the first row ending after start
            int64 begin = 0;
            int64 end = num_rows;
            while (begin < end) {
                const auto mid = begin + (end - begin) / 2;
                if (row_ptrs[mid + 1] <= start) {
                    begin = mid + 1;
                } else {
                    end = mid;
                }
            }
            srow[warp] = static_cast<IndexType>(begin);
        },
        srow.get_size(), row_ptrs, static_cast<int64>(num_rows), num_lines,
        num_warps, static_cast<int64>(warp_size), srow.get_data());
}

GKO_INSTANTIATE_FOR_EACH_INDEX_AND_ROW_PTR_TYPE(
    GKO_DECLARE_CSR_COMPUTE_LOAD_BALANCE_SROW_KERNEL);


template <typename IndexType, typename RowPtrType>
void build_lookup_offsets(std::shared_ptr<const DefaultExecutor> exec,
                          const RowPtrType* row_ptrs, const IndexType* col_idxs,
                          size_type num_rows,
                          matrix::csr::sparsity_type allowed,
                          RowPtrType* storage_offsets)
{
    using matrix::csr::sparsity_bitmap_block_size;
    using matrix::csr::sparsity_type;
    run_kernel(
        exec,
        [] GKO_KERNEL(auto row, auto row_ptrs, auto col_idxs, auto num_rows,
                      auto allowed, auto storage_offsets) {
            const auto row_begin = row_ptrs[row];
            const auto row_len = row_ptrs[row + 1] - row_begin;
            const auto local_cols = col_idxs + row_begin;
            const auto min_col = row_len > 0 ? local_cols[0] : 0;
            const auto col_range =
                row_len > 0 ? local_cols[row_len - 1] - min_col + 1 : 0;
            if (csr_lookup_allowed(allowed, sparsity_type::full) &&
                row_len == col_range) {
                storage_offsets[row] = 0;
            } else {
                const auto hashmap_storage = row_len == 0 ? 1 : 2 * row_len;
                const auto bitmap_num_blocks = static_cast<int32>(
                    ceildiv(col_range, sparsity_bitmap_block_size));
                const auto bitmap_storage = 2 * bitmap_num_blocks;
                if (csr_lookup_allowed(allowed, sparsity_type::bitmap) &&
                    bitmap_storage <= hashmap_storage) {
                    storage_offsets[row] = bitmap_storage;
                } else if (csr_lookup_allowed(allowed, sparsity_type::hash)) {
                    storage_offsets[row] = hashmap_storage;
                } else {
                    storage_offsets[row] = 0;
                }
            }
        },
        num_rows, row_ptrs, col_idxs, num_rows, allowed, storage_offsets);
    components::prefix_sum_nonnegative(exec, storage_offsets, num_rows + 1);
}

GKO_INSTANTIATE_FOR_EACH_INDEX_AND_ROW_PTR_TYPE(
    GKO_DECLARE_CSR_BUILD_LOOKUP_OFFSETS_KERNEL);


template <typename IndexType, typename RowPtrType>
void benchmark_lookup(std::shared_ptr<const DefaultExecutor> exec,
                      const RowPtrType* row_ptrs, const IndexType* col_idxs,
                      size_type num_rows, const RowPtrType* storage_offsets,
                      const int64* row_desc, const int32* storage,
                      IndexType sample_size, RowPtrType* result)
{
    run_kernel(
        exec,
        [] GKO_KERNEL(auto row, auto row_ptrs, auto col_idxs, auto num_rows,
                      auto storage_offsets, auto storage, auto row_descs,
                      auto sample_size, auto result) {
            gko::matrix::csr::device_sparsity_lookup<IndexType> lookup{
                row_ptrs, col_idxs,  storage_offsets,
                storage,  row_descs, static_cast<size_type>(row)};
            const auto row_begin = row_ptrs[row];
            const auto row_end = row_ptrs[row + 1];
            const auto row_len = static_cast<IndexType>(row_end - row_begin);
            for (IndexType sample = 0; sample < sample_size; sample++) {
                if (row_len > 0) {
                    const auto sample_idx = row_len * sample / sample_size;
                    const auto col = col_idxs[row_begin + sample_idx];
                    result[row * sample_size + sample] =
                        lookup.lookup_unsafe(col) + row_begin;
                } else {
                    result[row * sample_size + sample] =
                        invalid_index<RowPtrType>();
                }
            }
        },
        num_rows, row_ptrs, col_idxs, num_rows, storage_offsets, storage,
        row_desc, sample_size, result);
}

GKO_INSTANTIATE_FOR_EACH_INDEX_AND_ROW_PTR_TYPE(
    GKO_DECLARE_CSR_BENCHMARK_LOOKUP_KERNEL);


template <typename ValueType, typename IndexType, typename RowPtrType>
void row_wise_absolute_sum(
    std::shared_ptr<const DefaultExecutor> exec,
    matrix::view::csr<const ValueType, const IndexType, const RowPtrType> orig,
    array<ValueType>& sum)
{
    run_kernel(
        exec,
        [] GKO_KERNEL(auto row, auto row_ptrs, auto value_ptr, auto sum_ptr) {
            sum_ptr[row] = zero<device_type<ValueType>>();
            for (auto k = row_ptrs[row]; k < row_ptrs[row + 1]; ++k) {
                sum_ptr[row] += abs(value_ptr[k]);
            }
        },
        sum.get_size(), orig.row_ptrs, orig.values, sum.get_data());
}

GKO_INSTANTIATE_FOR_EACH_VALUE_INDEX_AND_ROW_PTR_TYPE(
    GKO_DECLARE_CSR_ROW_WISE_ABSOLUTE_SUM);


}  // namespace csr
}  // namespace GKO_DEVICE_NAMESPACE
}  // namespace kernels
}  // namespace gko
