// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_CORE_MATRIX_CSR_KERNELS_HPP_
#define GKO_CORE_MATRIX_CSR_KERNELS_HPP_


#include <ginkgo/core/base/array.hpp>
#include <ginkgo/core/base/index_set.hpp>
#include <ginkgo/core/base/types.hpp>
#include <ginkgo/core/matrix/csr.hpp>
#include <ginkgo/core/matrix/device_views.hpp>
#include <ginkgo/core/matrix/diagonal.hpp>
#include <ginkgo/core/matrix/sellp.hpp>
#include <ginkgo/core/matrix/sparsity_csr.hpp>

#include "core/base/kernel_declaration.hpp"
#include "core/matrix/csr_builder.hpp"
#include "core/matrix/csr_lookup.hpp"


namespace gko {
namespace kernels {


#define GKO_DECLARE_CSR_SPMV_KERNEL(MatrixValueType, InputValueType,        \
                                    OutputValueType, IndexType, RowPtrType) \
    void spmv(std::shared_ptr<const DefaultExecutor> exec,                  \
              const matrix::csr::spmv_strategy strategy,                    \
              const IndexType max_nnz_per_row, size_type num_srow_elements, \
              const IndexType* srow,                                        \
              matrix::view::csr<const MatrixValueType, const IndexType,     \
                                const RowPtrType>                           \
                  a,                                                        \
              matrix::view::dense<const InputValueType> b,                  \
              matrix::view::dense<OutputValueType> c)

#define GKO_DECLARE_CSR_ADVANCED_SPMV_KERNEL(                                \
    MatrixValueType, InputValueType, OutputValueType, IndexType, RowPtrType) \
    void advanced_spmv(std::shared_ptr<const DefaultExecutor> exec,          \
                       const matrix::csr::spmv_strategy strategy,            \
                       const IndexType max_nnz_per_row,                      \
                       size_type num_srow_elements, const IndexType* srow,   \
                       matrix::view::dense<const MatrixValueType> alpha,     \
                       matrix::view::csr<const MatrixValueType,              \
                                         const IndexType, const RowPtrType>  \
                           a,                                                \
                       matrix::view::dense<const InputValueType> b,          \
                       matrix::view::dense<const OutputValueType> beta,      \
                       matrix::view::dense<OutputValueType> c)

#define GKO_DECLARE_CSR_SPGEMM_KERNEL(ValueType, IndexType, RowPtrType)       \
    void spgemm(                                                              \
        std::shared_ptr<const DefaultExecutor> exec,                          \
        matrix::view::csr<const ValueType, const IndexType, const RowPtrType> \
            a,                                                                \
        matrix::view::csr<const ValueType, const IndexType, const RowPtrType> \
            b,                                                                \
        matrix::CsrBuilder<ValueType, IndexType, RowPtrType>* c_builder)

#define GKO_DECLARE_CSR_ADVANCED_SPGEMM_KERNEL(ValueType, IndexType,          \
                                               RowPtrType)                    \
    void advanced_spgemm(                                                     \
        std::shared_ptr<const DefaultExecutor> exec,                          \
        matrix::view::dense<const ValueType> alpha,                           \
        matrix::view::csr<const ValueType, const IndexType, const RowPtrType> \
            a,                                                                \
        matrix::view::csr<const ValueType, const IndexType, const RowPtrType> \
            b,                                                                \
        matrix::view::dense<const ValueType> beta,                            \
        matrix::view::csr<const ValueType, const IndexType, const RowPtrType> \
            d,                                                                \
        matrix::CsrBuilder<ValueType, IndexType, RowPtrType>* c_builder)

#define GKO_DECLARE_CSR_SPGEMM_REUSE_KERNEL(ValueType, IndexType, RowPtrType) \
    void spgemm_reuse(                                                        \
        std::shared_ptr<const DefaultExecutor> exec,                          \
        matrix::view::csr<const ValueType, const IndexType, const RowPtrType> \
            a,                                                                \
        matrix::view::csr<const ValueType, const IndexType, const RowPtrType> \
            b,                                                                \
        const matrix::csr::lookup_data<RowPtrType>& c_lookup,                 \
        matrix::view::csr<ValueType, IndexType, RowPtrType> c)

#define GKO_DECLARE_CSR_ADVANCED_SPGEMM_REUSE_KERNEL(ValueType, IndexType,    \
                                                     RowPtrType)              \
    void advanced_spgemm_reuse(                                               \
        std::shared_ptr<const DefaultExecutor> exec,                          \
        matrix::view::dense<const ValueType> alpha,                           \
        matrix::view::csr<const ValueType, const IndexType, const RowPtrType> \
            a,                                                                \
        matrix::view::csr<const ValueType, const IndexType, const RowPtrType> \
            b,                                                                \
        matrix::view::dense<const ValueType> beta,                            \
        matrix::view::csr<const ValueType, const IndexType, const RowPtrType> \
            d,                                                                \
        const matrix::csr::lookup_data<RowPtrType>& c_lookup,                 \
        matrix::view::csr<ValueType, IndexType, RowPtrType> c)

#define GKO_DECLARE_CSR_SPGEAM_KERNEL(ValueType, IndexType, RowPtrType)       \
    void spgeam(                                                              \
        std::shared_ptr<const DefaultExecutor> exec,                          \
        matrix::view::dense<const ValueType> alpha,                           \
        matrix::view::csr<const ValueType, const IndexType, const RowPtrType> \
            a,                                                                \
        matrix::view::dense<const ValueType> beta,                            \
        matrix::view::csr<const ValueType, const IndexType, const RowPtrType> \
            b,                                                                \
        matrix::CsrBuilder<ValueType, IndexType, RowPtrType>* c_builder)

#define GKO_DECLARE_CSR_SPGEAM_NUMERIC_KERNEL(ValueType, IndexType,           \
                                              RowPtrType)                     \
    void spgeam_numeric(                                                      \
        std::shared_ptr<const DefaultExecutor> exec,                          \
        matrix::view::dense<const ValueType> alpha,                           \
        matrix::view::csr<const ValueType, const IndexType, const RowPtrType> \
            a,                                                                \
        matrix::view::dense<const ValueType> beta,                            \
        matrix::view::csr<const ValueType, const IndexType, const RowPtrType> \
            b,                                                                \
        matrix::view::csr<ValueType, IndexType, RowPtrType> c)

#define GKO_DECLARE_CSR_FILL_IN_DENSE_KERNEL(ValueType, IndexType, RowPtrType) \
    void fill_in_dense(                                                        \
        std::shared_ptr<const DefaultExecutor> exec,                           \
        matrix::view::csr<const ValueType, const IndexType, const RowPtrType>  \
            source,                                                            \
        matrix::view::dense<ValueType> result)

#define GKO_DECLARE_CSR_CONVERT_TO_ELL_KERNEL(ValueType, IndexType,           \
                                              RowPtrType)                     \
    void convert_to_ell(                                                      \
        std::shared_ptr<const DefaultExecutor> exec,                          \
        matrix::view::csr<const ValueType, const IndexType, const RowPtrType> \
            source,                                                           \
        matrix::view::ell<ValueType, IndexType> result)

#define GKO_DECLARE_CSR_CONVERT_TO_FBCSR_KERNEL(ValueType, IndexType,         \
                                                RowPtrType)                   \
    void convert_to_fbcsr(                                                    \
        std::shared_ptr<const DefaultExecutor> exec,                          \
        matrix::view::csr<const ValueType, const IndexType, const RowPtrType> \
            source,                                                           \
        int block_size, array<IndexType>& row_ptrs,                           \
        array<IndexType>& col_idxs, array<ValueType>& values)

#define GKO_DECLARE_CSR_CONVERT_TO_HYBRID_KERNEL(ValueType, IndexType,        \
                                                 RowPtrType)                  \
    void convert_to_hybrid(                                                   \
        std::shared_ptr<const DefaultExecutor> exec,                          \
        matrix::view::csr<const ValueType, const IndexType, const RowPtrType> \
            source,                                                           \
        const int64* coo_row_ptrs,                                            \
        matrix::view::hybrid<ValueType, IndexType> result)

#define GKO_DECLARE_CSR_CONVERT_TO_SELLP_KERNEL(ValueType, IndexType,         \
                                                RowPtrType)                   \
    void convert_to_sellp(                                                    \
        std::shared_ptr<const DefaultExecutor> exec,                          \
        matrix::view::csr<const ValueType, const IndexType, const RowPtrType> \
            source,                                                           \
        matrix::view::sellp<ValueType, IndexType> result)

#define GKO_DECLARE_CSR_TRANSPOSE_KERNEL(ValueType, IndexType, RowPtrType)    \
    void transpose(                                                           \
        std::shared_ptr<const DefaultExecutor> exec,                          \
        matrix::view::csr<const ValueType, const IndexType, const RowPtrType> \
            orig,                                                             \
        matrix::view::csr<ValueType, IndexType, RowPtrType> trans)

#define GKO_DECLARE_CSR_CONJ_TRANSPOSE_KERNEL(ValueType, IndexType,           \
                                              RowPtrType)                     \
    void conj_transpose(                                                      \
        std::shared_ptr<const DefaultExecutor> exec,                          \
        matrix::view::csr<const ValueType, const IndexType, const RowPtrType> \
            orig,                                                             \
        matrix::view::csr<ValueType, IndexType, RowPtrType> trans)

#define GKO_DECLARE_CSR_INV_SYMM_PERMUTE_KERNEL(ValueType, IndexType,         \
                                                RowPtrType)                   \
    void inv_symm_permute(                                                    \
        std::shared_ptr<const DefaultExecutor> exec,                          \
        const IndexType* permutation_indices,                                 \
        matrix::view::csr<const ValueType, const IndexType, const RowPtrType> \
            orig,                                                             \
        matrix::view::csr<ValueType, IndexType, RowPtrType> permuted)

#define GKO_DECLARE_CSR_ROW_PERMUTE_KERNEL(ValueType, IndexType, RowPtrType)  \
    void row_permute(                                                         \
        std::shared_ptr<const DefaultExecutor> exec,                          \
        const IndexType* permutation_indices,                                 \
        matrix::view::csr<const ValueType, const IndexType, const RowPtrType> \
            orig,                                                             \
        matrix::view::csr<ValueType, IndexType, RowPtrType> row_permuted)

#define GKO_DECLARE_CSR_INV_ROW_PERMUTE_KERNEL(ValueType, IndexType,          \
                                               RowPtrType)                    \
    void inv_row_permute(                                                     \
        std::shared_ptr<const DefaultExecutor> exec,                          \
        const IndexType* permutation_indices,                                 \
        matrix::view::csr<const ValueType, const IndexType, const RowPtrType> \
            orig,                                                             \
        matrix::view::csr<ValueType, IndexType, RowPtrType> row_permuted)

#define GKO_DECLARE_CSR_INV_COL_PERMUTE_KERNEL(ValueType, IndexType,          \
                                               RowPtrType)                    \
    void inv_col_permute(                                                     \
        std::shared_ptr<const DefaultExecutor> exec,                          \
        const IndexType* permutation_indices,                                 \
        matrix::view::csr<const ValueType, const IndexType, const RowPtrType> \
            orig,                                                             \
        matrix::view::csr<ValueType, IndexType, RowPtrType> col_permuted)

#define GKO_DECLARE_CSR_INV_NONSYMM_PERMUTE_KERNEL(ValueType, IndexType,      \
                                                   RowPtrType)                \
    void inv_nonsymm_permute(                                                 \
        std::shared_ptr<const DefaultExecutor> exec,                          \
        const IndexType* row_permutation_indices,                             \
        const IndexType* column_permutation_indices,                          \
        matrix::view::csr<const ValueType, const IndexType, const RowPtrType> \
            orig,                                                             \
        matrix::view::csr<ValueType, IndexType, RowPtrType> permuted)

#define GKO_DECLARE_CSR_INV_SYMM_SCALE_PERMUTE_KERNEL(ValueType, IndexType,   \
                                                      RowPtrType)             \
    void inv_symm_scale_permute(                                              \
        std::shared_ptr<const DefaultExecutor> exec, const ValueType* scale,  \
        const IndexType* permutation_indices,                                 \
        matrix::view::csr<const ValueType, const IndexType, const RowPtrType> \
            orig,                                                             \
        matrix::view::csr<ValueType, IndexType, RowPtrType> permuted)

#define GKO_DECLARE_CSR_ROW_SCALE_PERMUTE_KERNEL(ValueType, IndexType,        \
                                                 RowPtrType)                  \
    void row_scale_permute(                                                   \
        std::shared_ptr<const DefaultExecutor> exec, const ValueType* scale,  \
        const IndexType* permutation_indices,                                 \
        matrix::view::csr<const ValueType, const IndexType, const RowPtrType> \
            orig,                                                             \
        matrix::view::csr<ValueType, IndexType, RowPtrType> row_permuted)

#define GKO_DECLARE_CSR_INV_ROW_SCALE_PERMUTE_KERNEL(ValueType, IndexType,    \
                                                     RowPtrType)              \
    void inv_row_scale_permute(                                               \
        std::shared_ptr<const DefaultExecutor> exec, const ValueType* scale,  \
        const IndexType* permutation_indices,                                 \
        matrix::view::csr<const ValueType, const IndexType, const RowPtrType> \
            orig,                                                             \
        matrix::view::csr<ValueType, IndexType, RowPtrType> row_permuted)

#define GKO_DECLARE_CSR_INV_COL_SCALE_PERMUTE_KERNEL(ValueType, IndexType,    \
                                                     RowPtrType)              \
    void inv_col_scale_permute(                                               \
        std::shared_ptr<const DefaultExecutor> exec, const ValueType* scale,  \
        const IndexType* permutation_indices,                                 \
        matrix::view::csr<const ValueType, const IndexType, const RowPtrType> \
            orig,                                                             \
        matrix::view::csr<ValueType, IndexType, RowPtrType> col_permuted)

#define GKO_DECLARE_CSR_INV_NONSYMM_SCALE_PERMUTE_KERNEL(ValueType, IndexType, \
                                                         RowPtrType)           \
    void inv_nonsymm_scale_permute(                                            \
        std::shared_ptr<const DefaultExecutor> exec,                           \
        const ValueType* row_scale, const IndexType* row_permutation_indices,  \
        const ValueType* column_scale,                                         \
        const IndexType* column_permutation_indices,                           \
        matrix::view::csr<const ValueType, const IndexType, const RowPtrType>  \
            orig,                                                              \
        matrix::view::csr<ValueType, IndexType, RowPtrType> col_permuted)

#define GKO_DECLARE_CSR_CALC_NNZ_PER_ROW_IN_SPAN_KERNEL(ValueType, IndexType, \
                                                        RowPtrType)           \
    void calculate_nonzeros_per_row_in_span(                                  \
        std::shared_ptr<const DefaultExecutor> exec,                          \
        matrix::view::csr<const ValueType, const IndexType, const RowPtrType> \
            source,                                                           \
        const span& row_span, const span& col_span,                           \
        array<RowPtrType>& row_nnz)

#define GKO_DECLARE_CSR_CALC_NNZ_PER_ROW_IN_INDEX_SET_KERNEL(                 \
    ValueType, IndexType, RowPtrType)                                         \
    void calculate_nonzeros_per_row_in_index_set(                             \
        std::shared_ptr<const DefaultExecutor> exec,                          \
        matrix::view::csr<const ValueType, const IndexType, const RowPtrType> \
            source,                                                           \
        const gko::index_set<IndexType>& row_index_set,                       \
        const gko::index_set<IndexType>& col_index_set, RowPtrType* row_nnz)

#define GKO_DECLARE_CSR_COMPUTE_SUB_MATRIX_KERNEL(ValueType, IndexType,       \
                                                  RowPtrType)                 \
    void compute_submatrix(                                                   \
        std::shared_ptr<const DefaultExecutor> exec,                          \
        matrix::view::csr<const ValueType, const IndexType, const RowPtrType> \
            source,                                                           \
        gko::span row_span, gko::span col_span,                               \
        matrix::view::csr<ValueType, IndexType, RowPtrType> result)

#define GKO_DECLARE_CSR_COMPUTE_SUB_MATRIX_FROM_INDEX_SET_KERNEL(             \
    ValueType, IndexType, RowPtrType)                                         \
    void compute_submatrix_from_index_set(                                    \
        std::shared_ptr<const DefaultExecutor> exec,                          \
        matrix::view::csr<const ValueType, const IndexType, const RowPtrType> \
            source,                                                           \
        const gko::index_set<IndexType>& row_index_set,                       \
        const gko::index_set<IndexType>& col_index_set,                       \
        matrix::view::csr<ValueType, IndexType, RowPtrType> result)

#define GKO_DECLARE_CSR_SORT_BY_COLUMN_INDEX(ValueType, IndexType, RowPtrType) \
    void sort_by_column_index(                                                 \
        std::shared_ptr<const DefaultExecutor> exec,                           \
        matrix::view::csr<ValueType, IndexType, RowPtrType> to_sort)

#define GKO_DECLARE_CSR_IS_SORTED_BY_COLUMN_INDEX(ValueType, IndexType,       \
                                                  RowPtrType)                 \
    void is_sorted_by_column_index(                                           \
        std::shared_ptr<const DefaultExecutor> exec,                          \
        matrix::view::csr<const ValueType, const IndexType, const RowPtrType> \
            to_check,                                                         \
        bool& is_sorted)

#define GKO_DECLARE_CSR_EXTRACT_DIAGONAL(ValueType, IndexType, RowPtrType)    \
    void extract_diagonal(                                                    \
        std::shared_ptr<const DefaultExecutor> exec,                          \
        matrix::view::csr<const ValueType, const IndexType, const RowPtrType> \
            orig,                                                             \
        matrix::Diagonal<ValueType>* diag)

#define GKO_DECLARE_CSR_SCALE_KERNEL(ValueType, IndexType, RowPtrType) \
    void scale(std::shared_ptr<const DefaultExecutor> exec,            \
               matrix::view::dense<const ValueType> alpha,             \
               matrix::view::csr<ValueType, IndexType, RowPtrType> to_scale)

#define GKO_DECLARE_CSR_INV_SCALE_KERNEL(ValueType, IndexType, RowPtrType) \
    void inv_scale(                                                        \
        std::shared_ptr<const DefaultExecutor> exec,                       \
        matrix::view::dense<const ValueType> alpha,                        \
        matrix::view::csr<ValueType, IndexType, RowPtrType> to_scale)

#define GKO_DECLARE_CSR_CHECK_DIAGONAL_ENTRIES_EXIST(ValueType, IndexType,    \
                                                     RowPtrType)              \
    void check_diagonal_entries_exist(                                        \
        std::shared_ptr<const DefaultExecutor> exec,                          \
        matrix::view::csr<const ValueType, const IndexType, const RowPtrType> \
            mtx,                                                              \
        bool& has_all_diags)

#define GKO_DECLARE_CSR_ADD_SCALED_IDENTITY_KERNEL(ValueType, IndexType, \
                                                   RowPtrType)           \
    void add_scaled_identity(                                            \
        std::shared_ptr<const DefaultExecutor> exec,                     \
        matrix::view::dense<const ValueType> alpha,                      \
        matrix::view::dense<const ValueType> beta,                       \
        matrix::view::csr<ValueType, IndexType, RowPtrType> mtx)

#define GKO_DECLARE_CSR_COMPUTE_LOAD_BALANCE_SROW_KERNEL(IndexType,  \
                                                         RowPtrType) \
    void compute_load_balance_srow(                                  \
        std::shared_ptr<const DefaultExecutor> exec,                 \
        const RowPtrType* row_ptrs, size_type num_rows,              \
        size_type num_stored_elements, int warp_size, array<IndexType>& srow)

#define GKO_DECLARE_CSR_BUILD_LOOKUP_OFFSETS_KERNEL(IndexType, RowPtrType)   \
    void build_lookup_offsets(std::shared_ptr<const DefaultExecutor> exec,   \
                              const RowPtrType* row_ptrs,                    \
                              const IndexType* col_idxs, size_type num_rows, \
                              matrix::csr::sparsity_type allowed,            \
                              RowPtrType* storage_offsets)

#define GKO_DECLARE_CSR_BUILD_LOOKUP_KERNEL(IndexType, RowPtrType)            \
    void build_lookup(std::shared_ptr<const DefaultExecutor> exec,            \
                      const RowPtrType* row_ptrs, const IndexType* col_idxs,  \
                      size_type num_rows, matrix::csr::sparsity_type allowed, \
                      const RowPtrType* storage_offsets, int64* row_desc,     \
                      int32* storage)

#define GKO_DECLARE_CSR_BENCHMARK_LOOKUP_KERNEL(IndexType, RowPtrType)   \
    void benchmark_lookup(std::shared_ptr<const DefaultExecutor> exec,   \
                          const RowPtrType* row_ptrs,                    \
                          const IndexType* col_idxs, size_type num_rows, \
                          const RowPtrType* storage_offsets,             \
                          const int64* row_desc, const int32* storage,   \
                          IndexType sample_size, RowPtrType* result)


#define GKO_DECLARE_CSR_ROW_WISE_ABSOLUTE_SUM(ValueType, IndexType,           \
                                              RowPtrType)                     \
    void row_wise_absolute_sum(                                               \
        std::shared_ptr<const DefaultExecutor> exec,                          \
        matrix::view::csr<const ValueType, const IndexType, const RowPtrType> \
            orig,                                                             \
        array<ValueType>& sum)


#define GKO_DECLARE_ALL_AS_TEMPLATES                                           \
    template <typename MatrixValueType, typename InputValueType,               \
              typename OutputValueType, typename IndexType,                    \
              typename RowPtrType>                                             \
    GKO_DECLARE_CSR_SPMV_KERNEL(MatrixValueType, InputValueType,               \
                                OutputValueType, IndexType, RowPtrType);       \
    template <typename MatrixValueType, typename InputValueType,               \
              typename OutputValueType, typename IndexType,                    \
              typename RowPtrType>                                             \
    GKO_DECLARE_CSR_ADVANCED_SPMV_KERNEL(MatrixValueType, InputValueType,      \
                                         OutputValueType, IndexType,           \
                                         RowPtrType);                          \
    template <typename ValueType, typename IndexType, typename RowPtrType>     \
    GKO_DECLARE_CSR_SPGEMM_KERNEL(ValueType, IndexType, RowPtrType);           \
    template <typename ValueType, typename IndexType, typename RowPtrType>     \
    GKO_DECLARE_CSR_ADVANCED_SPGEMM_KERNEL(ValueType, IndexType, RowPtrType);  \
    template <typename ValueType, typename IndexType, typename RowPtrType>     \
    GKO_DECLARE_CSR_SPGEMM_REUSE_KERNEL(ValueType, IndexType, RowPtrType);     \
    template <typename ValueType, typename IndexType, typename RowPtrType>     \
    GKO_DECLARE_CSR_ADVANCED_SPGEMM_REUSE_KERNEL(ValueType, IndexType,         \
                                                 RowPtrType);                  \
    template <typename ValueType, typename IndexType, typename RowPtrType>     \
    GKO_DECLARE_CSR_SPGEAM_NUMERIC_KERNEL(ValueType, IndexType, RowPtrType);   \
    template <typename ValueType, typename IndexType, typename RowPtrType>     \
    GKO_DECLARE_CSR_SPGEAM_KERNEL(ValueType, IndexType, RowPtrType);           \
    template <typename ValueType, typename IndexType, typename RowPtrType>     \
    GKO_DECLARE_CSR_FILL_IN_DENSE_KERNEL(ValueType, IndexType, RowPtrType);    \
    template <typename ValueType, typename IndexType, typename RowPtrType>     \
    GKO_DECLARE_CSR_CONVERT_TO_SELLP_KERNEL(ValueType, IndexType, RowPtrType); \
    template <typename ValueType, typename IndexType, typename RowPtrType>     \
    GKO_DECLARE_CSR_CONVERT_TO_HYBRID_KERNEL(ValueType, IndexType,             \
                                             RowPtrType);                      \
    template <typename ValueType, typename IndexType, typename RowPtrType>     \
    GKO_DECLARE_CSR_CONVERT_TO_ELL_KERNEL(ValueType, IndexType, RowPtrType);   \
    template <typename ValueType, typename IndexType, typename RowPtrType>     \
    GKO_DECLARE_CSR_CONVERT_TO_FBCSR_KERNEL(ValueType, IndexType, RowPtrType); \
    template <typename ValueType, typename IndexType, typename RowPtrType>     \
    GKO_DECLARE_CSR_TRANSPOSE_KERNEL(ValueType, IndexType, RowPtrType);        \
    template <typename ValueType, typename IndexType, typename RowPtrType>     \
    GKO_DECLARE_CSR_CONJ_TRANSPOSE_KERNEL(ValueType, IndexType, RowPtrType);   \
    template <typename ValueType, typename IndexType, typename RowPtrType>     \
    GKO_DECLARE_CSR_INV_SYMM_PERMUTE_KERNEL(ValueType, IndexType, RowPtrType); \
    template <typename ValueType, typename IndexType, typename RowPtrType>     \
    GKO_DECLARE_CSR_ROW_PERMUTE_KERNEL(ValueType, IndexType, RowPtrType);      \
    template <typename ValueType, typename IndexType, typename RowPtrType>     \
    GKO_DECLARE_CSR_INV_ROW_PERMUTE_KERNEL(ValueType, IndexType, RowPtrType);  \
    template <typename ValueType, typename IndexType, typename RowPtrType>     \
    GKO_DECLARE_CSR_INV_COL_PERMUTE_KERNEL(ValueType, IndexType, RowPtrType);  \
    template <typename ValueType, typename IndexType, typename RowPtrType>     \
    GKO_DECLARE_CSR_INV_NONSYMM_PERMUTE_KERNEL(ValueType, IndexType,           \
                                               RowPtrType);                    \
    template <typename ValueType, typename IndexType, typename RowPtrType>     \
    GKO_DECLARE_CSR_INV_SYMM_SCALE_PERMUTE_KERNEL(ValueType, IndexType,        \
                                                  RowPtrType);                 \
    template <typename ValueType, typename IndexType, typename RowPtrType>     \
    GKO_DECLARE_CSR_ROW_SCALE_PERMUTE_KERNEL(ValueType, IndexType,             \
                                             RowPtrType);                      \
    template <typename ValueType, typename IndexType, typename RowPtrType>     \
    GKO_DECLARE_CSR_INV_ROW_SCALE_PERMUTE_KERNEL(ValueType, IndexType,         \
                                                 RowPtrType);                  \
    template <typename ValueType, typename IndexType, typename RowPtrType>     \
    GKO_DECLARE_CSR_INV_COL_SCALE_PERMUTE_KERNEL(ValueType, IndexType,         \
                                                 RowPtrType);                  \
    template <typename ValueType, typename IndexType, typename RowPtrType>     \
    GKO_DECLARE_CSR_INV_NONSYMM_SCALE_PERMUTE_KERNEL(ValueType, IndexType,     \
                                                     RowPtrType);              \
    template <typename ValueType, typename IndexType, typename RowPtrType>     \
    GKO_DECLARE_CSR_CALC_NNZ_PER_ROW_IN_SPAN_KERNEL(ValueType, IndexType,      \
                                                    RowPtrType);               \
    template <typename ValueType, typename IndexType, typename RowPtrType>     \
    GKO_DECLARE_CSR_COMPUTE_SUB_MATRIX_KERNEL(ValueType, IndexType,            \
                                              RowPtrType);                     \
    template <typename ValueType, typename IndexType, typename RowPtrType>     \
    GKO_DECLARE_CSR_CALC_NNZ_PER_ROW_IN_INDEX_SET_KERNEL(ValueType, IndexType, \
                                                         RowPtrType);          \
    template <typename ValueType, typename IndexType, typename RowPtrType>     \
    GKO_DECLARE_CSR_COMPUTE_SUB_MATRIX_FROM_INDEX_SET_KERNEL(                  \
        ValueType, IndexType, RowPtrType);                                     \
    template <typename ValueType, typename IndexType, typename RowPtrType>     \
    GKO_DECLARE_CSR_SORT_BY_COLUMN_INDEX(ValueType, IndexType, RowPtrType);    \
    template <typename ValueType, typename IndexType, typename RowPtrType>     \
    GKO_DECLARE_CSR_IS_SORTED_BY_COLUMN_INDEX(ValueType, IndexType,            \
                                              RowPtrType);                     \
    template <typename ValueType, typename IndexType, typename RowPtrType>     \
    GKO_DECLARE_CSR_EXTRACT_DIAGONAL(ValueType, IndexType, RowPtrType);        \
    template <typename ValueType, typename IndexType, typename RowPtrType>     \
    GKO_DECLARE_CSR_SCALE_KERNEL(ValueType, IndexType, RowPtrType);            \
    template <typename ValueType, typename IndexType, typename RowPtrType>     \
    GKO_DECLARE_CSR_INV_SCALE_KERNEL(ValueType, IndexType, RowPtrType);        \
    template <typename ValueType, typename IndexType, typename RowPtrType>     \
    GKO_DECLARE_CSR_CHECK_DIAGONAL_ENTRIES_EXIST(ValueType, IndexType,         \
                                                 RowPtrType);                  \
    template <typename ValueType, typename IndexType, typename RowPtrType>     \
    GKO_DECLARE_CSR_ADD_SCALED_IDENTITY_KERNEL(ValueType, IndexType,           \
                                               RowPtrType);                    \
    template <typename IndexType, typename RowPtrType>                         \
    GKO_DECLARE_CSR_COMPUTE_LOAD_BALANCE_SROW_KERNEL(IndexType, RowPtrType);   \
    template <typename IndexType, typename RowPtrType>                         \
    GKO_DECLARE_CSR_BUILD_LOOKUP_OFFSETS_KERNEL(IndexType, RowPtrType);        \
    template <typename IndexType, typename RowPtrType>                         \
    GKO_DECLARE_CSR_BUILD_LOOKUP_KERNEL(IndexType, RowPtrType);                \
    template <typename IndexType, typename RowPtrType>                         \
    GKO_DECLARE_CSR_BENCHMARK_LOOKUP_KERNEL(IndexType, RowPtrType);            \
    template <typename ValueType, typename IndexType, typename RowPtrType>     \
    GKO_DECLARE_CSR_ROW_WISE_ABSOLUTE_SUM(ValueType, IndexType, RowPtrType)


GKO_DECLARE_FOR_ALL_EXECUTOR_NAMESPACES(csr, GKO_DECLARE_ALL_AS_TEMPLATES);


#undef GKO_DECLARE_ALL_AS_TEMPLATES


}  // namespace kernels
}  // namespace gko


#endif  // GKO_CORE_MATRIX_CSR_KERNELS_HPP_
