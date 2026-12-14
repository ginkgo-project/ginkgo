// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_CORE_PRECONDITIONER_ISAI_KERNELS_HPP_
#define GKO_CORE_PRECONDITIONER_ISAI_KERNELS_HPP_


#include <ginkgo/core/matrix/csr.hpp>
#include <ginkgo/core/matrix/device_views.hpp>
#include <ginkgo/core/preconditioner/isai.hpp>

#include "core/base/kernel_declaration.hpp"


namespace gko {
namespace kernels {


#define GKO_DECLARE_ISAI_GENERATE_TRI_INVERSE_KERNEL(ValueType, IndexType) \
    void generate_tri_inverse(                                             \
        std::shared_ptr<const DefaultExecutor> exec,                       \
        matrix::view::csr<const ValueType, const IndexType> input,         \
        matrix::view::csr<ValueType, IndexType> inverse,                   \
        IndexType* excess_rhs_ptrs, IndexType* excess_nz_ptrs, bool lower)

#define GKO_DECLARE_ISAI_GENERATE_GENERAL_INVERSE_KERNEL(ValueType, IndexType) \
    void generate_general_inverse(                                             \
        std::shared_ptr<const DefaultExecutor> exec,                           \
        matrix::view::csr<const ValueType, const IndexType> input,             \
        matrix::view::csr<ValueType, IndexType> inverse,                       \
        IndexType* excess_rhs_ptrs, IndexType* excess_nz_ptrs)

#define GKO_DECLARE_ISAI_GENERATE_EXCESS_SYSTEM_KERNEL(ValueType, IndexType) \
    void generate_excess_system(                                             \
        std::shared_ptr<const DefaultExecutor> exec,                         \
        matrix::view::csr<const ValueType, const IndexType> input,           \
        matrix::view::csr<const ValueType, const IndexType> inverse,         \
        const IndexType* excess_rhs_ptrs, const IndexType* excess_nz_ptrs,   \
        matrix::view::csr<ValueType, IndexType> excess_system,               \
        matrix::view::dense<ValueType> excess_rhs, size_type e_start,        \
        size_type e_end)

#define GKO_DECLARE_ISAI_SCATTER_EXCESS_SOLUTION_KERNEL(ValueType, IndexType) \
    void scatter_excess_solution(                                             \
        std::shared_ptr<const DefaultExecutor> exec,                          \
        const IndexType* excess_rhs_ptrs,                                     \
        matrix::view::dense<const ValueType> excess_solution,                 \
        matrix::view::csr<ValueType, IndexType> inverse, size_type e_start,   \
        size_type e_end)

// workspace_bytes bounds the device workspace of long rows, 0 lets the kernel
// choose; reference and OpenMP ignore it, device tests pass small values.
#define GKO_DECLARE_ISAI_GENERATE_SPD_INVERSE_KERNEL(ValueType, IndexType) \
    void generate_spd_inverse(                                             \
        std::shared_ptr<const DefaultExecutor> exec,                       \
        matrix::view::csr<const ValueType, const IndexType> input,         \
        matrix::view::csr<ValueType, IndexType> inverse,                   \
        size_type workspace_bytes)

#define GKO_DECLARE_ISAI_GENERATE_SPD_INVERSE_ROWWISE_KERNEL(ValueType, \
                                                             IndexType) \
    void generate_spd_inverse_rowwise(                                  \
        std::shared_ptr<const DefaultExecutor> exec,                    \
        matrix::view::csr<const ValueType, const IndexType> input,      \
        matrix::view::csr<ValueType, IndexType> inverse,                \
        size_type workspace_bytes)

#define GKO_DECLARE_ISAI_COMPUTE_FILTER_WEIGHTS_KERNEL(ValueType, IndexType) \
    void compute_filter_weights(                                             \
        std::shared_ptr<const DefaultExecutor> exec,                         \
        matrix::view::csr<const ValueType, const IndexType> inverse,         \
        const ValueType* diag, ValueType* weights)

#define GKO_DECLARE_ALL_AS_TEMPLATES                                        \
    constexpr int row_size_limit = 32;                                      \
    template <typename ValueType, typename IndexType>                       \
    GKO_DECLARE_ISAI_GENERATE_TRI_INVERSE_KERNEL(ValueType, IndexType);     \
    template <typename ValueType, typename IndexType>                       \
    GKO_DECLARE_ISAI_GENERATE_GENERAL_INVERSE_KERNEL(ValueType, IndexType); \
    template <typename ValueType, typename IndexType>                       \
    GKO_DECLARE_ISAI_GENERATE_EXCESS_SYSTEM_KERNEL(ValueType, IndexType);   \
    template <typename ValueType, typename IndexType>                       \
    GKO_DECLARE_ISAI_SCATTER_EXCESS_SOLUTION_KERNEL(ValueType, IndexType);  \
    template <typename ValueType, typename IndexType>                       \
    GKO_DECLARE_ISAI_GENERATE_SPD_INVERSE_KERNEL(ValueType, IndexType);     \
    template <typename ValueType, typename IndexType>                       \
    GKO_DECLARE_ISAI_GENERATE_SPD_INVERSE_ROWWISE_KERNEL(ValueType,         \
                                                         IndexType);        \
    template <typename ValueType, typename IndexType>                       \
    GKO_DECLARE_ISAI_COMPUTE_FILTER_WEIGHTS_KERNEL(ValueType, IndexType)


GKO_DECLARE_FOR_ALL_EXECUTOR_NAMESPACES(isai, GKO_DECLARE_ALL_AS_TEMPLATES);


#undef GKO_DECLARE_ALL_AS_TEMPLATES


}  // namespace kernels
}  // namespace gko


#endif  // GKO_CORE_PRECONDITIONER_ISAI_KERNELS_HPP_
