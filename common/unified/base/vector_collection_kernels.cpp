// SPDX-FileCopyrightText: 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "core/base/vector_collection_kernels.hpp"

#include <ginkgo/core/base/math.hpp>

#include "common/unified/base/kernel_launch.hpp"
#include "common/unified/base/kernel_launch_reduction.hpp"


namespace gko {
namespace kernels {
namespace GKO_DEVICE_NAMESPACE {
/**
 * @brief The vector_collection namespace.
 *
 * @ingroup vector_collection
 */
namespace vector_collection {


template <typename ValueType>
void compute_norm2(std::shared_ptr<const DefaultExecutor> exec,
                   matrix::view::vector_collection<const ValueType> basis,
                   matrix::view::dense<remove_complex<ValueType>> result,
                   array<char>& tmp)
{
    run_kernel_col_reduction_cached(
        exec,
        [] GKO_KERNEL(auto row, auto col, auto basis, auto num_cols) {
            return squared_norm(basis(col / num_cols, row, col % num_cols));
        },
        [] GKO_KERNEL(auto a, auto b) { return a + b; },
        [] GKO_KERNEL(auto a) { return sqrt(a); }, remove_complex<ValueType>{},
        result.values,
        dim<2>{basis.element_size[0], basis.size * basis.element_size[1]}, tmp,
        basis, static_cast<int64>(basis.element_size[1]));
}

GKO_INSTANTIATE_FOR_EACH_VALUE_TYPE(GKO_DECLARE_VECTOR_COLLECTION_NORM2);


template <typename ValueType>
void compute_squared_norm2(
    std::shared_ptr<const DefaultExecutor> exec,
    matrix::view::vector_collection<const ValueType> basis,
    matrix::view::dense<remove_complex<ValueType>> result, array<char>& tmp)
{
    run_kernel_col_reduction_cached(
        exec,
        [] GKO_KERNEL(auto row, auto col, auto basis, auto num_cols) {
            return squared_norm(basis(col / num_cols, row, col % num_cols));
        },
        GKO_KERNEL_REDUCE_SUM(remove_complex<ValueType>), result.values,
        dim<2>{basis.element_size[0], basis.size * basis.element_size[1]}, tmp,
        basis, static_cast<int64>(basis.element_size[1]));
}

GKO_INSTANTIATE_FOR_EACH_VALUE_TYPE(
    GKO_DECLARE_VECTOR_COLLECTION_SQUARED_NORM2);


}  // namespace vector_collection
}  // namespace GKO_DEVICE_NAMESPACE
}  // namespace kernels
}  // namespace gko
