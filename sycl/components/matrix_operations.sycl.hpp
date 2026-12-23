// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_SYCL_COMPONENTS_MATRIX_OPERATIONS_SYCL_HPP_
#define GKO_SYCL_COMPONENTS_MATRIX_OPERATIONS_SYCL_HPP_


#include <ginkgo/core/base/math.hpp>


namespace gko {
namespace kernels {
namespace sycl {


/**
 * @internal
 *
 * Computes the infinity norm of a column-major matrix.
 */
template <typename ValueType>
remove_complex<ValueType> compute_inf_norm(
    size_type num_rows, size_type num_cols, const ValueType* matrix,
    size_type stride) GKO_NOT_IMPLEMENTED;


}  // namespace sycl
}  // namespace kernels
}  // namespace gko


#endif  // GKO_SYCL_COMPONENTS_MATRIX_OPERATIONS_SYCL_HPP_
