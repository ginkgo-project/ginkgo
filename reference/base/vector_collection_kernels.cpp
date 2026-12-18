// SPDX-FileCopyrightText: 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "core/base/vector_collection_kernels.hpp"

#include <ginkgo/core/base/math.hpp>
#include <ginkgo/core/base/types.hpp>


namespace gko {
namespace kernels {
namespace reference {
/**
 * @brief The vector_collection namespace.
 *
 * @ingroup vector_collection
 */
namespace vector_collection {


template <typename ValueType>
void compute_squared_norm2(
    std::shared_ptr<const ReferenceExecutor> exec,
    matrix::view::vector_collection<const ValueType> basis,
    matrix::view::dense<remove_complex<ValueType>> result, array<char>&)
{
    const auto num_cols = basis.element_size[1];
    for (size_type l = 0; l < basis.size; ++l) {
        const auto vec = basis.at(l);
        for (size_type j = 0; j < num_cols; ++j) {
            auto sum = zero<remove_complex<ValueType>>();
            for (size_type i = 0; i < vec.size[0]; ++i) {
                sum += squared_norm(vec(i, j));
            }
            result(0, l * num_cols + j) = sum;
        }
    }
}

GKO_INSTANTIATE_FOR_EACH_VALUE_TYPE(
    GKO_DECLARE_VECTOR_COLLECTION_SQUARED_NORM2);


template <typename ValueType>
void compute_norm2(std::shared_ptr<const ReferenceExecutor> exec,
                   matrix::view::vector_collection<const ValueType> basis,
                   matrix::view::dense<remove_complex<ValueType>> result,
                   array<char>& tmp)
{
    compute_squared_norm2(exec, basis, result, tmp);
    for (size_type j = 0; j < basis.size * basis.element_size[1]; ++j) {
        result(0, j) = sqrt(result(0, j));
    }
}

GKO_INSTANTIATE_FOR_EACH_VALUE_TYPE(GKO_DECLARE_VECTOR_COLLECTION_NORM2);


}  // namespace vector_collection
}  // namespace reference
}  // namespace kernels
}  // namespace gko
