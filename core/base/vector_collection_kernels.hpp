// SPDX-FileCopyrightText: 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#pragma once


#include "core/matrix/vector_collection.hpp"

#include <ginkgo/core/base/executor.hpp>
#include <ginkgo/core/base/math.hpp>
#include <ginkgo/core/matrix/device_views.hpp>

#include "core/base/kernel_declaration.hpp"


namespace gko {
namespace kernels {


/**
 * Computes the column-wise 2-norms of all vectors in the collection.
 * The result is a single row with `basis.size * basis.element_size[1]`
 * entries, where the norm of column `j` of vector `l` is stored at
 * `result(0, l * basis.element_size[1] + j)`.
 */
#define GKO_DECLARE_VECTOR_COLLECTION_NORM2(ValueType)                         \
    void compute_norm2(std::shared_ptr<const DefaultExecutor> exec,            \
                       matrix::view::vector_collection<const ValueType> basis, \
                       matrix::view::dense<remove_complex<ValueType>> result,  \
                       array<char>& tmp)

/**
 * Computes the column-wise squared 2-norms of all vectors in the collection.
 * The result layout is the same as for compute_norm2.
 */
#define GKO_DECLARE_VECTOR_COLLECTION_SQUARED_NORM2(ValueType)  \
    void compute_squared_norm2(                                 \
        std::shared_ptr<const DefaultExecutor> exec,            \
        matrix::view::vector_collection<const ValueType> basis, \
        matrix::view::dense<remove_complex<ValueType>> result,  \
        array<char>& tmp)


#define GKO_DECLARE_ALL_AS_TEMPLATES                \
    template <typename ValueType>                   \
    GKO_DECLARE_VECTOR_COLLECTION_NORM2(ValueType); \
    template <typename ValueType>                   \
    GKO_DECLARE_VECTOR_COLLECTION_SQUARED_NORM2(ValueType)

GKO_DECLARE_FOR_ALL_EXECUTOR_NAMESPACES(vector_collection,
                                        GKO_DECLARE_ALL_AS_TEMPLATES);

#undef GKO_DECLARE_ALL_AS_TEMPLATES


}  // namespace kernels
}  // namespace gko
