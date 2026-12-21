// SPDX-FileCopyrightText: 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_CORE_MATRIX_VECTOR_COLLECTION_HPP_
#define GKO_CORE_MATRIX_VECTOR_COLLECTION_HPP_


#include <ginkgo/core/base/dim.hpp>
#include <ginkgo/core/base/types.hpp>
#include <ginkgo/core/matrix/device_views.hpp>


namespace gko {
namespace matrix {
namespace view {


/**
 * Non-owning view of a collection of dense vectors with the same size and
 * stride, to be used inside device kernels.
 *
 * @tparam ValueType  the value type used to store vector entries.
 */
template <typename ValueType>
struct vector_collection {
    size_type size;
    dim<2> element_size;
    size_type stride;
    ValueType* const* values;

    constexpr vector_collection(size_type size, dim<2> element_size,
                                size_type stride, ValueType* const* values)
        : size{size}, element_size{element_size}, stride{stride}, values{values}
    {}

    constexpr auto at(size_type index) const -> dense<ValueType>
    {
        GKO_ASSERT(index < size);
        return {element_size, stride, values[index]};
    }

    constexpr auto operator()(size_type index, size_type row,
                              size_type col) const -> ValueType&
    {
        auto elem = at(index);
        return elem(row, col);
    }
};


}  // namespace view
}  // namespace matrix
}  // namespace gko


#endif  // GKO_CORE_MATRIX_VECTOR_COLLECTION_HPP_
