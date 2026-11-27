// SPDX-FileCopyrightText: 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <ginkgo/core/base/multivector.hpp>
#include <ginkgo/core/base/polymorphic_object.hpp>
#include <ginkgo/core/base/range.hpp>
#include <ginkgo/core/matrix/device_views.hpp>

#include "allocator.hpp"
#include "index_range.hpp"


namespace gko {
namespace matrix::view {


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


}  // namespace matrix::view


template <typename ValueType>
class VectorCollection : public PolymorphicObject {
public:
    using device_view = matrix::view::vector_collection<ValueType>;
    using const_device_view = matrix::view::vector_collection<const ValueType>;

    static auto create_with_config_of(
        ptr_param<const AbstractMultiVector> blueprint,
        size_type collection_size) -> std::unique_ptr<VectorCollection>
    {
        return std::unique_ptr<VectorCollection>(
            new VectorCollection(blueprint, collection_size));
    }

    auto at(size_type index) -> AbstractMultiVector*
    {
        return vectors_.at(index).get();
    }

    auto at(size_type index) const -> const AbstractMultiVector*
    {
        return vectors_.at(index).get();
    }

    auto get_size() const -> size_type { return size_; }

    auto get_element_size() const -> dim<2> { return element_size_; }

    device_view get_device_view()
    {
        auto stride = size_ > 0
                          ? vectors_.front()
                                ->template get_local_device_view<ValueType>()
                                .stride
                          : 0;
        return {size_, element_size_, stride, vectors_ptrs_.get_data()};
    }

    const_device_view get_device_view() const
    {
        auto stride = size_ > 0
                          ? vectors_.front()
                                ->template get_local_device_view<ValueType>()
                                .stride
                          : 0;
        return {size_, element_size_, stride, vectors_ptrs_.get_const_data()};
    }

private:
    VectorCollection(ptr_param<const AbstractMultiVector> blueprint,
                     size_type collection_size)
        : PolymorphicObject(blueprint->get_executor()),
          size_{collection_size},
          element_size_{blueprint->get_size()},
          vectors_(this->get_executor()->get_master())
    {
        vector<ValueType*> vectors_ptrs_host(
            this->get_executor()->get_master());
        for (auto _ : irange(static_cast<int64_t>(collection_size))) {
            vectors_.emplace_back(
                AbstractMultiVector::create_with_config_of(blueprint));
            vectors_ptrs_host.push_back(
                vectors_.back()
                    ->template get_local_device_view<ValueType>()
                    .values);
        }
        vectors_ptrs_ =
            array<ValueType*>(this->get_executor(), vectors_ptrs_host.begin(),
                              vectors_ptrs_host.end());
    }

    size_type size_;
    dim<2> element_size_;
    vector<std::unique_ptr<AbstractMultiVector>> vectors_;
    array<ValueType*> vectors_ptrs_;
};


}  // namespace gko
