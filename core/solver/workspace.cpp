// SPDX-FileCopyrightText: 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include <ginkgo/core/solver/workspace.hpp>

#include "core/base/vector_collection.hpp"

namespace gko {
namespace solver {
namespace detail {


template <typename ValueType>
VectorCollection<ValueType>* any_vector_collection::init(
    ptr_param<const AbstractMultiVector> blueprint, size_type collection_size)
{
    data_ = share(VectorCollection<ValueType>::create_with_config_of(
        blueprint, collection_size));
    return this->get<ValueType>();
}

#define GKO_DECLARE_ANY_VECTOR_COLLECTION_INIT(ValueType)                \
    VectorCollection<ValueType>* any_vector_collection::init<ValueType>( \
        ptr_param<const AbstractMultiVector> blueprint,                  \
        size_type collection_size)

GKO_INSTANTIATE_FOR_EACH_VALUE_TYPE(GKO_DECLARE_ANY_VECTOR_COLLECTION_INIT);


template <typename ValueType>
VectorCollection<ValueType>* any_vector_collection::get()
{
    return std::any_cast<std::shared_ptr<VectorCollection<ValueType>>>(data_)
        .get();
}

#define GKO_DECLARE_ANY_VECTOR_COLLECTION_GET(ValueType) \
    VectorCollection<ValueType>* any_vector_collection::get<ValueType>()

GKO_INSTANTIATE_FOR_EACH_VALUE_TYPE(GKO_DECLARE_ANY_VECTOR_COLLECTION_GET);


template <typename ValueType>
bool any_vector_collection::contains() const
{
    return data_.type() == typeid(std::shared_ptr<VectorCollection<ValueType>>);
}

#define GKO_DECLARE_ANY_VECTOR_COLLECTION_CONTAINS(ValueType) \
    bool any_vector_collection::contains<ValueType>() const

GKO_INSTANTIATE_FOR_EACH_VALUE_TYPE(GKO_DECLARE_ANY_VECTOR_COLLECTION_CONTAINS);


bool any_vector_collection::empty() const { return !data_.has_value(); }


void any_vector_collection::clear() { data_.reset(); }


}  // namespace detail
}  // namespace solver
}  // namespace gko
