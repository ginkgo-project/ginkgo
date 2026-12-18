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


template <typename ValueType>
VectorCollection<ValueType>* workspace::create_or_get_vector_collection(
    int id, ptr_param<const AbstractMultiVector> blueprint,
    size_type collection_size)
{
    GKO_ASSERT(id >= 0 && id < vector_collections_.size());
    auto& any_vc = vector_collections_[id];
    if (any_vc.empty()) {
        auto result =
            any_vc.template init<ValueType>(blueprint, collection_size);
        return result;
    }
    // vector collection types should not change!
    GKO_ASSERT(any_vc.template contains<ValueType>());
    auto vc = any_vc.template get<ValueType>();

    if (vc->get_size() != collection_size ||
        vc->get_element_size() != blueprint->get_size() ||
        (collection_size > 0 && typeid(*vc->at(0)) != typeid(*blueprint))) {
        any_vc.clear();
        auto result =
            any_vc.template init<ValueType>(blueprint, collection_size);
        return result;
    }

    return vc;
}

#define GKO_DECLARE_WORKSPACE_CREATE_OR_GET_VECTOR_COLLECTION(ValueType)     \
    VectorCollection<ValueType>* workspace::create_or_get_vector_collection( \
        int id, ptr_param<const AbstractMultiVector> blueprint,              \
        size_type collection_size)

GKO_INSTANTIATE_FOR_EACH_VALUE_TYPE(
    GKO_DECLARE_WORKSPACE_CREATE_OR_GET_VECTOR_COLLECTION);


}  // namespace detail
}  // namespace solver
}  // namespace gko
