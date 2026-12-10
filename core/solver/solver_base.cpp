// SPDX-FileCopyrightText: 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "core/solver/solver_base.hpp"

#include "core/base/vector_collection.hpp"


namespace gko {
namespace solver {
namespace detail {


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


template <typename ValueType>
VectorCollection<ValueType>*
SolverBaseLinOp::create_workspace_vector_collection(
    int id, ptr_param<const AbstractMultiVector> vec,
    size_type collection_size) const
{
    return workspace_.create_or_get_vector_collection<ValueType>(
        id, vec, collection_size);
}


#define GKO_DECLARE_SOLVER_BASE_CREATE_WORKSPACE_VECTOR_COLLECTION(ValueType) \
    VectorCollection<ValueType>*                                              \
    SolverBaseLinOp::create_workspace_vector_collection(                      \
        int id, ptr_param<const AbstractMultiVector> vec,                     \
        size_type collection_size) const

GKO_INSTANTIATE_FOR_EACH_VALUE_TYPE(
    GKO_DECLARE_SOLVER_BASE_CREATE_WORKSPACE_VECTOR_COLLECTION);


}  // namespace detail
}  // namespace solver
}  // namespace gko
