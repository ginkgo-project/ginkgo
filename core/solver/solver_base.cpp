// SPDX-FileCopyrightText: 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "core/solver/solver_base.hpp"

#include "core/base/vector_collection.hpp"


namespace gko {
namespace solver {


template <typename ValueType>
VectorCollection<ValueType>* SolverBase::create_workspace_vector_collection(
    int id, ptr_param<const AbstractMultiVector> vec,
    size_type collection_size) const
{
    return workspace_.create_or_get_vector_collection<ValueType>(
        id, vec, collection_size);
}


#define GKO_DECLARE_SOLVER_BASE_CREATE_WORKSPACE_VECTOR_COLLECTION(ValueType) \
    VectorCollection<ValueType>*                                              \
    SolverBase::create_workspace_vector_collection(                           \
        int id, ptr_param<const AbstractMultiVector> vec,                     \
        size_type collection_size) const

GKO_INSTANTIATE_FOR_EACH_VALUE_TYPE(
    GKO_DECLARE_SOLVER_BASE_CREATE_WORKSPACE_VECTOR_COLLECTION);


}  // namespace solver
}  // namespace gko
