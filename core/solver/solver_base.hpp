// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_CORE_SOLVER_SOLVER_BASE_HPP_
#define GKO_CORE_SOLVER_SOLVER_BASE_HPP_


#include <ginkgo/core/solver/solver_base.hpp>


namespace gko {
namespace solver {


/**
 * Modify the input vector x by the guess
 *
 * @param b  the right hand side vectors
 * @param x  the input vectors
 * @param guess  the input guess
 */
inline void prepare_initial_guess(const AbstractMultiVector* b,
                                  AbstractMultiVector* x,
                                  initial_guess_mode guess)
{
    if (guess == initial_guess_mode::zero) {
        x->fill(0.0);
    } else if (guess == initial_guess_mode::rhs) {
        x->copy_from(b);
    }
}


namespace detail {


template <typename ValueType>
VectorCollection<ValueType>* any_vector_collection::init(
    ptr_param<const AbstractMultiVector> blueprint, size_type collection_size)
{
    data_ = share(VectorCollection<ValueType>::create_with_config_of(
        blueprint, collection_size));
    return this->get<ValueType>();
}


template <typename ValueType>
VectorCollection<ValueType>* any_vector_collection::get()
{
    return std::any_cast<std::shared_ptr<VectorCollection<ValueType>>>(data_)
        .get();
}


template <typename ValueType>
bool any_vector_collection::contains() const
{
    return data_.type() == typeid(std::shared_ptr<VectorCollection<ValueType>>);
}


inline bool any_vector_collection::empty() const { return !data_.has_value(); }


inline void any_vector_collection::clear() { data_.reset(); }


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


template <typename ValueType>
VectorCollection<ValueType>*
SolverBaseLinOp::create_workspace_vector_collection(
    int id, ptr_param<const AbstractMultiVector> vec,
    size_type collection_size) const
{
    return workspace_.create_or_get_vector_collection<ValueType>(
        id, vec, collection_size);
}


}  // namespace detail
}  // namespace solver
}  // namespace gko


#endif  // GKO_CORE_SOLVER_SOLVER_BASE_HPP_
