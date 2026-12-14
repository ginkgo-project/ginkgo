// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "ginkgo/core/reorder/scaled_reordered.hpp"

#include <utility>

#include <ginkgo/core/matrix/csr.hpp>
#include <ginkgo/core/matrix/permutation.hpp>


namespace gko {
namespace experimental {
namespace reorder {


template <typename ValueType, typename IndexType>
void ScaledReordered<ValueType, IndexType>::apply_impl(
    const AbstractMultiVector* b, AbstractMultiVector* x) const
{
    auto exec = this->get_executor();
    auto converted_b = b->as_precision(precision_v<ValueType>);
    auto converted_x = x->as_precision(precision_v<ValueType>);
    auto vecs = this->set_cache_to(converted_b.get(), converted_x.get());
    auto inner_b = vecs.b;
    auto inner_x = vecs.x;
    auto intermediate = vecs.intermediate;

    // Preprocess the input vectors before applying the inner operator.
    if (row_scaling_) {
        row_scaling_->apply(inner_b, intermediate);
        std::swap(inner_b, intermediate);
    }
    // Col scaling for x is only necessary if the inner operator uses an
    // initial guess. Otherwise x is overwritten anyway.
    if (col_scaling_ && inner_operator_->apply_uses_initial_guess()) {
        col_scaling_->inverse_apply(inner_x, intermediate);
        std::swap(inner_x, intermediate);
    }
    if (permutation_array_.get_size() > 0) {
        inner_b->row_permute(&permutation_array_, intermediate);
        std::swap(inner_b, intermediate);
        if (inner_operator_->apply_uses_initial_guess()) {
            inner_x->row_permute(&permutation_array_, intermediate);
            std::swap(inner_x, intermediate);
        }
    }

    inner_operator_->apply(inner_b, inner_x);

    // Permute and scale the solution vector back.
    if (permutation_array_.get_size() > 0) {
        inner_x->inverse_row_permute(&permutation_array_, intermediate);
        std::swap(inner_x, intermediate);
    }
    if (col_scaling_) {
        col_scaling_->apply(inner_x, intermediate);
        std::swap(inner_x, intermediate);
    }
    // @todo: this needs two copies in the mixed precision case:
    //        inner->converted and converted->x
    converted_x->copy_from(inner_x);
}


template <typename ValueType, typename IndexType>
void ScaledReordered<ValueType, IndexType>::apply_impl(
    const AbstractMultiVector* alpha, const AbstractMultiVector* b,
    const AbstractMultiVector* beta, AbstractMultiVector* x) const
{
    auto x_clone = x->clone();
    this->apply_impl(b, x_clone.get());
    x->scale(beta);
    x->add_scaled(alpha, x_clone);
}


#define GKO_DECLARE_SCALED_REORDERED(ValueType, IndexType) \
    class ScaledReordered<ValueType, IndexType>
GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(GKO_DECLARE_SCALED_REORDERED);


}  // namespace reorder
}  // namespace experimental
}  // namespace gko
