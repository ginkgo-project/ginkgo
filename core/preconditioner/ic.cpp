// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "ginkgo/core/preconditioner/ic.hpp"

#include <ginkgo/core/base/types.hpp>
#include <ginkgo/core/base/utils_helper.hpp>
#include <ginkgo/core/config/config.hpp>
#include <ginkgo/core/config/registry.hpp>

#include "core/base/dispatch_helper.hpp"
#include "core/config/config_helper.hpp"
#include "core/config/dispatch.hpp"


namespace gko {
namespace preconditioner {


template <typename ValueType, typename IndexType>
typename Ic<ValueType, IndexType>::parameters_type
Ic<ValueType, IndexType>::parse(const config::pnode& config,
                                const config::registry& context,
                                const config::type_descriptor& td_for_child)

{
    auto params = Ic::build();
    config::config_check_decorator config_check(config);

    if (auto& obj = config_check.get("l_solver")) {
        params.with_l_solver(
            gko::config::parse_or_get_factory<const LinOpFactory>(
                obj, context, td_for_child));
    }
    if (auto& obj = config_check.get("factorization")) {
        params.with_factorization(
            config::parse_or_get_factory<const LinOpFactory>(obj, context,
                                                             td_for_child));
    }

    return params;
}


template <typename ValueType, typename IndexType>
std::unique_ptr<LinOp> Ic<ValueType, IndexType>::transpose() const

{
    std::unique_ptr<transposed_type> transposed{
        new transposed_type{this->get_executor()}};
    transposed->set_size(gko::transpose(this->get_size()));
    transposed->l_solver_ =
        share(as<Transposable>(this->get_lh_solver())->transpose());
    transposed->lh_solver_ =
        share(as<Transposable>(this->get_l_solver())->transpose());

    return std::move(transposed);
}


template <typename ValueType, typename IndexType>
std::unique_ptr<LinOp> Ic<ValueType, IndexType>::conj_transpose() const

{
    std::unique_ptr<transposed_type> transposed{
        new transposed_type{this->get_executor()}};
    transposed->set_size(gko::transpose(this->get_size()));
    transposed->l_solver_ =
        share(as<Transposable>(this->get_lh_solver())->conj_transpose());
    transposed->lh_solver_ =
        share(as<Transposable>(this->get_l_solver())->conj_transpose());

    return std::move(transposed);
}


template <typename ValueType, typename IndexType>
void Ic<ValueType, IndexType>::apply_impl(const AbstractMultiVector* b,
                                          AbstractMultiVector* x) const
{
    auto converted_b = b->as_precision(precision_v<ValueType>);
    auto converted_x = x->as_precision(precision_v<ValueType>);
    auto dense_b = converted_b.get();
    auto dense_x = converted_x.get();

    this->set_cache_to(dense_b);
    l_solver_->apply(dense_b, intermediate_);
    if (lh_solver_->apply_uses_initial_guess()) {
        dense_x->copy_from(intermediate_.get());
    }
    lh_solver_->apply(intermediate_, dense_x);
}


template <typename ValueType, typename IndexType>
void Ic<ValueType, IndexType>::apply_impl(const AbstractMultiVector* alpha,
                                          const AbstractMultiVector* b,
                                          const AbstractMultiVector* beta,
                                          AbstractMultiVector* x) const
{
    auto converted_b = b->as_precision(precision_v<ValueType>);
    auto converted_x = x->as_precision(precision_v<ValueType>);
    auto dense_b = converted_b.get();
    auto dense_x = converted_x.get();
    this->set_cache_to(dense_b);
    l_solver_->apply(dense_b, intermediate_);
    lh_solver_->apply(alpha, intermediate_, beta, dense_x);
}


template <typename ValueType, typename IndexType>
Ic<ValueType, IndexType>::Ic(std::shared_ptr<const Executor> exec)
    : LinOp(std::move(exec))
{}


template <typename ValueType, typename IndexType>
Ic<ValueType, IndexType>::Ic(const Factory* factory,
                             LinOpGenerateComponents components)
    : LinOp(factory->get_executor(), components.system_matrix->get_size()),
      parameters_{factory->get_parameters()}
{
    auto lin_op = std::move(components.system_matrix);
    auto comp =
        std::dynamic_pointer_cast<const Composition<value_type>>(lin_op);
    std::shared_ptr<const LinOp> l_factor;

    // build factorization if we weren't passed a composition
    if (!comp) {
        auto exec = lin_op->get_executor();

        if (!parameters_.factorization_factory) {
            parameters_.factorization_factory =
                factorization::ParIc<value_type, index_type>::build()
                    .with_both_factors(false)
                    .on(exec);
        }
        auto fact = std::shared_ptr<const LinOp>(
            parameters_.factorization_factory->generate(lin_op));
        // ensure that the result is a composition
        comp = gko::as<const Composition<value_type>>(fact);
    }
    // comp must contain one or two factors
    if (comp->get_operators().size() > 2 || comp->get_operators().empty()) {
        GKO_NOT_SUPPORTED(comp);
    }
    l_factor = comp->get_operators()[0];
    GKO_ASSERT_IS_SQUARE_MATRIX(l_factor);

    auto exec = this->get_executor();

    // If no factories are provided, generate default ones
    if (!parameters_.l_solver_factory) {
        // when not providing l_solver_factory, use LowerTrs as the default one
        l_solver_ = solver::LowerTrs<value_type, index_type>::build()
                        .on(exec)
                        ->generate(l_factor);
        // If comp contains both factors: We only check the dimension from
        // the second factor. However, we still use the l_solver^H not
        // generate the solver on L^H to preserve the Hermitian property of
        // this preconditioner. LSolver(L)^H is not always LSolver^H(L^H).
        if (comp->get_operators().size() == 2) {
            auto lh_factor = comp->get_operators()[1];
            GKO_ASSERT_EQUAL_DIMENSIONS(l_factor, lh_factor);
        }
        lh_solver_ = as<Transposable>(l_solver_)->conj_transpose();
    } else {
        l_solver_ = parameters_.l_solver_factory->generate(l_factor);
        lh_solver_ = as<Transposable>(l_solver_)->conj_transpose();
    }
}


template <typename ValueType, typename IndexType>
void Ic<ValueType, IndexType>::set_cache_to(const AbstractMultiVector* b) const
{
    if (intermediate_ == nullptr) {
        intermediate_ =
            matrix::MultiVector<value_type>::create(this->get_executor());
    }
    // Use b as the initial guess for the first triangular solve
    as<Cloneable>(intermediate_.get())->copy_from(as<Cloneable>(b));
}


// only instantiate the value type variants of IC, whose solver is LinOp.
#define GKO_DECLARE_IC(ValueType, IndexType) class Ic<ValueType, IndexType>

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(GKO_DECLARE_IC);


}  // namespace preconditioner
}  // namespace gko
