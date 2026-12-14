// SPDX-FileCopyrightText: 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "ginkgo/core/preconditioner/nullspace_projection.hpp"

#include <utility>

#include <ginkgo/core/base/exception_helpers.hpp>
#include <ginkgo/core/base/math.hpp>
#include <ginkgo/core/matrix/identity.hpp>

#include "core/config/config_helper.hpp"
#include "core/distributed/helpers.hpp"


namespace gko {
namespace preconditioner {
template <typename ValueType>
template <typename VectorType>
VectorType* NullspaceProjection<ValueType>::workspace_vector_like(
    int id, const VectorType* like) const
{
    this->set_workspace_size(2, 0);
    return this->template create_workspace_op_if<VectorType>(
        id,
        [like](const VectorType& vec) {
            return typeid(vec) != typeid(*like) ||
                   vec.get_executor() != like->get_executor() ||
                   vec.get_size() != like->get_size() ||
                   vec.get_local_size() != like->get_local_size() ||
                   vec.get_precision() != like->get_precision() ||
                   gko::detail::has_other_communicator(vec, *like);
        },
        [like] { return AbstractMultiVector::create_with_config_of(like); });
}


template <typename ValueType>
typename NullspaceProjection<ValueType>::parameters_type
NullspaceProjection<ValueType>::parse(
    const config::pnode& config, const config::registry& context,
    const config::type_descriptor& td_for_child)
{
    auto params = NullspaceProjection::build();
    config::config_check_decorator config_check(config);
    if (auto& obj = config_check.get("preconditioner")) {
        params.with_preconditioner(
            config::parse_or_get_factory<const LinOpFactory>(obj, context,
                                                             td_for_child));
    }
    if (auto& obj = config_check.get("generated_preconditioner")) {
        params.with_generated_preconditioner(
            config::get_stored_obj<const LinOp>(obj, context));
    }
    if (auto& obj = config_check.get("nullspace")) {
        params.with_nullspace(
            config::get_stored_obj<const LinOp>(obj, context));
    }
    if (auto& obj = config_check.get("left_nullspace")) {
        params.with_left_nullspace(
            config::get_stored_obj<const LinOp>(obj, context));
    }
    return params;
}


template <typename ValueType>
NullspaceProjection<ValueType>::NullspaceProjection(
    const Factory* factory, LinOpGenerateComponents components)
    : LinOp(factory->get_executor(),
            gko::transpose(components.system_matrix->get_size())),
      gko::detail::WorkspaceHolder(factory->get_executor(), components),
      parameters_{factory->get_parameters()}
{
    auto system_matrix = std::move(components.system_matrix);
    GKO_ASSERT_IS_SQUARE_MATRIX(system_matrix);
    auto exec = this->get_executor();
    const auto size = system_matrix->get_size()[0];
    if (parameters_.generated_preconditioner) {
        preconditioner_ = parameters_.generated_preconditioner;
    } else if (parameters_.preconditioner) {
        preconditioner_ = gko::detail::generate_with_view(
            parameters_.preconditioner.get(), system_matrix,
            this->get_workspace_node()->get_or_create_child("preconditioner"));
    } else {
        preconditioner_ = matrix::Identity<ValueType>::create(exec, size);
    }
    GKO_ASSERT_EQUAL_DIMENSIONS(preconditioner_, this);
    if (preconditioner_->get_executor() != exec) {
        preconditioner_ = gko::clone(exec, preconditioner_);
    }
    nullspace_ = solver::detail::prepare_nullspace<ValueType>(
        parameters_.nullspace, "nullspace", system_matrix.get(), size, exec,
        this->get_workspace_node());
    left_nullspace_ = solver::detail::prepare_nullspace<ValueType>(
        parameters_.left_nullspace, "left_nullspace", system_matrix.get(), size,
        exec, this->get_workspace_node());
}


template <typename ValueType>
NullspaceProjection<ValueType>::NullspaceProjection(
    std::shared_ptr<const Executor> exec, dim<2> size,
    std::shared_ptr<const LinOp> preconditioner,
    std::shared_ptr<const solver::Nullspace<ValueType>> nullspace,
    std::shared_ptr<const solver::Nullspace<ValueType>> left_nullspace)
    : LinOp(std::move(exec), size),
      gko::detail::WorkspaceHolder(this->get_executor()),
      preconditioner_{std::move(preconditioner)},
      nullspace_{std::move(nullspace)},
      left_nullspace_{std::move(left_nullspace)}
{
    parameters_.with_generated_preconditioner(preconditioner_)
        .with_nullspace(nullspace_)
        .with_left_nullspace(left_nullspace_);
}


template <typename ValueType>
std::shared_ptr<const LinOp>
NullspaceProjection<ValueType>::get_preconditioner() const
{
    return preconditioner_;
}


template <typename ValueType>
std::shared_ptr<const solver::Nullspace<ValueType>>
NullspaceProjection<ValueType>::get_nullspace() const
{
    return nullspace_;
}


template <typename ValueType>
std::shared_ptr<const solver::Nullspace<ValueType>>
NullspaceProjection<ValueType>::get_left_nullspace() const
{
    return left_nullspace_;
}


template <typename ValueType>
std::unique_ptr<LinOp> NullspaceProjection<ValueType>::transpose() const
{
    // the transposed projectors would need the complex conjugate bases
    if (is_complex<ValueType>() && (nullspace_ || left_nullspace_)) {
        GKO_NOT_SUPPORTED(this);
    }
    // (P M Q)^T = Q^T M^T P^T, with symmetric projectors for real values
    return std::unique_ptr<NullspaceProjection>(new NullspaceProjection(
        this->get_executor(), gko::transpose(this->get_size()),
        share(as<Transposable>(preconditioner_.get())->transpose()),
        left_nullspace_, nullspace_));
}


template <typename ValueType>
std::unique_ptr<LinOp> NullspaceProjection<ValueType>::conj_transpose() const
{
    // (P M Q)^H = Q M^H P, since the projectors are Hermitian
    return std::unique_ptr<NullspaceProjection>(new NullspaceProjection(
        this->get_executor(), gko::transpose(this->get_size()),
        share(as<Transposable>(preconditioner_.get())->conj_transpose()),
        left_nullspace_, nullspace_));
}


template <typename ValueType>
void NullspaceProjection<ValueType>::apply_impl(const AbstractMultiVector* b,
                                                AbstractMultiVector* x) const
{
    precision_dispatch<ValueType>(
        [this](auto converted_b, auto converted_x) {
            if (left_nullspace_) {
                auto projected = this->workspace_vector_like(projected_input_id,
                                                             converted_b);
                left_nullspace_->apply(converted_b, projected);
                preconditioner_->apply(projected, converted_x);
            } else {
                preconditioner_->apply(converted_b, converted_x);
            }
            if (nullspace_) {
                nullspace_->project(converted_x);
            }
        },
        b, x);
}


template <typename ValueType>
void NullspaceProjection<ValueType>::apply_impl(
    const AbstractMultiVector* alpha, const AbstractMultiVector* b,
    const AbstractMultiVector* beta, AbstractMultiVector* x) const
{
    auto result = this->workspace_vector_like(result_id, x);
    this->apply_impl(b, result);
    x->scale(beta);
    x->add_scaled(alpha, result);
}


#define GKO_DECLARE_NULLSPACE_PROJECTION(ValueType) \
    class NullspaceProjection<ValueType>
GKO_INSTANTIATE_FOR_EACH_VALUE_TYPE(GKO_DECLARE_NULLSPACE_PROJECTION);


}  // namespace preconditioner
}  // namespace gko
