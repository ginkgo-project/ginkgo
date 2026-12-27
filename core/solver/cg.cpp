// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "ginkgo/core/solver/cg.hpp"

#include <string>
#include <typeinfo>

#include <ginkgo/core/base/exception.hpp>
#include <ginkgo/core/base/exception_helpers.hpp>
#include <ginkgo/core/base/executor.hpp>
#include <ginkgo/core/base/math.hpp>
#include <ginkgo/core/stop/iteration.hpp>
#include <ginkgo/core/stop/residual_norm.hpp>

#include "core/base/dispatch_helper.hpp"
#include "core/config/config_helper.hpp"
#include "core/config/solver_config.hpp"
#include "core/distributed/helpers.hpp"
#include "core/solver/cg_kernels.hpp"
#include "core/solver/solver_boilerplate.hpp"

namespace gko {
namespace solver {
namespace cg {
namespace {


GKO_REGISTER_OPERATION(initialize, cg::initialize);
GKO_REGISTER_OPERATION(step_1, cg::step_1);
GKO_REGISTER_OPERATION(step_2, cg::step_2);


// Only reorder checks known to depend on the iteration or explicit residual.
// A derived or user-defined criterion may read rho or depend on timing.
template <typename ValueType>
bool can_check_before_preconditioning(const stop::Criterion& criterion)
{
    if (!criterion.get_loggers().empty() ||
        criterion.get_executor()->should_propagate_log()) {
        return false;
    }
    if (typeid(criterion) == typeid(stop::Combined)) {
        return static_cast<const stop::Combined&>(criterion).all_of(
            can_check_before_preconditioning<ValueType>);
    }
    return typeid(criterion) == typeid(stop::Iteration) ||
           typeid(criterion) == typeid(stop::ResidualNorm<ValueType>);
}


}  // anonymous namespace
}  // namespace cg


template <typename ValueType>
typename Cg<ValueType>::parameters_type Cg<ValueType>::parse(
    const config::pnode& config, const config::registry& context,
    const config::type_descriptor& td_for_child)
{
    auto params = solver::Cg<ValueType>::build();
    config::config_check_decorator config_check(config);
    config::common_solver_parse(params, config_check, context, td_for_child);

    return params;
}


template <typename ValueType>
std::unique_ptr<LinOp> Cg<ValueType>::transpose() const
{
    return build()
        .with_generated_preconditioner(
            share(as<Transposable>(this->get_unprojected_preconditioner())
                      ->transpose()))
        .with_criteria(this->get_stop_criterion_factory())
        .with_nullspace(this->get_transposed_nullspace(false))
        .with_left_nullspace(this->get_transposed_left_nullspace(false))
        .on(this->get_executor())
        ->generate(
            share(as<Transposable>(this->get_system_matrix())->transpose()));
}


template <typename ValueType>
std::unique_ptr<LinOp> Cg<ValueType>::conj_transpose() const
{
    return build()
        .with_generated_preconditioner(
            share(as<Transposable>(this->get_unprojected_preconditioner())
                      ->conj_transpose()))
        .with_criteria(this->get_stop_criterion_factory())
        .with_nullspace(this->get_transposed_nullspace(true))
        .with_left_nullspace(this->get_transposed_left_nullspace(true))
        .on(this->get_executor())
        ->generate(share(
            as<Transposable>(this->get_system_matrix())->conj_transpose()));
}


template <typename ValueType>
void Cg<ValueType>::apply_impl(const AbstractMultiVector* b,
                               AbstractMultiVector* x) const
{
    if (!this->get_system_matrix()) {
        return;
    }

    precision_dispatch<ValueType>(
        [this](auto converted_b, auto converted_x) {
            using std::swap;

            constexpr uint8 RelativeStoppingId{1};

            auto exec = this->get_executor();
            this->setup_workspace();
            // solve with the consistent right-hand side if a left nullspace is
            // set
            converted_b = this->get_consistent_rhs(
                converted_b, workspace_traits<Cg>::proj_rhs);

            GKO_SOLVER_VECTOR(r, converted_b);
            GKO_SOLVER_VECTOR(z, converted_b);
            GKO_SOLVER_VECTOR(p, converted_b);
            GKO_SOLVER_VECTOR(q, converted_b);

            GKO_SOLVER_SCALAR(beta, converted_b);
            GKO_SOLVER_SCALAR(prev_rho, converted_b);
            GKO_SOLVER_SCALAR(rho, converted_b);

            GKO_SOLVER_ONE_MINUS_ONE();

            GKO_SOLVER_STOP_REDUCTION_ARRAYS(converted_b->get_size()[1]);

            // r = dense_b
            // rho = 0.0
            // prev_rho = 1.0
            // z = p = q = 0
            exec->run(cg::make_initialize(
                converted_b->template get_const_local_device_view<ValueType>(),
                r->template get_local_device_view<ValueType>(),
                z->template get_local_device_view<ValueType>(),
                p->template get_local_device_view<ValueType>(),
                q->template get_local_device_view<ValueType>(),
                prev_rho->get_device_view(), rho->get_device_view(),
                stop_status));

            this->get_system_matrix()->apply(neg_one_op, converted_x, one_op,
                                             r);
            // A annihilates N(A), so removing it from x keeps r unchanged
            this->project_nullspace(converted_x);
            auto stop_criterion = this->get_stop_criterion_factory()->generate(
                this->get_system_matrix(),
                std::shared_ptr<const AbstractMultiVector>(
                    converted_b, [](const AbstractMultiVector*) {}),
                converted_x, r);

            auto check_stop = [&](int iter,
                                  const AbstractMultiVector* norm_sq) {
                return stop_criterion->update()
                    .num_iterations(iter)
                    .residual(r)
                    .implicit_sq_residual_norm(norm_sq)
                    .solution(converted_x)
                    .check(RelativeStoppingId, true, &stop_status)
                    .all_converged;
            };
            // Both iteration and criterion loggers can observe rho. Don't
            // let rank-local logging change the order of MPI collectives.
            const bool check_initial =
                !distributed::detail::is_distributed(converted_b) &&
                this->get_loggers().empty() && !exec->should_propagate_log() &&
                cg::can_check_before_preconditioning<ValueType>(
                    *stop_criterion);
            if (check_initial && check_stop(0, nullptr)) {
                return;
            }

            /* Memory movement summary:
             * 18n * values + matrix/preconditioner storage
             * 1x SpMV:           2n * values + storage
             * 1x Preconditioner: 2n * values + storage
             * 2x dot             4n
             * 1x step 1 (axpy)   3n
             * 1x step 2 (axpys)  6n
             * 1x norm2 residual   n
             */
            for (int iter = 0;; ++iter) {
                // z = preconditioner * r
                this->get_preconditioner()->apply(r, z);
                // rho = dot(r, z)
                r->compute_conj_dot(z, rho, reduction_tmp);

                const bool all_stopped =
                    (iter != 0 || !check_initial) && check_stop(iter, rho);
                this->template log<log::Logger::iteration_complete>(
                    this, converted_b, converted_x, iter, r, nullptr, rho,
                    &stop_status, all_stopped);
                if (all_stopped) {
                    break;
                }

                // tmp = rho / prev_rho
                // p = z + tmp * p
                exec->run(cg::make_step_1(
                    p->template get_local_device_view<ValueType>(),
                    z->template get_const_local_device_view<ValueType>(),
                    rho->get_const_device_view(),
                    prev_rho->get_const_device_view(), stop_status));
                // q = A * p
                this->get_system_matrix()->apply(p, q);
                // beta = dot(p, q)
                p->compute_conj_dot(q, beta, reduction_tmp);
                // tmp = rho / beta
                // x = x + tmp * p
                // r = r - tmp * q
                exec->run(cg::make_step_2(
                    converted_x->template get_local_device_view<ValueType>(),
                    r->template get_local_device_view<ValueType>(),
                    p->template get_const_local_device_view<ValueType>(),
                    q->template get_const_local_device_view<ValueType>(),
                    beta->get_const_device_view(), rho->get_const_device_view(),
                    stop_status));
                swap(prev_rho, rho);
            }
        },
        b, x);
}


template <typename ValueType>
void Cg<ValueType>::apply_impl(const AbstractMultiVector* alpha,
                               const AbstractMultiVector* b,
                               const AbstractMultiVector* beta,
                               AbstractMultiVector* x) const
{
    if (!this->get_system_matrix()) {
        return;
    }
    LinOp::apply_impl(alpha, b, beta, x);
}


template <typename ValueType>
int workspace_traits<Cg<ValueType>>::num_arrays(const Solver&)
{
    return 2;
}


template <typename ValueType>
int workspace_traits<Cg<ValueType>>::num_vectors(const Solver&)
{
    return 10;
}


template <typename ValueType>
std::vector<std::string> workspace_traits<Cg<ValueType>>::op_names(
    const Solver&)
{
    return {
        "r",        "z",   "p",   "q",         "beta",
        "prev_rho", "rho", "one", "minus_one", "proj_rhs",
    };
}


template <typename ValueType>
std::vector<std::string> workspace_traits<Cg<ValueType>>::array_names(
    const Solver&)
{
    return {"stop", "tmp"};
}


template <typename ValueType>
std::vector<int> workspace_traits<Cg<ValueType>>::scalars(const Solver&)
{
    return {beta, prev_rho, rho};
}


template <typename ValueType>
std::vector<int> workspace_traits<Cg<ValueType>>::vectors(const Solver&)
{
    return {r, z, p, q, proj_rhs};
}


#define GKO_DECLARE_CG(ValueType) class Cg<ValueType>
#define GKO_DECLARE_CG_TRAITS(ValueType) struct workspace_traits<Cg<ValueType>>
GKO_INSTANTIATE_FOR_EACH_VALUE_TYPE(GKO_DECLARE_CG);
GKO_INSTANTIATE_FOR_EACH_VALUE_TYPE(GKO_DECLARE_CG_TRAITS);


}  // namespace solver
}  // namespace gko
