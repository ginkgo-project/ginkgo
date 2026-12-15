// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include <optional>
#include <string>

#include <ginkgo/core/base/array.hpp>
#include <ginkgo/core/base/exception_helpers.hpp>
#include <ginkgo/core/base/executor.hpp>
#include <ginkgo/core/base/polymorphic_object.hpp>
#include <ginkgo/core/base/types.hpp>
#include <ginkgo/core/base/utils.hpp>
#include <ginkgo/core/matrix/csr.hpp>
#include <ginkgo/core/matrix/multivector.hpp>
#include <ginkgo/core/solver/triangular.hpp>

#include "core/base/dispatch_helper.hpp"
#include "core/config/config_helper.hpp"
#include "core/config/trisolver_config.hpp"
#include "core/solver/upper_trs_kernels.hpp"


namespace gko {
namespace solver {
namespace upper_trs {
namespace {


GKO_REGISTER_OPERATION(generate, upper_trs::generate);
GKO_REGISTER_OPERATION(should_perform_transpose,
                       upper_trs::should_perform_transpose);
GKO_REGISTER_OPERATION(solve, upper_trs::solve);


}  // anonymous namespace
}  // namespace upper_trs


template <typename ValueType, typename IndexType>
typename UpperTrs<ValueType, IndexType>::parameters_type
UpperTrs<ValueType, IndexType>::parse(
    const config::pnode& config, const config::registry& context,
    const config::type_descriptor& td_for_child)
{
    auto params = UpperTrs<ValueType, IndexType>::build();
    config::config_check_decorator config_check(config);
    config::common_trisolver_parse(params, config_check, context, td_for_child);

    return params;
}


template <typename ValueType, typename IndexType>
std::unique_ptr<LinOp> UpperTrs<ValueType, IndexType>::transpose() const
{
    return transposed_type::build()
        .with_num_rhs(this->parameters_.num_rhs)
        .with_algorithm(this->parameters_.algorithm)
        .on(this->get_executor())
        ->generate(share(this->get_system_matrix()->transpose()));
}


template <typename ValueType, typename IndexType>
std::unique_ptr<LinOp> UpperTrs<ValueType, IndexType>::conj_transpose() const
{
    return transposed_type::build()
        .with_num_rhs(this->parameters_.num_rhs)
        .with_algorithm(this->parameters_.algorithm)
        .on(this->get_executor())
        ->generate(share(this->get_system_matrix()->conj_transpose()));
}


template <typename ValueType, typename IndexType>
void UpperTrs<ValueType, IndexType>::generate()
{
    if (this->get_system_matrix() &&
        this->parameters_.algorithm == trisolve_algorithm::sparselib) {
        this->get_executor()->run(upper_trs::make_generate(
            this->get_system_matrix()->get_const_device_view(),
            this->solve_struct_, this->get_parameters().unit_diagonal,
            parameters_.algorithm, parameters_.num_rhs));
    }
}


static bool needs_transpose(std::shared_ptr<const Executor> exec)
{
    bool result{};
    exec->run(upper_trs::make_should_perform_transpose(result));
    return result;
}


template <typename ValueType, typename IndexType>
void UpperTrs<ValueType, IndexType>::apply_impl(const AbstractMultiVector* b,
                                                AbstractMultiVector* x) const
{
    if (!this->get_system_matrix()) {
        return;
    }
    auto op = [this](auto b_, auto x_, auto precision_b, auto precision_x) {
        using InputVector =
            matrix::MultiVector<std::decay_t<decltype(precision_b)>>;
        using OutputVector =
            matrix::MultiVector<std::decay_t<decltype(precision_x)>>;
        using ws = workspace_traits<UpperTrs>;
        const auto exec = this->get_executor();
        this->setup_workspace();

        auto dense_b = as<InputVector>(b_);
        auto dense_x = as<OutputVector>(x_);

        // This kernel checks if a transpose is needed for the multiple rhs
        // case. Currently only the algorithm for HIP needs this
        // transposition due to the limitation in the hipsparse algorithm.
        // The other executors (omp and reference, CUDA) do not use the
        // transpose (trans_x and trans_b) and hence are passed in empty
        // pointers.
        InputVector* trans_b{};
        OutputVector* trans_x{};
        using optional_input_view =
            std::optional<typename InputVector::device_view>;
        using optional_output_view =
            std::optional<typename OutputVector::device_view>;
        if (this->parameters_.algorithm == trisolve_algorithm::sparselib &&
            needs_transpose(exec)) {
            trans_b = this->template create_workspace_op<InputVector>(
                ws::transposed_b, gko::transpose(dense_b->get_size()));
            trans_x = this->template create_workspace_op<OutputVector>(
                ws::transposed_x, gko::transpose(dense_x->get_size()));
        }
        exec->run(upper_trs::make_solve(
            this->get_system_matrix()->get_const_device_view(),
            this->solve_struct_.get(), this->get_parameters().unit_diagonal,
            parameters_.algorithm,
            trans_b ? optional_input_view{trans_b->get_device_view()}
                    : optional_input_view{},
            trans_x ? optional_output_view{trans_x->get_device_view()}
                    : optional_output_view{},
            dense_b->get_const_device_view(), dense_x->get_device_view()));
    };

    if (this->parameters_.algorithm == trisolve_algorithm::syncfree) {
        mixed_precision_dispatch<ValueType>(op, b, x);
    } else {
        precision_dispatch<ValueType>(
            [&](auto b_, auto x_) { op(b_, x_, ValueType{}, ValueType{}); }, b,
            x);
    }
}


template <typename ValueType, typename IndexType>
void UpperTrs<ValueType, IndexType>::apply_impl(
    const AbstractMultiVector* alpha, const AbstractMultiVector* b,
    const AbstractMultiVector* beta, AbstractMultiVector* x) const
{
    if (!this->get_system_matrix()) {
        return;
    }
    LinOp::apply_impl(alpha, b, beta, x);
}


template <typename ValueType, typename IndexType>
int workspace_traits<UpperTrs<ValueType, IndexType>>::num_arrays(const Solver&)
{
    return 0;
}


template <typename ValueType, typename IndexType>
int workspace_traits<UpperTrs<ValueType, IndexType>>::num_vectors(
    const Solver& solver)
{
    return needs_transpose(solver.get_executor()) ? 2 : 0;
}


template <typename ValueType, typename IndexType>
std::vector<std::string>
workspace_traits<UpperTrs<ValueType, IndexType>>::op_names(const Solver& solver)
{
    return needs_transpose(solver.get_executor()) ? std::vector<std::string>{
        "transposed_b",
        "transposed_x",
    } : std::vector<std::string>{};
}


template <typename ValueType, typename IndexType>
std::vector<std::string>
workspace_traits<UpperTrs<ValueType, IndexType>>::array_names(const Solver&)
{
    return {};
}


template <typename ValueType, typename IndexType>
std::vector<int> workspace_traits<UpperTrs<ValueType, IndexType>>::scalars(
    const Solver&)
{
    return {};
}


template <typename ValueType, typename IndexType>
std::vector<int> workspace_traits<UpperTrs<ValueType, IndexType>>::vectors(
    const Solver& solver)
{
    return needs_transpose(solver.get_executor()) ? std::vector<int>{
        transposed_b,
        transposed_x,
    } : std::vector<int>{};
}


#define GKO_DECLARE_UPPER_TRS(ValueType, IndexType) \
    class UpperTrs<ValueType, IndexType>
#define GKO_DECLARE_UPPER_TRS_TRAITS(ValueType, IndexType) \
    struct workspace_traits<UpperTrs<ValueType, IndexType>>
GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(GKO_DECLARE_UPPER_TRS);
GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(GKO_DECLARE_UPPER_TRS_TRAITS);


}  // namespace solver
}  // namespace gko
