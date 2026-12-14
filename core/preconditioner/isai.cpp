// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "ginkgo/core/preconditioner/isai.hpp"

#include <cmath>
#include <functional>
#include <memory>
#include <type_traits>

#include <ginkgo/core/base/exception_helpers.hpp>
#include <ginkgo/core/base/executor.hpp>
#include <ginkgo/core/base/utils.hpp>
#include <ginkgo/core/config/config.hpp>
#include <ginkgo/core/config/registry.hpp>
#include <ginkgo/core/matrix/coo.hpp>
#include <ginkgo/core/matrix/csr.hpp>
#include <ginkgo/core/matrix/diagonal.hpp>
#include <ginkgo/core/preconditioner/jacobi.hpp>
#include <ginkgo/core/solver/gmres.hpp>
#include <ginkgo/core/solver/triangular.hpp>
#include <ginkgo/core/stop/iteration.hpp>
#include <ginkgo/core/stop/residual_norm.hpp>

#include "core/base/array_access.hpp"
#include "core/base/utils.hpp"
#include "core/config/config_helper.hpp"
#include "core/config/dispatch.hpp"
#include "core/factorization/factorization_kernels.hpp"
#include "core/factorization/par_ilut_kernels.hpp"
#include "core/matrix/csr_builder.hpp"
#include "core/preconditioner/isai_kernels.hpp"


namespace gko {
namespace preconditioner {
namespace isai {
namespace {


GKO_REGISTER_OPERATION(generate_tri_inverse, isai::generate_tri_inverse);
GKO_REGISTER_OPERATION(generate_general_inverse,
                       isai::generate_general_inverse);
GKO_REGISTER_OPERATION(generate_excess_system, isai::generate_excess_system);
GKO_REGISTER_OPERATION(scatter_excess_solution, isai::scatter_excess_solution);
GKO_REGISTER_OPERATION(generate_spd_inverse, isai::generate_spd_inverse);
GKO_REGISTER_OPERATION(initialize_row_ptrs_l,
                       factorization::initialize_row_ptrs_l);
GKO_REGISTER_OPERATION(initialize_l, factorization::initialize_l);
GKO_REGISTER_OPERATION(compute_filter_weights, isai::compute_filter_weights);
GKO_REGISTER_OPERATION(threshold_select,
                       par_ilut_factorization::threshold_select);
GKO_REGISTER_OPERATION(threshold_filter,
                       par_ilut_factorization::threshold_filter);


}  // anonymous namespace
}  // namespace isai


/**
 * @internal
 *
 * Helper function that extends the sparsity pattern of the matrix M to M^n
 * without changing its values.
 *
 * The input matrix must be sorted and on the correct executor for this to work.
 * If `power` is 1, the matrix will be returned unchanged.
 */
template <typename Csr>
std::shared_ptr<Csr> extend_sparsity(std::shared_ptr<const Executor>& exec,
                                     std::shared_ptr<const Csr> mtx, int power)
{
    GKO_ASSERT_EQ(power >= 1, true);
    if (power == 1) {
        // copy the matrix, as it will be used to store the inverse
        return {std::move(mtx->clone())};
    }

    auto id_power = mtx->clone();
    // accumulates mtx * the remainder from odd powers
    auto acc = mtx->clone();
    // compute id^(n-1) using square-and-multiply
    int i = power - 1;
    while (i > 1) {
        if (i % 2 != 0) {
            // store one power in acc:
            // i^(2n+1) -> i*i^2n
            acc = id_power->multiply(acc);
            i--;
        }
        // square id_power: i^2n -> (i^2)^n
        id_power = id_power->multiply(id_power);
        i /= 2;
    }
    // combine acc and id_power again
    return id_power->multiply(acc);
}


/**
 * @internal
 *
 * Returns the pattern of the `keep` entries of the sorted lower `inverse` with
 * the largest |L(i, j)| sqrt(|A(j, j)|), always with the diagonal; its values
 * are these weights.
 */
template <typename Csr>
std::shared_ptr<Csr> filter_spd_pattern(std::shared_ptr<const Executor> exec,
                                        const Csr* system, const Csr* inverse,
                                        size_type keep)
{
    using value_type = typename Csr::value_type;
    using index_type = typename Csr::index_type;
    const auto nnz = inverse->get_num_stored_elements();
    const auto diag = system->extract_diagonal();
    array<value_type> weights{exec, nnz};
    exec->run(isai::make_compute_filter_weights(
        inverse->get_const_device_view(), diag->get_const_values(),
        weights.get_data()));
    const matrix::view::csr<const value_type, const index_type> weighted{
        inverse->get_size(), nnz, weights.get_const_data(),
        inverse->get_const_row_ptrs(), inverse->get_const_col_idxs()};
    // the threshold is the keep-th largest weight; entries tied with it stay
    // too
    const auto rank = static_cast<index_type>(nnz > keep ? nnz - keep : 0);
    array<value_type> select_tmp{exec};
    array<remove_complex<value_type>> select_tmp2{exec};
    remove_complex<value_type> threshold{};
    exec->run(isai::make_threshold_select(weighted, rank, select_tmp,
                                          select_tmp2, threshold));
    auto result = share(Csr::create(exec, inverse->get_size()));
    exec->run(isai::make_threshold_filter(
        weighted, threshold, matrix::make_builder_unique_ptr(result).get(),
        static_cast<matrix::Coo<value_type, index_type>*>(nullptr), true));
    return result;
}


template <isai_type IsaiType, typename ValueType, typename IndexType>
typename Isai<IsaiType, ValueType, IndexType>::parameters_type
Isai<IsaiType, ValueType, IndexType>::parse(
    const config::pnode& config, const config::registry& context,
    const config::type_descriptor& td_for_child)
{
    auto params = preconditioner::Isai<IsaiType, ValueType, IndexType>::build();
    // isai_type is allowed to select the instantiation.
    config::config_check_decorator config_check(config, {"isai_type"});
    if (auto& obj = config_check.get("skip_sorting")) {
        params.with_skip_sorting(config::get_value<bool>(obj));
    }
    if (auto& obj = config_check.get("sparsity_power")) {
        params.with_sparsity_power(config::get_value<int>(obj));
    }
    if (auto& obj = config_check.get("excess_limit")) {
        params.with_excess_limit(config::get_value<size_type>(obj));
    }
    if (auto& obj = config_check.get("excess_solver_factory")) {
        params.with_excess_solver_factory(
            config::parse_or_get_factory<const LinOpFactory>(obj, context,
                                                             td_for_child));
    }
    if (auto& obj = config_check.get("excess_solver_reduction")) {
        params.with_excess_solver_reduction(
            config::get_value<remove_complex<ValueType>>(obj));
    }
    if (auto& obj = config_check.get("filter_budget")) {
        params.with_filter_budget(config::get_value<double>(obj));
    }

    return params;
}

template <isai_type IsaiType, typename ValueType, typename IndexType>
void Isai<IsaiType, ValueType, IndexType>::generate_inverse(
    std::shared_ptr<const LinOp> input, bool skip_sorting, int power,
    IndexType excess_limit, remove_complex<ValueType> excess_solver_reduction,
    double filter_budget)
{
    using MultiVector = matrix::MultiVector<ValueType>;
    using LowerTrs = solver::LowerTrs<ValueType, IndexType>;
    using UpperTrs = solver::UpperTrs<ValueType, IndexType>;
    using Gmres = solver::Gmres<ValueType>;
    using Bj = preconditioner::Jacobi<ValueType, IndexType>;
    GKO_ASSERT_IS_SQUARE_MATRIX(input);
    auto is_spd = IsaiType == isai_type::spd;
    if (!is_spd && filter_budget != 0.0) {
        GKO_NOT_SUPPORTED(this);
    }
    if (!(filter_budget >= 0.0)) {
        GKO_INVALID_STATE("filter_budget must be a non-negative number");
    }
    auto exec = this->get_executor();
    auto is_lower = IsaiType == isai_type::lower;
    auto is_general = IsaiType == isai_type::general;
    auto to_invert = convert_to_with_sorting<Csr>(exec, input, skip_sorting);
    auto num_rows = to_invert->get_size()[0];
    std::shared_ptr<Csr> inverted;
    // nnz(tril(A)), the reference for filter_budget
    size_type lower_nnz{};
    if (!is_spd) {
        inverted = extend_sparsity(exec, to_invert, power);
    } else {
        // Extract lower triangular part: compute non-zeros
        array<IndexType> inverted_row_ptrs{exec, num_rows + 1};
        exec->run(isai::make_initialize_row_ptrs_l(
            to_invert->get_const_device_view(), inverted_row_ptrs.get_data()));

        // Get nnz from device memory
        auto inverted_nnz =
            static_cast<size_type>(get_element(inverted_row_ptrs, num_rows));

        // Init arrays
        array<IndexType> inverted_col_idxs{exec, inverted_nnz};
        array<ValueType> inverted_vals{exec, inverted_nnz};
        auto inverted_base = share(Csr::create(
            exec, dim<2>{num_rows, num_rows}, std::move(inverted_vals),
            std::move(inverted_col_idxs), std::move(inverted_row_ptrs)));

        // Extract lower factor: columns and values
        exec->run(isai::make_initialize_l(to_invert->get_const_device_view(),
                                          inverted_base->get_device_view(),
                                          false));

        lower_nnz = inverted_base->get_num_stored_elements();
        inverted = power == 1
                       ? std::move(inverted_base)
                       : extend_sparsity<Csr>(exec, inverted_base, power);
    }

    if (is_spd) {
        exec->run(isai::make_generate_spd_inverse(
            to_invert->get_const_device_view(), inverted->get_device_view(),
            /* workspace_bytes */ size_type{}));
        if (filter_budget > 0.0) {
            const auto target =
                std::ceil(filter_budget * static_cast<double>(lower_nnz));
            const auto nnz_before = inverted->get_num_stored_elements();
            if (target < static_cast<double>(nnz_before)) {
                const auto keep = static_cast<size_type>(target);
                auto filtered = filter_spd_pattern(exec, to_invert.get(),
                                                   inverted.get(), keep);
                // ties at the threshold may keep every entry: L is final then
                if (filtered->get_num_stored_elements() < nnz_before) {
                    inverted = std::move(filtered);
                    exec->run(isai::make_generate_spd_inverse(
                        to_invert->get_const_device_view(),
                        inverted->get_device_view(), size_type{}));
                }
            }
        }
    } else {
        // This stores the beginning of the RHS for the sparse block associated
        // with each row of inverted_l
        array<IndexType> excess_block_ptrs{exec, num_rows + 1};
        // This stores the beginning of the non-zeros belonging to each row in
        // the system of excess blocks
        array<IndexType> excess_row_ptrs_full{exec, num_rows + 1};

        if (is_general) {
            exec->run(isai::make_generate_general_inverse(
                to_invert->get_const_device_view(), inverted->get_device_view(),
                excess_block_ptrs.get_data(), excess_row_ptrs_full.get_data()));
        } else {
            exec->run(isai::make_generate_tri_inverse(
                to_invert->get_const_device_view(), inverted->get_device_view(),
                excess_block_ptrs.get_data(), excess_row_ptrs_full.get_data(),
                is_lower));
        }

        auto host_excess_block_ptrs_array =
            array<IndexType>(exec->get_host(), excess_block_ptrs);
        auto host_excess_block_ptrs =
            host_excess_block_ptrs_array.get_const_data();
        auto host_excess_row_ptrs_full_array =
            array<IndexType>(exec->get_host(), excess_row_ptrs_full);
        auto host_excess_row_ptrs_full =
            host_excess_row_ptrs_full_array.get_const_data();
        auto total_excess_dim = host_excess_block_ptrs[num_rows];
        auto excess_lim = excess_limit == 0 ? total_excess_dim : excess_limit;
        // if we had long rows:
        if (total_excess_dim > 0) {
            size_type block = 0;
            while (block < num_rows) {
                // build the excess sparse triangular system
                size_type excess_dim;
                size_type excess_start = block;
                const auto block_offset = host_excess_block_ptrs[block];
                const auto nnz_offset = host_excess_row_ptrs_full[block];
                for (excess_dim = 0;
                     excess_dim < excess_lim && block < num_rows;
                     excess_dim =
                         host_excess_block_ptrs[block] - block_offset) {
                    block++;
                }
                if (excess_dim == 0) {
                    break;
                }
                auto excess_nnz = host_excess_row_ptrs_full[block] - nnz_offset;
                auto excess_system = Csr::create(
                    exec, dim<2>(excess_dim, excess_dim), excess_nnz);
                excess_system->set_strategy(
                    gko::matrix::csr::spmv_strategy::classical);
                auto excess_rhs =
                    MultiVector::create(exec, dim<2>(excess_dim, 1));
                auto excess_solution =
                    MultiVector::create(exec, dim<2>(excess_dim, 1));
                exec->run(isai::make_generate_excess_system(
                    to_invert->get_const_device_view(),
                    inverted->get_const_device_view(),
                    excess_block_ptrs.get_const_data(),
                    excess_row_ptrs_full.get_const_data(),
                    excess_system->get_device_view(),
                    excess_rhs->get_device_view(), excess_start, block));
                // solve it after transposing
                auto system_copy = gko::clone(exec->get_host(), excess_system);
                auto rhs_copy = gko::clone(exec->get_host(), excess_rhs);
                std::shared_ptr<const LinOpFactory> excess_solver_factory;
                if (parameters_.excess_solver_factory) {
                    excess_solver_factory = parameters_.excess_solver_factory;
                    excess_solution->copy_from(excess_rhs);
                } else if (is_general) {
                    excess_solver_factory =
                        Gmres::build()
                            .with_preconditioner(
                                Bj::build().with_max_block_size(32u))
                            .with_criteria(
                                gko::stop::Iteration::build().with_max_iters(
                                    excess_dim),
                                gko::stop::ResidualNorm<ValueType>::build()
                                    .with_baseline(gko::stop::mode::rhs_norm)
                                    .with_reduction_factor(
                                        remove_complex<ValueType>{
                                            excess_solver_reduction}))
                            .on(exec);
                    excess_solution->copy_from(excess_rhs);
                } else if (is_lower) {
                    excess_solver_factory = UpperTrs::build().on(exec);
                } else {
                    excess_solver_factory = LowerTrs::build().on(exec);
                }
                excess_solver_factory
                    ->generate(share(excess_system->transpose()))
                    ->apply(excess_rhs, excess_solution);
                // and copy the results back to the original ISAI
                exec->run(isai::make_scatter_excess_solution(
                    excess_block_ptrs.get_const_data(),
                    excess_solution->get_const_device_view(),
                    inverted->get_device_view(), excess_start, block));
            }
        }
    }

    approximate_inverse_ = std::move(inverted);
}


template <isai_type IsaiType, typename ValueType, typename IndexType>
std::unique_ptr<LinOp> Isai<IsaiType, ValueType, IndexType>::transpose() const
{
    std::unique_ptr<transposed_type> transp{
        new transposed_type{this->get_executor()}};
    transp->set_size(gko::transpose(this->get_size()));
    transp->approximate_inverse_ =
        share(as<Transposable>(approximate_inverse_)->transpose());

    return std::move(transp);
}


template <isai_type IsaiType, typename ValueType, typename IndexType>
std::unique_ptr<LinOp> Isai<IsaiType, ValueType, IndexType>::conj_transpose()
    const
{
    std::unique_ptr<transposed_type> transp{
        new transposed_type{this->get_executor()}};
    transp->set_size(gko::transpose(this->get_size()));
    transp->approximate_inverse_ =
        share(as<Transposable>(approximate_inverse_)->conj_transpose());

    return std::move(transp);
}


#define GKO_DECLARE_LOWER_ISAI(ValueType, IndexType) \
    class Isai<isai_type::lower, ValueType, IndexType>
GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(GKO_DECLARE_LOWER_ISAI);

#define GKO_DECLARE_UPPER_ISAI(ValueType, IndexType) \
    class Isai<isai_type::upper, ValueType, IndexType>
GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(GKO_DECLARE_UPPER_ISAI);

#define GKO_DECLARE_GENERAL_ISAI(ValueType, IndexType) \
    class Isai<isai_type::general, ValueType, IndexType>
GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(GKO_DECLARE_GENERAL_ISAI);

#define GKO_DECLARE_SPD_ISAI(ValueType, IndexType) \
    class Isai<isai_type::spd, ValueType, IndexType>
GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(GKO_DECLARE_SPD_ISAI);


}  // namespace preconditioner
}  // namespace gko
