// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "core/solver/gmres_kernels.hpp"

#include <random>

#include <gtest/gtest.h>

#include <ginkgo/core/base/exception.hpp>
#include <ginkgo/core/base/executor.hpp>
#include <ginkgo/core/base/math.hpp>
#include <ginkgo/core/log/convergence.hpp>
#include <ginkgo/core/matrix/dense.hpp>
#include <ginkgo/core/matrix/multivector.hpp>
#include <ginkgo/core/solver/gmres.hpp>
#include <ginkgo/core/stop/combined.hpp>
#include <ginkgo/core/stop/iteration.hpp>
#include <ginkgo/core/stop/residual_norm.hpp>

#include "core/solver/common_gmres_kernels.hpp"
#include "core/test/utils.hpp"
#include "test/utils/common_fixture.hpp"


class Gmres : public CommonTestFixture {
protected:
    using Mtx = gko::matrix::MultiVector<value_type>;
    using Dense = gko::matrix::Dense<value_type>;
    using Solver = gko::solver::Gmres<value_type>;
    using norm_type = gko::remove_complex<value_type>;
    using NormVector = gko::matrix::MultiVector<norm_type>;
    template <typename T>
    using MultiVector = typename gko::matrix::MultiVector<T>;

    Gmres() : rand_engine(30)
    {
        mtx = gen_mtx(123, 123)->as_dense_view()->clone();
        d_mtx = gko::clone(exec, mtx);
        exec_gmres_factory =
            Solver::build()
                .with_criteria(
                    gko::stop::Iteration::build().with_max_iters(246u),
                    gko::stop::ResidualNorm<value_type>::build()
                        .with_reduction_factor(value_type{1e-15}))
                .on(exec);

        ref_gmres_factory =
            Solver::build()
                .with_criteria(
                    gko::stop::Iteration::build().with_max_iters(246u),
                    gko::stop::ResidualNorm<value_type>::build()
                        .with_reduction_factor(value_type{1e-15}))
                .on(ref);
    }

    template <typename ValueType = value_type, typename IndexType = index_type>
    std::unique_ptr<MultiVector<ValueType>> gen_mtx(int num_rows, int num_cols)
    {
        return gko::test::generate_random_matrix<MultiVector<ValueType>>(
            num_rows, num_cols,
            std::uniform_int_distribution<IndexType>(num_cols, num_cols),
            std::normal_distribution<ValueType>(-1.0, 1.0), rand_engine, ref);
    }

    void initialize_data(int nrhs = 43)
    {
#ifdef GINKGO_FAST_TESTS
        int m = 123;
#else
        int m = 597;
#endif
        x = gen_mtx(m, nrhs);
        y = gen_mtx(gko::solver::gmres_default_krylov_dim, nrhs);
        before_preconditioner = Mtx::create_with_config_of(x);
        b = gen_mtx(m, nrhs);
        krylov_bases =
            gen_mtx(m * (gko::solver::gmres_default_krylov_dim + 1), nrhs);
        hessenberg =
            gen_mtx(gko::solver::gmres_default_krylov_dim,
                    (gko::solver::gmres_default_krylov_dim + 1) * nrhs);
        hessenberg_iter =
            gen_mtx(gko::solver::gmres_default_krylov_dim + 1, nrhs);
        residual = gen_mtx(m, nrhs);
        residual_norm = gen_mtx<norm_type>(1, nrhs);
        residual_norm_collection =
            gen_mtx(gko::solver::gmres_default_krylov_dim + 1, nrhs);
        givens_sin = gen_mtx(gko::solver::gmres_default_krylov_dim, nrhs);
        givens_cos = gen_mtx(gko::solver::gmres_default_krylov_dim, nrhs);
        stop_status = gko::array<gko::stopping_status>(ref, nrhs);
        for (size_t i = 0; i < stop_status.get_size(); ++i) {
            stop_status.get_data()[i].reset();
        }
        final_iter_nums = gko::array<gko::size_type>(ref, nrhs);
        for (size_t i = 0; i < final_iter_nums.get_size(); ++i) {
            final_iter_nums.get_data()[i] = 5;
        }

        d_x = gko::clone(exec, x);
        d_before_preconditioner = Mtx::create_with_config_of(d_x);
        d_y = gko::clone(exec, y);
        d_b = gko::clone(exec, b);
        d_krylov_bases = gko::clone(exec, krylov_bases);
        d_hessenberg = gko::clone(exec, hessenberg);
        d_hessenberg_iter = gko::clone(exec, hessenberg_iter);
        d_residual = gko::clone(exec, residual);
        d_residual_norm = gko::clone(exec, residual_norm);
        d_residual_norm_collection = gko::clone(exec, residual_norm_collection);
        d_givens_sin = gko::clone(exec, givens_sin);
        d_givens_cos = gko::clone(exec, givens_cos);
        d_stop_status = gko::array<gko::stopping_status>(exec, stop_status);
        d_final_iter_nums = gko::array<gko::size_type>(exec, final_iter_nums);
    }

    std::default_random_engine rand_engine;

    std::shared_ptr<Dense> mtx;
    std::shared_ptr<Dense> d_mtx;
    std::unique_ptr<Solver::Factory> exec_gmres_factory;
    std::unique_ptr<Solver::Factory> ref_gmres_factory;

    std::unique_ptr<Mtx> before_preconditioner;
    std::unique_ptr<Mtx> x;
    std::unique_ptr<Mtx> y;
    std::unique_ptr<Mtx> b;
    std::unique_ptr<Mtx> krylov_bases;
    std::unique_ptr<Mtx> hessenberg;
    std::unique_ptr<Mtx> hessenberg_iter;
    std::unique_ptr<Mtx> residual;
    std::unique_ptr<NormVector> residual_norm;
    std::unique_ptr<Mtx> residual_norm_collection;
    std::unique_ptr<Mtx> givens_sin;
    std::unique_ptr<Mtx> givens_cos;
    gko::array<gko::stopping_status> stop_status;
    gko::array<gko::size_type> final_iter_nums;

    std::unique_ptr<Mtx> d_x;
    std::unique_ptr<Mtx> d_before_preconditioner;
    std::unique_ptr<Mtx> d_y;
    std::unique_ptr<Mtx> d_b;
    std::unique_ptr<Mtx> d_krylov_bases;
    std::unique_ptr<Mtx> d_hessenberg;
    std::unique_ptr<Mtx> d_hessenberg_iter;
    std::unique_ptr<Mtx> d_residual;
    std::unique_ptr<NormVector> d_residual_norm;
    std::unique_ptr<Mtx> d_residual_norm_collection;
    std::unique_ptr<Mtx> d_givens_sin;
    std::unique_ptr<Mtx> d_givens_cos;
    gko::array<gko::stopping_status> d_stop_status;
    gko::array<gko::size_type> d_final_iter_nums;
};


TEST_F(Gmres, PreservesExactInitialSolutionWithoutResidualCriterion)
{
    using Solver = gko::solver::Gmres<value_type>;
    auto matrix =
        gko::share(gko::initialize<Dense>({{2.0, 0.0}, {0.0, 4.0}}, exec));
    auto b = gko::initialize<Mtx>({2.0, 8.0}, exec);
    auto x = gko::initialize<Mtx>({1.0, 2.0}, exec);
    auto logger = gko::share(gko::log::Convergence<value_type>::create());
    auto solver =
        Solver::build()
            .with_criteria(gko::stop::Iteration::build().with_max_iters(2u))
            .on(exec)
            ->generate(matrix);
    solver->add_logger(logger);

    solver->apply(b, x);

    auto result = gko::clone(ref, x);
    EXPECT_EQ(result->at(0, 0), value_type{1.0});
    EXPECT_EQ(result->at(1, 0), value_type{2.0});
    EXPECT_EQ(logger->get_num_iterations(), 0);
}


TEST_F(Gmres, PreservesSolvedColumnWhileOtherColumnAdvances)
{
    using Solver = gko::solver::Gmres<value_type>;
    auto matrix =
        gko::share(gko::initialize<Dense>({{2.0, 0.0}, {0.0, 4.0}}, exec));
    auto b = gko::initialize<Mtx>({{2.0, 2.0}, {8.0, 8.0}}, exec);
    auto x = gko::initialize<Mtx>({{1.0, 0.0}, {2.0, 0.0}}, exec);
    auto solver =
        Solver::build()
            .with_criteria(gko::stop::Iteration::build().with_max_iters(1u))
            .on(exec)
            ->generate(matrix);

    solver->apply(b, x);

    auto result = gko::clone(ref, x);
    EXPECT_EQ(result->at(0, 0), value_type{1.0});
    EXPECT_EQ(result->at(1, 0), value_type{2.0});
    const auto alpha = (value_type{4.0} * value_type{2.0} +
                        value_type{32.0} * value_type{8.0}) /
                       (gko::squared_norm(value_type{4.0}) +
                        gko::squared_norm(value_type{32.0}));
    GKO_ASSERT_MTX_NEAR(result,
                        l({{value_type{1.0}, alpha * value_type{2.0}},
                           {value_type{2.0}, alpha * value_type{8.0}}}),
                        r<value_type>::value * 100);
}


TEST_F(Gmres, PreservesSolvedColumnWithResidualCriterion)
{
    using Solver = gko::solver::Gmres<value_type>;
    auto matrix =
        gko::share(gko::initialize<Dense>({{2.0, 0.0}, {0.0, 4.0}}, exec));
    auto b = gko::initialize<Mtx>({{2.0, 2.0}, {8.0, 8.0}}, exec);
    auto x = gko::initialize<Mtx>({{1.0, 0.0}, {2.0, 0.0}}, exec);
    auto solver =
        Solver::build()
            .with_criteria(gko::stop::Iteration::build().with_max_iters(1u),
                           gko::stop::ResidualNorm<value_type>::build()
                               .with_reduction_factor(1e-6))
            .on(exec)
            ->generate(matrix);

    solver->apply(b, x);

    auto result = gko::clone(ref, x);
    EXPECT_EQ(result->at(0, 0), value_type{1.0});
    EXPECT_EQ(result->at(1, 0), value_type{2.0});
    const auto alpha = (value_type{4.0} * value_type{2.0} +
                        value_type{32.0} * value_type{8.0}) /
                       (gko::squared_norm(value_type{4.0}) +
                        gko::squared_norm(value_type{32.0}));
    GKO_ASSERT_MTX_NEAR(result,
                        l({{value_type{1.0}, alpha * value_type{2.0}},
                           {value_type{2.0}, alpha * value_type{8.0}}}),
                        r<value_type>::value * 100);
}


TEST_F(Gmres, GmresKernelInitializeIsEquivalentToRef)
{
    initialize_data();

    gko::kernels::reference::common_gmres::initialize(
        ref, b->get_const_device_view(), residual->get_device_view(),
        givens_sin->get_device_view(), givens_cos->get_device_view(),
        stop_status.get_data());
    gko::kernels::GKO_DEVICE_NAMESPACE::common_gmres::initialize(
        exec, d_b->get_const_device_view(), d_residual->get_device_view(),
        d_givens_sin->get_device_view(), d_givens_cos->get_device_view(),
        d_stop_status.get_data());

    GKO_ASSERT_MTX_NEAR(d_residual, residual, r<value_type>::value);
    GKO_ASSERT_MTX_NEAR(d_givens_sin, givens_sin, r<value_type>::value);
    GKO_ASSERT_MTX_NEAR(d_givens_cos, givens_cos, r<value_type>::value);
    GKO_ASSERT_ARRAY_EQ(d_stop_status, stop_status);
}


TEST_F(Gmres, GmresKernelRestartIsEquivalentToRef)
{
    initialize_data();
    residual->compute_norm2(residual_norm);
    d_residual_norm->copy_from(residual_norm);

    gko::kernels::reference::gmres::restart(
        ref, residual->get_const_device_view(),
        residual_norm->get_const_device_view(),
        residual_norm_collection->get_device_view(),
        krylov_bases->get_device_view(), final_iter_nums.get_data());
    gko::kernels::GKO_DEVICE_NAMESPACE::gmres::restart(
        exec, d_residual->get_const_device_view(),
        d_residual_norm->get_const_device_view(),
        d_residual_norm_collection->get_device_view(),
        d_krylov_bases->get_device_view(), d_final_iter_nums.get_data());

    GKO_ASSERT_MTX_NEAR(d_residual_norm, residual_norm, r<value_type>::value);
    GKO_ASSERT_MTX_NEAR(d_residual_norm_collection, residual_norm_collection,
                        r<value_type>::value);
    GKO_ASSERT_MTX_NEAR(d_krylov_bases, krylov_bases, r<value_type>::value);
    GKO_ASSERT_ARRAY_EQ(d_final_iter_nums, final_iter_nums);
}


TEST_F(Gmres, GmresKernelHessenbergQRIsEquivalentToRef)
{
    initialize_data();
    int iter = 5;

    gko::kernels::reference::common_gmres::hessenberg_qr(
        ref, givens_sin->get_device_view(), givens_cos->get_device_view(),
        residual_norm->get_device_view(),
        residual_norm_collection->get_device_view(),
        hessenberg_iter->get_device_view(), iter, final_iter_nums.get_data(),
        stop_status.get_const_data());
    gko::kernels::GKO_DEVICE_NAMESPACE::common_gmres::hessenberg_qr(
        exec, d_givens_sin->get_device_view(), d_givens_cos->get_device_view(),
        d_residual_norm->get_device_view(),
        d_residual_norm_collection->get_device_view(),
        d_hessenberg_iter->get_device_view(), iter,
        d_final_iter_nums.get_data(), d_stop_status.get_const_data());

    GKO_ASSERT_MTX_NEAR(d_givens_sin, givens_sin, r<value_type>::value);
    GKO_ASSERT_MTX_NEAR(d_givens_cos, givens_cos, r<value_type>::value);
    GKO_ASSERT_MTX_NEAR(d_residual_norm, residual_norm, r<value_type>::value);
    GKO_ASSERT_MTX_NEAR(d_residual_norm_collection, residual_norm_collection,
                        r<value_type>::value);
    GKO_ASSERT_MTX_NEAR(d_hessenberg_iter, hessenberg_iter,
                        r<value_type>::value);
    GKO_ASSERT_MTX_NEAR(d_krylov_bases, krylov_bases, r<value_type>::value);
    GKO_ASSERT_ARRAY_EQ(d_final_iter_nums, final_iter_nums);
}


TEST_F(Gmres, GmresKernelHessenbergQROnSingleRHSIsEquivalentToRef)
{
    initialize_data(1);
    int iter = 5;

    gko::kernels::reference::common_gmres::hessenberg_qr(
        ref, givens_sin->get_device_view(), givens_cos->get_device_view(),
        residual_norm->get_device_view(),
        residual_norm_collection->get_device_view(),
        hessenberg_iter->get_device_view(), iter, final_iter_nums.get_data(),
        stop_status.get_const_data());
    gko::kernels::GKO_DEVICE_NAMESPACE::common_gmres::hessenberg_qr(
        exec, d_givens_sin->get_device_view(), d_givens_cos->get_device_view(),
        d_residual_norm->get_device_view(),
        d_residual_norm_collection->get_device_view(),
        d_hessenberg_iter->get_device_view(), iter,
        d_final_iter_nums.get_data(), d_stop_status.get_const_data());

    GKO_ASSERT_MTX_NEAR(d_givens_sin, givens_sin, r<value_type>::value);
    GKO_ASSERT_MTX_NEAR(d_givens_cos, givens_cos, r<value_type>::value);
    GKO_ASSERT_MTX_NEAR(d_residual_norm, residual_norm, r<value_type>::value);
    GKO_ASSERT_MTX_NEAR(d_residual_norm_collection, residual_norm_collection,
                        r<value_type>::value);
    GKO_ASSERT_MTX_NEAR(d_hessenberg_iter, hessenberg_iter,
                        r<value_type>::value);
    GKO_ASSERT_MTX_NEAR(d_krylov_bases, krylov_bases, r<value_type>::value);
    GKO_ASSERT_ARRAY_EQ(d_final_iter_nums, final_iter_nums);
}


TEST_F(Gmres, GmresKernelSolveKrylovIsEquivalentToRef)
{
    initialize_data();

    gko::kernels::reference::common_gmres::solve_krylov(
        ref, residual_norm_collection->get_const_device_view(),
        hessenberg->get_const_device_view(), y->get_device_view(),
        final_iter_nums.get_const_data(), stop_status.get_const_data());
    gko::kernels::GKO_DEVICE_NAMESPACE::common_gmres::solve_krylov(
        exec, d_residual_norm_collection->get_const_device_view(),
        d_hessenberg->get_const_device_view(), d_y->get_device_view(),
        d_final_iter_nums.get_const_data(), d_stop_status.get_const_data());

    GKO_ASSERT_MTX_NEAR(d_y, y, r<value_type>::value);
}


TEST_F(Gmres, GmresKernelMultiAxpyIsEquivalentToRef)
{
    initialize_data();

    gko::kernels::reference::gmres::multi_axpy(
        ref, krylov_bases->get_const_device_view(), y->get_const_device_view(),
        before_preconditioner->get_device_view(),
        final_iter_nums.get_const_data(), stop_status.get_data());
    gko::kernels::GKO_DEVICE_NAMESPACE::gmres::multi_axpy(
        exec, d_krylov_bases->get_const_device_view(),
        d_y->get_const_device_view(),
        d_before_preconditioner->get_device_view(),
        d_final_iter_nums.get_const_data(), d_stop_status.get_data());

    GKO_ASSERT_MTX_NEAR(d_before_preconditioner, before_preconditioner,
                        r<value_type>::value);
    GKO_ASSERT_ARRAY_EQ(stop_status, d_stop_status);
}

TEST_F(Gmres, GmresKernelMultiDotIsEquivalentToRef)
{
    initialize_data();
    auto krylov_basis = krylov_bases->create_subview(
        gko::local_span{
            0, x->get_size()[0] * gko::solver::gmres_default_krylov_dim},
        gko::local_span{0, x->get_size()[1]});
    auto d_krylov_basis = d_krylov_bases->create_subview(
        gko::local_span{
            0, d_x->get_size()[0] * gko::solver::gmres_default_krylov_dim},
        gko::local_span{0, d_x->get_size()[1]});
    auto next_krylov = krylov_bases->create_subview(
        gko::local_span{
            x->get_size()[0] * gko::solver::gmres_default_krylov_dim,
            x->get_size()[0] * (gko::solver::gmres_default_krylov_dim + 1)},
        gko::span{0, x->get_size()[1]});
    auto d_next_krylov = d_krylov_bases->create_subview(
        gko::local_span{
            d_x->get_size()[0] * gko::solver::gmres_default_krylov_dim,
            d_x->get_size()[0] * (gko::solver::gmres_default_krylov_dim + 1)},
        gko::span{0, d_x->get_size()[1]});

    gko::kernels::reference::gmres::multi_dot(
        ref, krylov_basis->get_const_device_view(),
        next_krylov->get_const_device_view(),
        hessenberg_iter->get_device_view());
    gko::kernels::GKO_DEVICE_NAMESPACE::gmres::multi_dot(
        exec, d_krylov_basis->get_const_device_view(),
        d_next_krylov->get_const_device_view(),
        d_hessenberg_iter->get_device_view());

    GKO_ASSERT_MTX_NEAR(d_hessenberg_iter, hessenberg_iter,
                        r<value_type>::value);
}


TEST_F(Gmres, GmresApplyOneRHSIsEquivalentToRef)
{
    int m = 123;
    int n = 1;
    auto ref_solver = ref_gmres_factory->generate(mtx);
    auto exec_solver = exec_gmres_factory->generate(d_mtx);
    auto b = gen_mtx(m, n);
    auto x = gen_mtx(m, n);
    auto d_b = gko::clone(exec, b);
    auto d_x = gko::clone(exec, x);

    ref_solver->apply(b, x);
    exec_solver->apply(d_b, d_x);

    GKO_ASSERT_MTX_NEAR(d_b, b, 0);
    GKO_ASSERT_MTX_NEAR(d_x, x, r<value_type>::value * 1e2);
}


TEST_F(Gmres, GmresApplyMultipleRHSIsEquivalentToRef)
{
    using gko::solver::gmres::ortho_method;
    auto base_params = Solver::build().with_criteria(
        gko::stop::Iteration::build().with_max_iters(246u),
        gko::stop::ResidualNorm<value_type>::build().with_reduction_factor(
            value_type{1e-15}));

    for (auto ortho :
         {ortho_method::mgs, ortho_method::cgs, ortho_method::cgs2}) {
        SCOPED_TRACE(ortho);
        int m = 123;
        int n = 5;
        auto ref_solver =
            base_params.with_ortho_method(ortho).on(ref)->generate(mtx);
        auto exec_solver =
            base_params.with_ortho_method(ortho).on(exec)->generate(d_mtx);
        auto b = gen_mtx(m, n);
        auto x = gen_mtx(m, n);
        auto d_b = gko::clone(exec, b);
        auto d_x = gko::clone(exec, x);

        ref_solver->apply(b, x);
        exec_solver->apply(d_b, d_x);

        GKO_ASSERT_MTX_NEAR(d_b, b, 0);
        GKO_ASSERT_MTX_NEAR(d_x, x, r<value_type>::value * 1e3);
    }
}
