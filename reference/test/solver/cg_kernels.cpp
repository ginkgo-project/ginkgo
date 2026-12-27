// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "core/solver/cg_kernels.hpp"

#include <gtest/gtest.h>

#include <ginkgo/core/base/exception.hpp>
#include <ginkgo/core/base/executor.hpp>
#include <ginkgo/core/log/convergence.hpp>
#include <ginkgo/core/log/record.hpp>
#include <ginkgo/core/matrix/dense.hpp>
#include <ginkgo/core/matrix/multivector.hpp>
#include <ginkgo/core/solver/cg.hpp>
#include <ginkgo/core/stop/combined.hpp>
#include <ginkgo/core/stop/iteration.hpp>
#include <ginkgo/core/stop/residual_norm.hpp>
#include <ginkgo/core/stop/time.hpp>

#include "core/test/utils.hpp"


namespace {


template <typename T>
class Cg : public ::testing::Test {
protected:
    using value_type = T;
    using Vec = gko::matrix::MultiVector<value_type>;
    using Dense = gko::matrix::Dense<value_type>;
    using Solver = gko::solver::Cg<value_type>;

    Cg()
        : exec(gko::ReferenceExecutor::create()),
          mtx(gko::initialize<Dense>(
              {{2, -1.0, 0.0}, {-1.0, 2, -1.0}, {0.0, -1.0, 2}}, exec)),
          stopped{},
          non_stopped{},
          cg_factory(Solver::build()
                         .with_criteria(
                             gko::stop::Iteration::build().with_max_iters(400u),
                             gko::stop::Time::build().with_time_limit(
                                 std::chrono::seconds(6)),
                             gko::stop::ResidualNorm<value_type>::build()
                                 .with_reduction_factor(r<value_type>::value))
                         .on(exec)),
          mtx_big(gko::initialize<Dense>(
              {{8828.0, 2673.0, 4150.0, -3139.5, 3829.5, 5856.0},
               {2673.0, 10765.5, 1805.0, 73.0, 1966.0, 3919.5},
               {4150.0, 1805.0, 6472.5, 2656.0, 2409.5, 3836.5},
               {-3139.5, 73.0, 2656.0, 6048.0, 665.0, -132.0},
               {3829.5, 1966.0, 2409.5, 665.0, 4240.5, 4373.5},
               {5856.0, 3919.5, 3836.5, -132.0, 4373.5, 5678.0}},
              exec)),
          cg_factory_big(
              Solver::build()
                  .with_criteria(
                      gko::stop::Iteration::build().with_max_iters(100u),
                      gko::stop::ResidualNorm<value_type>::build()
                          .with_reduction_factor(r<value_type>::value))
                  .on(exec)),
          cg_factory_big2(
              Solver::build()
                  .with_criteria(
                      gko::stop::Iteration::build().with_max_iters(100u),
                      gko::stop::ImplicitResidualNorm<value_type>::build()
                          .with_reduction_factor(r<value_type>::value))
                  .on(exec))
    {
        auto small_size = gko::dim<2>{2, 2};
        auto small_scalar_size = gko::dim<2>{1, small_size[1]};
        small_b = Vec::create(exec, small_size, small_size[1] + 1);
        small_x = Vec::create(exec, small_size, small_size[1] + 2);
        small_one = Vec::create(exec, small_size);
        small_zero = Vec::create(exec, small_size);
        small_prev_rho = Vec::create(exec, small_scalar_size);
        small_rho = Vec::create(exec, small_scalar_size);
        small_beta = Vec::create(exec, small_scalar_size);
        small_zero->fill(0);
        small_one->fill(1);
        small_r = small_zero->clone();
        small_z = small_zero->clone();
        small_p = small_zero->clone();
        small_q = small_zero->clone();
        small_stop = gko::array<gko::stopping_status>(exec, small_size[1]);
        stopped.stop(1);
        non_stopped.reset();
        std::fill_n(small_stop.get_data(), small_stop.get_size(), non_stopped);
    }

    std::shared_ptr<const gko::ReferenceExecutor> exec;
    std::shared_ptr<Dense> mtx;
    std::shared_ptr<Dense> mtx_big;
    std::unique_ptr<Vec> small_one;
    std::unique_ptr<Vec> small_zero;
    std::unique_ptr<Vec> small_prev_rho;
    std::unique_ptr<Vec> small_beta;
    std::unique_ptr<Vec> small_rho;
    std::unique_ptr<Vec> small_x;
    std::unique_ptr<Vec> small_b;
    std::unique_ptr<Vec> small_r;
    std::unique_ptr<Vec> small_z;
    std::unique_ptr<Vec> small_p;
    std::unique_ptr<Vec> small_q;
    gko::array<gko::stopping_status> small_stop;
    gko::stopping_status stopped;
    gko::stopping_status non_stopped;
    std::unique_ptr<typename Solver::Factory> cg_factory;
    std::unique_ptr<typename Solver::Factory> cg_factory_big;
    std::unique_ptr<typename Solver::Factory> cg_factory_big2;
};

TYPED_TEST_SUITE(Cg, gko::test::ValueTypes, TypenameNameGenerator);


TYPED_TEST(Cg, KernelInitialize)
{
    this->small_b->fill(2);
    this->small_r->fill(0);
    this->small_z->fill(1);
    this->small_p->fill(1);
    this->small_q->fill(1);
    this->small_prev_rho->fill(0);
    this->small_rho->fill(1);
    std::fill_n(this->small_stop.get_data(), this->small_stop.get_size(),
                this->stopped);

    gko::kernels::reference::cg::initialize(
        this->exec, this->small_b->get_const_device_view(),
        this->small_r->get_device_view(), this->small_z->get_device_view(),
        this->small_p->get_device_view(), this->small_q->get_device_view(),
        this->small_prev_rho->get_device_view(),
        this->small_rho->get_device_view(), this->small_stop);

    GKO_ASSERT_MTX_NEAR(this->small_r, this->small_b, 0);
    GKO_ASSERT_MTX_NEAR(this->small_z, this->small_zero, 0);
    GKO_ASSERT_MTX_NEAR(this->small_p, this->small_zero, 0);
    GKO_ASSERT_MTX_NEAR(this->small_q, this->small_zero, 0);
    GKO_ASSERT_MTX_NEAR(this->small_rho, l({{0.0, 0.0}}), 0);
    GKO_ASSERT_MTX_NEAR(this->small_prev_rho, l({{1.0, 1.0}}), 0);
    ASSERT_EQ(this->small_stop.get_data()[0], this->non_stopped);
    ASSERT_EQ(this->small_stop.get_data()[1], this->non_stopped);
}


TYPED_TEST(Cg, KernelStep1)
{
    this->small_p->fill(3);
    this->small_z->fill(-2);
    this->small_rho->at(0) = 2;
    this->small_rho->at(1) = 3;
    this->small_prev_rho->at(0) = 8;
    this->small_prev_rho->at(1) = 3;
    this->small_stop.get_data()[1] = this->stopped;

    gko::kernels::reference::cg::step_1(
        this->exec, this->small_p->get_device_view(),
        this->small_z->get_const_device_view(),
        this->small_rho->get_const_device_view(),
        this->small_prev_rho->get_const_device_view(), this->small_stop);

    GKO_ASSERT_MTX_NEAR(this->small_p, l({{-1.25, 3.0}, {-1.25, 3.0}}), 0);
}


TYPED_TEST(Cg, KernelStep1DivByZero)
{
    this->small_p->fill(3);
    this->small_z->fill(-2);
    this->small_rho->fill(1);
    this->small_prev_rho->fill(0);

    gko::kernels::reference::cg::step_1(
        this->exec, this->small_p->get_device_view(),
        this->small_z->get_const_device_view(),
        this->small_rho->get_const_device_view(),
        this->small_prev_rho->get_const_device_view(), this->small_stop);

    GKO_ASSERT_MTX_NEAR(this->small_p, l({{-2.0, -2.0}, {-2.0, -2.0}}), 0);
}


TYPED_TEST(Cg, KernelStep2)
{
    this->small_x->fill(-2);
    this->small_p->fill(3);
    this->small_r->fill(4);
    this->small_q->fill(-5);
    this->small_rho->at(0) = 2;
    this->small_rho->at(1) = 3;
    this->small_beta->at(0) = 8;
    this->small_beta->at(1) = 3;
    this->small_stop.get_data()[1] = this->stopped;

    gko::kernels::reference::cg::step_2(
        this->exec, this->small_x->get_device_view(),
        this->small_r->get_device_view(),
        this->small_p->get_const_device_view(),
        this->small_q->get_const_device_view(),
        this->small_beta->get_const_device_view(),
        this->small_rho->get_const_device_view(), this->small_stop);

    GKO_ASSERT_MTX_NEAR(this->small_x, l({{-1.25, -2.0}, {-1.25, -2.0}}), 0);
    GKO_ASSERT_MTX_NEAR(this->small_r, l({{5.25, 4.0}, {5.25, 4.0}}), 0);
}


TYPED_TEST(Cg, KernelStep2DivByZero)
{
    this->small_x->fill(-2);
    this->small_p->fill(3);
    this->small_r->fill(4);
    this->small_q->fill(-5);
    this->small_rho->fill(1);
    this->small_beta->fill(0);

    gko::kernels::reference::cg::step_2(
        this->exec, this->small_x->get_device_view(),
        this->small_r->get_device_view(),
        this->small_p->get_const_device_view(),
        this->small_q->get_const_device_view(),
        this->small_beta->get_const_device_view(),
        this->small_rho->get_const_device_view(), this->small_stop);

    GKO_ASSERT_MTX_NEAR(this->small_x, l({{-2.0, -2.0}, {-2.0, -2.0}}), 0);
    GKO_ASSERT_MTX_NEAR(this->small_r, l({{4.0, 4.0}, {4.0, 4.0}}), 0);
}


class CgInitialGuess : public ::testing::Test {
protected:
    using Vec = gko::matrix::MultiVector<double>;
    using Dense = gko::matrix::Dense<double>;

    CgInitialGuess() { preconditioner->add_logger(calls); }

    auto make_solver(
        gko::deferred_factory_parameter<gko::stop::CriterionFactory> criterion)
    {
        return gko::solver::Cg<double>::build()
            .with_generated_preconditioner(preconditioner)
            .with_criteria(gko::stop::max_iters(2), criterion)
            .on(exec)
            ->generate(matrix);
    }

    std::shared_ptr<const gko::Executor> exec =
        gko::ReferenceExecutor::create();
    std::shared_ptr<Dense> matrix =
        gko::initialize<Dense>({{2.0, 0.0}, {0.0, 2.0}}, exec);
    std::shared_ptr<Dense> preconditioner =
        gko::initialize<Dense>({{4.0, 0.0}, {0.0, 4.0}}, exec);
    std::shared_ptr<gko::log::Record> calls =
        gko::log::Record::create(gko::log::Logger::linop_apply_started_mask, 0);
    std::unique_ptr<Vec> b = gko::initialize<Vec>({2.125, 2.0}, exec);
    std::unique_ptr<Vec> x = gko::initialize<Vec>({1.0, 1.0}, exec);
};


TEST_F(CgInitialGuess, SkipsPreconditionerForExactInitialGuess)
{
    auto solver = gko::solver::Cg<double>::build()
                      .with_generated_preconditioner(preconditioner)
                      .with_criteria(gko::stop::relative_residual_norm(1e-8))
                      .on(exec)
                      ->generate(matrix);
    x->at(0) = 1.0625;

    solver->apply(b, x);

    ASSERT_TRUE(calls->get().linop_apply_started.empty());
    GKO_ASSERT_MTX_NEAR(x, l({1.0625, 1.0}), 0);
}


TEST_F(CgInitialGuess, SkipsPreconditionerWithinTolerance)
{
    auto solver = make_solver(gko::stop::absolute_residual_norm(0.1875));

    solver->apply(b, x);

    ASSERT_TRUE(calls->get().linop_apply_started.empty());
    GKO_ASSERT_MTX_NEAR(x, l({1.0, 1.0}), 0);
}


TEST_F(CgInitialGuess, PreservesStoppedColumnWhileSolvingOtherRhs)
{
    auto solver = make_solver(gko::stop::absolute_residual_norm(0.1875));
    b = gko::initialize<Vec>({{2.125, 4.0}, {2.0, 4.0}}, exec);
    x = gko::initialize<Vec>({{1.0, 0.0}, {1.0, 0.0}}, exec);

    solver->apply(b, x);

    ASSERT_EQ(calls->get().linop_apply_started.size(), 2);
    GKO_ASSERT_MTX_NEAR(x, l({{1.0, 2.0}, {1.0, 2.0}}), 0);
}


TEST_F(CgInitialGuess, ChecksPreconditionedImplicitResidual)
{
    // ||r|| = 1/8 is below tolerance, but sqrt(r^H z) = 1/4 is not.
    auto solver =
        make_solver(gko::stop::absolute_implicit_residual_norm(0.1875));

    solver->apply(b, x);

    ASSERT_EQ(calls->get().linop_apply_started.size(), 2);
    GKO_ASSERT_MTX_NEAR(x, l({1.0625, 1.0}), 0);
}


TEST_F(CgInitialGuess, LogsPreconditionedResidualForNestedCriterion)
{
    auto log = gko::share(gko::log::Convergence<double>::create());
    auto criterion = gko::stop::absolute_residual_norm(0.1875).on(exec);
    criterion->add_logger(log);
    auto solver =
        make_solver(gko::stop::Combined::build().with_criteria(criterion));

    solver->apply(b, x);

    ASSERT_EQ(calls->get().linop_apply_started.size(), 1);
    ASSERT_TRUE(log->has_converged());
    ASSERT_EQ(log->get_num_iterations(), 0);
    ASSERT_NE(log->get_implicit_sq_resnorm(), nullptr);
    ASSERT_EQ(gko::as<Vec>(log->get_implicit_sq_resnorm())->at(0), 0.0625);
}


TEST_F(CgInitialGuess, LogsPreconditionedResidualOnceAtIterationZero)
{
    auto solver = make_solver(gko::stop::absolute_residual_norm(0.1875));
    auto log = gko::share(
        gko::log::Record::create(gko::log::Logger::iteration_complete_mask, 0));
    solver->add_logger(log);

    solver->apply(b, x);

    ASSERT_EQ(log->get().iteration_completed.size(), 1);
    const auto& event = log->get().iteration_completed.front();
    ASSERT_EQ(event->num_iterations, 0);
    ASSERT_TRUE(event->all_stopped);
    ASSERT_NE(event->implicit_sq_residual_norm, nullptr);
    ASSERT_EQ(gko::as<Vec>(event->implicit_sq_residual_norm.get())->at(0),
              0.0625);
}


TYPED_TEST(Cg, SolvesStencilSystem)
{
    using Vec = typename TestFixture::Vec;
    using value_type = typename TestFixture::value_type;
    auto solver = this->cg_factory->generate(this->mtx);
    auto b = gko::initialize<Vec>({-1.0, 3.0, 1.0}, this->exec);
    auto x = gko::initialize<Vec>({0.0, 0.0, 0.0}, this->exec);

    solver->apply(b, x);

    GKO_ASSERT_MTX_NEAR(x, l({1.0, 3.0, 2.0}), r<value_type>::value);
}


TYPED_TEST(Cg, SolvesStencilSystemMixed)
{
    using value_type = gko::next_precision<typename TestFixture::value_type>;
    using Vec = gko::matrix::MultiVector<value_type>;
    auto solver = this->cg_factory->generate(this->mtx);
    auto b = gko::initialize<Vec>({-1.0, 3.0, 1.0}, this->exec);
    auto x = gko::initialize<Vec>({0.0, 0.0, 0.0}, this->exec);

    solver->apply(b, x);

    GKO_ASSERT_MTX_NEAR(x, l({1.0, 3.0, 2.0}),
                        (r_mixed<value_type, TypeParam>()));
}


TYPED_TEST(Cg, SolvesMultipleStencilSystems)
{
    using Vec = typename TestFixture::Vec;
    using value_type = typename TestFixture::value_type;
    using T = value_type;
    auto solver = this->cg_factory->generate(this->mtx);
    auto b = gko::initialize<Vec>(
        {I<T>{-1.0, 1.0}, I<T>{3.0, 0.0}, I<T>{1.0, 1.0}}, this->exec);
    auto x = gko::initialize<Vec>(
        {I<T>{0.0, 0.0}, I<T>{0.0, 0.0}, I<T>{0.0, 0.0}}, this->exec);

    solver->apply(b, x);

    GKO_ASSERT_MTX_NEAR(x, l({{1.0, 1.0}, {3.0, 1.0}, {2.0, 1.0}}),
                        r<value_type>::value);
}


TYPED_TEST(Cg, SolvesStencilSystemUsingAdvancedApply)
{
    using Vec = typename TestFixture::Vec;
    using value_type = typename TestFixture::value_type;
    auto solver = this->cg_factory->generate(this->mtx);
    auto alpha = gko::initialize<Vec>({2.0}, this->exec);
    auto beta = gko::initialize<Vec>({-1.0}, this->exec);
    auto b = gko::initialize<Vec>({-1.0, 3.0, 1.0}, this->exec);
    auto x = gko::initialize<Vec>({0.5, 1.0, 2.0}, this->exec);

    solver->apply(alpha, b, beta, x);

    GKO_ASSERT_MTX_NEAR(x, l({1.5, 5.0, 2.0}), r<value_type>::value);
}


TYPED_TEST(Cg, SolvesStencilSystemUsingAdvancedApplyMixed)
{
    using value_type = gko::next_precision<typename TestFixture::value_type>;
    using Vec = gko::matrix::MultiVector<value_type>;
    auto solver = this->cg_factory->generate(this->mtx);
    auto alpha = gko::initialize<Vec>({2.0}, this->exec);
    auto beta = gko::initialize<Vec>({-1.0}, this->exec);
    auto b = gko::initialize<Vec>({-1.0, 3.0, 1.0}, this->exec);
    auto x = gko::initialize<Vec>({0.5, 1.0, 2.0}, this->exec);

    solver->apply(alpha, b, beta, x);

    GKO_ASSERT_MTX_NEAR(x, l({1.5, 5.0, 2.0}),
                        (r_mixed<value_type, TypeParam>()));
}


TYPED_TEST(Cg, SolvesMultipleStencilSystemsUsingAdvancedApply)
{
    using Vec = typename TestFixture::Vec;
    using value_type = typename TestFixture::value_type;
    using T = value_type;
    auto solver = this->cg_factory->generate(this->mtx);
    auto alpha = gko::initialize<Vec>({2.0}, this->exec);
    auto beta = gko::initialize<Vec>({-1.0}, this->exec);
    auto b = gko::initialize<Vec>(
        {I<T>{-1.0, 1.0}, I<T>{3.0, 0.0}, I<T>{1.0, 1.0}}, this->exec);
    auto x = gko::initialize<Vec>(
        {I<T>{0.5, 1.0}, I<T>{1.0, 2.0}, I<T>{2.0, 3.0}}, this->exec);

    solver->apply(alpha, b, beta, x);

    GKO_ASSERT_MTX_NEAR(x, l({{1.5, 1.0}, {5.0, 0.0}, {2.0, -1.0}}),
                        r<value_type>::value * 1e1);
}


TYPED_TEST(Cg, SolvesBigMultiVectorSystem1)
{
    using Vec = typename TestFixture::Vec;
    using value_type = typename TestFixture::value_type;
    // the system is already out of half precision range
    SKIP_IF_HALF(value_type);
    auto solver = this->cg_factory_big->generate(this->mtx_big);
    auto b = gko::initialize<Vec>(
        {1300083.0, 1018120.5, 906410.0, -42679.5, 846779.5, 1176858.5},
        this->exec);
    auto x = gko::initialize<Vec>({0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, this->exec);

    solver->apply(b, x);

    GKO_ASSERT_MTX_NEAR(x, l({81.0, 55.0, 45.0, 5.0, 85.0, -10.0}),
                        r<value_type>::value * 1e2);
}


TYPED_TEST(Cg, SolvesBigMultiVectorSystem2)
{
    using Vec = typename TestFixture::Vec;
    using value_type = typename TestFixture::value_type;
    // the system is already out of half precision range
    SKIP_IF_HALF(value_type);
    auto solver = this->cg_factory_big->generate(this->mtx_big);
    auto b = gko::initialize<Vec>(
        {886630.5, -172578.0, 684522.0, -65310.5, 455487.5, 607436.0},
        this->exec);
    auto x = gko::initialize<Vec>({0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, this->exec);

    solver->apply(b, x);

    GKO_ASSERT_MTX_NEAR(x, l({33.0, -56.0, 81.0, -30.0, 21.0, 40.0}),
                        r<value_type>::value * 1e2);
}


TYPED_TEST(Cg, SolvesBigMultiVectorSystem3)
{
    using Vec = typename TestFixture::Vec;
    using value_type = typename TestFixture::value_type;
    // the system is already out of half precision range
    SKIP_IF_HALF(value_type);
    auto solver = this->cg_factory_big2->generate(this->mtx_big);
    auto b = gko::initialize<Vec>(
        {886630.5, -172578.0, 684522.0, -65310.5, 455487.5, 607436.0},
        this->exec);
    auto x = gko::initialize<Vec>({0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, this->exec);

    solver->apply(b, x);

    GKO_ASSERT_MTX_NEAR(x, l({33.0, -56.0, 81.0, -30.0, 21.0, 40.0}),
                        r<value_type>::value * 1e2);
}


TYPED_TEST(Cg, SolvesMultipleMultiVectorSystemForDivergenceCheck)
{
    using Vec = typename TestFixture::Vec;
    using value_type = typename TestFixture::value_type;
    // the system is already out of half precision range
    SKIP_IF_HALF(value_type);
    auto solver = this->cg_factory_big->generate(this->mtx_big);
    auto b1 = gko::initialize<Vec>(
        {1300083.0, 1018120.5, 906410.0, -42679.5, 846779.5, 1176858.5},
        this->exec);
    auto b2 = gko::initialize<Vec>(
        {886630.5, -172578.0, 684522.0, -65310.5, 455487.5, 607436.0},
        this->exec);

    auto x1 = gko::initialize<Vec>({0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, this->exec);
    auto x2 = gko::initialize<Vec>({0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, this->exec);

    auto bc =
        Vec::create(this->exec, gko::dim<2>{this->mtx_big->get_size()[0], 2});
    auto xc =
        Vec::create(this->exec, gko::dim<2>{this->mtx_big->get_size()[1], 2});
    for (size_t i = 0; i < bc->get_size()[0]; ++i) {
        bc->at(i, 0) = b1->at(i);
        bc->at(i, 1) = b2->at(i);

        xc->at(i, 0) = x1->at(i);
        xc->at(i, 1) = x2->at(i);
    }

    solver->apply(b1, x1);
    solver->apply(b2, x2);
    solver->apply(bc, xc);
    auto mergedRes = Vec::create(this->exec, gko::dim<2>{b1->get_size()[0], 2});
    for (size_t i = 0; i < mergedRes->get_size()[0]; ++i) {
        mergedRes->at(i, 0) = x1->at(i);
        mergedRes->at(i, 1) = x2->at(i);
    }

    auto alpha = gko::initialize<Vec>({1.0}, this->exec);
    auto beta = gko::initialize<Vec>({-1.0}, this->exec);

    auto residual1 = Vec::create(this->exec, b1->get_size());
    residual1->copy_from(b1);
    auto residual2 = Vec::create(this->exec, b2->get_size());
    residual2->copy_from(b2);
    auto residualC = Vec::create(this->exec, bc->get_size());
    residualC->copy_from(bc);

    this->mtx_big->apply(alpha, x1, beta, residual1);
    this->mtx_big->apply(alpha, x2, beta, residual2);
    this->mtx_big->apply(alpha, xc, beta, residualC);

    auto normS1 = inf_norm(residual1);
    auto normS2 = inf_norm(residual2);
    auto normC1 = inf_norm(residualC, 0);
    auto normC2 = inf_norm(residualC, 1);
    auto normB1 = inf_norm(b1);
    auto normB2 = inf_norm(b2);

    // make sure that all combined solutions are as good or better than the
    // single solutions
    ASSERT_LE(normC1 / normB1, normS1 / normB1 + r<value_type>::value);
    ASSERT_LE(normC2 / normB2, normS2 / normB2 + r<value_type>::value);

    // Not sure if this is necessary, the assertions above should cover what is
    // needed.
    GKO_ASSERT_MTX_NEAR(xc, mergedRes, r<value_type>::value);
}


TYPED_TEST(Cg, SolvesTransposedBigMultiVectorSystem)
{
    using Vec = typename TestFixture::Vec;
    using value_type = typename TestFixture::value_type;
    // the system is already out of half precision range
    SKIP_IF_HALF(value_type);
    auto solver = this->cg_factory_big->generate(this->mtx_big);
    auto b = gko::initialize<Vec>(
        {1300083.0, 1018120.5, 906410.0, -42679.5, 846779.5, 1176858.5},
        this->exec);
    auto x = gko::initialize<Vec>({0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, this->exec);

    solver->transpose()->apply(b, x);

    GKO_ASSERT_MTX_NEAR(x, l({81.0, 55.0, 45.0, 5.0, 85.0, -10.0}),
                        r<value_type>::value * 1e2);
}


TYPED_TEST(Cg, SolvesConjTransposedBigMultiVectorSystem)
{
    using Vec = typename TestFixture::Vec;
    using value_type = typename TestFixture::value_type;
    // the system is already out of half precision range
    SKIP_IF_HALF(value_type);
    auto solver = this->cg_factory_big->generate(this->mtx_big);
    auto b = gko::initialize<Vec>(
        {1300083.0, 1018120.5, 906410.0, -42679.5, 846779.5, 1176858.5},
        this->exec);
    auto x = gko::initialize<Vec>({0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, this->exec);

    solver->conj_transpose()->apply(b, x);

    GKO_ASSERT_MTX_NEAR(x, l({81.0, 55.0, 45.0, 5.0, 85.0, -10.0}),
                        r<value_type>::value * 1e2);
}


}  // namespace
