// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include <type_traits>

#include <gtest/gtest.h>

#include <ginkgo/config.hpp>
#include <ginkgo/core/distributed/preconditioner/schwarz.hpp>
#include <ginkgo/core/matrix/csr.hpp>
#include <ginkgo/core/multigrid/pgm.hpp>
#include <ginkgo/core/preconditioner/jacobi.hpp>
#include <ginkgo/core/solver/cg.hpp>
#include <ginkgo/core/stop/iteration.hpp>

#include "core/test/utils.hpp"


template <typename ValueLocalGlobalIndexType>
class SchwarzFactory : public ::testing::Test {
protected:
    using value_type = typename std::tuple_element<
        0, decltype(ValueLocalGlobalIndexType())>::type;
    using local_index_type = typename std::tuple_element<
        1, decltype(ValueLocalGlobalIndexType())>::type;
    using global_index_type = typename std::tuple_element<
        1, decltype(ValueLocalGlobalIndexType())>::type;
    using Schwarz =
        gko::distributed::preconditioner::Schwarz<value_type, local_index_type,
                                                  global_index_type>;
    using Jacobi = gko::preconditioner::Jacobi<value_type, local_index_type>;
    using Pgm = gko::multigrid::Pgm<value_type, local_index_type>;
    using Cg = gko::solver::Cg<value_type>;
    using Mtx = gko::distributed::Matrix<value_type, local_index_type,
                                         global_index_type>;

    SchwarzFactory()
        : exec(gko::ReferenceExecutor::create()),
          jacobi_factory(Jacobi::build().on(exec)),
          pgm_factory(Pgm::build().on(exec)),
          cg_factory(Cg::build().on(exec)),
          mtx(Mtx::create(exec, MPI_COMM_WORLD))
    {
        schwarz = Schwarz::build()
                      .with_local_solver(jacobi_factory)
                      .with_coarse_level(pgm_factory)
                      .with_coarse_solver(cg_factory)
                      .with_coarse_weight(value_type{0.4})
                      .on(exec)
                      ->generate(mtx);
    }


    template <typename T>
    void init_array(T* arr, std::initializer_list<T> vals)
    {
        std::copy(std::begin(vals), std::end(vals), arr);
    }

    void assert_same_precond(gko::ptr_param<const Schwarz> a,
                             gko::ptr_param<const Schwarz> b)
    {
        ASSERT_EQ(a->get_size(), b->get_size());
        ASSERT_EQ(a->get_parameters().local_solver,
                  b->get_parameters().local_solver);
        ASSERT_EQ(a->get_parameters().coarse_level,
                  b->get_parameters().coarse_level);
        ASSERT_EQ(a->get_parameters().coarse_solver,
                  b->get_parameters().coarse_solver);
        ASSERT_EQ(a->get_parameters().coarse_weight,
                  b->get_parameters().coarse_weight);
    }

    std::shared_ptr<const gko::Executor> exec;
    std::unique_ptr<Schwarz> schwarz;
    std::shared_ptr<typename Jacobi::Factory> jacobi_factory;
    std::shared_ptr<typename Pgm::Factory> pgm_factory;
    std::shared_ptr<typename Cg::Factory> cg_factory;
    std::shared_ptr<Mtx> mtx;
};

TYPED_TEST_SUITE(SchwarzFactory, gko::test::ValueLocalGlobalIndexTypes,
                 TupleTypenameNameGenerator);


TYPED_TEST(SchwarzFactory, KnowsItsExecutor)
{
    ASSERT_EQ(this->schwarz->get_executor(), this->exec);
}


TYPED_TEST(SchwarzFactory, CanSetLocalFactory)
{
    ASSERT_EQ(this->schwarz->get_parameters().local_solver,
              this->jacobi_factory);
}


TYPED_TEST(SchwarzFactory, CanSetCoarseLevelFactory)
{
    ASSERT_EQ(this->schwarz->get_parameters().coarse_level, this->pgm_factory);
}


TYPED_TEST(SchwarzFactory, CanSetCoarseSolverFactory)
{
    ASSERT_EQ(this->schwarz->get_parameters().coarse_solver, this->cg_factory);
}


TYPED_TEST(SchwarzFactory, CanSetCoarseWeight)
{
    using value_type = typename TestFixture::value_type;

    ASSERT_EQ(this->schwarz->get_parameters().coarse_weight, value_type{0.4});
}


TYPED_TEST(SchwarzFactory, PassExplicitFactory)
{
    using Jacobi = typename TestFixture::Jacobi;
    using Schwarz = typename TestFixture::Schwarz;
    auto jacobi_factory = gko::share(Jacobi::build().on(this->exec));

    auto factory =
        Schwarz::build().with_local_solver(jacobi_factory).on(this->exec);

    ASSERT_EQ(factory->get_parameters().local_solver, jacobi_factory);
}


TYPED_TEST(SchwarzFactory, ApplyUsesInitialGuessAsLocalSolver)
{
    using value_type = typename TestFixture::value_type;
    using Cg = typename gko::solver::Cg<value_type>;
    using Jacobi = typename TestFixture::Jacobi;
    using Schwarz = typename TestFixture::Schwarz;

    auto schwarz_with_jacobi = Schwarz::build()
                                   .with_local_solver(Jacobi::build())
                                   .on(this->exec)
                                   ->generate(this->mtx);
    auto schwarz_with_cg =
        Schwarz::build()
            .with_local_solver(Cg::build().with_criteria(
                gko::stop::Iteration::build().with_max_iters(1u)))
            .on(this->exec)
            ->generate(this->mtx);

    ASSERT_EQ(schwarz_with_jacobi->apply_uses_initial_guess(), false);
    ASSERT_EQ(schwarz_with_cg->apply_uses_initial_guess(), true);
}


TYPED_TEST(SchwarzFactory, SchwarzCannotBeCopied)
{
    using Schwarz = typename TestFixture::Schwarz;

    ASSERT_FALSE(std::is_copy_constructible<Schwarz>::value);
    ASSERT_FALSE(std::is_copy_assignable<Schwarz>::value);
}


TYPED_TEST(SchwarzFactory, SchwarzCannotBeMoved)
{
    using Schwarz = typename TestFixture::Schwarz;

    ASSERT_FALSE(std::is_move_constructible<Schwarz>::value);
    ASSERT_FALSE(std::is_move_assignable<Schwarz>::value);
}
