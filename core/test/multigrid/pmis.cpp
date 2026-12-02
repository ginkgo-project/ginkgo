// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include <memory>

#include <gtest/gtest.h>

#include <ginkgo/core/base/exception.hpp>
#include <ginkgo/core/base/executor.hpp>
#include <ginkgo/core/matrix/csr.hpp>
#include <ginkgo/core/multigrid/pmis.hpp>
#include <ginkgo/core/solver/multigrid.hpp>
#include <ginkgo/core/stop/iteration.hpp>

#include "core/test/utils.hpp"


template <typename ValueIndexType>
class PmisFactory : public ::testing::Test {
protected:
    using value_type =
        typename std::tuple_element<0, decltype(ValueIndexType())>::type;
    using index_type =
        typename std::tuple_element<1, decltype(ValueIndexType())>::type;
    using Mtx = gko::matrix::Csr<value_type, index_type>;
    using Vec = gko::matrix::MultiVector<value_type>;
    using MgLevel = gko::multigrid::Pmis<value_type, index_type>;
    using real_type = gko::remove_complex<value_type>;
    PmisFactory()
        : exec(gko::ReferenceExecutor::create()),
          pmis_factory(MgLevel::build()
                           .with_strength_threshold(real_type{0.125})
                           .with_skip_sorting(true)
                           .on(exec))

    {}

    std::shared_ptr<const gko::Executor> exec;
    std::unique_ptr<typename MgLevel::Factory> pmis_factory;
};

TYPED_TEST_SUITE(PmisFactory, gko::test::ValueIndexTypes,
                 PairTypenameNameGenerator);


TYPED_TEST(PmisFactory, FactoryKnowsItsExecutor)
{
    ASSERT_EQ(this->pmis_factory->get_executor(), this->exec);
}


TYPED_TEST(PmisFactory, DefaultSetting)
{
    using real_type = typename TestFixture::real_type;
    using MgLevel = typename TestFixture::MgLevel;
    auto factory = MgLevel::build().on(this->exec);

    ASSERT_EQ(factory->get_parameters().strength_threshold, real_type{0.25});
    ASSERT_EQ(factory->get_parameters().skip_sorting, false);
    ASSERT_EQ(factory->get_parameters().max_row_sum, real_type{0.9});
}


TYPED_TEST(PmisFactory, SetStrengthThreshold)
{
    using real_type = typename TestFixture::real_type;
    ASSERT_EQ(this->pmis_factory->get_parameters().strength_threshold,
              real_type{0.125});
}

TYPED_TEST(PmisFactory, SetSkipSorting)
{
    ASSERT_EQ(this->pmis_factory->get_parameters().skip_sorting, true);
}


class PmisTerminalCoarsening : public ::testing::Test {
protected:
    using value_type = double;
    using index_type = gko::int32;
    using Mtx = gko::matrix::Csr<value_type, index_type>;
    using MgLevel = gko::multigrid::Pmis<value_type, index_type>;

    PmisTerminalCoarsening() : exec(gko::ReferenceExecutor::create()) {}

    std::shared_ptr<const gko::Executor> exec;
};


TEST_F(PmisTerminalCoarsening, MatrixThatCannotCoarsenAtAllStillFails)
{
    auto fully_summed = gko::share(Mtx::create(exec));
    fully_summed->read({{5, 5},
                        {{0, 0, value_type{4}},
                         {0, 2, value_type{1}},
                         {0, 4, value_type{1}},
                         {1, 1, value_type{4}},
                         {1, 4, value_type{1}},
                         {2, 1, value_type{5}},
                         {2, 2, value_type{3}},
                         {2, 4, value_type{1}},
                         {3, 2, value_type{-1}},
                         {3, 3, value_type{2}},
                         {3, 4, value_type{1}},
                         {4, 4, value_type{1}}}});

    ASSERT_THROW(
        gko::solver::Multigrid::build()
            .with_max_levels(10u)
            .with_min_coarse_rows(2u)
            .with_mg_level(MgLevel::build())
            .with_criteria(gko::stop::Iteration::build().with_max_iters(10u))
            .on(exec)
            ->generate(fully_summed),
        gko::ValueMismatch);
}
