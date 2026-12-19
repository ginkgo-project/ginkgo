// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include <memory>

#include <gtest/gtest.h>

#include <ginkgo/core/base/executor.hpp>
#include <ginkgo/core/matrix/dense.hpp>
#include <ginkgo/core/matrix/multivector.hpp>
#include <ginkgo/core/solver/triangular.hpp>

#include "core/test/utils.hpp"


namespace {


template <typename ValueIndexType>
class LowerTrs : public ::testing::Test {
protected:
    using value_type =
        typename std::tuple_element<0, decltype(ValueIndexType())>::type;
    using index_type =
        typename std::tuple_element<1, decltype(ValueIndexType())>::type;
    using Solver = gko::solver::LowerTrs<value_type, index_type>;

    LowerTrs()
        : exec(gko::ReferenceExecutor::create()),
          lower_trs_factory(Solver::build().on(exec))
    {}

    std::shared_ptr<const gko::Executor> exec;
    std::unique_ptr<typename Solver::Factory> lower_trs_factory;
};

TYPED_TEST_SUITE(LowerTrs, gko::test::ValueIndexTypes,
                 PairTypenameNameGenerator);


TYPED_TEST(LowerTrs, LowerTrsFactoryKnowsItsExecutor)
{
    ASSERT_EQ(this->lower_trs_factory->get_executor(), this->exec);
}


TYPED_TEST(LowerTrs, ThrowsOnRectangularMatrixInFactory)
{
    using Mtx = gko::matrix::Dense<typename TestFixture::value_type>;
    std::shared_ptr<Mtx> rectangular_matrix =
        Mtx::create(this->exec, gko::dim<2>{1, 2});

    ASSERT_THROW(this->lower_trs_factory->generate(rectangular_matrix),
                 gko::DimensionMismatch);
}


TYPED_TEST(LowerTrs, TransposePreservesUnitDiagonal)
{
    using value_type = typename TestFixture::value_type;
    using Mtx = gko::matrix::Dense<value_type>;
    using Vec = gko::matrix::MultiVector<value_type>;
    using Solver = typename TestFixture::Solver;
    using TransposedSolver = typename Solver::transposed_type;
    std::shared_ptr<Mtx> mtx = gko::initialize<Mtx>({2.0}, this->exec);
    auto b = gko::initialize<Vec>({8.0}, this->exec);
    auto x = Vec::create(this->exec, gko::dim<2>{1, 1});
    auto lower =
        Solver::build().with_unit_diagonal(true).on(this->exec)->generate(mtx);
    auto upper = TransposedSolver::build()
                     .with_unit_diagonal(true)
                     .on(this->exec)
                     ->generate(mtx);
    auto lower_default = Solver::build().on(this->exec)->generate(mtx);
    auto upper_default =
        TransposedSolver::build().on(this->exec)->generate(mtx);
    auto check_transpose = [&](const auto& solver, value_type expected) {
        x->fill(value_type{-1.0});
        solver->transpose()->apply(b, x);

        EXPECT_EQ(x->at(0, 0), expected);

        x->fill(value_type{-1.0});
        solver->conj_transpose()->apply(b, x);

        EXPECT_EQ(x->at(0, 0), expected);
    };

    check_transpose(lower, value_type{8.0});
    check_transpose(upper, value_type{8.0});
    check_transpose(lower_default, value_type{4.0});
    check_transpose(upper_default, value_type{4.0});
}


}  // namespace
