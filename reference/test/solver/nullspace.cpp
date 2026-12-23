// SPDX-FileCopyrightText: 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include <initializer_list>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include <ginkgo/core/base/exception.hpp>
#include <ginkgo/core/base/executor.hpp>
#include <ginkgo/core/base/math.hpp>
#include <ginkgo/core/log/logger.hpp>
#include <ginkgo/core/matrix/csr.hpp>
#include <ginkgo/core/matrix/dense.hpp>
#include <ginkgo/core/preconditioner/jacobi.hpp>
#include <ginkgo/core/preconditioner/nullspace_projection.hpp>
#include <ginkgo/core/solver/cg.hpp>
#include <ginkgo/core/solver/cgs.hpp>
#include <ginkgo/core/solver/gmres.hpp>
#include <ginkgo/core/solver/minres.hpp>
#include <ginkgo/core/solver/nullspace.hpp>
#include <ginkgo/core/stop/iteration.hpp>

#include "core/base/vector_collection.hpp"
#include "core/test/utils.hpp"


namespace {


template <typename T>
class Nullspace : public ::testing::Test {
protected:
    using value_type = T;
    using vec = gko::matrix::MultiVector<value_type>;
    using real = gko::remove_complex<value_type>;

    Nullspace() : exec(gko::ReferenceExecutor::create()) {}

    std::shared_ptr<gko::AbstractMultiVector> col(
        std::initializer_list<value_type> vals)
    {
        auto n = vals.size();
        auto v = vec::create(exec, gko::dim<2>{n, 1});
        gko::size_type i = 0;
        for (auto val : vals) {
            v->at(i++, 0) = val;
        }
        return std::move(v);
    }

    std::shared_ptr<gko::AbstractMultiVector> block(
        std::initializer_list<std::initializer_list<value_type>> cols)
    {
        auto k = cols.size();
        auto n = cols.begin()->size();
        auto v = vec::create(exec, gko::dim<2>{n, k});
        gko::size_type j = 0;
        for (auto c : cols) {
            gko::size_type i = 0;
            for (auto val : c) {
                v->at(i++, j) = val;
            }
            ++j;
        }
        return std::move(v);
    }

    // computes the Gram matrix G(i, j) = b_i^H b_j of the basis vectors
    std::unique_ptr<vec> gram_matrix(
        const std::vector<std::shared_ptr<gko::AbstractMultiVector>>& basis)
    {
        const auto k = basis.size();
        auto gram = vec::create(exec, gko::dim<2>{k, k});
        auto entry = vec::create(exec, gko::dim<2>{1, 1});
        for (gko::size_type i = 0; i < k; ++i) {
            for (gko::size_type j = 0; j < k; ++j) {
                basis.at(i)->compute_conj_dot(basis.at(j), entry);
                gram->at(i, j) = entry->at(0, 0);
            }
        }
        return gram;
    }

    std::unique_ptr<vec> test_vector(gko::size_type n, gko::size_type k)
    {
        auto v = vec::create(exec, gko::dim<2>{n, k});
        for (gko::size_type i = 0; i < n; ++i) {
            for (gko::size_type j = 0; j < k; ++j) {
                v->at(i, j) = static_cast<value_type>(
                    static_cast<real>((3 * i + 5 * j) % 7) - real{2});
            }
        }
        return v;
    }

    std::shared_ptr<gko::matrix::Csr<value_type, int>> laplacian(int n)
    {
        gko::matrix_data<value_type, int> data(gko::dim<2>(n, n));
        for (int i = 0; i < n; ++i) {
            value_type diag{};
            if (i > 0) {
                data.nonzeros.emplace_back(i, i - 1, -gko::one<value_type>());
                diag += gko::one<value_type>();
            }
            if (i < n - 1) {
                data.nonzeros.emplace_back(i, i + 1, -gko::one<value_type>());
                diag += gko::one<value_type>();
            }
            data.nonzeros.emplace_back(i, i, diag);
        }
        data.sort_row_major();
        auto mtx = gko::share(gko::matrix::Csr<value_type, int>::create(exec));
        mtx->read(data);
        return mtx;
    }

    std::shared_ptr<const gko::ReferenceExecutor> exec;
};

TYPED_TEST_SUITE(Nullspace, gko::test::ValueTypes, TypenameNameGenerator);


struct AllocationCounter : gko::log::Logger {
    AllocationCounter()
        : gko::log::Logger(gko::log::Logger::allocation_completed_mask)
    {}

    void on_allocation_completed(const gko::Executor*, const gko::size_type&,
                                 const gko::uintptr&) const override
    {
        ++count;
    }

    mutable int count = 0;
};


TYPED_TEST(Nullspace, ProjectRemovesComponentAlongBasis)
{
    using vec = typename TestFixture::vec;
    using value_type = typename TestFixture::value_type;
    const auto o = gko::one<value_type>();
    const auto z = gko::zero<value_type>();
    auto ns = gko::solver::Nullspace<value_type>::create(
        this->exec, {this->col({o, o, z, z})});
    auto v = gko::initialize<vec>(
        {value_type{2}, value_type{0}, value_type{5}, value_type{7}},
        this->exec);

    ns->project(v);

    GKO_ASSERT_MTX_NEAR(v,
                        gko::initialize<vec>({value_type{1}, value_type{-1},
                                              value_type{5}, value_type{7}},
                                             this->exec),
                        r<value_type>::value);
}


TYPED_TEST(Nullspace, ConstantProjectionRemovesMeanOfAnySize)
{
    using vec = typename TestFixture::vec;
    using value_type = typename TestFixture::value_type;
    auto ns =
        gko::solver::Nullspace<value_type>::create_from_constant(this->exec);
    auto v3 = gko::initialize<vec>(
        {value_type{1}, value_type{2}, value_type{6}}, this->exec);
    auto v4 = gko::initialize<vec>(
        {value_type{1}, value_type{2}, value_type{3}, value_type{6}},
        this->exec);

    ns->project(v3);
    ns->project(v4);

    ASSERT_TRUE(ns->contains_constant());
    ASSERT_EQ(ns->get_dimension(), gko::size_type{1});
    GKO_ASSERT_MTX_NEAR(
        v3,
        gko::initialize<vec>({value_type{-2}, value_type{-1}, value_type{3}},
                             this->exec),
        r<value_type>::value);
    GKO_ASSERT_MTX_NEAR(v4,
                        gko::initialize<vec>({value_type{-2}, value_type{-1},
                                              value_type{0}, value_type{3}},
                                             this->exec),
                        r<value_type>::value);
}


TYPED_TEST(Nullspace, ProjectConvertsPrecision)
{
    using value_type = typename TestFixture::value_type;
    using other_type = gko::next_precision<value_type>;
    using other_vec = gko::matrix::MultiVector<other_type>;
    auto ns = gko::solver::Nullspace<value_type>::create_from_constant(
        this->exec, gko::dim<2>{4, 4});
    auto v = gko::initialize<other_vec>(
        {other_type{1}, other_type{2}, other_type{3}, other_type{6}},
        this->exec);

    ns->project(v);

    GKO_ASSERT_MTX_NEAR(
        v,
        gko::initialize<other_vec>(
            {other_type{-2}, other_type{-1}, other_type{0}, other_type{3}},
            this->exec),
        r<value_type>::value);
}


TYPED_TEST(Nullspace, ProjectRemovesBasisAndConstant)
{
    using vec = typename TestFixture::vec;
    using value_type = typename TestFixture::value_type;
    auto ns = gko::solver::Nullspace<value_type>::create(
        this->exec,
        {this->col(
            {value_type{1}, value_type{2}, value_type{3}, value_type{4}})},
        true);
    auto v = gko::initialize<vec>(
        {value_type{4}, value_type{1}, value_type{2}, value_type{9}},
        this->exec);

    ns->project(v);

    ASSERT_EQ(ns->get_dimension(), gko::size_type{2});
    GKO_ASSERT_MTX_NEAR(
        v,
        gko::initialize<vec>({value_type{2.4}, value_type{-2.2},
                              value_type{-2.8}, value_type{2.6}},
                             this->exec),
        r<value_type>::value);
}


TYPED_TEST(Nullspace, ApplyMatchesProject)
{
    using vec = typename TestFixture::vec;
    using value_type = typename TestFixture::value_type;
    const auto o = gko::one<value_type>();
    const auto z = gko::zero<value_type>();
    auto ns = gko::solver::Nullspace<value_type>::create(
        this->exec, {this->col({o, o, z, z})}, true);
    auto v = this->test_vector(4, 2);
    auto out = vec::create(this->exec, v->get_size());

    ns->apply(v, out);
    ns->project(v);

    GKO_ASSERT_MTX_NEAR(out, v, r<value_type>::value);
}


TYPED_TEST(Nullspace, AdvancedApplyMatchesProject)
{
    using vec = typename TestFixture::vec;
    using value_type = typename TestFixture::value_type;
    const auto o = gko::one<value_type>();
    const auto z = gko::zero<value_type>();
    auto ns = gko::solver::Nullspace<value_type>::create(
        this->exec, {this->col({o, o, z, z})}, true);
    auto alpha = gko::initialize<vec>({value_type{2}}, this->exec);
    auto beta = gko::initialize<vec>({value_type{-1}}, this->exec);
    auto b = this->test_vector(4, 2);
    auto x = this->test_vector(4, 2);
    x->scale(gko::initialize<vec>({value_type{3}}, this->exec));
    auto expected = gko::clone(b);
    ns->project(expected);
    expected->scale(alpha);
    expected->sub_scaled(gko::initialize<vec>({o}, this->exec), x);

    ns->apply(alpha, b, beta, x);

    GKO_ASSERT_MTX_NEAR(x, expected, r<value_type>::value);
}


TYPED_TEST(Nullspace, OrthonormalizesBasis)
{
    using vec = typename TestFixture::vec;
    using value_type = typename TestFixture::value_type;
    const auto o = gko::one<value_type>();
    const auto z = gko::zero<value_type>();
    auto ns = gko::solver::Nullspace<value_type>::create(
        this->exec, {this->col({o, o, z, z}), this->col({o, z, o, z})});

    auto basis = ns->get_basis();
    ASSERT_EQ(basis.size(), 2);
    ASSERT_EQ(basis.at(0)->get_size(), (gko::dim<2>{4, 1}));
    auto gram = this->gram_matrix(basis);
    GKO_ASSERT_MTX_NEAR(gram,
                        gko::initialize<vec>({{o, z}, {z, o}}, this->exec),
                        r<value_type>::value);
}


TYPED_TEST(Nullspace, OrthonormalizesComplexBasis)
{
    using vec = typename TestFixture::vec;
    using value_type = typename TestFixture::value_type;
    if constexpr (gko::is_complex<value_type>()) {
        using real = typename TestFixture::real;
        const auto o = gko::one<value_type>();
        const auto z = gko::zero<value_type>();
        const auto i = value_type{real{0}, real{1}};
        auto ns = gko::solver::Nullspace<value_type>::create(
            this->exec, {this->col({o, i}), this->col({z, o})});
        auto v = gko::initialize<vec>(
            {value_type{real{1}, real{2}}, value_type{real{3}, real{-1}}},
            this->exec);

        ns->project(v);

        auto gram = this->gram_matrix(ns->get_basis());
        GKO_ASSERT_MTX_NEAR(gram,
                            gko::initialize<vec>({{o, z}, {z, o}}, this->exec),
                            r<value_type>::value);
        auto norm = gko::matrix::MultiVector<real>::create(this->exec,
                                                           gko::dim<2>{1, 1});
        v->compute_norm2(norm);
        ASSERT_LT(norm->at(0, 0), r<value_type>::value);
    }
}


TYPED_TEST(Nullspace, DropsConstantBasisVectorIfConstantIncluded)
{
    using value_type = typename TestFixture::value_type;
    const auto t = value_type{3};
    auto ns = gko::solver::Nullspace<value_type>::create(
        this->exec, {this->col({t, t, t, t})}, true);

    ASSERT_TRUE(ns->get_basis().empty());
    ASSERT_EQ(ns->get_dimension(), gko::size_type{1});
}


TYPED_TEST(Nullspace, DropsDependentColumnsIndependentOfScale)
{
    using vec = typename TestFixture::vec;
    using value_type = typename TestFixture::value_type;
    using real = typename TestFixture::real;
    const auto large =
        real{1} / gko::sqrt(std::numeric_limits<real>::epsilon());
    const value_type u[] = {value_type{0.1}, value_type{0.7}, value_type{0.3},
                            value_type{0.9}};
    auto ns = gko::solver::Nullspace<value_type>::create(
        this->exec,
        {this->col({u[0], u[1], u[2], u[3]}),
         this->col({u[0] * large, u[1] * large, u[2] * large, u[3] * large})});
    auto v = gko::initialize<vec>(
        {value_type{7}, value_type{-1}, value_type{0}, value_type{0}},
        this->exec);
    auto v_orig = gko::clone(v);

    ns->project(v);

    ASSERT_EQ(ns->get_dimension(), gko::size_type{1});
    GKO_ASSERT_MTX_NEAR(v, v_orig, r<value_type>::value);
}


TYPED_TEST(Nullspace, KeepsSmallScaleBasis)
{
    using vec = typename TestFixture::vec;
    using value_type = typename TestFixture::value_type;
    using real = typename TestFixture::real;
    const auto s = static_cast<value_type>(
        gko::sqrt(std::numeric_limits<real>::epsilon()));
    auto ns = gko::solver::Nullspace<value_type>::create(
        this->exec, {this->col({s, s, s, s})});
    auto v = gko::initialize<vec>(
        {value_type{1}, value_type{2}, value_type{3}, value_type{6}},
        this->exec);
    auto expected = gko::initialize<vec>(
        {value_type{-2}, value_type{-1}, value_type{0}, value_type{3}},
        this->exec);

    ns->project(v);

    ASSERT_EQ(ns->get_dimension(), gko::size_type{1});
    GKO_ASSERT_MTX_NEAR(v, expected, r<value_type>::value);
}


TYPED_TEST(Nullspace, AcceptsMultiColumnBasisEntries)
{
    using value_type = typename TestFixture::value_type;
    const auto o = gko::one<value_type>();
    const auto z = gko::zero<value_type>();
    auto ns_cols = gko::solver::Nullspace<value_type>::create(
        this->exec, {this->col({o, o, z, z}), this->col({o, z, o, z})});
    auto ns_block = gko::solver::Nullspace<value_type>::create(
        this->exec, {this->block({{o, o, z, z}, {o, z, o, z}})});
    auto v1 = this->test_vector(4, 1);
    auto v2 = gko::clone(v1);

    ns_cols->project(v1);
    ns_block->project(v2);

    GKO_ASSERT_MTX_NEAR(v1, v2, r<value_type>::value);
}


TYPED_TEST(Nullspace, ProjectsColumnsIndependently)
{
    using value_type = typename TestFixture::value_type;
    const auto o = gko::one<value_type>();
    const auto z = gko::zero<value_type>();
    auto ns = gko::solver::Nullspace<value_type>::create(
        this->exec, {this->col({o, o, z, z, z})}, true);
    auto v = this->test_vector(5, 3);
    auto expected = gko::clone(v);
    for (gko::size_type j = 0; j < 3; ++j) {
        ns->project(expected->create_subview(gko::local_span{0, 5},
                                             gko::local_span{j, j + 1}));
    }

    ns->project(v);

    GKO_ASSERT_MTX_NEAR(v, expected, r<value_type>::value);
}


TYPED_TEST(Nullspace, ProjectDoesNotAllocateAfterFirstUse)
{
    using value_type = typename TestFixture::value_type;
    const auto o = gko::one<value_type>();
    const auto z = gko::zero<value_type>();
    auto exec = gko::ReferenceExecutor::create();
    auto ns = gko::solver::Nullspace<value_type>::create(
        exec, {this->col({o, -o, z, z})}, true);
    auto v = gko::clone(exec, this->test_vector(4, 2));
    ns->project(v);
    auto logger = std::make_shared<AllocationCounter>();
    exec->add_logger(logger);

    ns->project(v);
    ns->project(v);

    exec->remove_logger(logger);
    ASSERT_EQ(logger->count, 0);
}


TYPED_TEST(Nullspace, ThrowsOnRowMismatch)
{
    using value_type = typename TestFixture::value_type;
    auto ns = gko::solver::Nullspace<value_type>::create_from_constant(
        this->exec, gko::dim<2>{4, 4});
    auto v = this->test_vector(5, 1);

    ASSERT_THROW(ns->project(v), gko::DimensionMismatch);
}


TYPED_TEST(Nullspace, UnsupportedSolverRejectsNullspace)
{
    using value_type = typename TestFixture::value_type;
    auto mtx = this->laplacian(4);
    auto ns =
        gko::share(gko::solver::Nullspace<value_type>::create_from_constant(
            this->exec, mtx->get_size()));
    auto factory =
        gko::solver::Cgs<value_type>::build()
            .with_criteria(gko::stop::Iteration::build().with_max_iters(1u))
            .with_nullspace(ns)
            .on(this->exec);

    ASSERT_THROW(factory->generate(mtx), gko::NotSupported);
}


TYPED_TEST(Nullspace, HermitianSolverUsesNullspaceAsLeftNullspace)
{
    using value_type = typename TestFixture::value_type;
    auto mtx = this->laplacian(4);
    auto ns =
        gko::share(gko::solver::Nullspace<value_type>::create_from_constant(
            this->exec, mtx->get_size()));
    auto criterion = gko::stop::Iteration::build().with_max_iters(1u);

    auto cg = gko::solver::Cg<value_type>::build()
                  .with_criteria(criterion)
                  .with_nullspace(ns)
                  .on(this->exec)
                  ->generate(mtx);
    auto gmres = gko::solver::Gmres<value_type>::build()
                     .with_criteria(criterion)
                     .with_nullspace(ns)
                     .on(this->exec)
                     ->generate(mtx);

    ASSERT_EQ(cg->get_left_nullspace(), cg->get_nullspace());
    ASSERT_EQ(gmres->get_left_nullspace(), nullptr);
}


TYPED_TEST(Nullspace, SolverWrapsPreconditionerInProjection)
{
    using value_type = typename TestFixture::value_type;
    using Projection = gko::preconditioner::NullspaceProjection<value_type>;
    auto mtx = this->laplacian(4);
    auto ns =
        gko::share(gko::solver::Nullspace<value_type>::create_from_constant(
            this->exec, mtx->get_size()));
    auto jacobi =
        gko::share(gko::preconditioner::Jacobi<value_type, int>::build()
                       .with_max_block_size(1u)
                       .on(this->exec)
                       ->generate(mtx));
    auto criterion = gko::stop::Iteration::build().with_max_iters(1u);

    auto cg = gko::solver::Cg<value_type>::build()
                  .with_criteria(criterion)
                  .with_generated_preconditioner(jacobi)
                  .with_nullspace(ns)
                  .on(this->exec)
                  ->generate(mtx);
    auto minres = gko::solver::Minres<value_type>::build()
                      .with_criteria(criterion)
                      .with_generated_preconditioner(jacobi)
                      .with_nullspace(ns)
                      .on(this->exec)
                      ->generate(mtx);

    auto cg_projection = gko::as<Projection>(cg->get_preconditioner());
    auto minres_projection = gko::as<Projection>(minres->get_preconditioner());
    ASSERT_EQ(cg_projection->get_preconditioner(), jacobi);
    ASSERT_EQ(cg->get_unprojected_preconditioner(), jacobi);
    ASSERT_TRUE(cg_projection->get_nullspace()->contains_constant());
    ASSERT_EQ(cg_projection->get_left_nullspace(), nullptr);
    ASSERT_TRUE(minres_projection->get_nullspace()->contains_constant());
    ASSERT_TRUE(minres_projection->get_left_nullspace()->contains_constant());
}


TYPED_TEST(Nullspace, SolverWrapsProjectionMissingItsNullspaces)
{
    using value_type = typename TestFixture::value_type;
    using Projection = gko::preconditioner::NullspaceProjection<value_type>;
    auto mtx = this->laplacian(4);
    auto ns = gko::share(
        gko::solver::Nullspace<value_type>::create_from_constant(this->exec));
    auto unprojected =
        gko::share(Projection::build().on(this->exec)->generate(mtx));
    auto one_sided = gko::share(
        Projection::build().with_nullspace(ns).on(this->exec)->generate(mtx));
    auto criterion = gko::stop::Iteration::build().with_max_iters(1u);
    auto cg_factory = gko::solver::Cg<value_type>::build()
                          .with_criteria(criterion)
                          .with_nullspace(ns)
                          .on(this->exec);
    auto minres_factory = gko::solver::Minres<value_type>::build()
                              .with_criteria(criterion)
                              .with_nullspace(ns)
                              .on(this->exec);
    auto cg = cg_factory->generate(mtx);
    auto minres = minres_factory->generate(mtx);

    cg->set_preconditioner(unprojected);
    auto cg_unprojected = cg->get_preconditioner();
    cg->set_preconditioner(one_sided);
    auto cg_one_sided = cg->get_preconditioner();
    minres->set_preconditioner(one_sided);
    auto minres_one_sided = minres->get_preconditioner();

    ASSERT_EQ(gko::as<Projection>(cg_unprojected)->get_preconditioner(),
              unprojected);
    ASSERT_EQ(cg_one_sided, one_sided);
    ASSERT_EQ(gko::as<Projection>(minres_one_sided)->get_preconditioner(),
              one_sided);
    ASSERT_NE(gko::as<Projection>(minres_one_sided)->get_left_nullspace(),
              nullptr);
}


TYPED_TEST(Nullspace, SetPreconditionerWrapsItOnSolverExecutor)
{
    using value_type = typename TestFixture::value_type;
    using Projection = gko::preconditioner::NullspaceProjection<value_type>;
    auto other_exec = gko::ReferenceExecutor::create();
    auto mtx = this->laplacian(4);
    auto jacobi =
        gko::share(gko::preconditioner::Jacobi<value_type, int>::build()
                       .with_max_block_size(1u)
                       .on(other_exec)
                       ->generate(mtx));
    auto solver =
        gko::solver::Cg<value_type>::build()
            .with_criteria(gko::stop::Iteration::build().with_max_iters(1u))
            .with_nullspace(gko::share(
                gko::solver::Nullspace<value_type>::create_from_constant(
                    this->exec)))
            .on(this->exec)
            ->generate(mtx);

    solver->set_preconditioner(jacobi);

    auto projection = gko::as<Projection>(solver->get_preconditioner());
    ASSERT_TRUE(projection->get_nullspace()->contains_constant());
    ASSERT_EQ(projection->get_executor(), this->exec);
    ASSERT_EQ(projection->get_preconditioner()->get_executor(), this->exec);
}


TYPED_TEST(Nullspace, SolverAdaptsConstantNullspaceToMatrix)
{
    using value_type = typename TestFixture::value_type;
    using other_type = gko::to_complex<gko::next_precision<value_type>>;
    auto ns = gko::share(
        gko::solver::Nullspace<other_type>::create_from_constant(this->exec));
    auto factory =
        gko::solver::Cg<value_type>::build()
            .with_criteria(gko::stop::Iteration::build().with_max_iters(1u))
            .with_nullspace(ns)
            .on(this->exec);

    auto solver4 = factory->generate(this->laplacian(4));
    auto solver6 = factory->generate(this->laplacian(6));

    ASSERT_EQ(solver4->get_nullspace()->get_size(), (gko::dim<2>{4, 4}));
    ASSERT_EQ(solver6->get_nullspace()->get_size(), (gko::dim<2>{6, 6}));
    ASSERT_TRUE(solver6->get_nullspace()->contains_constant());
}


TYPED_TEST(Nullspace, SolverRejectsBasisOfWrongSize)
{
    using value_type = typename TestFixture::value_type;
    const auto o = gko::one<value_type>();
    const auto z = gko::zero<value_type>();
    auto ns = gko::share(gko::solver::Nullspace<value_type>::create(
        this->exec, {this->col({o, o, z, z})}));
    auto factory =
        gko::solver::Cg<value_type>::build()
            .with_criteria(gko::stop::Iteration::build().with_max_iters(1u))
            .with_nullspace(ns)
            .on(this->exec);

    ASSERT_THROW(factory->generate(this->laplacian(6)), gko::DimensionMismatch);
}


TYPED_TEST(Nullspace, SolverRejectsBasisOfOtherValueType)
{
    using value_type = typename TestFixture::value_type;
    using other_type = gko::next_precision<value_type>;
    const auto o = gko::one<other_type>();
    const auto z = gko::zero<other_type>();
    auto mtx = this->laplacian(4);
    auto ns = gko::share(gko::solver::Nullspace<other_type>::create(
        this->exec,
        {gko::share(gko::initialize<gko::matrix::MultiVector<other_type>>(
            {o, o, z, z}, this->exec))}));
    auto factory =
        gko::solver::Cg<value_type>::build()
            .with_criteria(gko::stop::Iteration::build().with_max_iters(1u))
            .with_nullspace(ns)
            .on(this->exec);

    ASSERT_THROW(factory->generate(mtx), gko::InvalidStateError);
}


TYPED_TEST(Nullspace, SolversGeneratesDifferentNullspaces)
{
    using value_type = typename TestFixture::value_type;
    using vec = typename TestFixture::vec;
    const auto o = gko::one<value_type>();
    const auto z = gko::zero<value_type>();
    auto mtx = this->laplacian(4);
    auto ns = gko::share(gko::solver::Nullspace<value_type>::create(
        this->exec, {this->col({o, -o, z, z})}, true));
    auto factory =
        gko::solver::Cg<value_type>::build()
            .with_criteria(gko::stop::Iteration::build().with_max_iters(1u))
            .with_nullspace(ns)
            .on(this->exec);

    auto solver1 = factory->generate(mtx);
    auto solver2 = factory->generate(mtx);

    ASSERT_NE(solver1->get_nullspace(), ns);
    ASSERT_NE(solver1->get_nullspace(), solver2->get_nullspace());
    ASSERT_EQ(solver1->get_nullspace()->contains_constant(),
              ns->contains_constant());
    ASSERT_EQ(solver1->get_nullspace()->contains_constant(),
              solver2->get_nullspace()->contains_constant());
    for (size_t i = 0; i < ns->get_basis().size(); ++i) {
        GKO_ASSERT_MTX_NEAR(
            gko::as<vec>(solver1->get_nullspace()->get_basis().at(i)),
            gko::as<vec>(ns->get_basis().at(i)), 0.0);
        GKO_ASSERT_MTX_NEAR(
            gko::as<vec>(solver1->get_nullspace()->get_basis().at(i)),
            gko::as<vec>(solver2->get_nullspace()->get_basis().at(i)), 0.0);
    }
}


TYPED_TEST(Nullspace, SolverMovesNullspaceToItsExecutor)
{
    using value_type = typename TestFixture::value_type;
    const auto o = gko::one<value_type>();
    const auto z = gko::zero<value_type>();
    auto other_exec = gko::ReferenceExecutor::create();
    auto mtx = this->laplacian(4);
    auto ns = gko::share(gko::solver::Nullspace<value_type>::create(
        other_exec, {this->col({o, -o, z, z})}, true));
    auto solver =
        gko::solver::Cg<value_type>::build()
            .with_criteria(gko::stop::Iteration::build().with_max_iters(1u))
            .with_nullspace(ns)
            .on(this->exec)
            ->generate(mtx);

    ASSERT_EQ(solver->get_nullspace()->get_executor(), this->exec);
    ASSERT_EQ(solver->get_left_nullspace()->get_executor(), this->exec);
}


TYPED_TEST(Nullspace, TransposedSolverSwapsNullspaces)
{
    using value_type = typename TestFixture::value_type;
    using vec = typename TestFixture::vec;
    using Gmres = gko::solver::Gmres<value_type>;
    const auto o = gko::one<value_type>();
    const auto z = gko::zero<value_type>();
    auto mtx = this->laplacian(4);
    auto right = gko::share(gko::solver::Nullspace<value_type>::create(
        this->exec, {this->col({o, o, z, z})}));
    auto left =
        gko::share(gko::solver::Nullspace<value_type>::create_from_constant(
            this->exec, mtx->get_size()));
    auto solver =
        Gmres::build()
            .with_criteria(gko::stop::Iteration::build().with_max_iters(1u))
            .with_nullspace(right)
            .with_left_nullspace(left)
            .on(this->exec)
            ->generate(mtx);

    auto conj_trans = gko::as<Gmres>(solver->conj_transpose());

    ASSERT_EQ(conj_trans->get_nullspace()->contains_constant(),
              left->contains_constant());
    ASSERT_EQ(conj_trans->get_nullspace()->get_basis().size(),
              left->get_basis().size());
    for (size_t i = 0; i < right->get_basis().size(); ++i) {
        GKO_ASSERT_MTX_NEAR(
            gko::as<vec>(conj_trans->get_left_nullspace()->get_basis().at(i)),
            gko::as<vec>(right->get_basis().at(i)), 0.0);
    }
    if (gko::is_complex<value_type>()) {
        ASSERT_THROW(solver->transpose(), gko::NotSupported);
    } else {
        auto trans = gko::as<Gmres>(solver->transpose());

        ASSERT_EQ(trans->get_nullspace()->contains_constant(),
                  left->contains_constant());
        ASSERT_EQ(trans->get_nullspace()->get_basis().size(),
                  left->get_basis().size());
        for (size_t i = 0; i < right->get_basis().size(); ++i) {
            GKO_ASSERT_MTX_NEAR(
                gko::as<vec>(trans->get_left_nullspace()->get_basis().at(i)),
                gko::as<vec>(right->get_basis().at(i)), 0.0);
        }
    }
}


}  // namespace
