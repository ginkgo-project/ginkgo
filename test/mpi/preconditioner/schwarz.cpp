// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include <array>
#include <memory>
#include <random>

#include <mpi.h>

#include <gtest/gtest.h>

#include <ginkgo/config.hpp>
#include <ginkgo/core/base/array.hpp>
#include <ginkgo/core/base/matrix_data.hpp>
#include <ginkgo/core/base/workspace.hpp>
#include <ginkgo/core/distributed/matrix.hpp>
#include <ginkgo/core/distributed/partition.hpp>
#include <ginkgo/core/distributed/preconditioner/schwarz.hpp>
#include <ginkgo/core/distributed/vector.hpp>
#include <ginkgo/core/log/logger.hpp>
#include <ginkgo/core/matrix/csr.hpp>
#include <ginkgo/core/matrix/dense.hpp>
#include <ginkgo/core/matrix/multivector.hpp>
#include <ginkgo/core/multigrid/pgm.hpp>
#include <ginkgo/core/multigrid/pmis.hpp>
#include <ginkgo/core/preconditioner/jacobi.hpp>
#include <ginkgo/core/solver/bicgstab.hpp>
#include <ginkgo/core/solver/cg.hpp>
#include <ginkgo/core/solver/multigrid.hpp>
#include <ginkgo/core/stop/iteration.hpp>
#include <ginkgo/core/stop/residual_norm.hpp>

#include "core/test/utils.hpp"
#include "core/test/utils/matrix_generator.hpp"
#include "core/utils/matrix_utils.hpp"
#include "test/utils/mpi/common_fixture.hpp"


template <typename ValueLocalGlobalIndexType>
class SchwarzPreconditioner : public CommonMpiTestFixture {
protected:
    using value_type = typename std::tuple_element<
        0, decltype(ValueLocalGlobalIndexType())>::type;
    using local_index_type = typename std::tuple_element<
        1, decltype(ValueLocalGlobalIndexType())>::type;
    using global_index_type = typename std::tuple_element<
        2, decltype(ValueLocalGlobalIndexType())>::type;
    using csr = gko::matrix::Csr<value_type, local_index_type>;
    using dist_mtx_type = gko::distributed::Matrix<value_type, local_index_type,
                                                   global_index_type>;
    using dist_vec_type = gko::distributed::Vector<value_type>;
    using local_vec_type = gko::matrix::MultiVector<value_type>;
    using dist_prec_type =
        gko::distributed::preconditioner::Schwarz<value_type, local_index_type,
                                                  global_index_type>;
    using solver_type = gko::solver::Bicgstab<value_type>;
    using mg_prec_type = gko::solver::Multigrid;
    using local_prec_type =
        gko::preconditioner::Jacobi<value_type, local_index_type>;
    using coarse_solver_type =
        gko::preconditioner::Jacobi<value_type, local_index_type>;
    using coarse_level_type = gko::multigrid::Pgm<value_type, local_index_type>;
    using local_matrix_type = gko::matrix::Csr<value_type, local_index_type>;
    using non_dist_matrix_type =
        gko::matrix::Csr<value_type, global_index_type>;
    using Partition =
        gko::distributed::Partition<local_index_type, global_index_type>;
    using matrix_data = gko::matrix_data<value_type, global_index_type>;


    SchwarzPreconditioner()
        : CommonMpiTestFixture(),
          size{8, 8},
          mat_input{size,
                    {{0, 0, 2},  {0, 1, -1}, {1, 0, -1}, {1, 1, 2},  {1, 2, -1},
                     {2, 1, -1}, {2, 2, 2},  {2, 3, -1}, {3, 2, -1}, {3, 3, 2},
                     {3, 4, -1}, {4, 3, -1}, {4, 4, 2},  {4, 5, -1}, {5, 4, -1},
                     {5, 5, 2},  {5, 6, -1}, {6, 5, -1}, {6, 6, 2},  {6, 7, -1},
                     {7, 6, -1}, {7, 7, 2}}}
    {
        row_part = Partition::build_from_contiguous(
            exec, gko::array<global_index_type>(
                      exec, I<global_index_type>{0, 2, 4, 8}));

        // the default off-diag matrix uses Coo, which does not support half
        // precision on HIP and DPCPP because of atomic
        dist_mat = dist_mtx_type::create(
            exec, comm, csr::create(exec),
            csr::create(exec, gko::matrix::csr::spmv_strategy::classical));
        dist_mat->read_distributed(mat_input, row_part);
        non_dist_mat = non_dist_matrix_type::create(exec);
        non_dist_mat->read(mat_input);

        auto nrhs = 1;
        auto global_size =
            gko::dim<2>{size[0], static_cast<gko::size_type>(nrhs)};
        auto local_size = gko::dim<2>{
            static_cast<gko::size_type>(row_part->get_part_size(comm.rank())),
            static_cast<gko::size_type>(nrhs)};
        auto dist_result =
            dist_vec_type::create(ref, comm, global_size, local_size, nrhs);
        dist_b = gko::share(gko::clone(exec, dist_result));
        dist_b->fill(-gko::one<value_type>());
        dist_x = gko::share(gko::clone(exec, dist_result));
        dist_x->fill(gko::zero<value_type>());
        dist_x2 = gko::share(gko::clone(exec, dist_result));
        dist_x2->fill(gko::zero<value_type>());
        auto non_dist_result = local_vec_type::create(ref, global_size, nrhs);
        non_dist_result->fill(-gko::one<value_type>());
        non_dist_b = gko::share(gko::clone(exec, non_dist_result));
        non_dist_x = gko::share(gko::clone(exec, non_dist_result));
        non_dist_x->fill(gko::zero<value_type>());

        local_solver_factory =
            local_prec_type::build().with_max_block_size(1u).on(exec);
        coarse_solver_factory =
            solver_type::build()
                .with_criteria(gko::stop::Iteration::build().with_max_iters(5u))
                .on(exec);
        pgm_factory = coarse_level_type::build().on(exec);
        one_ = gko::initialize<local_vec_type>({gko::one<value_type>()},
                                               this->exec);
    }

    void SetUp() override { ASSERT_EQ(comm.size(), 3); }

    gko::dim<2> size;
    std::shared_ptr<Partition> row_part;

    gko::matrix_data<value_type, global_index_type> mat_input;

    std::shared_ptr<dist_mtx_type> dist_mat;
    std::shared_ptr<dist_vec_type> dist_b;
    std::shared_ptr<dist_vec_type> dist_x;
    std::shared_ptr<dist_vec_type> dist_x2;
    std::shared_ptr<non_dist_matrix_type> non_dist_mat;
    std::shared_ptr<local_vec_type> non_dist_b;
    std::shared_ptr<local_vec_type> non_dist_x;
    std::shared_ptr<local_vec_type> one_;
    std::shared_ptr<gko::LinOpFactory> non_dist_solver_factory;
    std::shared_ptr<gko::LinOpFactory> dist_solver_factory;
    std::shared_ptr<gko::LinOpFactory> local_solver_factory;
    std::shared_ptr<gko::LinOpFactory> pgm_factory;
    std::shared_ptr<gko::LinOpFactory> coarse_solver_factory;

    void assert_equal_to_non_distributed_vector(
        std::shared_ptr<dist_vec_type> dist_vec,
        std::shared_ptr<local_vec_type> local_vec)
    {
        auto l_dist_vec = dist_vec->get_local_vector();
        auto vec_view = local_vec_type::create_const(
            exec, l_dist_vec->get_size(),
            gko::array<value_type>::const_view(
                exec, l_dist_vec->get_size()[0],
                local_vec->get_const_values() +
                    exec->copy_val_to_host(row_part->get_range_bounds() +
                                           comm.rank())),
            l_dist_vec->get_size()[1]);
        GKO_ASSERT_MTX_NEAR(l_dist_vec, vec_view.get(), r<value_type>::value);
    }
};

TYPED_TEST_SUITE(SchwarzPreconditioner, gko::test::ValueLocalGlobalIndexTypes,
                 TupleTypenameNameGenerator);

TYPED_TEST(SchwarzPreconditioner, GenerateFailsIfInvalidState)
{
    using value_type = typename TestFixture::value_type;
    using local_index_type = typename TestFixture::local_index_type;
    using local_prec_type =
        gko::preconditioner::Jacobi<value_type, local_index_type>;
    using prec = typename TestFixture::dist_prec_type;

    auto local_solver = gko::share(local_prec_type::build()
                                       .with_max_block_size(1u)
                                       .on(this->exec)
                                       ->generate(this->non_dist_mat));
    auto schwarz = prec::build()
                       .with_local_solver(this->local_solver_factory)
                       .with_generated_local_solver(local_solver)
                       .on(this->exec);

    ASSERT_THROW(schwarz->generate(this->dist_mat), gko::InvalidStateError);
}


TYPED_TEST(SchwarzPreconditioner, GenerateFailsIfNoSolverProvided)
{
    using prec = typename TestFixture::dist_prec_type;
    auto schwarz_no_solver = prec::build().on(this->exec);

    ASSERT_THROW(schwarz_no_solver->generate(this->dist_mat),
                 gko::InvalidStateError);
}


TYPED_TEST(SchwarzPreconditioner, CanApplyPreconditionedSolver)
{
    using value_type = typename TestFixture::value_type;
    using csr = typename TestFixture::local_matrix_type;
    using cg = typename TestFixture::solver_type;
    using prec = typename TestFixture::dist_prec_type;
    constexpr double tolerance = 1e-20;
    auto iter_stop = gko::share(
        gko::stop::Iteration::build().with_max_iters(200u).on(this->exec));
    auto tol_stop = gko::share(
        gko::stop::ResidualNorm<value_type>::build()
            .with_reduction_factor(
                static_cast<gko::remove_complex<value_type>>(tolerance))
            .on(this->exec));
    this->dist_solver_factory =
        cg::build()
            .with_preconditioner(
                prec::build()
                    .with_local_solver(this->local_solver_factory)
                    .on(this->exec))
            .with_criteria(iter_stop, tol_stop)
            .on(this->exec);
    auto dist_solver = this->dist_solver_factory->generate(this->dist_mat);
    this->non_dist_solver_factory =
        cg::build()
            .with_preconditioner(this->local_solver_factory)
            .with_criteria(iter_stop, tol_stop)
            .on(this->exec);
    auto non_dist_solver =
        this->non_dist_solver_factory->generate(this->non_dist_mat);

    dist_solver->apply(this->dist_b.get(), this->dist_x.get());
    non_dist_solver->apply(this->non_dist_b.get(), this->non_dist_x.get());

    this->assert_equal_to_non_distributed_vector(this->dist_x,
                                                 this->non_dist_x);
}


TYPED_TEST(SchwarzPreconditioner, CanApplyPreconditionedSolverWithPregenSolver)
{
    using value_type = typename TestFixture::value_type;
    using local_index_type = typename TestFixture::local_index_type;
    using local_prec_type =
        gko::preconditioner::Jacobi<value_type, local_index_type>;
    using csr = typename TestFixture::local_matrix_type;
    using cg = typename TestFixture::solver_type;
    using prec = typename TestFixture::dist_prec_type;

    auto local_solver =
        gko::share(local_prec_type::build()
                       .with_max_block_size(1u)
                       .on(this->exec)
                       ->generate(this->dist_mat->get_diag_matrix()));
    auto precond = prec::build()
                       .with_local_solver(this->local_solver_factory)
                       .on(this->exec)
                       ->generate(this->dist_mat);
    auto precond_pregen = prec::build()
                              .with_generated_local_solver(local_solver)
                              .on(this->exec)
                              ->generate(this->dist_mat);
    auto dist_x = gko::share(this->dist_x->clone());
    auto dist_x_pregen = gko::share(this->dist_x->clone());

    precond->apply(this->dist_b.get(), dist_x.get());
    precond_pregen->apply(this->dist_b.get(), dist_x_pregen.get());

    GKO_ASSERT_MTX_NEAR(dist_x->get_local_vector(),
                        dist_x_pregen->get_local_vector(),
                        r<value_type>::value);
}


TYPED_TEST(SchwarzPreconditioner, CanApplyPreconditioner)
{
    using value_type = typename TestFixture::value_type;
    using prec = typename TestFixture::dist_prec_type;

    auto precond_factory = prec::build()
                               .with_local_solver(this->local_solver_factory)
                               .on(this->exec);
    auto local_precond =
        this->local_solver_factory->generate(this->non_dist_mat);
    auto precond = precond_factory->generate(this->dist_mat);

    precond->apply(this->dist_b.get(), this->dist_x.get());
    local_precond->apply(this->non_dist_b.get(), this->non_dist_x.get());

    this->assert_equal_to_non_distributed_vector(this->dist_x,
                                                 this->non_dist_x);
}


TYPED_TEST(SchwarzPreconditioner, CanApplyTwolevelPreconditioner)
{
    using value_type = typename TestFixture::value_type;
    using prec = typename TestFixture::dist_prec_type;
    using mg_prec = typename TestFixture::mg_prec_type;
    using dist_vec = typename TestFixture::dist_vec_type;

    auto precond_factory = prec::build()
                               .with_local_solver(this->local_solver_factory)
                               .with_coarse_solver(this->coarse_solver_factory)
                               .with_coarse_level(this->pgm_factory)
                               .on(this->exec);
    auto local_precond_factory =
        prec::build()
            .with_local_solver(this->local_solver_factory)
            .on(this->exec);
    auto mg_precond_factory =
        mg_prec::build()
            .with_coarsest_solver(this->coarse_solver_factory)
            .with_mg_level(this->pgm_factory)
            .with_post_smoother(nullptr)
            .with_pre_smoother(nullptr)
            .with_max_levels(1u)
            .with_min_coarse_rows(1u)
            .with_criteria(gko::stop::Iteration::build().with_max_iters(1u))
            .on(this->exec);
    auto precond = precond_factory->generate(this->dist_mat);
    auto mg_precond = mg_precond_factory->generate(this->dist_mat);
    auto local_precond = local_precond_factory->generate(this->dist_mat);
    auto local_dist_x = gko::clone(this->dist_x);
    local_precond->apply(this->dist_b.get(), local_dist_x.get());
    mg_precond->apply(this->dist_b.get(), this->dist_x2.get());
    this->dist_x2->add_scaled(this->one_, local_dist_x);

    precond->apply(this->dist_b.get(), this->dist_x.get());

    GKO_ASSERT_MTX_NEAR(this->dist_x->get_local_vector(),
                        this->dist_x2->get_local_vector(),
                        r<value_type>::value);
}


TYPED_TEST(SchwarzPreconditioner, GenerateFailsIfCoarseLevelDoesNotCoarsen)
{
    using value_type = typename TestFixture::value_type;
    using local_index_type = typename TestFixture::local_index_type;
    using global_index_type = typename TestFixture::global_index_type;
    using csr = typename TestFixture::local_matrix_type;
    using dist_mtx_type = typename TestFixture::dist_mtx_type;
    using matrix_data = typename TestFixture::matrix_data;
    using prec = typename TestFixture::dist_prec_type;
    using pmis_type = gko::multigrid::Pmis<value_type, local_index_type>;
    const auto num_rows = static_cast<global_index_type>(this->size[0]);
    matrix_data fully_summed{this->size, {}};
    for (global_index_type i = 0; i < num_rows; ++i) {
        if (i > 0) {
            fully_summed.nonzeros.emplace_back(
                i, i - 1, static_cast<value_type>(-0.0625));
        }
        fully_summed.nonzeros.emplace_back(i, i, static_cast<value_type>(2.0));
        if (i + 1 < num_rows) {
            fully_summed.nonzeros.emplace_back(
                i, i + 1, static_cast<value_type>(-0.0625));
        }
    }
    auto mass_mat = gko::share(dist_mtx_type::create(
        this->exec, this->comm, csr::create(this->exec),
        csr::create(this->exec, gko::matrix::csr::spmv_strategy::classical)));
    mass_mat->read_distributed(fully_summed, this->row_part);
    auto precond_factory =
        prec::build()
            .with_local_solver(this->local_solver_factory)
            .with_coarse_solver(this->coarse_solver_factory)
            .with_coarse_level(gko::share(pmis_type::build().on(this->exec)))
            .on(this->exec);

    ASSERT_THROW(precond_factory->generate(mass_mat), gko::InvalidStateError);
}


TYPED_TEST(SchwarzPreconditioner, CanAdvancedApplyPreconditioner)
{
    using value_type = typename TestFixture::value_type;
    using csr = typename TestFixture::local_matrix_type;
    using vec = typename TestFixture::local_vec_type;
    using cg = typename TestFixture::solver_type;
    using prec = typename TestFixture::dist_prec_type;

    auto precond_factory = prec::build()
                               .with_local_solver(this->local_solver_factory)
                               .on(this->exec);
    auto local_precond =
        this->local_solver_factory->generate(this->non_dist_mat);
    auto precond = precond_factory->generate(this->dist_mat);
    auto one = gko::initialize<vec>({gko::one<value_type>()}, this->exec);
    auto two = gko::initialize<vec>({2.0}, this->exec);

    precond->apply(two.get(), this->dist_b.get(), one.get(),
                   this->dist_x.get());
    local_precond->apply(two.get(), this->non_dist_b.get(), one.get(),
                         this->non_dist_x.get());

    this->assert_equal_to_non_distributed_vector(this->dist_x,
                                                 this->non_dist_x);
}


struct SchwarzAllocationCounter : gko::log::Logger {
    SchwarzAllocationCounter()
        : gko::log::Logger(gko::log::Logger::allocation_completed_mask)
    {}

    void on_allocation_completed(const gko::Executor*, const gko::size_type&,
                                 const gko::uintptr&) const override
    {
        ++count;
    }

    mutable int count = 0;
};


TYPED_TEST(SchwarzPreconditioner, TwolevelKeepsCoarseVectorsAcrossRegeneration)
{
    using value_type = typename TestFixture::value_type;
    using prec = typename TestFixture::dist_prec_type;
    auto precond_factory = prec::build()
                               .with_local_solver(this->local_solver_factory)
                               .with_coarse_solver(this->coarse_solver_factory)
                               .with_coarse_level(this->pgm_factory)
                               .on(this->exec);
    auto expected = gko::clone(this->dist_x);
    precond_factory->generate(this->dist_mat)->apply(this->dist_b, expected);
    std::unique_ptr<gko::LinOp> precond = precond_factory->generate(
        this->dist_mat, gko::Workspace::create(this->exec));
    auto x = gko::clone(this->dist_x);
    precond->apply(this->dist_b, x);
    auto ws = gko::invalidate_and_extract_workspace(std::move(precond));
    // slots 1 and 2 hold the coarse solution and right-hand side
    const auto* coarse_solution = ws->get_vector(1);
    const auto* coarse_rhs = ws->get_vector(2);
    precond = precond_factory->generate(this->dist_mat, std::move(ws));
    x = gko::clone(this->dist_x);

    precond->apply(this->dist_b, x);

    ws = gko::invalidate_and_extract_workspace(std::move(precond));
    ASSERT_NE(coarse_solution, nullptr);
    ASSERT_EQ(ws->get_vector(1), coarse_solution);
    ASSERT_EQ(ws->get_vector(2), coarse_rhs);
    GKO_ASSERT_MTX_NEAR(x->get_local_vector(), expected->get_local_vector(),
                        r<value_type>::value);
}


TYPED_TEST(SchwarzPreconditioner, AdvancedApplyReusesWorkspaceAfterRegeneration)
{
    using value_type = typename TestFixture::value_type;
    using prec = typename TestFixture::dist_prec_type;
    using vec = typename TestFixture::local_vec_type;
    auto precond_factory = prec::build()
                               .with_local_solver(this->local_solver_factory)
                               .on(this->exec);
    auto one = gko::initialize<vec>({gko::one<value_type>()}, this->exec);
    auto two = gko::initialize<vec>({2.0}, this->exec);
    auto expected = gko::clone(this->dist_x);
    precond_factory->generate(this->dist_mat)
        ->apply(two, this->dist_b, one, expected);
    std::unique_ptr<gko::LinOp> precond = precond_factory->generate(
        this->dist_mat, gko::Workspace::create(this->exec));
    auto x = gko::clone(this->dist_x);
    precond->apply(two, this->dist_b, one, x);
    auto ws = gko::invalidate_and_extract_workspace(std::move(precond));
    precond = precond_factory->generate(this->dist_mat, std::move(ws));
    auto counter = std::make_shared<SchwarzAllocationCounter>();
    x = gko::clone(this->dist_x);
    auto y = gko::clone(this->dist_x);
    this->exec->add_logger(counter);
    precond->apply(two, this->dist_b, one, x);
    const auto first = counter->count;
    counter->count = 0;
    precond->apply(two, this->dist_b, one, y);
    const auto steady = counter->count;
    this->exec->remove_logger(counter);

    ASSERT_EQ(first, steady);
    GKO_ASSERT_MTX_NEAR(x->get_local_vector(), expected->get_local_vector(),
                        r<value_type>::value);
}


TYPED_TEST(SchwarzPreconditioner, CanApplyPreconditionerWithL1Smoother)
{
    using value_type = typename TestFixture::value_type;
    using prec = typename TestFixture::dist_prec_type;
    using local_matrix_type = typename TestFixture::local_matrix_type;
    auto non_dist_diag_with_l1 =
        gko::share(gko::matrix::Diagonal<value_type>::create(
            this->exec, 8u,
            gko::array<value_type>(this->exec, {2, 3, 3, 3, 3, 2, 2, 2})));
    auto precond_factory = prec::build()
                               .with_local_solver(this->local_solver_factory)
                               .with_l1_smoother(true)
                               .on(this->exec);
    auto local_precond = this->local_solver_factory->generate(
        gko::copy_and_convert_to<local_matrix_type>(this->exec,
                                                    non_dist_diag_with_l1));
    auto precond = precond_factory->generate(this->dist_mat);

    precond->apply(this->dist_b.get(), this->dist_x.get());
    local_precond->apply(this->non_dist_b.get(), this->non_dist_x.get());

    this->assert_equal_to_non_distributed_vector(this->dist_x,
                                                 this->non_dist_x);
}


TYPED_TEST(SchwarzPreconditioner, UnsortedMatrixSolverWithL1Smoother)
{
    using value_type = typename TestFixture::value_type;
    using global_index_type = typename TestFixture::global_index_type;
    using dist_mtx_type = typename TestFixture::dist_mtx_type;
    using prec = typename TestFixture::dist_prec_type;
    using local_matrix_type = typename TestFixture::local_matrix_type;

    gko::matrix_data<value_type, global_index_type> unsorted_data({8, 8});
    auto rank = this->comm.rank();

    if (rank == 0) {
        unsorted_data.nonzeros = {
            {0, 1, -1.0}, {0, 0, 2.0}, {1, 2, -1.0}, {1, 0, -1.0}, {1, 1, 2.0}};
    } else if (rank == 1) {
        unsorted_data.nonzeros = {{2, 3, -1.0}, {2, 1, -1.0}, {2, 2, 2.0},
                                  {3, 4, -1.0}, {3, 2, -1.0}, {3, 3, 2.0}};
    } else if (rank == 2) {
        unsorted_data.nonzeros = {{4, 5, -1.0}, {4, 3, -1.0}, {4, 4, 2.0},
                                  {5, 6, -1.0}, {5, 4, -1.0}, {5, 5, 2.0},
                                  {6, 7, -1.0}, {6, 5, -1.0}, {6, 6, 2.0},
                                  {7, 6, -1.0}, {7, 7, 2.0}};
    }

    auto dist_mat_unsorted =
        gko::share(dist_mtx_type::create(this->exec, this->comm));
    dist_mat_unsorted->read_distributed(unsorted_data, this->row_part);

    auto sorted_data = unsorted_data;
    sorted_data.sort_row_major();

    auto dist_mat_sorted =
        gko::share(dist_mtx_type::create(this->exec, this->comm));
    dist_mat_sorted->read_distributed(sorted_data, this->row_part);

    // ensure the unsorted matrix is actually unsorted
    auto local_mtx =
        gko::as<local_matrix_type>(dist_mat_unsorted->get_diag_matrix());
    auto host_local_mtx = gko::clone(this->exec->get_host(), local_mtx);
    bool is_sorted = true;
    for (gko::size_type i = 0; i < host_local_mtx->get_size()[0]; ++i) {
        for (auto j = host_local_mtx->get_const_row_ptrs()[i];
             j < host_local_mtx->get_const_row_ptrs()[i + 1] - 1; ++j) {
            if (host_local_mtx->get_const_col_idxs()[j] >
                host_local_mtx->get_const_col_idxs()[j + 1]) {
                is_sorted = false;
                break;
            }
        }
    }
    ASSERT_FALSE(is_sorted) << "The matrix was unexpectedly sorted.";

    auto precond_factory = prec::build()
                               .with_local_solver(this->local_solver_factory)
                               .with_l1_smoother(true)
                               .on(this->exec);

    auto precond_unsorted = precond_factory->generate(dist_mat_unsorted);
    auto precond_sorted = precond_factory->generate(dist_mat_sorted);

    auto dist_x_unsorted = gko::clone(this->dist_x);
    auto dist_x_sorted = gko::clone(this->dist_x);

    precond_unsorted->apply(this->dist_b.get(), dist_x_unsorted.get());
    precond_sorted->apply(this->dist_b.get(), dist_x_sorted.get());

    GKO_ASSERT_MTX_NEAR(dist_x_unsorted->get_local_vector(),
                        dist_x_sorted->get_local_vector(),
                        r<value_type>::value);
}
