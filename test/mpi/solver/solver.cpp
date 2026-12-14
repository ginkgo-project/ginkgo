// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <memory>
#include <numeric>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include <ginkgo/core/base/matrix_data.hpp>
#include <ginkgo/core/base/name_demangling.hpp>
#include <ginkgo/core/base/workspace.hpp>
#include <ginkgo/core/distributed/matrix.hpp>
#include <ginkgo/core/distributed/partition.hpp>
#include <ginkgo/core/distributed/preconditioner/schwarz.hpp>
#include <ginkgo/core/distributed/vector.hpp>
#include <ginkgo/core/matrix/csr.hpp>
#include <ginkgo/core/matrix/dense.hpp>
#include <ginkgo/core/matrix/multivector.hpp>
#include <ginkgo/core/multigrid/pgm.hpp>
#include <ginkgo/core/preconditioner/jacobi.hpp>
#include <ginkgo/core/preconditioner/nullspace_projection.hpp>
#include <ginkgo/core/solver/bicgstab.hpp>
#include <ginkgo/core/solver/cg.hpp>
#include <ginkgo/core/solver/cgs.hpp>
#include <ginkgo/core/solver/fcg.hpp>
#include <ginkgo/core/solver/gcr.hpp>
#include <ginkgo/core/solver/gmres.hpp>
#include <ginkgo/core/solver/ir.hpp>
#include <ginkgo/core/solver/multigrid.hpp>
#include <ginkgo/core/solver/pipe_cg.hpp>
#include <ginkgo/core/stop/iteration.hpp>
#include <ginkgo/core/stop/residual_norm.hpp>

#include "core/test/utils.hpp"
#include "core/test/utils/matrix_generator.hpp"
#include "core/utils/matrix_utils.hpp"
#include "test/utils/mpi/common_fixture.hpp"


#if GINKGO_DPCPP_SINGLE_MODE
using solver_value_type = float;
#else
using solver_value_type = double;
#endif  // GINKGO_DPCPP_SINGLE_MODE


template <typename SolverType>
struct SimpleSolverTest {
    using solver_type = SolverType;
    using value_type = typename solver_type::value_type;
    using mixed_value_type = gko::next_precision_base<value_type>;
    using local_index_type = gko::int32;
    using global_index_type = gko::int64;
    using dist_matrix_type =
        gko::distributed::Matrix<value_type, local_index_type,
                                 global_index_type>;
    using non_dist_matrix_type =
        gko::matrix::Csr<value_type, global_index_type>;
    using dist_vector_type = gko::distributed::Vector<value_type>;
    using non_dist_vector_type = gko::matrix::MultiVector<value_type>;
    using mixed_dist_vector_type = gko::distributed::Vector<mixed_value_type>;
    using mixed_non_dist_vector_type =
        gko::matrix::MultiVector<mixed_value_type>;
    using partition_type =
        gko::distributed::Partition<local_index_type, global_index_type>;

    static constexpr double tolerance() { return 10 * reduction_factor(); }

    static constexpr gko::size_type iteration_count() { return 200u; }

    static constexpr value_type reduction_factor() { return 1e-4; }

    static void preprocess(
        gko::matrix_data<value_type, global_index_type>& data)
    {
        gko::utils::make_diag_dominant(data, 1.5);
    }

    static typename solver_type::parameters_type build(
        std::shared_ptr<const gko::Executor> exec)
    {
        return solver_type::build().with_criteria(
            gko::stop::max_iters(iteration_count()),
            gko::stop::absolute_residual_norm(reduction_factor()).on(exec));
    }

    static void assert_empty_state(const solver_type* mtx)
    {
        ASSERT_FALSE(mtx->get_size());
        ASSERT_EQ(mtx->get_system_matrix(), nullptr);
        ASSERT_EQ(mtx->get_preconditioner(), nullptr);
        ASSERT_EQ(mtx->get_stopping_criterion_factory(), nullptr);
    }

    static bool blacklisted(const std::string& test) { return false; }
};


struct Cg : SimpleSolverTest<gko::solver::Cg<solver_value_type>> {
    static void preprocess(
        gko::matrix_data<value_type, global_index_type>& data)
    {
        // make sure the matrix is well-conditioned
        gko::utils::make_hpd(data, 1.5);
    }
};


struct PipeCg : SimpleSolverTest<gko::solver::PipeCg<solver_value_type>> {
    static void preprocess(
        gko::matrix_data<value_type, global_index_type>& data)
    {
        // make sure the matrix is well-conditioned
        gko::utils::make_hpd(data, 1.5);
    }
};


struct CgWithMg : SimpleSolverTest<gko::solver::Cg<solver_value_type>> {
    static void preprocess(
        gko::matrix_data<value_type, global_index_type>& data)
    {
        // the MG preconditioner doesn's seem to be able to handle
        // random HPD matrices well, so replace it with a 3-pt stencil matrix
        data.nonzeros.clear();
        for (int i = 0; i < data.size[0]; ++i) {
            if (i > 0) {
                data.nonzeros.emplace_back(i, i - 1, value_type(-1));
            }
            data.nonzeros.emplace_back(i, i, value_type(2));
            if (i < data.size[0] - 1) {
                data.nonzeros.emplace_back(i, i + 1, value_type(-1));
            }
        }
    }

    static typename solver_type::parameters_type build(
        std::shared_ptr<const gko::Executor> exec)
    {
        return SimpleSolverTest<gko::solver::Cg<solver_value_type>>::build(exec)
            .with_preconditioner(
                gko::solver::Multigrid::build()
                    .with_mg_level(
                        gko::multigrid::Pgm<solver_value_type>::build()
                            .with_deterministic(false))
                    .with_min_coarse_rows(
                        16u)  // necessary since the test matrices have less
                              // rows than the default value
                    .with_criteria(
                        gko::stop::Iteration::build().with_max_iters(1u)));
    }

    static bool blacklisted(const std::string& test) { return false; }
};


struct Cgs : SimpleSolverTest<gko::solver::Cgs<solver_value_type>> {};


struct Fcg : SimpleSolverTest<gko::solver::Fcg<solver_value_type>> {
    static void preprocess(
        gko::matrix_data<value_type, global_index_type>& data)
    {
        gko::utils::make_hpd(data, 1.5);
    }
};


struct Bicgstab : SimpleSolverTest<gko::solver::Bicgstab<solver_value_type>> {
    static constexpr double tolerance() { return 300 * reduction_factor(); }
};


struct Ir : SimpleSolverTest<gko::solver::Ir<solver_value_type>> {
    static void preprocess(
        gko::matrix_data<value_type, global_index_type>& data)
    {
        gko::utils::make_hpd(data, 1.5);
    }

    static typename solver_type::parameters_type build(
        std::shared_ptr<const gko::Executor> exec)
    {
        return SimpleSolverTest<gko::solver::Ir<solver_value_type>>::build(exec)
            .with_solver(gko::solver::Cg<value_type>::build().with_criteria(
                gko::stop::Iteration::build().with_max_iters(iteration_count()),
                gko::stop::ResidualNorm<value_type>::build()
                    .with_baseline(gko::stop::mode::absolute)
                    .with_reduction_factor(2 * reduction_factor())))
            .with_relaxation_factor(0.9);
    }
};


template <unsigned dimension, gko::solver::gmres::ortho_method ortho>
struct Gmres : SimpleSolverTest<gko::solver::Gmres<solver_value_type>> {
    static typename solver_type::parameters_type build(
        std::shared_ptr<const gko::Executor> exec)
    {
        return SimpleSolverTest<gko::solver::Gmres<solver_value_type>>::build(
                   std::move(exec))
            .with_ortho_method(ortho)
            .with_krylov_dim(dimension);
    }
};


template <unsigned dimension>
struct Gcr : SimpleSolverTest<gko::solver::Gcr<solver_value_type>> {
    static typename solver_type::parameters_type build(
        std::shared_ptr<const gko::Executor> exec)
    {
        return SimpleSolverTest<gko::solver::Gcr<solver_value_type>>::build(
                   std::move(exec))
            .with_krylov_dim(dimension);
    }
};


template <typename T>
class Solver : public CommonMpiTestFixture {
protected:
    using Config = T;
    using SolverType = typename T::solver_type;
    using Mtx = typename T::dist_matrix_type;
    using local_index_type = typename T::local_index_type;
    using global_index_type = typename T::global_index_type;
    using value_type = typename T::value_type;
    using mixed_value_type = gko::next_precision_base<value_type>;
    using Vec = typename T::dist_vector_type;
    using LocalVec = typename T::non_dist_vector_type;
    using MixedVec = typename T::mixed_dist_vector_type;
    using MixedLocalVec = typename T::mixed_non_dist_vector_type;
    using Part = typename T::partition_type;

    Solver() : rand_engine(15) {}

    std::shared_ptr<Part> gen_part(int size, int num_active_parts)
    {
        auto mapping =
            gko::test::generate_random_array<gko::distributed::comm_index_type>(
                size,
                std::uniform_int_distribution<
                    gko::distributed::comm_index_type>(0, num_active_parts - 1),
                rand_engine, ref);
        return gko::share(Part::build_from_mapping(ref, mapping, comm.size()));
    }


    std::shared_ptr<Mtx> gen_mtx(std::shared_ptr<const Part> part, int num_rows,
                                 int num_cols, int min_cols, int max_cols)
    {
        auto data = gko::test::generate_random_matrix_data<value_type,
                                                           global_index_type>(
            num_rows, num_cols,
            std::uniform_int_distribution<>(min_cols, max_cols),
            std::normal_distribution<>(0.0, 1.0), rand_engine);
        Config::preprocess(data);
        auto dist_mtx = Mtx::create(ref, comm);
        dist_mtx->read_distributed(data, part);
        return gko::share(gko::clone(exec, dist_mtx));
    }

    template <typename ValueType, typename IndexType>
    gko::matrix_data<ValueType, IndexType> gen_dense_data(gko::dim<2> size)
    {
        return {size, std::normal_distribution<>(0.0, 1.0), rand_engine};
    }

    template <typename DistVecType = Vec>
    std::shared_ptr<DistVecType> gen_in_vec(
        std::shared_ptr<const Part> part,
        const std::shared_ptr<SolverType>& solver, int nrhs, int stride)
    {
        auto global_size = gko::dim<2>{solver->get_size()[1],
                                       static_cast<gko::size_type>(nrhs)};
        auto local_size = gko::dim<2>{
            static_cast<gko::size_type>(part->get_part_size(comm.rank())),
            static_cast<gko::size_type>(nrhs)};
        auto dist_result =
            DistVecType::create(ref, comm, global_size, local_size, stride);
        dist_result->read_distributed(
            gen_dense_data<typename DistVecType::value_type, global_index_type>(
                global_size),
            part);
        return gko::share(gko::clone(exec, dist_result));
    }

    template <typename VecType = LocalVec>
    std::shared_ptr<VecType> gen_scalar()
    {
        return gko::share(gko::initialize<VecType>(
            {gko::test::detail::get_rand_value<typename VecType::value_type>(
                std::normal_distribution<>(0.0, 1.0), rand_engine)},
            exec));
    }

    template <typename DistVecType = Vec>
    std::shared_ptr<DistVecType> gen_out_vec(
        std::shared_ptr<const Part> part,
        const std::shared_ptr<SolverType>& solver, int nrhs, int stride)
    {
        auto global_size = gko::dim<2>{solver->get_size()[0],
                                       static_cast<gko::size_type>(nrhs)};
        auto local_size = gko::dim<2>{
            static_cast<gko::size_type>(part->get_part_size(comm.rank())),
            static_cast<gko::size_type>(nrhs)};
        auto dist_result =
            DistVecType::create(ref, comm, global_size, local_size, stride);
        dist_result->read_distributed(
            gen_dense_data<typename DistVecType::value_type, global_index_type>(
                global_size),
            part);
        return gko::share(gko::clone(exec, dist_result));
    }

    template <typename VecType>
    double tol(const std::shared_ptr<VecType>& x)
    {
        return Config::tolerance() * std::sqrt(x->get_size()[1]);
    }

    template <typename VecType>
    double mixed_tol(const std::shared_ptr<VecType>& x)
    {
        return std::max(r_mixed<value_type, mixed_value_type>() *
                            std::sqrt(x->get_size()[1]),
                        tol(x));
    }

    template <typename TestFunction>
    void forall_partition_scenarios(TestFunction fn)
    {
        auto guarded_fn = [&](auto prt) {
            try {
                comm.synchronize();
                fn(std::move(prt));
            } catch (std::exception& e) {
                FAIL() << e.what();
            }
        };
        {
            SCOPED_TRACE("Empty partition");
            guarded_fn(gen_part(0, comm.size()));
        }
        {
            SCOPED_TRACE("Full partition");
            guarded_fn(gen_part(50, comm.size()));
        }
        {
            SCOPED_TRACE("Some empty partition");
            if (Config::blacklisted("some-empty-partition")) {
                return;
            }
            guarded_fn(gen_part(50, std::max(1, comm.size() - 1)));
        }
    }

    template <typename TestFunction>
    void forall_matrix_scenarios(std::shared_ptr<const Part> part,
                                 TestFunction fn)
    {
        auto guarded_fn = [&](auto mtx) {
            try {
                fn(std::move(mtx));
            } catch (std::exception& e) {
                FAIL() << e.what();
            }
        };
        {
            int num_rows = part->get_size();
            SCOPED_TRACE("Sparse Matrix with variable row nnz (" +
                         std::to_string(num_rows) + "x" +
                         std::to_string(num_rows) + ")");
            guarded_fn(gen_mtx(part, num_rows, num_rows, std::min(10, num_rows),
                               num_rows));
        }
    }

    template <typename TestFunction>
    void forall_solver_scenarios(const std::shared_ptr<Mtx>& mtx,
                                 TestFunction fn)
    {
        auto guarded_fn = [&](auto solver) {
            try {
                fn(std::move(solver));
            } catch (std::exception& e) {
                FAIL() << e.what();
            }
        };
        {
            SCOPED_TRACE(
                "Unpreconditioned solver with fixed tolerance and number of "
                "iterations");
            guarded_fn(gko::share(Config::build(exec).on(exec)->generate(mtx)));
        }
    }

    template <typename DistVecType = Vec, typename NonDistVecType = LocalVec,
              typename TestFunction>
    void forall_vector_scenarios(std::shared_ptr<const Part> part,
                                 const std::shared_ptr<SolverType>& solver,
                                 TestFunction fn)
    {
        auto guarded_fn = [&](auto b, auto x) {
            try {
                fn(std::move(b), std::move(x));
            } catch (std::exception& e) {
                FAIL() << e.what();
            }
        };
        {
            SCOPED_TRACE("Multivector with 0 columns");
            guarded_fn(gen_in_vec<DistVecType>(part, solver, 0, 0),
                       gen_out_vec<DistVecType>(part, solver, 0, 0));
        }
        {
            SCOPED_TRACE("Single vector");
            guarded_fn(gen_in_vec<DistVecType>(part, solver, 1, 1),
                       gen_out_vec<DistVecType>(part, solver, 1, 1));
        }
        {
            SCOPED_TRACE("Single vector with correct initial guess");
            auto in = gen_in_vec<DistVecType>(part, solver, 1, 1);
            auto out = gen_out_vec<DistVecType>(part, solver, 1, 1);
            solver->get_system_matrix()->apply(out, in);
            guarded_fn(std::move(in), std::move(out));
        }
        {
            SCOPED_TRACE("Single strided vector");
            guarded_fn(gen_in_vec<DistVecType>(part, solver, 1, 2),
                       gen_out_vec<DistVecType>(part, solver, 1, 3));
        }
        {
            SCOPED_TRACE("Multivector with 2 columns");
            guarded_fn(gen_in_vec<DistVecType>(part, solver, 2, 2),
                       gen_out_vec<DistVecType>(part, solver, 2, 2));
        }
        {
            SCOPED_TRACE("Strided multivector with 2 columns");
            guarded_fn(gen_in_vec<DistVecType>(part, solver, 2, 3),
                       gen_out_vec<DistVecType>(part, solver, 2, 4));
        }
        {
#ifndef GINKGO_FAST_TESTS
            SCOPED_TRACE("Multivector with 17 columns");
            guarded_fn(gen_in_vec<DistVecType>(part, solver, 17, 17),
                       gen_out_vec<DistVecType>(part, solver, 17, 17));
#endif
        }
        {
#ifndef GINKGO_FAST_TESTS
            SCOPED_TRACE("Strided multivector with 17 columns");
            guarded_fn(gen_in_vec<DistVecType>(part, solver, 17, 21),
                       gen_out_vec<DistVecType>(part, solver, 17, 21));
#endif
        }
    }

    template <typename M1, typename DistVecType>
    void assert_residual_near(const std::shared_ptr<M1>& mtx,
                              const std::shared_ptr<DistVecType>& x,
                              const std::shared_ptr<DistVecType>& b,
                              double tolerance)
    {
        auto one = gko::initialize<LocalVec>({gko::one<value_type>()}, exec);
        auto neg_one =
            gko::initialize<LocalVec>({-gko::one<value_type>()}, exec);
        auto norm = DistVecType::local_vector_type::absolute_type::create(
            ref, gko::dim<2>{1, b->get_size()[1]});
        auto dist_res = gko::clone(b);
        mtx->apply(neg_one, x, one, dist_res);
        dist_res->compute_norm2(norm);

        for (int i = 0; i < norm->get_num_stored_elements(); ++i) {
            ASSERT_LE(norm->at(i), tolerance);
        }
    }


    template <typename M1, typename DistVecType, typename NonDistVecType>
    void assert_residual_near(const std::shared_ptr<M1>& mtx,
                              const std::shared_ptr<DistVecType>& x_sol,
                              const std::shared_ptr<DistVecType>& x_old,
                              const std::shared_ptr<DistVecType>& b,
                              const std::shared_ptr<NonDistVecType>& alpha,
                              const std::shared_ptr<NonDistVecType>& beta,
                              double tolerance)
    {
        auto one = gko::initialize<LocalVec>({gko::one<value_type>()}, exec);
        auto neg_one =
            gko::initialize<LocalVec>({-gko::one<value_type>()}, exec);
        auto norm = DistVecType::local_vector_type::absolute_type::create(
            ref, gko::dim<2>{1, b->get_size()[1]});
        auto dist_res = gko::clone(b);
        // compute rx = (x_sol - beta * x_old) / alpha, since A * rx = b
        // and we only know the accuracy of that operation
        auto recovered_x = gko::clone(x_sol);
        recovered_x->sub_scaled(beta, x_old);
        recovered_x->inv_scale(alpha);
        mtx->apply(neg_one, recovered_x, one, dist_res);
        dist_res->compute_norm2(norm);

        for (int i = 0; i < norm->get_num_stored_elements(); ++i) {
            ASSERT_LE(norm->at(i), tolerance);
        }
    }

    std::default_random_engine rand_engine;
};

using SolverTypes =
    ::testing::Types<Cg, CgWithMg, Cgs, Fcg, Bicgstab, Ir, Gcr<10u>, Gcr<100u>,
                     Gmres<10u, gko::solver::gmres::ortho_method::mgs>,
                     Gmres<10u, gko::solver::gmres::ortho_method::cgs>,
                     Gmres<10u, gko::solver::gmres::ortho_method::cgs2>,
                     Gmres<100u, gko::solver::gmres::ortho_method::mgs>,
                     PipeCg>;

TYPED_TEST_SUITE(Solver, SolverTypes, TypenameNameGenerator);


TYPED_TEST(Solver, ApplyIsEquivalentToRef)
{
    this->forall_partition_scenarios([&](auto part) {
        this->forall_matrix_scenarios(part, [&](auto mtx) {
            this->forall_solver_scenarios(mtx, [&](auto solver) {
                this->forall_vector_scenarios(
                    part, solver, [&](auto b, auto x) {
                        solver->apply(b, x);

                        this->assert_residual_near(mtx, x, b, this->tol(x));
                    });
            });
        });
    });
}


TYPED_TEST(Solver, AdvancedApplyIsEquivalentToRef)
{
    this->forall_partition_scenarios([&](auto part) {
        this->forall_matrix_scenarios(part, [&](auto mtx) {
            this->forall_solver_scenarios(mtx, [&](auto solver) {
                this->forall_vector_scenarios(
                    part, solver, [&](auto b, auto x) {
                        auto alpha = this->gen_scalar();
                        auto beta = this->gen_scalar();
                        auto x_old = gko::share(gko::clone(x));

                        solver->apply(alpha, b, beta, x);

                        this->assert_residual_near(mtx, x, x_old, b, alpha,
                                                   beta, 10 * this->tol(x));
                    });
            });
        });
    });
}

#if !(GINKGO_DPCPP_SINGLE_MODE)
TYPED_TEST(Solver, MixedApplyIsEquivalentToRef)
{
    using MixedVec = typename TestFixture::MixedVec;
    this->forall_partition_scenarios([&](auto part) {
        this->forall_matrix_scenarios(part, [&](auto mtx) {
            this->forall_solver_scenarios(mtx, [&](auto solver) {
                this->template forall_vector_scenarios<MixedVec>(
                    part, solver, [&](auto b, auto x) {
                        solver->apply(b, x);

                        this->assert_residual_near(mtx, x, b,
                                                   this->mixed_tol(x));
                    });
            });
        });
    });
}


TYPED_TEST(Solver, MixedAdvancedApplyIsEquivalentToRef)
{
    using MixedVec = typename TestFixture::MixedVec;
    using MixedLocalVec = typename TestFixture::MixedLocalVec;
    this->forall_partition_scenarios([&](auto part) {
        this->forall_matrix_scenarios(part, [&](auto mtx) {
            this->forall_solver_scenarios(mtx, [&](auto solver) {
                this->template forall_vector_scenarios<MixedVec>(
                    part, solver, [&](auto b, auto x) {
                        auto alpha = this->template gen_scalar<MixedLocalVec>();
                        auto beta = this->template gen_scalar<MixedLocalVec>();
                        auto x_old = gko::share(gko::clone(x));

                        solver->apply(alpha, b, beta, x);

                        this->assert_residual_near(mtx, x, x_old, b, alpha,
                                                   beta,
                                                   10 * this->mixed_tol(x));
                    });
            });
        });
    });
}
#endif


class WorkspaceRepartition : public CommonMpiTestFixture {
protected:
    using local_index_type = gko::int32;
    using global_index_type = gko::int64;
    using dist_mtx_type =
        gko::experimental::distributed::Matrix<value_type, local_index_type,
                                               global_index_type>;
    using dist_vec_type = gko::experimental::distributed::Vector<value_type>;
    using part_type =
        gko::experimental::distributed::Partition<local_index_type,
                                                  global_index_type>;

    static constexpr global_index_type n = 12;

    // contiguous partition with the range bounds `bounds`
    std::shared_ptr<part_type> partition(std::vector<global_index_type> bounds)
    {
        return gko::share(part_type::build_from_contiguous(
            exec,
            gko::array<global_index_type>(exec, bounds.begin(), bounds.end())));
    }

    std::shared_ptr<dist_mtx_type> matrix(
        std::shared_ptr<part_type> part,
        const gko::experimental::mpi::communicator& mtx_comm)
    {
        gko::matrix_data<value_type, global_index_type> data{gko::dim<2>(n, n)};
        for (global_index_type i = 0; i < n; i++) {
            if (i > 0) {
                data.nonzeros.emplace_back(i, i - 1, -1.0);
            }
            data.nonzeros.emplace_back(i, i, 2.5);
            if (i + 1 < n) {
                data.nonzeros.emplace_back(i, i + 1, -1.0);
            }
        }
        auto mtx = gko::share(dist_mtx_type::create(exec, mtx_comm));
        mtx->read_distributed(data, part);
        return mtx;
    }

    std::unique_ptr<dist_vec_type> vector(
        std::shared_ptr<part_type> part, bool rhs,
        const gko::experimental::mpi::communicator& vec_comm)
    {
        gko::matrix_data<value_type, global_index_type> data{gko::dim<2>(n, 1)};
        for (global_index_type i = 0; i < n; i++) {
            data.nonzeros.emplace_back(i, 0,
                                       rhs ? std::sin(0.3 * i + 0.1) : 0.5);
        }
        auto vec = dist_vec_type::create(exec, vec_comm);
        vec->read_distributed(data, part);
        return vec;
    }

    // Generates from `factory` with a workspace on a matrix partitioned
    // uniformly, applies it, extracts the workspace and regenerates on the
    // same matrix partitioned differently, then compares with a solver
    // generated without a workspace.
    std::unique_ptr<gko::Workspace> check_regeneration_on_repartitioned_matrix(
        const gko::LinOpFactory* factory)
    {
        const auto size = static_cast<global_index_type>(comm.size());
        std::vector<global_index_type> uniform(size + 1);
        std::vector<global_index_type> shifted(size + 1);
        for (global_index_type i = 0; i <= size; i++) {
            uniform[i] = i * n / size;
            shifted[i] = (i == 0 || i == size) ? uniform[i] : uniform[i] - 1;
        }
        auto part1 = partition(uniform);
        auto part2 = partition(shifted);
        auto mtx1 = matrix(part1, comm);
        auto mtx2 = matrix(part2, comm);
        auto expected = vector(part2, false, comm);
        factory->generate(mtx2)->apply(vector(part2, true, comm), expected);
        std::unique_ptr<gko::LinOp> solver =
            factory->generate(mtx1, gko::Workspace::create(exec));
        auto x1 = vector(part1, false, comm);
        solver->apply(vector(part1, true, comm), x1);
        auto ws = gko::invalidate_and_extract_workspace(std::move(solver));
        solver = factory->generate(mtx2, std::move(ws));
        auto x2 = vector(part2, false, comm);

        solver->apply(vector(part2, true, comm), x2);

        GKO_EXPECT_MTX_NEAR(x2->get_local_vector(),
                            expected->get_local_vector(), r<value_type>::value);
        return gko::invalidate_and_extract_workspace(std::move(solver));
    }

    // the number of rows this rank owns in the shifted partition
    gko::size_type shifted_local_rows() const
    {
        const auto size = static_cast<global_index_type>(comm.size());
        const auto rank = static_cast<global_index_type>(comm.rank());
        auto bound = [&](global_index_type i) {
            const auto uniform = i * n / size;
            return (i == 0 || i == size) ? uniform : uniform - 1;
        };
        return static_cast<gko::size_type>(bound(rank + 1) - bound(rank));
    }

    // Generates from `factory` with a workspace, applies it, extracts the
    // workspace and regenerates on the same matrix on `other_comm`, then
    // applies it again and returns the extracted workspace. With `advanced`,
    // both applies are advanced applies.
    std::unique_ptr<gko::Workspace> regenerate_on_other_communicator(
        const gko::LinOpFactory* factory, bool advanced = false)
    {
        const auto size = static_cast<global_index_type>(comm.size());
        std::vector<global_index_type> uniform(size + 1);
        for (global_index_type i = 0; i <= size; i++) {
            uniform[i] = i * n / size;
        }
        auto part = partition(uniform);
        auto alpha =
            gko::initialize<gko::matrix::MultiVector<value_type>>({2.0}, exec);
        auto apply = [&](gko::LinOp* op,
                         const gko::experimental::mpi::communicator& c) {
            auto x = vector(part, false, c);
            if (advanced) {
                op->apply(alpha, vector(part, true, c), alpha, x);
            } else {
                op->apply(vector(part, true, c), x);
            }
        };
        std::unique_ptr<gko::LinOp> solver =
            factory->generate(matrix(part, comm), gko::Workspace::create(exec));
        apply(solver.get(), comm);
        auto ws = gko::invalidate_and_extract_workspace(std::move(solver));
        solver = factory->generate(matrix(part, other_comm), std::move(ws));
        apply(solver.get(), other_comm);
        return gko::invalidate_and_extract_workspace(std::move(solver));
    }

    bool is_on_other_communicator(const gko::AbstractMultiVector* vec) const
    {
        return gko::as<dist_vec_type>(vec)->get_communicator().is_identical(
            other_comm);
    }

    // checks that the distributed vector in operator slot `op_id` was
    // recreated on `other_comm`
    void check_vector_recreated_on_other_communicator(
        const gko::LinOpFactory* factory, int op_id)
    {
        auto ws = regenerate_on_other_communicator(factory);

        ASSERT_TRUE(is_on_other_communicator(ws->get_vector(op_id)));
    }

    // a congruent copy of the communicator
    gko::experimental::mpi::communicator other_comm{comm, 0, comm.rank()};
};


TEST_F(WorkspaceRepartition, CgRegeneratesOnRepartitionedMatrix)
{
    auto factory =
        gko::solver::Cg<value_type>::build()
            .with_criteria(gko::stop::Iteration::build().with_max_iters(5u))
            .on(exec);

    check_regeneration_on_repartitioned_matrix(factory.get());
}


TEST_F(WorkspaceRepartition, GmresRegeneratesOnRepartitionedMatrix)
{
    auto factory =
        gko::solver::Gmres<value_type>::build()
            .with_criteria(gko::stop::Iteration::build().with_max_iters(5u))
            .on(exec);

    check_regeneration_on_repartitioned_matrix(factory.get());
}


TEST_F(WorkspaceRepartition, CgRecreatesVectorsOnOtherCommunicator)
{
    using solver_type = gko::solver::Cg<value_type>;
    auto factory =
        solver_type::build()
            .with_criteria(gko::stop::Iteration::build().with_max_iters(5u))
            .on(exec);

    check_vector_recreated_on_other_communicator(
        factory.get(), gko::solver::workspace_traits<solver_type>::r);
}


TEST_F(WorkspaceRepartition, GmresRecreatesKrylovBasesOnOtherCommunicator)
{
    using solver_type = gko::solver::Gmres<value_type>;
    auto factory =
        solver_type::build()
            .with_criteria(gko::stop::Iteration::build().with_max_iters(5u))
            .on(exec);

    check_vector_recreated_on_other_communicator(
        factory.get(),
        gko::solver::workspace_traits<solver_type>::krylov_bases);
}


TEST_F(WorkspaceRepartition, MultigridRegeneratesOnRepartitionedMatrix)
{
    auto factory =
        gko::solver::Multigrid::build()
            .with_mg_level(
                gko::multigrid::Pgm<value_type, local_index_type>::build())
            .with_max_levels(1u)
            .with_min_coarse_rows(2u)
            .with_criteria(gko::stop::Iteration::build().with_max_iters(2u))
            .on(exec);

    auto ws = check_regeneration_on_repartitioned_matrix(factory.get());

    // the residual of the finest level follows the new partition
    auto residual =
        gko::as<dist_vec_type>(ws->get_child("level_0")->get_vector(0));
    ASSERT_EQ(residual->get_local_vector()->get_size()[0],
              shifted_local_rows());
}


TEST_F(WorkspaceRepartition, MultigridRecreatesLevelVectorsOnOtherCommunicator)
{
    auto factory =
        gko::solver::Multigrid::build()
            .with_mg_level(
                gko::multigrid::Pgm<value_type, local_index_type>::build())
            .with_max_levels(1u)
            .with_min_coarse_rows(2u)
            .with_criteria(gko::stop::Iteration::build().with_max_iters(2u))
            .on(exec);

    auto ws = regenerate_on_other_communicator(factory.get());

    // slots 0 to 2 hold the residual and the coarse right-hand side and error
    auto level = ws->get_child("level_0");
    ASSERT_TRUE(is_on_other_communicator(level->get_vector(0)));
    ASSERT_TRUE(is_on_other_communicator(level->get_vector(1)));
    ASSERT_TRUE(is_on_other_communicator(level->get_vector(2)));
}


TEST_F(WorkspaceRepartition, SchwarzRecreatesVectorsOnOtherCommunicator)
{
    auto factory =
        gko::experimental::distributed::preconditioner::Schwarz<
            value_type, local_index_type, global_index_type>::build()
            .with_local_solver(
                gko::preconditioner::Jacobi<value_type,
                                            local_index_type>::build()
                    .with_max_block_size(1u))
            .with_coarse_level(
                gko::multigrid::Pgm<value_type, local_index_type>::build())
            .with_coarse_solver(
                gko::solver::Cg<value_type>::build().with_criteria(
                    gko::stop::Iteration::build().with_max_iters(2u)))
            .on(exec);

    auto ws = regenerate_on_other_communicator(factory.get(), true);

    // slot 0 holds the copy of x for the advanced apply, slots 1 and 2 the
    // coarse solution and right-hand side
    ASSERT_TRUE(is_on_other_communicator(ws->get_vector(0)));
    ASSERT_TRUE(is_on_other_communicator(ws->get_vector(1)));
    ASSERT_TRUE(is_on_other_communicator(ws->get_vector(2)));
}


TEST_F(WorkspaceRepartition,
       NullspaceProjectionRecreatesResultOnOtherCommunicator)
{
    auto factory =
        gko::preconditioner::NullspaceProjection<value_type>::build()
            .with_preconditioner(
                gko::experimental::distributed::preconditioner::Schwarz<
                    value_type, local_index_type, global_index_type>::build()
                    .with_local_solver(
                        gko::preconditioner::Jacobi<value_type,
                                                    local_index_type>::build()
                            .with_max_block_size(1u)))
            .on(exec);

    auto ws = regenerate_on_other_communicator(factory.get(), true);

    // slot 1 holds the result of the advanced apply
    ASSERT_TRUE(is_on_other_communicator(ws->get_vector(1)));
}
