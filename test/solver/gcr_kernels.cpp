// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "core/solver/gcr_kernels.hpp"

#include <random>

#include <gtest/gtest.h>

#include <ginkgo/core/base/exception.hpp>
#include <ginkgo/core/base/executor.hpp>
#include <ginkgo/core/base/math.hpp>
#include <ginkgo/core/matrix/multivector.hpp>
#include <ginkgo/core/solver/gcr.hpp>
#include <ginkgo/core/stop/combined.hpp>
#include <ginkgo/core/stop/iteration.hpp>
#include <ginkgo/core/stop/residual_norm.hpp>

#include "core/base/vector_collection.hpp"
#include "core/test/utils.hpp"
#include "core/utils/matrix_utils.hpp"
#include "test/utils/common_fixture.hpp"


class Gcr : public CommonTestFixture {
protected:
    using Mtx = gko::matrix::MultiVector<value_type>;
    using VC = gko::VectorCollection<value_type>;
    using Dense = gko::matrix::Dense<value_type>;
    using Solver = gko::solver::Gcr<value_type>;
    using norm_type = gko::remove_complex<value_type>;
    using NormVector = gko::matrix::MultiVector<norm_type>;
    using mtx_data = gko::matrix_data<value_type, int>;
    template <typename T>
    using MultiVector = typename gko::matrix::MultiVector<T>;

    Gcr() : rand_engine(30)
    {
        mtx = gen_mtx(123, 123)->as_dense_view()->clone();
        mtx->write(data);
        gko::utils::make_spd(data, 1.0001);
        mtx->read(data);
        d_mtx = gko::clone(exec, mtx);
        exec_gcr_factory =
            Solver::build()
                .with_criteria(
                    gko::stop::Iteration::build().with_max_iters(246u),
                    gko::stop::ResidualNorm<value_type>::build()
                        .with_reduction_factor(value_type{1e-15}))
                .on(exec);

        ref_gcr_factory =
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
        b = gen_mtx(m, nrhs);
        residual = gen_mtx(m, nrhs);
        A_residual = gen_mtx(m, nrhs);
        p_bases = VC::create_with_config_of(
            x, gko::solver::gcr_default_krylov_dim + 1);
        Ap_bases = VC::create_with_config_of(
            x, gko::solver::gcr_default_krylov_dim + 1);
        for (gko::size_type i = 0; i < p_bases->get_size(); ++i) {
            p_bases->at(i)->copy_from(gen_mtx(m, nrhs));
            Ap_bases->at(i)->copy_from(gen_mtx(m, nrhs));
        }
        p = gen_mtx(m, nrhs);
        Ap = gen_mtx(m, nrhs);
        rAp = gen_mtx(1, nrhs);
        Ap_norm = gen_mtx<norm_type>(1, nrhs);


        stop_status = gko::array<gko::stopping_status>(ref, nrhs);
        for (size_t i = 0; i < stop_status.get_size(); ++i) {
            stop_status.get_data()[i].reset();
        }
        final_iter_nums = gko::array<gko::size_type>(ref, nrhs);
        for (size_t i = 0; i < final_iter_nums.get_size(); ++i) {
            final_iter_nums.get_data()[i] = 5;
        }

        d_x = gko::clone(exec, x);
        d_b = gko::clone(exec, b);
        d_residual = gko::clone(exec, residual);
        d_A_residual = gko::clone(exec, A_residual);
        d_p_bases = gko::clone(exec, p_bases);
        d_p = gko::clone(exec, p);
        d_Ap_bases = gko::clone(exec, Ap_bases);
        d_Ap = gko::clone(exec, Ap);
        d_rAp = gko::clone(exec, rAp);
        d_Ap_norm = gko::clone(exec, Ap_norm);
        d_stop_status = gko::array<gko::stopping_status>(exec, stop_status);
        d_final_iter_nums = gko::array<gko::size_type>(exec, final_iter_nums);
    }

    static void assert_bases_near(const std::unique_ptr<VC>& d_bases,
                                  const std::unique_ptr<VC>& bases)
    {
        ASSERT_EQ(d_bases->get_size(), bases->get_size());
        for (gko::size_type i = 0; i < bases->get_size(); ++i) {
            GKO_ASSERT_MTX_NEAR(gko::as<Mtx>(d_bases->at(i)),
                                gko::as<Mtx>(bases->at(i)),
                                r<value_type>::value);
        }
    }

    std::default_random_engine rand_engine;

    std::shared_ptr<Dense> mtx;
    mtx_data data;
    std::shared_ptr<Dense> d_mtx;
    std::unique_ptr<Solver::Factory> exec_gcr_factory;
    std::unique_ptr<Solver::Factory> ref_gcr_factory;

    std::unique_ptr<Mtx> x;
    std::unique_ptr<Mtx> b;
    std::unique_ptr<Mtx> residual;
    std::unique_ptr<Mtx> A_residual;
    std::unique_ptr<VC> p_bases;
    std::unique_ptr<Mtx> p;
    std::unique_ptr<VC> Ap_bases;
    std::unique_ptr<Mtx> Ap;
    std::unique_ptr<Mtx> rAp;
    std::unique_ptr<NormVector> Ap_norm;
    gko::array<gko::stopping_status> stop_status;
    gko::array<gko::size_type> final_iter_nums;

    std::unique_ptr<Mtx> d_x;
    std::unique_ptr<Mtx> d_b;
    std::unique_ptr<Mtx> d_residual;
    std::unique_ptr<Mtx> d_A_residual;
    std::unique_ptr<VC> d_p_bases;
    std::unique_ptr<Mtx> d_p;
    std::unique_ptr<VC> d_Ap_bases;
    std::unique_ptr<Mtx> d_Ap;
    std::unique_ptr<Mtx> d_rAp;
    std::unique_ptr<NormVector> d_Ap_norm;
    gko::array<gko::stopping_status> d_stop_status;
    gko::array<gko::size_type> d_final_iter_nums;
};


TEST_F(Gcr, GcrKernelInitializeIsEquivalentToRef)
{
    initialize_data();

    gko::kernels::reference::gcr::initialize(ref, b->get_const_device_view(),
                                             residual->get_device_view(),
                                             stop_status.get_data());
    gko::kernels::GKO_DEVICE_NAMESPACE::gcr::initialize(
        exec, d_b->get_const_device_view(), d_residual->get_device_view(),
        d_stop_status.get_data());

    GKO_ASSERT_MTX_NEAR(d_residual, residual, r<value_type>::value);
    GKO_ASSERT_ARRAY_EQ(d_stop_status, stop_status);
}


TEST_F(Gcr, GcrKernelInitializeWithStrideIsEquivalentToRef)
{
    initialize_data();
    auto d_b_strided = Mtx::create(exec, b->get_size(), b->get_stride() + 2);
    d_b_strided->copy_from(d_b);

    gko::kernels::reference::gcr::initialize(ref, b->get_const_device_view(),
                                             residual->get_device_view(),
                                             stop_status.get_data());
    gko::kernels::GKO_DEVICE_NAMESPACE::gcr::initialize(
        exec, d_b_strided->get_const_device_view(),
        d_residual->get_device_view(), d_stop_status.get_data());

    GKO_ASSERT_MTX_NEAR(d_residual, residual, r<value_type>::value);
    GKO_ASSERT_ARRAY_EQ(d_stop_status, stop_status);
}


TEST_F(Gcr, GcrKernelRestartIsEquivalentToRef)
{
    initialize_data();

    gko::kernels::reference::gcr::restart(
        ref, residual->get_const_device_view(),
        A_residual->get_const_device_view(), p_bases->get_device_view(),
        Ap_bases->get_device_view(), final_iter_nums.get_data());
    gko::kernels::GKO_DEVICE_NAMESPACE::gcr::restart(
        exec, d_residual->get_const_device_view(),
        d_A_residual->get_const_device_view(), d_p_bases->get_device_view(),
        d_Ap_bases->get_device_view(), d_final_iter_nums.get_data());

    assert_bases_near(d_p_bases, p_bases);
    assert_bases_near(d_Ap_bases, Ap_bases);
    GKO_ASSERT_ARRAY_EQ(d_final_iter_nums, final_iter_nums);
}


TEST_F(Gcr, GcrStep1IsEquivalentToRef)
{
    initialize_data();

    gko::kernels::reference::gcr::step_1(
        ref, x->get_device_view(), residual->get_device_view(),
        p->get_const_device_view(), Ap->get_const_device_view(),
        Ap_norm->get_const_device_view(), rAp->get_const_device_view(),
        stop_status.get_data());
    gko::kernels::GKO_DEVICE_NAMESPACE::gcr::step_1(
        exec, d_x->get_device_view(), d_residual->get_device_view(),
        d_p->get_const_device_view(), d_Ap->get_const_device_view(),
        d_Ap_norm->get_const_device_view(), d_rAp->get_const_device_view(),
        d_stop_status.get_data());

    GKO_ASSERT_MTX_NEAR(d_x, x, r<value_type>::value);
    GKO_ASSERT_MTX_NEAR(d_residual, residual, r<value_type>::value);
}


TEST_F(Gcr, GcrApplyOneRHSIsEquivalentToRef)
{
    int m = 123;
    int n = 1;
    auto ref_solver = ref_gcr_factory->generate(mtx);
    auto exec_solver = exec_gcr_factory->generate(d_mtx);
    auto b = gen_mtx(m, n);
    auto x = gen_mtx(m, n);
    auto d_b = gko::clone(exec, b);
    auto d_x = gko::clone(exec, x);

    ref_solver->apply(b.get(), x.get());
    exec_solver->apply(d_b.get(), d_x.get());

    GKO_ASSERT_MTX_NEAR(d_b, b, 0);
    GKO_ASSERT_MTX_NEAR(d_x, x, r<value_type>::value * 1e3);
}


TEST_F(Gcr, GcrApplyMultipleRHSIsEquivalentToRef)
{
    int m = 123;
    int n = 5;
    auto ref_solver = ref_gcr_factory->generate(mtx);
    auto exec_solver = exec_gcr_factory->generate(d_mtx);
    auto b = gen_mtx(m, n);
    auto x = gen_mtx(m, n);
    auto d_b = gko::clone(exec, b);
    auto d_x = gko::clone(exec, x);

    ref_solver->apply(b.get(), x.get());
    exec_solver->apply(d_b.get(), d_x.get());

    GKO_ASSERT_MTX_NEAR(d_b, b, 0);
    GKO_ASSERT_MTX_NEAR(d_x, x, r<value_type>::value * 1e3);
}
