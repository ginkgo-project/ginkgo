// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "core/matrix/coo_kernels.hpp"

#include <random>

#include <gtest/gtest.h>

#include <ginkgo/core/base/exception.hpp>
#include <ginkgo/core/base/exception_helpers.hpp>
#include <ginkgo/core/base/executor.hpp>
#include <ginkgo/core/matrix/coo.hpp>
#include <ginkgo/core/matrix/csr.hpp>
#include <ginkgo/core/matrix/dense.hpp>
#include <ginkgo/core/matrix/diagonal.hpp>
#include <ginkgo/core/matrix/multivector.hpp>

#include "core/test/utils.hpp"
#include "core/test/utils/unsort_matrix.hpp"
#include "test/utils/common_fixture.hpp"


class Coo : public CommonTestFixture {
protected:
    using Mtx = gko::matrix::Coo<value_type>;
    using Vec = gko::matrix::MultiVector<value_type>;

    Coo() : rand_engine(42) {}

    template <typename MtxType = Vec>
    std::unique_ptr<MtxType> gen_mtx(int num_rows, int num_cols)
    {
        return gko::test::generate_random_matrix<MtxType>(
            num_rows, num_cols, std::uniform_int_distribution<>(1, num_cols),
            std::normal_distribution<value_type>(-1.0, 1.0), rand_engine, ref);
    }

    void set_up_apply_data(int num_vectors = 1)
    {
        mtx = gen_mtx<Mtx>(532, 231);
        expected = gen_mtx(532, num_vectors);
        y = gen_mtx(231, num_vectors);
        alpha = gko::initialize<Vec>({2.0}, ref);
        beta = gko::initialize<Vec>({-1.0}, ref);
        dmtx = gko::clone(exec, mtx);
        dresult = gko::clone(exec, expected);
        dy = gko::clone(exec, y);
        dalpha = gko::clone(exec, alpha);
        dbeta = gko::clone(exec, beta);
    }

    void unsort_mtx()
    {
        gko::test::unsort_matrix(mtx, rand_engine);
        dmtx->copy_from(mtx);
    }

    std::default_random_engine rand_engine;

    std::unique_ptr<Mtx> mtx;
    std::unique_ptr<Vec> expected;
    std::unique_ptr<Vec> y;
    std::unique_ptr<Vec> alpha;
    std::unique_ptr<Vec> beta;

    std::unique_ptr<Mtx> dmtx;
    std::unique_ptr<Vec> dresult;
    std::unique_ptr<Vec> dy;
    std::unique_ptr<Vec> dalpha;
    std::unique_ptr<Vec> dbeta;
};


TEST_F(Coo, SimpleApplyIsEquivalentToRef)
{
    set_up_apply_data();

    mtx->apply(y, expected);
    dmtx->apply(dy, dresult);

    GKO_ASSERT_MTX_NEAR(dresult, expected, r<value_type>::value);
}


TEST_F(Coo, SimpleApplyDoesntOverwritePadding)
{
    set_up_apply_data();
    auto dresult_padded =
        Vec::create(exec, dresult->get_size(), dresult->get_stride() + 1);
    dresult_padded->copy_from(dresult);
    value_type padding_val{1234.0};
    exec->copy_from(exec->get_host(), 1, &padding_val,
                    dresult_padded->get_values() + 1);

    mtx->apply(y, expected);
    dmtx->apply(dy, dresult_padded);

    GKO_ASSERT_MTX_NEAR(dresult_padded, expected, r<value_type>::value);
    ASSERT_EQ(exec->copy_val_to_host(dresult_padded->get_values() + 1), 1234.0);
}


TEST_F(Coo, SimpleApplyIsEquivalentToRefUnsorted)
{
    set_up_apply_data();
    unsort_mtx();

    mtx->apply(y, expected);
    dmtx->apply(dy, dresult);

    GKO_ASSERT_MTX_NEAR(dresult, expected, r<value_type>::value);
}


TEST_F(Coo, AdvancedApplyIsEquivalentToRef)
{
    set_up_apply_data();

    mtx->apply(alpha, y, beta, expected);
    dmtx->apply(dalpha, dy, dbeta, dresult);

    GKO_ASSERT_MTX_NEAR(dresult, expected, r<value_type>::value);
}


TEST_F(Coo, AdvancedApplyDoesntOverwritePadding)
{
    set_up_apply_data();
    auto dresult_padded =
        Vec::create(exec, dresult->get_size(), dresult->get_stride() + 1);
    dresult_padded->copy_from(dresult);
    value_type padding_val{1234.0};
    exec->copy_from(exec->get_host(), 1, &padding_val,
                    dresult_padded->get_values() + 1);

    mtx->apply(alpha, y, beta, expected);
    dmtx->apply(dalpha, dy, dbeta, dresult_padded);

    GKO_ASSERT_MTX_NEAR(dresult_padded, expected, r<value_type>::value);
    ASSERT_EQ(exec->copy_val_to_host(dresult_padded->get_values() + 1), 1234.0);
}


TEST_F(Coo, SimpleApplyAddIsEquivalentToRef)
{
    set_up_apply_data();

    mtx->apply2(y, expected);
    dmtx->apply2(dy, dresult);

    GKO_ASSERT_MTX_NEAR(dresult, expected, r<value_type>::value);
}


TEST_F(Coo, AdvancedApplyAddIsEquivalentToRef)
{
    set_up_apply_data();

    mtx->apply2(alpha, y, expected);
    dmtx->apply2(dalpha, dy, dresult);

    GKO_ASSERT_MTX_NEAR(dresult, expected, r<value_type>::value);
}


TEST_F(Coo, SimpleApplyToMultiVectorMatrixIsEquivalentToRef)
{
    set_up_apply_data(3);

    mtx->apply(y, expected);
    dmtx->apply(dy, dresult);

    GKO_ASSERT_MTX_NEAR(dresult, expected, r<value_type>::value);
}


TEST_F(Coo, AdvancedApplyToMultiVectorMatrixIsEquivalentToRef)
{
    set_up_apply_data(4);

    mtx->apply(alpha, y, beta, expected);
    dmtx->apply(dalpha, dy, dbeta, dresult);

    GKO_ASSERT_MTX_NEAR(dresult, expected, r<value_type>::value);
}


TEST_F(Coo, SimpleApplyAddToMultiVectorMatrixIsEquivalentToRef)
{
    set_up_apply_data(5);

    mtx->apply2(y, expected);
    dmtx->apply2(dy, dresult);

    GKO_ASSERT_MTX_NEAR(dresult, expected, r<value_type>::value);
}


TEST_F(Coo, SimpleApplyAddToMultiVectorMatrixIsEquivalentToRefUnsorted)
{
    set_up_apply_data(6);
    unsort_mtx();

    mtx->apply2(y, expected);
    dmtx->apply2(dy, dresult);

    GKO_ASSERT_MTX_NEAR(dresult, expected, r<value_type>::value);
}


TEST_F(Coo, SimpleApplyAddToLargeMultiVectorMatrixIsEquivalentToRef)
{
    set_up_apply_data(33);

    mtx->apply2(y, expected);
    dmtx->apply2(dy, dresult);

    GKO_ASSERT_MTX_NEAR(dresult, expected, r<value_type>::value);
}


TEST_F(Coo, AdvancedApplyAddToMultiVectorMatrixIsEquivalentToRef)
{
    set_up_apply_data(7);

    mtx->apply2(alpha, y, expected);
    dmtx->apply2(dalpha, dy, dresult);

    GKO_ASSERT_MTX_NEAR(dresult, expected, r<value_type>::value);
}


TEST_F(Coo, AdvancedApplyAddToLargeMultiVectorMatrixIsEquivalentToRef)
{
    set_up_apply_data(33);

    mtx->apply2(y, expected);
    dmtx->apply2(dy, dresult);

    GKO_ASSERT_MTX_NEAR(dresult, expected, r<value_type>::value);
}


TEST_F(Coo, ConvertToDenseIsEquivalentToRef)
{
    set_up_apply_data();
    auto dense_mtx = gko::matrix::Dense<value_type>::create(ref);
    auto ddense_mtx = gko::matrix::Dense<value_type>::create(exec);

    mtx->convert_to(dense_mtx);
    dmtx->convert_to(ddense_mtx);

    GKO_ASSERT_MTX_NEAR(dense_mtx, ddense_mtx, 0);
}


TEST_F(Coo, ConvertToCsrIsEquivalentToRef)
{
    set_up_apply_data();
    auto dense_mtx = gko::matrix::Dense<value_type>::create(ref);
    auto csr_mtx = gko::matrix::Csr<value_type>::create(ref);
    auto dcsr_mtx = gko::matrix::Csr<value_type>::create(exec);

    mtx->convert_to(dense_mtx);
    dense_mtx->convert_to(csr_mtx);
    dmtx->convert_to(dcsr_mtx);

    GKO_ASSERT_MTX_NEAR(csr_mtx, dcsr_mtx, 0);
}


TEST_F(Coo, ConvertToCsrWithInt64RowPtrsIsEquivalentToRef)
{
    using Csr = gko::matrix::Csr<value_type, index_type, gko::int64>;
    set_up_apply_data();
    auto csr_mtx = Csr::create(ref);
    auto dcsr_mtx = Csr::create(exec);

    mtx->convert_to(csr_mtx);
    dmtx->convert_to(dcsr_mtx);

    GKO_ASSERT_MTX_NEAR(csr_mtx, dcsr_mtx, 0);
}


TEST_F(Coo, MoveToCsrWithInt64RowPtrsIsEquivalentToRef)
{
    using Csr = gko::matrix::Csr<value_type, index_type, gko::int64>;
    set_up_apply_data();
    auto csr_mtx = Csr::create(ref);
    auto dcsr_mtx = Csr::create(exec);

    mtx->move_to(csr_mtx);
    dmtx->move_to(dcsr_mtx);

    GKO_ASSERT_MTX_NEAR(csr_mtx, dcsr_mtx, 0);
}


TEST_F(Coo, ConvertInt64ToCsrWithInt32IndicesIsEquivalentToRef)
{
    using Mtx64 = gko::matrix::Coo<value_type, gko::int64>;
    using Csr = gko::matrix::Csr<value_type, gko::int32, gko::int64>;
    auto mtx64 = gen_mtx<Mtx64>(532, 231);
    auto dmtx64 = gko::clone(exec, mtx64);
    auto csr_mtx = Csr::create(ref);
    auto dcsr_mtx = Csr::create(exec);

    mtx64->convert_to(csr_mtx);
    dmtx64->convert_to(dcsr_mtx);

    GKO_ASSERT_MTX_NEAR(csr_mtx, dcsr_mtx, 0);
}


TEST_F(Coo, MoveInt64ToCsrWithInt32IndicesIsEquivalentToRef)
{
    using Mtx64 = gko::matrix::Coo<value_type, gko::int64>;
    using Csr = gko::matrix::Csr<value_type, gko::int32, gko::int64>;
    auto mtx64 = gen_mtx<Mtx64>(532, 231);
    auto dmtx64 = gko::clone(exec, mtx64);
    auto csr_mtx = Csr::create(ref);
    auto dcsr_mtx = Csr::create(exec);

    mtx64->move_to(csr_mtx);
    dmtx64->move_to(dcsr_mtx);

    GKO_ASSERT_MTX_NEAR(csr_mtx, dcsr_mtx, 0);
}


TEST_F(Coo, ExtractDiagonalIsEquivalentToRef)
{
    set_up_apply_data();

    auto diag = mtx->extract_diagonal();
    auto ddiag = dmtx->extract_diagonal();

    GKO_ASSERT_MTX_NEAR(diag, ddiag, 0);
}


TEST_F(Coo, InplaceAbsoluteMatrixIsEquivalentToRef)
{
    set_up_apply_data();

    mtx->compute_absolute_inplace();
    dmtx->compute_absolute_inplace();

    GKO_ASSERT_MTX_NEAR(mtx, dmtx, r<value_type>::value);
}


TEST_F(Coo, OutplaceAbsoluteMatrixIsEquivalentToRef)
{
    set_up_apply_data();

    auto abs_mtx = mtx->compute_absolute();
    auto dabs_mtx = dmtx->compute_absolute();

    GKO_ASSERT_MTX_NEAR(abs_mtx, dabs_mtx, r<value_type>::value);
}


TEST_F(Coo, TransposeIsEquivalentToRef)
{
    set_up_apply_data();

    auto trans = gko::as<Mtx>(mtx->transpose());
    auto dtrans = gko::as<Mtx>(dmtx->transpose());

    GKO_ASSERT_MTX_EQ_SPARSITY(dtrans, trans);
    GKO_ASSERT_MTX_NEAR(dtrans, trans, 0.0);
}


TEST_F(Coo, ConjugateTransposeIsEquivalentToRef)
{
    set_up_apply_data();

    auto trans = gko::as<Mtx>(mtx->conj_transpose());
    auto dtrans = gko::as<Mtx>(dmtx->conj_transpose());

    GKO_ASSERT_MTX_EQ_SPARSITY(dtrans, trans);
    GKO_ASSERT_MTX_NEAR(dtrans, trans, 0.0);
}
