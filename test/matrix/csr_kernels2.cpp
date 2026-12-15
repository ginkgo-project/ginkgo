// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include <random>
#include <stdexcept>

#include <gtest/gtest.h>

#include <ginkgo/core/base/exception.hpp>
#include <ginkgo/core/base/executor.hpp>
#include <ginkgo/core/matrix/coo.hpp>
#include <ginkgo/core/matrix/csr.hpp>
#include <ginkgo/core/matrix/dense.hpp>
#include <ginkgo/core/matrix/diagonal.hpp>
#include <ginkgo/core/matrix/ell.hpp>
#include <ginkgo/core/matrix/hybrid.hpp>
#include <ginkgo/core/matrix/identity.hpp>
#include <ginkgo/core/matrix/multivector.hpp>
#include <ginkgo/core/matrix/permutation.hpp>
#include <ginkgo/core/matrix/scaled_permutation.hpp>
#include <ginkgo/core/matrix/sellp.hpp>
#include <ginkgo/core/matrix/sparsity_csr.hpp>

#include "core/components/prefix_sum_kernels.hpp"
#include "core/matrix/csr_kernels.hpp"
#include "core/matrix/csr_strategy.hpp"
#include "core/test/utils.hpp"
#include "core/test/utils/assertions.hpp"
#include "core/test/utils/unsort_matrix.hpp"
#include "core/utils/matrix_utils.hpp"
#include "test/utils/common_fixture.hpp"


template <typename RowPtrType>
class Csr : public CommonTestFixture {
protected:
    using row_ptr_type = RowPtrType;
    using Arr = gko::array<index_type>;
    using Vec = gko::matrix::MultiVector<value_type>;
    using Dense = gko::matrix::Dense<value_type>;
    using Mtx = gko::matrix::Csr<value_type, index_type, row_ptr_type>;
    using ComplexMtx =
        gko::matrix::Csr<std::complex<value_type>, index_type, row_ptr_type>;
    using Perm = gko::matrix::Permutation<index_type>;
    using ScaledPerm = gko::matrix::ScaledPermutation<value_type, index_type>;

    Csr()
#ifdef GINKGO_FAST_TESTS
        : mtx_size(152, 231),
#else
        : mtx_size(532, 231),
#endif
          rand_engine(42)
    {}

    template <typename MtxType>
    std::unique_ptr<MtxType> gen_mtx(int num_rows, int num_cols,
                                     int min_nnz_row, int max_nnz_row)
    {
        return gko::test::generate_random_matrix<MtxType>(
            num_rows, num_cols,
            std::uniform_int_distribution<>(min_nnz_row, max_nnz_row),
            std::normal_distribution<value_type>(-1.0, 1.0), rand_engine, ref);
    }

    template <typename MtxType>
    std::unique_ptr<MtxType> gen_mtx(int num_rows, int num_cols,
                                     int min_nnz_row)
    {
        return gen_mtx<MtxType>(num_rows, num_cols, min_nnz_row, num_cols);
    }

    void set_up_mat_data()
    {
        mtx2 = Mtx::create(ref);
        mtx2->move_from(gen_mtx<Mtx>(mtx_size[0], mtx_size[1], 5));
        dmtx2 = Mtx::create(exec);
        dmtx2->copy_from(mtx2);
    }

    template <gko::matrix::csr::spmv_strategy strategy>
    void set_up_apply_data(int num_vectors = 1)
    {
        mtx = Mtx::create(ref, strategy);
        mtx->move_from(gen_mtx<Dense>(mtx_size[0], mtx_size[1], 1));
        square_mtx = Mtx::create(ref, strategy);
        square_mtx->move_from(gen_mtx<Dense>(mtx_size[0], mtx_size[0], 1));
        expected = gen_mtx<Vec>(mtx_size[0], num_vectors, 1);
        y = gen_mtx<Vec>(mtx_size[1], num_vectors, 1);
        alpha = gko::initialize<Vec>({2.0}, ref);
        beta = gko::initialize<Vec>({-1.0}, ref);
        dmtx = Mtx::create(exec, strategy);
        dmtx->copy_from(mtx);
        dsquare_mtx = Mtx::create(exec, strategy);
        dsquare_mtx->copy_from(square_mtx);
        dresult = gko::clone(exec, expected);
        dy = gko::clone(exec, y);
        dalpha = gko::clone(exec, alpha);
        dbeta = gko::clone(exec, beta);

        std::vector<int> tmp(mtx->get_size()[0], 0);
        auto rng = std::default_random_engine{};
        std::iota(tmp.begin(), tmp.end(), 0);
        std::shuffle(tmp.begin(), tmp.end(), rng);
        std::vector<int> tmp2(mtx->get_size()[1], 0);
        std::iota(tmp2.begin(), tmp2.end(), 0);
        std::shuffle(tmp2.begin(), tmp2.end(), rng);
        std::vector<value_type> scale(mtx->get_size()[0]);
        std::vector<value_type> scale2(mtx->get_size()[1]);
        std::uniform_real_distribution<value_type> dist(1, 2);
        auto gen = [&] { return dist(rng); };
        std::generate(scale.begin(), scale.end(), gen);
        std::generate(scale2.begin(), scale2.end(), gen);
        rpermute_idxs = std::make_unique<Arr>(ref, tmp.begin(), tmp.end());
        cpermute_idxs = std::make_unique<Arr>(ref, tmp2.begin(), tmp2.end());
        rpermutation = Perm::create(ref, *rpermute_idxs);
        cpermutation = Perm::create(ref, *cpermute_idxs);
        srpermutation = ScaledPerm::create(
            ref, gko::array<value_type>(ref, scale.begin(), scale.end()),
            *rpermute_idxs);
        scpermutation = ScaledPerm::create(
            ref, gko::array<value_type>(ref, scale2.begin(), scale2.end()),
            *cpermute_idxs);
    }

    template <gko::matrix::csr::spmv_strategy strategy>
    void set_up_apply_complex_data()
    {
        complex_mtx = ComplexMtx::create(ref, strategy);
        complex_mtx->move_from(
            gen_mtx<ComplexMtx>(mtx_size[0], mtx_size[1], 1));
        dcomplex_mtx = ComplexMtx::create(exec, strategy);
        dcomplex_mtx->copy_from(complex_mtx);
    }

    void unsort_mtx()
    {
        gko::test::unsort_matrix(mtx, rand_engine);
        dmtx->copy_from(mtx);
    }

    const gko::dim<2> mtx_size;
    std::default_random_engine rand_engine;

    std::unique_ptr<Mtx> mtx;
    std::unique_ptr<Mtx> mtx2;
    std::unique_ptr<ComplexMtx> complex_mtx;
    std::unique_ptr<Mtx> square_mtx;
    std::unique_ptr<Vec> expected;
    std::unique_ptr<Vec> y;
    std::unique_ptr<Vec> alpha;
    std::unique_ptr<Vec> beta;

    std::unique_ptr<Mtx> dmtx;
    std::unique_ptr<Mtx> dmtx2;
    std::unique_ptr<ComplexMtx> dcomplex_mtx;
    std::unique_ptr<Mtx> dsquare_mtx;
    std::unique_ptr<Vec> dresult;
    std::unique_ptr<Vec> dy;
    std::unique_ptr<Vec> dalpha;
    std::unique_ptr<Vec> dbeta;
    std::unique_ptr<Arr> rpermute_idxs;
    std::unique_ptr<Arr> cpermute_idxs;
    std::unique_ptr<Perm> rpermutation;
    std::unique_ptr<Perm> cpermutation;
    std::unique_ptr<ScaledPerm> srpermutation;
    std::unique_ptr<ScaledPerm> scpermutation;
};

TYPED_TEST_SUITE(Csr, gko::test::IndexTypes, TypenameNameGenerator);


// The vendor libraries that compute SpGEMM for CUDA and HIP don't support int32
// indices with int64 row pointers.
#if defined(GKO_COMPILING_CUDA) || defined(GKO_COMPILING_HIP)
#define SKIP_IF_SPGEMM_NOT_IMPLEMENTED                                       \
    if (!std::is_same<typename TestFixture::index_type,                      \
                      typename TestFixture::row_ptr_type>::value) {          \
        GTEST_SKIP() << "SpGEMM is not implemented for int64 row pointers";  \
    }                                                                        \
    static_assert(true,                                                      \
                  "This assert is used to counter the false positive extra " \
                  "semi-colon warnings")
#else
#define SKIP_IF_SPGEMM_NOT_IMPLEMENTED                                       \
    static_assert(true,                                                      \
                  "This assert is used to counter the false positive extra " \
                  "semi-colon warnings")
#endif


// The reuse functions store int64 nonzero indices as double values, which are
// not available in single mode.
#define SKIP_IF_REUSE_NOT_IMPLEMENTED                                          \
    if (std::is_same<typename TestFixture::row_ptr_type, gko::int64>::value) { \
        SKIP_IF_SINGLE_MODE;                                                   \
    }                                                                          \
    static_assert(true,                                                        \
                  "This assert is used to counter the false positive extra "   \
                  "semi-colon warnings")


TYPED_TEST(Csr, StrategyAfterCopyIsEquivalentToRef)
{
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::merge_path>();

    ASSERT_EQ(this->mtx->get_strategy(), this->dmtx->get_strategy());
}


TYPED_TEST(Csr, SrowIsCorrectFromLoadBalance)
{
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::load_balance>();

    if (std::dynamic_pointer_cast<const gko::OmpExecutor>(this->exec)) {
        GTEST_SKIP() << "Csr does not have load balance on OmpExecutor";
    }
    int warp_size = 0;
    if (auto dexec =
            std::dynamic_pointer_cast<const gko::CudaExecutor>(this->exec)) {
        warp_size = dexec->get_warp_size();
    } else if (auto dexec = std::dynamic_pointer_cast<const gko::HipExecutor>(
                   this->exec)) {
        warp_size = dexec->get_warp_size();
    } else if (auto dexec = std::dynamic_pointer_cast<const gko::SyclExecutor>(
                   this->exec)) {
        warp_size = 32;
    }
    const auto srow_size = this->dmtx->get_num_srow_elements();
    // group `warp_size` as a unit, num_lines means how many units we need to
    // handle
    const auto num_lines =
        gko::ceildiv(this->dmtx->get_num_stored_elements(), warp_size);
    ASSERT_GT(srow_size, 0);
    ASSERT_EQ(this->exec->copy_val_to_host(this->dmtx->get_const_srow()), 0);
    for (int i = 1; i < srow_size; i++) {
        auto start = (i * num_lines / srow_size) * warp_size;
        auto srow_val =
            this->exec->copy_val_to_host(this->dmtx->get_const_srow() + i);
        if (srow_val > 0) {
            // the number of elements before this row should be less than the
            // assigned number
            ASSERT_LE(this->exec->copy_val_to_host(
                          this->dmtx->get_const_row_ptrs() + srow_val - 1),
                      start);
        }
        // the starting point should be in this row not the next row.
        ASSERT_GE(start, this->exec->copy_val_to_host(
                             this->dmtx->get_const_row_ptrs() + srow_val));
        ASSERT_LT(start, this->exec->copy_val_to_host(
                             this->dmtx->get_const_row_ptrs() + srow_val + 1));
    }
}


TYPED_TEST(Csr, ComputeLoadBalanceSrowIsEquivalentToRef)
{
    using Mtx = typename TestFixture::Mtx;
    using value_type = typename TestFixture::value_type;
    using index_type = typename TestFixture::index_type;
    auto data = gko::test::generate_random_matrix_data<value_type, index_type>(
        this->mtx_size[0] - 5, this->mtx_size[1],
        std::uniform_int_distribution<>(0, 10),
        std::normal_distribution<value_type>(-1.0, 1.0), this->rand_engine);
    // the starting rows need to skip leading empty rows
    data.size = this->mtx_size;
    for (auto& entry : data.nonzeros) {
        entry.row += 5;
    }
    auto mtx = Mtx::create(this->ref);
    mtx->read(data);
    auto dmtx = gko::clone(this->exec, mtx);
    for (gko::size_type num_warps : {1, 7, 64, 1000}) {
        SCOPED_TRACE(num_warps);
        gko::array<index_type> srow{this->ref, num_warps};
        gko::array<index_type> dsrow{this->exec, num_warps};

        gko::kernels::reference::csr::compute_load_balance_srow(
            this->ref, mtx->get_const_row_ptrs(), mtx->get_size()[0],
            mtx->get_num_stored_elements(), 32, srow);
        gko::kernels::GKO_DEVICE_NAMESPACE::csr::compute_load_balance_srow(
            this->exec, dmtx->get_const_row_ptrs(), dmtx->get_size()[0],
            dmtx->get_num_stored_elements(), 32, dsrow);

        GKO_ASSERT_ARRAY_EQ(dsrow, srow);
    }
}


TYPED_TEST(Csr, SrowAndMaxNnzPerRowMatchRecomputation)
{
    using Mtx = typename TestFixture::Mtx;
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::load_balance>();
    auto assert_matches_recomputation = [](auto mtx) {
        auto recomputed = gko::clone(mtx);
        recomputed->set_strategy(mtx->get_strategy());
        const auto exec = mtx->get_executor();
        GKO_ASSERT_ARRAY_EQ(
            gko::make_const_array_view(exec, mtx->get_num_srow_elements(),
                                       mtx->get_const_srow())
                .copy_to_array(),
            gko::make_const_array_view(exec,
                                       recomputed->get_num_srow_elements(),
                                       recomputed->get_const_srow())
                .copy_to_array());
        ASSERT_EQ(
            gko::matrix::make_builder_unique_ptr(mtx)->get_max_nnz_per_row(),
            gko::matrix::make_builder_unique_ptr(recomputed)
                ->get_max_nnz_per_row());
    };
    auto moved = Mtx::create(this->exec);
    moved->move_from(gko::clone(this->ref, this->mtx));
    // filling the arrays directly leaves a stale max_nnz_per_row behind
    auto filled = Mtx::create(this->ref, this->mtx->get_size(),
                              this->mtx->get_num_stored_elements(),
                              this->mtx->get_strategy());
    this->ref->copy(this->mtx->get_size()[0] + 1,
                    this->mtx->get_const_row_ptrs(), filled->get_row_ptrs());
    this->ref->copy(this->mtx->get_num_stored_elements(),
                    this->mtx->get_const_col_idxs(), filled->get_col_idxs());
    this->ref->copy(this->mtx->get_num_stored_elements(),
                    this->mtx->get_const_values(), filled->get_values());
    auto moved_filled = Mtx::create(this->exec);
    moved_filled->move_from(gko::clone(filled));

    {
        SCOPED_TRACE("copy");
        assert_matches_recomputation(this->dmtx.get());
    }
    {
        SCOPED_TRACE("move");
        assert_matches_recomputation(moved.get());
    }
    {
        SCOPED_TRACE("copy filled");
        assert_matches_recomputation(gko::clone(this->exec, filled).get());
    }
    {
        SCOPED_TRACE("move filled");
        assert_matches_recomputation(moved_filled.get());
    }
#if !(GINKGO_COMMON_SINGLE_MODE)
    {
        SCOPED_TRACE("convert");
        auto converted = gko::matrix::Csr<
            gko::next_precision<value_type>, typename TestFixture::index_type,
            typename TestFixture::row_ptr_type>::create(this->exec);
        this->dmtx->convert_to(converted);
        assert_matches_recomputation(converted.get());
    }
    {
        SCOPED_TRACE("convert filled");
        auto converted = gko::matrix::Csr<
            gko::next_precision<value_type>, typename TestFixture::index_type,
            typename TestFixture::row_ptr_type>::create(this->exec);
        filled->convert_to(converted);
        assert_matches_recomputation(converted.get());
    }
#endif
    {
        SCOPED_TRACE("row permute");
        assert_matches_recomputation(
            this->dmtx
                ->permute(this->rpermutation, gko::matrix::permute_mode::rows)
                .get());
    }
    {
        SCOPED_TRACE("symmetric permute");
        assert_matches_recomputation(
            this->dsquare_mtx->permute(this->rpermutation).get());
    }
    {
        SCOPED_TRACE("scale permute");
        assert_matches_recomputation(
            this->dsquare_mtx->scale_permute(this->srpermutation).get());
    }
    {
        SCOPED_TRACE("absolute");
        assert_matches_recomputation(this->dmtx->compute_absolute().get());
    }
    {
        SCOPED_TRACE("submatrix");
        assert_matches_recomputation(
            this->dmtx->create_submatrix(gko::span{7, 51}, gko::span{22, 88})
                .get());
    }
}

TYPED_TEST(Csr, SimpleApplyIsEquivalentToRefWithClassical)
{
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();

    this->mtx->apply(this->y, this->expected);
    this->dmtx->apply(this->dy, this->dresult);

    GKO_ASSERT_MTX_NEAR(this->dresult, this->expected, r<value_type>::value);
}


TYPED_TEST(Csr, SimpleApplyIsEquivalentToRefWithClassicalUnsorted)
{
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();
    this->unsort_mtx();

    this->mtx->apply(this->y, this->expected);
    this->dmtx->apply(this->dy, this->dresult);

    GKO_ASSERT_MTX_NEAR(this->dresult, this->expected, r<value_type>::value);
}


TYPED_TEST(Csr, AdvancedApplyIsEquivalentToRefWithClassical)
{
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();

    this->mtx->apply(this->alpha, this->y, this->beta, this->expected);
    this->dmtx->apply(this->dalpha, this->dy, this->dbeta, this->dresult);

    GKO_ASSERT_MTX_NEAR(this->dresult, this->expected, r<value_type>::value);
}


TYPED_TEST(Csr, SimpleApplyToMultiVectorMatrixIsEquivalentToRefWithClassical)
{
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>(3);

    this->mtx->apply(this->y, this->expected);
    this->dmtx->apply(this->dy, this->dresult);

    GKO_ASSERT_MTX_NEAR(this->dresult, this->expected, r<value_type>::value);
}


TYPED_TEST(Csr, AdvancedApplyToMultiVectorMatrixIsEquivalentToRefWithClassical)
{
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>(3);

    this->mtx->apply(this->alpha, this->y, this->beta, this->expected);
    this->dmtx->apply(this->dalpha, this->dy, this->dbeta, this->dresult);

    GKO_ASSERT_MTX_NEAR(this->dresult, this->expected, r<value_type>::value);
}


// OpenMP doesn't have strategies
#ifndef GKO_COMPILING_OMP


TYPED_TEST(Csr, SimpleApplyIsEquivalentToRefWithLoadBalance)
{
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::load_balance>();

    this->mtx->apply(this->y, this->expected);
    this->dmtx->apply(this->dy, this->dresult);

    GKO_ASSERT_MTX_NEAR(this->dresult, this->expected, r<value_type>::value);
}


TYPED_TEST(Csr, SimpleApplyIsEquivalentToRefWithLoadBalanceUnsorted)
{
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::load_balance>();
    this->unsort_mtx();

    this->mtx->apply(this->y, this->expected);
    this->dmtx->apply(this->dy, this->dresult);

    GKO_ASSERT_MTX_NEAR(this->dresult, this->expected, r<value_type>::value);
}


TYPED_TEST(Csr, AdvancedApplyIsEquivalentToRefWithLoadBalance)
{
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::load_balance>();

    this->mtx->apply(this->alpha, this->y, this->beta, this->expected);
    this->dmtx->apply(this->dalpha, this->dy, this->dbeta, this->dresult);

    GKO_ASSERT_MTX_NEAR(this->dresult, this->expected, r<value_type>::value);
}


TYPED_TEST(Csr, AdvancedApplyIsEquivalentToRefWithLoadBalanceAndEmptyRowRuns)
{
    using Mtx = typename TestFixture::Mtx;
    using Vec = typename TestFixture::Vec;
    using value_type = typename TestFixture::value_type;
    using index_type = typename TestFixture::index_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::load_balance>();
    const index_type num_rows = 30000;
    auto data = gko::test::generate_random_matrix_data<value_type, index_type>(
        40, this->mtx_size[1], std::uniform_int_distribution<>(1, 40),
        std::normal_distribution<value_type>(-1.0, 1.0), this->rand_engine);
    data.size =
        gko::dim<2>{static_cast<gko::size_type>(num_rows), this->mtx_size[1]};
    for (auto& entry : data.nonzeros) {
        entry.row = entry.row < 10   ? entry.row + 5
                    : entry.row < 20 ? entry.row + 10000
                    : entry.row < 30 ? entry.row + 10040
                                     : entry.row + num_rows - 45;
    }
    this->mtx =
        Mtx::create(this->ref, gko::matrix::csr::spmv_strategy::load_balance);
    this->mtx->read(data);
    this->dmtx =
        Mtx::create(this->exec, gko::matrix::csr::spmv_strategy::load_balance);
    this->dmtx->copy_from(this->mtx);
    this->expected = this->template gen_mtx<Vec>(num_rows, 1, 1);
    this->dresult = gko::clone(this->exec, this->expected);

    this->mtx->apply(this->alpha, this->y, this->beta, this->expected);
    this->dmtx->apply(this->dalpha, this->dy, this->dbeta, this->dresult);

    GKO_ASSERT_MTX_NEAR(this->dresult, this->expected, r<value_type>::value);
}


TYPED_TEST(Csr, SimpleApplyIsEquivalentToRefWithSparselib)
{
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::sparselib>();

    this->mtx->apply(this->y, this->expected);
    this->dmtx->apply(this->dy, this->dresult);

    GKO_ASSERT_MTX_NEAR(this->dresult, this->expected, r<value_type>::value);
}


TYPED_TEST(Csr, SimpleApplyIsEquivalentToRefWithSparselibUnsorted)
{
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::sparselib>();
    this->unsort_mtx();

    this->mtx->apply(this->y, this->expected);
    this->dmtx->apply(this->dy, this->dresult);

    GKO_ASSERT_MTX_NEAR(this->dresult, this->expected, r<value_type>::value);
}


TYPED_TEST(Csr, AdvancedApplyIsEquivalentToRefWithSparselib)
{
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::sparselib>();

    this->mtx->apply(this->alpha, this->y, this->beta, this->expected);
    this->dmtx->apply(this->dalpha, this->dy, this->dbeta, this->dresult);

    GKO_ASSERT_MTX_NEAR(this->dresult, this->expected, r<value_type>::value);
}


TYPED_TEST(Csr, SimpleApplyIsEquivalentToRefWithMergePath)
{
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::merge_path>();

    this->mtx->apply(this->y, this->expected);
    this->dmtx->apply(this->dy, this->dresult);

    GKO_ASSERT_MTX_NEAR(this->dresult, this->expected, r<value_type>::value);
}


TYPED_TEST(Csr, SimpleApplyIsEquivalentToRefWithMergePathUnsorted)
{
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::merge_path>();
    this->unsort_mtx();

    this->mtx->apply(this->y, this->expected);
    this->dmtx->apply(this->dy, this->dresult);

    GKO_ASSERT_MTX_NEAR(this->dresult, this->expected, r<value_type>::value);
}


TYPED_TEST(Csr, AdvancedApplyIsEquivalentToRefWithMergePath)
{
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::merge_path>();

    this->mtx->apply(this->alpha, this->y, this->beta, this->expected);
    this->dmtx->apply(this->dalpha, this->dy, this->dbeta, this->dresult);

    GKO_ASSERT_MTX_NEAR(this->dresult, this->expected, r<value_type>::value);
}


TYPED_TEST(Csr, SimpleApplyIsEquivalentToRefWithAutomatic)
{
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::automatic>();

    this->mtx->apply(this->y, this->expected);
    this->dmtx->apply(this->dy, this->dresult);

    GKO_ASSERT_MTX_NEAR(this->dresult, this->expected, r<value_type>::value);
}


TYPED_TEST(Csr, SimpleApplyIsEquivalentToRefWithAutomaticUnsorted)
{
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::automatic>();
    this->unsort_mtx();

    this->mtx->apply(this->y, this->expected);
    this->dmtx->apply(this->dy, this->dresult);

    GKO_ASSERT_MTX_NEAR(this->dresult, this->expected, r<value_type>::value);
}


TYPED_TEST(Csr, SimpleApplyToMultiVectorMatrixIsEquivalentToRefWithLoadBalance)
{
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::load_balance>(3);

    this->mtx->apply(this->y, this->expected);
    this->dmtx->apply(this->dy, this->dresult);

    GKO_ASSERT_MTX_NEAR(this->dresult, this->expected, r<value_type>::value);
}


TYPED_TEST(Csr,
           AdvancedApplyToMultiVectorMatrixIsEquivalentToRefWithLoadBalance)
{
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::load_balance>(3);

    this->mtx->apply(this->alpha, this->y, this->beta, this->expected);
    this->dmtx->apply(this->dalpha, this->dy, this->dbeta, this->dresult);

    GKO_ASSERT_MTX_NEAR(this->dresult, this->expected, r<value_type>::value);
}


TYPED_TEST(Csr, SimpleApplyToMultiVectorMatrixIsEquivalentToRefWithMergePath)
{
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::merge_path>(3);

    this->mtx->apply(this->y, this->expected);
    this->dmtx->apply(this->dy, this->dresult);

    GKO_ASSERT_MTX_NEAR(this->dresult, this->expected, r<value_type>::value);
}


TYPED_TEST(Csr, AdvancedApplyToMultiVectorMatrixIsEquivalentToRefWithMergePath)
{
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::merge_path>(3);

    this->mtx->apply(this->alpha, this->y, this->beta, this->expected);
    this->dmtx->apply(this->dalpha, this->dy, this->dbeta, this->dresult);

    GKO_ASSERT_MTX_NEAR(this->dresult, this->expected, r<value_type>::value);
}


TYPED_TEST(Csr, OneAutomaticWorksWithDifferentMatrices)
{
    using Mtx = typename TestFixture::Mtx;
    if (std::dynamic_pointer_cast<const gko::OmpExecutor>(this->exec)) {
        GTEST_SKIP() << "Csr does not have load balance under automatic on "
                        "OmpExecutor";
    }
    auto automatic = gko::matrix::csr::spmv_strategy::automatic;
#ifdef GKO_COMPILING_CUDA
    int64_t nnz_limit = 1e6;
    int64_t row_len_limit = 1024;
#elif defined(GKO_COMPILING_HIP)
    int64_t nnz_limit = 1e8;
    int64_t row_len_limit = 768;
#else  // INTEL
    int64_t nnz_limit = 3e8;
    int64_t row_len_limit = 25600;
#endif
    auto load_balance_mtx =
        this->template gen_mtx<Mtx>(1, row_len_limit + 1000, row_len_limit + 1);
    auto classical_mtx = this->template gen_mtx<Mtx>(50, 50, 1);
    auto get_max_nnz_per_row = [](gko::size_type num_rows, auto row_ptrs) {
        int64_t max_row_nnz = 0;
        for (gko::size_type i = 0; i < num_rows; i++) {
            max_row_nnz =
                std::max(max_row_nnz,
                         static_cast<int64_t>(row_ptrs[i + 1] - row_ptrs[i]));
        }
        return max_row_nnz;
    };
    auto load_balance_max_row_nnz =
        get_max_nnz_per_row(load_balance_mtx->get_size()[0],
                            load_balance_mtx->get_const_row_ptrs());
    auto classical_max_row_nnz = get_max_nnz_per_row(
        classical_mtx->get_size()[0], classical_mtx->get_const_row_ptrs());
    auto load_balance_mtx_d = gko::clone(this->exec, load_balance_mtx);
    auto classical_mtx_d = gko::clone(this->exec, classical_mtx);

    load_balance_mtx_d->set_strategy(automatic);
    classical_mtx_d->set_strategy(automatic);

    EXPECT_EQ(gko::matrix::csr::detail::get_actual_strategy(
                  this->exec, load_balance_mtx_d->get_strategy(),
                  load_balance_mtx_d->get_num_stored_elements(),
                  static_cast<gko::size_type>(load_balance_max_row_nnz)),
              gko::matrix::csr::spmv_strategy::load_balance);
    EXPECT_EQ(gko::matrix::csr::detail::get_actual_strategy(
                  this->exec, classical_mtx_d->get_strategy(),
                  classical_mtx_d->get_num_stored_elements(),
                  static_cast<gko::size_type>(classical_max_row_nnz)),
              gko::matrix::csr::spmv_strategy::classical);
}


#endif


TYPED_TEST(Csr, MultiplyAddIsEquivalentToRef)
{
    SKIP_IF_SPGEMM_NOT_IMPLEMENTED;
    using Mtx = typename TestFixture::Mtx;
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();
    auto trans = gko::as<Mtx>(this->mtx->transpose());
    auto dtrans = gko::as<Mtx>(this->dmtx->transpose());

    auto result = this->mtx->multiply_add(this->alpha, trans, this->beta,
                                          this->square_mtx);
    auto dresult = this->dmtx->multiply_add(this->dalpha, dtrans, this->dbeta,
                                            this->dsquare_mtx);

    GKO_ASSERT_MTX_EQ_SPARSITY(result, dresult);
    GKO_ASSERT_MTX_NEAR(result, dresult, r<value_type>::value);
    ASSERT_TRUE(dresult->is_sorted_by_column_index());
}


TYPED_TEST(Csr, MultiplyAddIsEquivalentToRefCrossExecutor)
{
    SKIP_IF_SPGEMM_NOT_IMPLEMENTED;
    using Mtx = typename TestFixture::Mtx;
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();
    auto trans = gko::as<Mtx>(this->mtx->transpose());

    auto result = this->mtx->multiply_add(this->alpha, trans, this->beta,
                                          this->square_mtx);
    auto dresult = this->dmtx->multiply_add(this->alpha, trans, this->beta,
                                            this->square_mtx);

    GKO_ASSERT_MTX_EQ_SPARSITY(result, dresult);
    GKO_ASSERT_MTX_NEAR(result, dresult, r<value_type>::value);
    ASSERT_TRUE(dresult->is_sorted_by_column_index());
    ASSERT_EQ(dresult->get_executor(), this->exec);
}


TYPED_TEST(Csr, MultiplyAddReuseCrossExecutor)
{
    SKIP_IF_SPGEMM_NOT_IMPLEMENTED;
    using Mtx = typename TestFixture::Mtx;
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();
    auto trans = gko::as<Mtx>(this->mtx->transpose());

    auto [dresult, _dreuse] = this->dmtx->multiply_add_reuse(
        this->alpha, trans, this->beta, this->square_mtx);
    auto result = this->mtx->multiply_add(this->alpha, trans, this->beta,
                                          this->square_mtx);

    GKO_ASSERT_MTX_EQ_SPARSITY(dresult, result);
    GKO_ASSERT_MTX_NEAR(dresult, result, r<value_type>::value);
    ASSERT_TRUE(dresult->is_sorted_by_column_index());
    ASSERT_EQ(dresult->get_executor(), this->exec);
}


TYPED_TEST(Csr, MultiplyAddReuseUpdateCrossExecutor)
{
    SKIP_IF_SPGEMM_NOT_IMPLEMENTED;
    using Mtx = typename TestFixture::Mtx;
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();
    auto trans = gko::as<Mtx>(this->mtx->transpose());
    auto [dresult, dreuse] = this->dmtx->multiply_add_reuse(
        this->alpha, trans, this->beta, this->square_mtx);
    auto result = this->mtx->multiply_add(this->alpha, trans, this->beta,
                                          this->square_mtx);
    // modify all involved matrices and scalars
    trans->scale(this->alpha);
    this->dmtx->scale(this->beta);
    this->square_mtx->scale(this->alpha);
    this->alpha->scale(this->alpha);
    this->beta->scale(this->beta);

    auto expected = this->dmtx->multiply_add(this->alpha, trans, this->beta,
                                             this->square_mtx);
    this->mtx = gko::clone(this->ref, this->dmtx);
    dreuse.update_values(this->mtx, this->alpha, trans, this->beta,
                         this->square_mtx, result);

    GKO_ASSERT_MTX_NEAR(result, expected, r<value_type>::value);
}


TYPED_TEST(Csr, MultiplyIsEquivalentToRefCrossExecutor)
{
    SKIP_IF_SPGEMM_NOT_IMPLEMENTED;
    using Mtx = typename TestFixture::Mtx;
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();
    auto trans = gko::as<Mtx>(this->mtx->transpose());

    auto result = this->mtx->multiply(trans);
    auto dresult = this->dmtx->multiply(trans);

    GKO_ASSERT_MTX_EQ_SPARSITY(dresult, result);
    GKO_ASSERT_MTX_NEAR(dresult, result, r<value_type>::value);
    ASSERT_TRUE(dresult->is_sorted_by_column_index());
    ASSERT_EQ(dresult->get_executor(), this->exec);
}


TYPED_TEST(Csr, MultiplyWithSparseIsEquivalentToRef)
{
    SKIP_IF_SPGEMM_NOT_IMPLEMENTED;
    using Mtx = typename TestFixture::Mtx;
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();
    auto mtx2 = this->template gen_mtx<Mtx>(
        this->mtx->get_size()[1], this->square_mtx->get_size()[1], 0, 10);
    auto dmtx2 = gko::clone(this->exec, mtx2);

    auto result = this->mtx->multiply(mtx2);
    auto dresult = this->dmtx->multiply(dmtx2);

    GKO_ASSERT_MTX_EQ_SPARSITY(this->dsquare_mtx, this->square_mtx);
    GKO_ASSERT_MTX_NEAR(this->dsquare_mtx, this->square_mtx,
                        r<value_type>::value);
    ASSERT_TRUE(this->dsquare_mtx->is_sorted_by_column_index());
}


TYPED_TEST(Csr, MultiplySparseWithSparseIsEquivalentToRef)
{
    SKIP_IF_SPGEMM_NOT_IMPLEMENTED;
    using Mtx = typename TestFixture::Mtx;
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();
    auto mtx1 = this->template gen_mtx<Mtx>(this->mtx->get_size()[0],
                                            this->mtx->get_size()[1], 0, 10);
    auto mtx2 = this->template gen_mtx<Mtx>(
        this->mtx->get_size()[1], this->square_mtx->get_size()[1], 0, 10);
    auto dmtx1 = gko::clone(this->exec, mtx1);
    auto dmtx2 = gko::clone(this->exec, mtx2);

    auto result = mtx1->multiply(mtx2);
    auto dresult = dmtx1->multiply(dmtx2);

    GKO_ASSERT_MTX_EQ_SPARSITY(dresult, result);
    GKO_ASSERT_MTX_NEAR(dresult, result, r<value_type>::value);
    ASSERT_TRUE(this->dsquare_mtx->is_sorted_by_column_index());
}


TYPED_TEST(Csr, MultiplyWithEmptyIsEquivalentToRef)
{
    SKIP_IF_SPGEMM_NOT_IMPLEMENTED;
    using Mtx = typename TestFixture::Mtx;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();
    auto mtx2 = this->template gen_mtx<Mtx>(
        this->mtx->get_size()[1], this->square_mtx->get_size()[1], 0, 0);
    auto dmtx2 = gko::clone(this->exec, mtx2);

    auto result = this->mtx->multiply(mtx2);
    auto dresult = this->dmtx->multiply(dmtx2);

    GKO_ASSERT_MTX_EQ_SPARSITY(dresult, result);
    GKO_ASSERT_MTX_NEAR(dresult, result, 0);
    ASSERT_TRUE(dresult->is_sorted_by_column_index());
}


TYPED_TEST(Csr, MultiplyReuseCrossExecutor)
{
    SKIP_IF_SPGEMM_NOT_IMPLEMENTED;
    using Mtx = typename TestFixture::Mtx;
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();
    auto trans = gko::as<Mtx>(this->mtx->transpose());

    auto [dresult, _dreuse] = this->dmtx->multiply_reuse(trans);
    auto expected = this->mtx->multiply(trans);

    GKO_ASSERT_MTX_EQ_SPARSITY(dresult, expected);
    GKO_ASSERT_MTX_NEAR(dresult, expected, r<value_type>::value);
    ASSERT_TRUE(dresult->is_sorted_by_column_index());
    ASSERT_EQ(dresult->get_executor(), this->exec);
}


TYPED_TEST(Csr, MultiplyReuseUpdateCrossExecutor)
{
    SKIP_IF_SPGEMM_NOT_IMPLEMENTED;
    using Mtx = typename TestFixture::Mtx;
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();
    auto trans = gko::as<Mtx>(this->mtx->transpose());
    auto [dresult, dreuse] = this->dmtx->multiply_reuse(trans);
    auto expected = this->mtx->multiply(trans);
    auto result = expected->clone();
    // modify all involved matrices and scalars
    this->mtx->scale(this->alpha);
    trans->scale(this->beta);

    dreuse.update_values(this->mtx, trans, result);
    expected = this->mtx->multiply(trans);

    GKO_ASSERT_MTX_NEAR(result, expected, r<value_type>::value);
}


TYPED_TEST(Csr, MultiplyReuseUpdateWithSparseIsEquivalentToRef)
{
    SKIP_IF_SPGEMM_NOT_IMPLEMENTED;
    using Mtx = typename TestFixture::Mtx;
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();
    // the average row length is about max_nnz_row / 2, covering subwarps 1-32
    for (int max_nnz_row : {1, 3, 6, 10, 20, 40}) {
        SCOPED_TRACE(max_nnz_row);
        auto mtx1 = this->template gen_mtx<Mtx>(
            this->mtx_size[0], this->mtx_size[1], 0, max_nnz_row);
        auto mtx2 = this->template gen_mtx<Mtx>(
            this->mtx_size[1], this->mtx_size[0], 0, max_nnz_row);
        auto dmtx1 = gko::clone(this->exec, mtx1);
        auto dmtx2 = gko::clone(this->exec, mtx2);
        auto [dresult, dreuse] = dmtx1->multiply_reuse(dmtx2);
        // modify all involved matrices
        mtx1->scale(this->alpha);
        mtx2->scale(this->beta);
        dmtx1->scale(this->dalpha);
        dmtx2->scale(this->dbeta);

        dreuse.update_values(dmtx1, dmtx2, dresult);
        auto expected = mtx1->multiply(mtx2);

        GKO_ASSERT_MTX_EQ_SPARSITY(dresult, expected);
        GKO_ASSERT_MTX_NEAR(dresult, expected, r<value_type>::value);
    }
}


TYPED_TEST(Csr, MultiplyAddReuseUpdateWithSparseIsEquivalentToRef)
{
    SKIP_IF_SPGEMM_NOT_IMPLEMENTED;
    using Mtx = typename TestFixture::Mtx;
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();
    // the average row length is about max_nnz_row / 2, covering subwarps 1-32
    for (int max_nnz_row : {1, 3, 6, 10, 20, 40}) {
        SCOPED_TRACE(max_nnz_row);
        auto mtx1 = this->template gen_mtx<Mtx>(
            this->mtx_size[0], this->mtx_size[1], 0, max_nnz_row);
        auto mtx2 = this->template gen_mtx<Mtx>(
            this->mtx_size[1], this->mtx_size[0], 0, max_nnz_row);
        auto mtx3 = this->template gen_mtx<Mtx>(
            this->mtx_size[0], this->mtx_size[0], 0, max_nnz_row);
        auto dmtx1 = gko::clone(this->exec, mtx1);
        auto dmtx2 = gko::clone(this->exec, mtx2);
        auto dmtx3 = gko::clone(this->exec, mtx3);
        auto [dresult, dreuse] =
            dmtx1->multiply_add_reuse(this->dalpha, dmtx2, this->dbeta, dmtx3);
        // modify all involved matrices
        mtx1->scale(this->alpha);
        mtx2->scale(this->beta);
        mtx3->scale(this->alpha);
        dmtx1->scale(this->dalpha);
        dmtx2->scale(this->dbeta);
        dmtx3->scale(this->dalpha);

        dreuse.update_values(dmtx1, this->dalpha, dmtx2, this->dbeta, dmtx3,
                             dresult);
        auto expected = mtx1->multiply_add(this->alpha, mtx2, this->beta, mtx3);

        GKO_ASSERT_MTX_EQ_SPARSITY(dresult, expected);
        GKO_ASSERT_MTX_NEAR(dresult, expected, r<value_type>::value);
    }
}


TYPED_TEST(Csr, ScaleAddZeroIsEquivalentToRef)
{
    using Mtx = typename TestFixture::Mtx;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();
    auto a = Mtx::create(this->ref);
    auto b = Mtx::create(this->ref);
    auto da = gko::clone(this->exec, a);
    auto db = gko::clone(this->exec, b);

    auto result = a->scale_add(this->alpha, this->beta, b);
    auto dresult = da->scale_add(this->dalpha, this->dbeta, db);

    GKO_ASSERT_MTX_NEAR(result, dresult, 0);
}


TYPED_TEST(Csr, ScaleAddIsEquivalentToRefCrossExecutor)
{
    using Mtx = typename TestFixture::Mtx;
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();
    auto a =
        this->template gen_mtx<Mtx>(this->mtx_size[0], this->mtx_size[1], 0);
    auto b =
        this->template gen_mtx<Mtx>(this->mtx_size[0], this->mtx_size[1], 0);
    auto da = gko::clone(this->exec, a);

    auto result = a->scale_add(this->alpha, this->beta, b);
    auto dresult = da->scale_add(this->alpha, this->beta, b);

    GKO_ASSERT_MTX_NEAR(result, dresult, r<value_type>::value);
    GKO_ASSERT_MTX_EQ_SPARSITY(result, dresult);
    ASSERT_TRUE(dresult->is_sorted_by_column_index());
    ASSERT_EQ(dresult->get_executor(), this->exec);
}


TYPED_TEST(Csr, ScaleAddReuseCrossExecutor)
{
    using Mtx = typename TestFixture::Mtx;
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();
    this->mtx =
        this->template gen_mtx<Mtx>(this->mtx_size[0], this->mtx_size[1], 0);
    this->mtx2 =
        this->template gen_mtx<Mtx>(this->mtx_size[0], this->mtx_size[1], 0);
    this->dmtx = gko::clone(this->exec, this->mtx);

    auto [dresult, _dreuse] =
        this->dmtx->add_scale_reuse(this->alpha, this->beta, this->mtx2);
    auto expected = this->dmtx->scale_add(this->alpha, this->beta, this->mtx2);
    auto result = expected->clone();

    GKO_ASSERT_MTX_EQ_SPARSITY(dresult, expected);
    GKO_ASSERT_MTX_NEAR(dresult, expected, r<value_type>::value);
    ASSERT_TRUE(dresult->is_sorted_by_column_index());
    ASSERT_EQ(dresult->get_executor(), this->exec);
}


TYPED_TEST(Csr, ScaleAddReuseUpdateCrossExecutor)
{
    using Mtx = typename TestFixture::Mtx;
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();
    this->mtx =
        this->template gen_mtx<Mtx>(this->mtx_size[0], this->mtx_size[1], 0);
    this->mtx2 =
        this->template gen_mtx<Mtx>(this->mtx_size[0], this->mtx_size[1], 0);
    this->dmtx = gko::clone(this->exec, this->mtx);
    auto [dresult, dreuse] =
        this->dmtx->add_scale_reuse(this->alpha, this->beta, this->mtx2);
    auto expected = this->dmtx->scale_add(this->alpha, this->beta, this->mtx2);
    auto result = expected->clone();
    // modify all involved matrices and scalars
    this->dmtx->scale(this->beta);
    this->mtx2->scale(this->alpha);
    this->alpha->scale(this->alpha);
    this->beta->scale(this->beta);

    expected = this->dmtx->scale_add(this->alpha, this->beta, this->mtx2);
    this->mtx = gko::clone(this->ref, this->dmtx);
    dreuse.update_values(this->alpha, this->mtx, this->beta, this->mtx2,
                         result);

    GKO_ASSERT_MTX_NEAR(result, expected, r<value_type>::value);
}


TYPED_TEST(Csr, TransposeIsEquivalentToRef)
{
    using Mtx = typename TestFixture::Mtx;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();

    auto trans = gko::as<Mtx>(this->mtx->transpose());
    auto dtrans = gko::as<Mtx>(this->dmtx->transpose());

    GKO_ASSERT_MTX_NEAR(dtrans, trans, 0.0);
    ASSERT_TRUE(dtrans->is_sorted_by_column_index());
}


TYPED_TEST(Csr, Transpose64IsEquivalentToRef)
{
    using value_type = typename TestFixture::value_type;
    using Mtx64 = gko::matrix::Csr<value_type, gko::int64>;
    auto mtx = this->template gen_mtx<Mtx64>(123, 234, 0);
    auto dmtx = gko::clone(this->exec, mtx);

    auto trans = gko::as<Mtx64>(mtx->transpose());
    auto dtrans = gko::as<Mtx64>(dmtx->transpose());

    GKO_ASSERT_MTX_NEAR(dtrans, trans, 0.0);
    ASSERT_TRUE(dtrans->is_sorted_by_column_index());
}


TYPED_TEST(Csr, TransposeReuseIsEquivalentToRef)
{
    SKIP_IF_REUSE_NOT_IMPLEMENTED;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();

    auto [trans, reuse] = this->mtx->transpose_reuse();
    auto [dtrans, dreuse] = this->dmtx->transpose_reuse();

    GKO_ASSERT_MTX_NEAR(dtrans, trans, 0);
    ASSERT_TRUE(dtrans->is_sorted_by_column_index());
    GKO_ASSERT_MTX_EQ_SPARSITY(dreuse.value_permutation,
                               reuse.value_permutation);
}


TYPED_TEST(Csr, TransposeReuseUpdateIsEquivalentToRef)
{
    using Mtx = typename TestFixture::Mtx;
    SKIP_IF_REUSE_NOT_IMPLEMENTED;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();
    auto [trans, reuse] = this->mtx->transpose_reuse();
    auto [dtrans, dreuse] = this->dmtx->transpose_reuse();
    // test that the value permutation works: modify input values
    this->mtx->create_value_view()->scale(this->alpha);
    this->dmtx->create_value_view()->scale(this->dalpha);

    reuse.update_values(this->mtx, trans);
    dreuse.update_values(this->dmtx, dtrans);

    GKO_ASSERT_MTX_NEAR(gko::as<Mtx>(this->mtx->transpose()), trans, 0);
    GKO_ASSERT_MTX_NEAR(gko::as<Mtx>(this->dmtx->transpose()), dtrans, 0);
}


TYPED_TEST(Csr, TransposeReuse64IsEquivalentToRef)
{
    using value_type = typename TestFixture::value_type;
    SKIP_IF_SINGLE_MODE;
    using Mtx64 = gko::matrix::Csr<value_type, gko::int64>;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();
    auto mtx = this->template gen_mtx<Mtx64>(123, 234, 0);
    auto dmtx = gko::clone(this->exec, mtx);

    auto [trans, reuse] = mtx->transpose_reuse();
    auto [dtrans, dreuse] = dmtx->transpose_reuse();

    GKO_ASSERT_MTX_NEAR(dtrans, trans, 0);
    ASSERT_TRUE(dtrans->is_sorted_by_column_index());
    GKO_ASSERT_MTX_EQ_SPARSITY(dreuse.value_permutation,
                               reuse.value_permutation);
}


TYPED_TEST(Csr, TransposeReuse64UpdateIsEquivalentToRef)
{
    using value_type = typename TestFixture::value_type;
    SKIP_IF_SINGLE_MODE;
    using Mtx64 = gko::matrix::Csr<value_type, gko::int64>;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();
    auto mtx = this->template gen_mtx<Mtx64>(123, 234, 0);
    auto dmtx = gko::clone(this->exec, mtx);
    auto [trans, reuse] = mtx->transpose_reuse();
    auto [dtrans, dreuse] = dmtx->transpose_reuse();
    // test that the value permutation works: modify input values
    mtx->create_value_view()->scale(this->alpha);
    dmtx->create_value_view()->scale(this->dalpha);

    reuse.update_values(mtx, trans);
    dreuse.update_values(dmtx, dtrans);

    GKO_ASSERT_MTX_NEAR(gko::as<Mtx64>(mtx->transpose()), trans, 0);
    GKO_ASSERT_MTX_NEAR(gko::as<Mtx64>(dmtx->transpose()), dtrans, 0);
}


TYPED_TEST(Csr, ConjugateTransposeIsEquivalentToRef)
{
    using ComplexMtx = typename TestFixture::ComplexMtx;
    this->template set_up_apply_complex_data<
        gko::matrix::csr::spmv_strategy::classical>();

    auto trans = gko::as<ComplexMtx>(this->complex_mtx->conj_transpose());
    auto dtrans = gko::as<ComplexMtx>(this->dcomplex_mtx->conj_transpose());

    GKO_ASSERT_MTX_NEAR(dtrans, trans, 0.0);
    ASSERT_TRUE(dtrans->is_sorted_by_column_index());
}


TYPED_TEST(Csr, ConjugateTranspose64IsEquivalentToRef)
{
    using value_type = typename TestFixture::value_type;
    using Mtx64 = gko::matrix::Csr<value_type, gko::int64>;
    auto mtx = this->template gen_mtx<Mtx64>(123, 234, 0);
    auto dmtx = gko::clone(this->exec, mtx);

    auto trans = gko::as<Mtx64>(mtx->transpose());
    auto dtrans = gko::as<Mtx64>(dmtx->transpose());

    GKO_ASSERT_MTX_NEAR(dtrans, trans, 0.0);
    ASSERT_TRUE(dtrans->is_sorted_by_column_index());
}


TYPED_TEST(Csr, ConvertToDenseIsEquivalentToRef)
{
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();
    auto dense_mtx = gko::matrix::Dense<value_type>::create(this->ref);
    auto ddense_mtx = gko::matrix::Dense<value_type>::create(this->exec);

    this->mtx->convert_to(dense_mtx);
    this->dmtx->convert_to(ddense_mtx);

    GKO_ASSERT_MTX_NEAR(dense_mtx, ddense_mtx, 0);
}


TYPED_TEST(Csr, MoveToDenseIsEquivalentToRef)
{
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();
    auto dense_mtx = gko::matrix::Dense<value_type>::create(this->ref);
    auto ddense_mtx = gko::matrix::Dense<value_type>::create(this->exec);

    this->mtx->move_to(dense_mtx);
    this->dmtx->move_to(ddense_mtx);

    GKO_ASSERT_MTX_NEAR(dense_mtx, ddense_mtx, 0);
}


TYPED_TEST(Csr, ConvertToOtherIndexTypesIsEquivalentToRef)
{
    using value_type = typename TestFixture::value_type;
    using Csr32 = gko::matrix::Csr<value_type, gko::int32>;
    using Csr32Int64RowPtrs =
        gko::matrix::Csr<value_type, gko::int32, gko::int64>;
    using Csr64 = gko::matrix::Csr<value_type, gko::int64>;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::load_balance>();
    auto res32 = Csr32::create(this->ref);
    auto dres32 = Csr32::create(this->exec);
    auto res32_int64_row_ptrs = Csr32Int64RowPtrs::create(this->ref);
    auto dres32_int64_row_ptrs = Csr32Int64RowPtrs::create(this->exec);
    auto res64 = Csr64::create(this->ref);
    auto dres64 = Csr64::create(this->exec);

    this->mtx->convert_to(res32);
    this->dmtx->convert_to(dres32);
    this->mtx->convert_to(res32_int64_row_ptrs);
    this->dmtx->convert_to(dres32_int64_row_ptrs);
    this->mtx->convert_to(res64);
    this->dmtx->convert_to(dres64);

    GKO_ASSERT_MTX_NEAR(dres32, res32, 0);
    GKO_ASSERT_MTX_NEAR(dres32_int64_row_ptrs, res32_int64_row_ptrs, 0);
    GKO_ASSERT_MTX_NEAR(dres64, res64, 0);
    GKO_ASSERT_ARRAY_EQ(
        gko::make_const_array_view(this->exec, dres32->get_num_srow_elements(),
                                   dres32->get_const_srow())
            .copy_to_array(),
        gko::make_const_array_view(this->exec,
                                   this->dmtx->get_num_srow_elements(),
                                   this->dmtx->get_const_srow())
            .copy_to_array());
}


TYPED_TEST(Csr, ConvertToEllIsEquivalentToRef)
{
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();
    auto ell_mtx = gko::matrix::Ell<value_type>::create(this->ref);
    auto dell_mtx = gko::matrix::Ell<value_type>::create(this->exec);

    this->mtx->convert_to(ell_mtx);
    this->dmtx->convert_to(dell_mtx);

    GKO_ASSERT_MTX_NEAR(ell_mtx, dell_mtx, 0);
}


TYPED_TEST(Csr, MoveToEllIsEquivalentToRef)
{
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();
    auto ell_mtx = gko::matrix::Ell<value_type>::create(this->ref);
    auto dell_mtx = gko::matrix::Ell<value_type>::create(this->exec);

    this->mtx->move_to(ell_mtx);
    this->dmtx->move_to(dell_mtx);

    GKO_ASSERT_MTX_NEAR(ell_mtx, dell_mtx, 0);
}


TYPED_TEST(Csr, ConvertToSparsityCsrIsEquivalentToRef)
{
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();
    auto sparsity_mtx = gko::matrix::SparsityCsr<value_type>::create(this->ref);
    auto d_sparsity_mtx =
        gko::matrix::SparsityCsr<value_type>::create(this->exec);

    this->mtx->convert_to(sparsity_mtx);
    this->dmtx->convert_to(d_sparsity_mtx);

    GKO_ASSERT_MTX_NEAR(sparsity_mtx, d_sparsity_mtx, 0);
}


TYPED_TEST(Csr, MoveToSparsityCsrIsEquivalentToRef)
{
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();
    auto sparsity_mtx = gko::matrix::SparsityCsr<value_type>::create(this->ref);
    auto d_sparsity_mtx =
        gko::matrix::SparsityCsr<value_type>::create(this->exec);

    this->mtx->move_to(sparsity_mtx);
    this->dmtx->move_to(d_sparsity_mtx);

    GKO_ASSERT_MTX_NEAR(sparsity_mtx, d_sparsity_mtx, 0);
}


TYPED_TEST(Csr, ConvertToCooIsEquivalentToRef)
{
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();
    auto coo_mtx = gko::matrix::Coo<value_type>::create(this->ref);
    auto dcoo_mtx = gko::matrix::Coo<value_type>::create(this->exec);

    this->mtx->convert_to(coo_mtx);
    this->dmtx->convert_to(dcoo_mtx);

    GKO_ASSERT_MTX_NEAR(coo_mtx, dcoo_mtx, 0);
}


TYPED_TEST(Csr, MoveToCooIsEquivalentToRef)
{
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();
    auto coo_mtx = gko::matrix::Coo<value_type>::create(this->ref);
    auto dcoo_mtx = gko::matrix::Coo<value_type>::create(this->exec);

    this->mtx->move_to(coo_mtx);
    this->dmtx->move_to(dcoo_mtx);

    GKO_ASSERT_MTX_NEAR(coo_mtx, dcoo_mtx, 0);
}


TYPED_TEST(Csr, ConvertToSellpIsEquivalentToRef)
{
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();
    auto sellp_mtx = gko::matrix::Sellp<value_type>::create(this->ref);
    auto dsellp_mtx = gko::matrix::Sellp<value_type>::create(this->exec);

    this->mtx->convert_to(sellp_mtx);
    this->dmtx->convert_to(dsellp_mtx);

    GKO_ASSERT_MTX_NEAR(sellp_mtx, dsellp_mtx, 0);
}


TYPED_TEST(Csr, MoveToSellpIsEquivalentToRef)
{
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();
    auto sellp_mtx = gko::matrix::Sellp<value_type>::create(this->ref);
    auto dsellp_mtx = gko::matrix::Sellp<value_type>::create(this->exec);

    this->mtx->move_to(sellp_mtx);
    this->dmtx->move_to(dsellp_mtx);

    GKO_ASSERT_MTX_NEAR(sellp_mtx, dsellp_mtx, 0);
}


TYPED_TEST(Csr, ConvertsEmptyToSellp)
{
    using Mtx = typename TestFixture::Mtx;
    using value_type = typename TestFixture::value_type;
    auto dempty_mtx = Mtx::create(this->exec);
    auto dsellp_mtx = gko::matrix::Sellp<value_type>::create(this->exec);

    dempty_mtx->convert_to(dsellp_mtx);

    ASSERT_EQ(this->exec->copy_val_to_host(dsellp_mtx->get_const_slice_sets()),
              0);
    ASSERT_FALSE(dsellp_mtx->get_size());
}


TYPED_TEST(Csr, ConvertToHybridIsEquivalentToRef)
{
    using value_type = typename TestFixture::value_type;
    using Hybrid_type = gko::matrix::Hybrid<value_type>;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();
    auto hybrid_mtx = Hybrid_type::create(
        this->ref, std::make_shared<typename Hybrid_type::column_limit>(2));
    auto dhybrid_mtx = Hybrid_type::create(
        this->exec, std::make_shared<typename Hybrid_type::column_limit>(2));

    this->mtx->convert_to(hybrid_mtx);
    this->dmtx->convert_to(dhybrid_mtx);

    GKO_ASSERT_MTX_NEAR(hybrid_mtx, dhybrid_mtx, 0);
}


TYPED_TEST(Csr, MoveToHybridIsEquivalentToRef)
{
    using value_type = typename TestFixture::value_type;
    using Hybrid_type = gko::matrix::Hybrid<value_type>;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();
    auto hybrid_mtx = Hybrid_type::create(
        this->ref, std::make_shared<typename Hybrid_type::column_limit>(2));
    auto dhybrid_mtx = Hybrid_type::create(
        this->exec, std::make_shared<typename Hybrid_type::column_limit>(2));

    this->mtx->move_to(hybrid_mtx);
    this->dmtx->move_to(dhybrid_mtx);

    GKO_ASSERT_MTX_NEAR(hybrid_mtx, dhybrid_mtx, 0);
}


TYPED_TEST(Csr, IsGenericPermutable)
{
    using gko::matrix::permute_mode;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();

    for (auto mode :
         {permute_mode::none, permute_mode::rows, permute_mode::columns,
          permute_mode::symmetric, permute_mode::inverse_rows,
          permute_mode::inverse_columns, permute_mode::inverse_symmetric}) {
        SCOPED_TRACE(mode);
        auto permuted = this->square_mtx->permute(this->rpermutation, mode);
        auto dpermuted = this->dsquare_mtx->permute(this->rpermutation, mode);

        GKO_ASSERT_MTX_NEAR(permuted, dpermuted, 0);
        GKO_ASSERT_MTX_EQ_SPARSITY(permuted, dpermuted);
        ASSERT_TRUE(dpermuted->is_sorted_by_column_index());
    }
}


TYPED_TEST(Csr, IsGenericReusePermutable)
{
    using gko::matrix::permute_mode;
    SKIP_IF_REUSE_NOT_IMPLEMENTED;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();

    for (auto mode :
         {permute_mode::none, permute_mode::rows, permute_mode::columns,
          permute_mode::symmetric, permute_mode::inverse_rows,
          permute_mode::inverse_columns, permute_mode::inverse_symmetric}) {
        SCOPED_TRACE(mode);
        auto [permuted, reuse] =
            this->square_mtx->permute_reuse(this->rpermutation, mode);
        auto [dpermuted, dreuse] =
            this->dsquare_mtx->permute_reuse(this->rpermutation, mode);

        GKO_ASSERT_MTX_NEAR(permuted, dpermuted, 0);
        GKO_ASSERT_MTX_EQ_SPARSITY(permuted, dpermuted);
        ASSERT_TRUE(dpermuted->is_sorted_by_column_index());
        GKO_ASSERT_MTX_EQ_SPARSITY(reuse.value_permutation,
                                   dreuse.value_permutation);
    }
}


TYPED_TEST(Csr, IsGenericReusePermuteUpdatable)
{
    using gko::matrix::permute_mode;
    SKIP_IF_REUSE_NOT_IMPLEMENTED;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();

    for (auto mode :
         {permute_mode::none, permute_mode::rows, permute_mode::columns,
          permute_mode::symmetric, permute_mode::inverse_rows,
          permute_mode::inverse_columns, permute_mode::inverse_symmetric}) {
        SCOPED_TRACE(mode);
        auto [permuted, reuse] =
            this->square_mtx->permute_reuse(this->rpermutation, mode);
        auto [dpermuted, dreuse] =
            this->dsquare_mtx->permute_reuse(this->rpermutation, mode);
        // test that the value permutation works: modify input values
        this->square_mtx->create_value_view()->scale(this->alpha);
        this->dsquare_mtx->create_value_view()->scale(this->dalpha);

        reuse.update_values(this->square_mtx, permuted);
        dreuse.update_values(this->dsquare_mtx, dpermuted);

        GKO_ASSERT_MTX_NEAR(this->square_mtx->permute(this->rpermutation, mode),
                            permuted, 0);
        GKO_ASSERT_MTX_NEAR(
            this->dsquare_mtx->permute(this->rpermutation, mode), dpermuted, 0);
    }
}


TYPED_TEST(Csr, IsColPermutableHypersparse)
{
    using Mtx = typename TestFixture::Mtx;
    using Perm = typename TestFixture::Perm;
    using index_type = typename TestFixture::index_type;
    using gko::matrix::permute_mode;
    auto hypersparse_mtx = gko::initialize<Mtx>(
        {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 0.0, 2.0}}, this->ref);
    auto dhypersparse_mtx = hypersparse_mtx->clone();
    auto perm3 =
        Perm::create(this->ref, gko::array<index_type>{this->ref, {1, 2, 0}});

    for (auto mode : {permute_mode::columns, permute_mode::inverse_columns}) {
        SCOPED_TRACE(mode);
        auto permuted = hypersparse_mtx->permute(perm3, mode);
        auto dpermuted = dhypersparse_mtx->permute(perm3, mode);

        GKO_ASSERT_MTX_NEAR(permuted, dpermuted, 0);
        GKO_ASSERT_MTX_EQ_SPARSITY(permuted, dpermuted);
        ASSERT_TRUE(dpermuted->is_sorted_by_column_index());
    }
}


TYPED_TEST(Csr, IsGenericPermutableRectangular)
{
    using gko::matrix::permute_mode;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();

    for (auto mode :
         {permute_mode::rows, permute_mode::columns, permute_mode::inverse_rows,
          permute_mode::inverse_columns}) {
        SCOPED_TRACE(mode);
        auto perm = (mode & permute_mode::rows) == permute_mode::rows
                        ? this->rpermutation.get()
                        : this->cpermutation.get();

        auto permuted = this->mtx->permute(perm, mode);
        auto dpermuted = this->dmtx->permute(perm, mode);

        GKO_ASSERT_MTX_NEAR(permuted, dpermuted, 0);
        GKO_ASSERT_MTX_EQ_SPARSITY(permuted, dpermuted);
        ASSERT_TRUE(dpermuted->is_sorted_by_column_index());
    }
}


TYPED_TEST(Csr, IsNonsymmPermutable)
{
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();

    for (auto invert : {false, true}) {
        SCOPED_TRACE(invert);
        auto permuted =
            this->mtx->permute(this->rpermutation, this->cpermutation, invert);
        auto dpermuted =
            this->dmtx->permute(this->rpermutation, this->cpermutation, invert);

        GKO_ASSERT_MTX_NEAR(permuted, dpermuted, 0);
        GKO_ASSERT_MTX_EQ_SPARSITY(permuted, dpermuted);
        ASSERT_TRUE(dpermuted->is_sorted_by_column_index());
    }
}


TYPED_TEST(Csr, IsNonsymmReusePermutable)
{
    using gko::matrix::permute_mode;
    SKIP_IF_REUSE_NOT_IMPLEMENTED;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();

    for (auto invert : {false, true}) {
        SCOPED_TRACE(invert);
        auto [permuted, reuse] = this->mtx->permute_reuse(
            this->rpermutation, this->cpermutation, invert);
        auto [dpermuted, dreuse] = this->dmtx->permute_reuse(
            this->rpermutation, this->cpermutation, invert);

        GKO_ASSERT_MTX_NEAR(permuted, dpermuted, 0);
        GKO_ASSERT_MTX_EQ_SPARSITY(permuted, dpermuted);
        ASSERT_TRUE(dpermuted->is_sorted_by_column_index());
        GKO_ASSERT_MTX_EQ_SPARSITY(reuse.value_permutation,
                                   dreuse.value_permutation);
    }
}


TYPED_TEST(Csr, IsNonsymmReusePermuteUpdatable)
{
    using gko::matrix::permute_mode;
    SKIP_IF_REUSE_NOT_IMPLEMENTED;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();

    for (auto invert : {false, true}) {
        SCOPED_TRACE(invert);
        auto [permuted, reuse] = this->mtx->permute_reuse(
            this->rpermutation, this->cpermutation, invert);
        auto [dpermuted, dreuse] = this->dmtx->permute_reuse(
            this->rpermutation, this->cpermutation, invert);
        // test that the value permutation works: modify input values
        this->mtx->create_value_view()->scale(this->alpha);
        this->dmtx->create_value_view()->scale(this->dalpha);

        reuse.update_values(this->mtx, permuted);
        dreuse.update_values(this->dmtx, dpermuted);

        GKO_ASSERT_MTX_NEAR(
            this->mtx->permute(this->rpermutation, this->cpermutation, invert),
            permuted, 0);
        GKO_ASSERT_MTX_NEAR(
            this->dmtx->permute(this->rpermutation, this->cpermutation, invert),
            dpermuted, 0);
    }
}


TYPED_TEST(Csr, IsGenericScalePermutable)
{
    using value_type = typename TestFixture::value_type;
    using gko::matrix::permute_mode;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();

    for (auto mode :
         {permute_mode::none, permute_mode::rows, permute_mode::columns,
          permute_mode::symmetric, permute_mode::inverse_rows,
          permute_mode::inverse_columns, permute_mode::inverse_symmetric}) {
        SCOPED_TRACE(mode);
        auto permuted =
            this->square_mtx->scale_permute(this->srpermutation, mode);
        auto dpermuted =
            this->dsquare_mtx->scale_permute(this->srpermutation, mode);

        GKO_EXPECT_MTX_NEAR(permuted, dpermuted, r<value_type>::value);
        GKO_EXPECT_MTX_EQ_SPARSITY(permuted, dpermuted);
        EXPECT_TRUE(dpermuted->is_sorted_by_column_index());
    }
}


TYPED_TEST(Csr, IsColScalePermutableHypersparse)
{
    using Mtx = typename TestFixture::Mtx;
    using ScaledPerm = typename TestFixture::ScaledPerm;
    using value_type = typename TestFixture::value_type;
    using index_type = typename TestFixture::index_type;
    using gko::matrix::permute_mode;
    auto hypersparse_mtx = gko::initialize<Mtx>(
        {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 0.0, 2.0}}, this->ref);
    auto dhypersparse_mtx = hypersparse_mtx->clone();
    auto perm3 = ScaledPerm::create(
        this->ref, gko::array<value_type>{this->ref, {1.0, 2.0, 4.0}},
        gko::array<index_type>{this->ref, {1, 2, 0}});

    for (auto mode : {permute_mode::columns, permute_mode::inverse_columns}) {
        SCOPED_TRACE(mode);
        auto permuted = hypersparse_mtx->scale_permute(perm3, mode);
        auto dpermuted = dhypersparse_mtx->scale_permute(perm3, mode);

        GKO_ASSERT_MTX_NEAR(permuted, dpermuted, r<value_type>::value);
        GKO_ASSERT_MTX_EQ_SPARSITY(permuted, dpermuted);
        ASSERT_TRUE(dpermuted->is_sorted_by_column_index());
    }
}


TYPED_TEST(Csr, IsGenericScalePermutableRectangular)
{
    using value_type = typename TestFixture::value_type;
    using gko::matrix::permute_mode;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();

    for (auto mode :
         {permute_mode::rows, permute_mode::columns, permute_mode::inverse_rows,
          permute_mode::inverse_columns}) {
        SCOPED_TRACE(mode);
        auto perm = (mode & permute_mode::rows) == permute_mode::rows
                        ? this->srpermutation.get()
                        : this->scpermutation.get();

        auto permuted = this->mtx->scale_permute(perm, mode);
        auto dpermuted = this->dmtx->scale_permute(perm, mode);

        GKO_ASSERT_MTX_NEAR(permuted, dpermuted, r<value_type>::value);
        GKO_ASSERT_MTX_EQ_SPARSITY(permuted, dpermuted);
        ASSERT_TRUE(dpermuted->is_sorted_by_column_index());
    }
}


TYPED_TEST(Csr, IsNonsymmScalePermutable)
{
    using value_type = typename TestFixture::value_type;
    using gko::matrix::permute_mode;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();

    for (auto invert : {false, true}) {
        SCOPED_TRACE(invert);
        auto permuted = this->mtx->scale_permute(this->srpermutation,
                                                 this->scpermutation, invert);
        auto dpermuted = this->dmtx->scale_permute(this->srpermutation,
                                                   this->scpermutation, invert);

        GKO_EXPECT_MTX_NEAR(permuted, dpermuted, r<value_type>::value);
        GKO_EXPECT_MTX_EQ_SPARSITY(permuted, dpermuted);
        EXPECT_TRUE(dpermuted->is_sorted_by_column_index());
    }
}


TYPED_TEST(Csr, IsPermutable)
{
    using Mtx = typename TestFixture::Mtx;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();

    auto permuted =
        gko::as<Mtx>(this->square_mtx->permute(this->rpermute_idxs.get()));
    auto dpermuted =
        gko::as<Mtx>(this->dsquare_mtx->permute(this->rpermute_idxs.get()));

    ASSERT_TRUE(dpermuted->is_sorted_by_column_index());
    GKO_ASSERT_MTX_EQ_SPARSITY(permuted, dpermuted);
    GKO_ASSERT_MTX_NEAR(permuted, dpermuted, 0);
}


TYPED_TEST(Csr, IsInversePermutable)
{
    using Mtx = typename TestFixture::Mtx;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();

    auto permuted = gko::as<Mtx>(
        this->square_mtx->inverse_permute(this->rpermute_idxs.get()));
    auto dpermuted = gko::as<Mtx>(
        this->dsquare_mtx->inverse_permute(this->rpermute_idxs.get()));

    ASSERT_TRUE(dpermuted->is_sorted_by_column_index());
    GKO_ASSERT_MTX_EQ_SPARSITY(permuted, dpermuted);
    GKO_ASSERT_MTX_NEAR(permuted, dpermuted, 0);
}


TYPED_TEST(Csr, IsRowPermutable)
{
    using Mtx = typename TestFixture::Mtx;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();

    auto r_permute =
        gko::as<Mtx>(this->mtx->row_permute(this->rpermute_idxs.get()));
    auto dr_permute =
        gko::as<Mtx>(this->dmtx->row_permute(this->rpermute_idxs.get()));

    ASSERT_TRUE(dr_permute->is_sorted_by_column_index());
    GKO_ASSERT_MTX_EQ_SPARSITY(r_permute, dr_permute);
    GKO_ASSERT_MTX_NEAR(r_permute, dr_permute, 0);
}


TYPED_TEST(Csr, IsColPermutable)
{
    using Mtx = typename TestFixture::Mtx;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();

    auto c_permute =
        gko::as<Mtx>(this->mtx->column_permute(this->cpermute_idxs.get()));
    auto dc_permute =
        gko::as<Mtx>(this->dmtx->column_permute(this->cpermute_idxs.get()));

    ASSERT_TRUE(dc_permute->is_sorted_by_column_index());
    GKO_ASSERT_MTX_EQ_SPARSITY(c_permute, dc_permute);
    GKO_ASSERT_MTX_NEAR(c_permute, dc_permute, 0);
}


TYPED_TEST(Csr, IsInverseRowPermutable)
{
    using Mtx = typename TestFixture::Mtx;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();

    auto inverse_r_permute =
        gko::as<Mtx>(this->mtx->inverse_row_permute(this->rpermute_idxs.get()));
    auto d_inverse_r_permute = gko::as<Mtx>(
        this->dmtx->inverse_row_permute(this->rpermute_idxs.get()));

    ASSERT_TRUE(d_inverse_r_permute->is_sorted_by_column_index());
    GKO_ASSERT_MTX_EQ_SPARSITY(inverse_r_permute, d_inverse_r_permute);
    GKO_ASSERT_MTX_NEAR(inverse_r_permute, d_inverse_r_permute, 0);
}


TYPED_TEST(Csr, IsInverseColPermutable)
{
    using Mtx = typename TestFixture::Mtx;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();

    auto inverse_c_permute = gko::as<Mtx>(
        this->mtx->inverse_column_permute(this->cpermute_idxs.get()));
    auto d_inverse_c_permute = gko::as<Mtx>(
        this->dmtx->inverse_column_permute(this->cpermute_idxs.get()));

    ASSERT_TRUE(d_inverse_c_permute->is_sorted_by_column_index());
    GKO_ASSERT_MTX_EQ_SPARSITY(inverse_c_permute, d_inverse_c_permute);
    GKO_ASSERT_MTX_NEAR(inverse_c_permute, d_inverse_c_permute, 0);
}


TYPED_TEST(Csr, RecognizeSortedMatrixIsEquivalentToRef)
{
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();
    bool is_sorted_exec{};
    bool is_sorted_ref{};

    is_sorted_ref = this->mtx->is_sorted_by_column_index();
    is_sorted_exec = this->dmtx->is_sorted_by_column_index();

    ASSERT_EQ(is_sorted_ref, is_sorted_exec);
}


TYPED_TEST(Csr, RecognizeUnsortedMatrixIsEquivalentToRef)
{
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();
    this->unsort_mtx();
    bool is_sorted_exec{};
    bool is_sorted_ref{};

    is_sorted_ref = this->mtx->is_sorted_by_column_index();
    is_sorted_exec = this->dmtx->is_sorted_by_column_index();

    ASSERT_EQ(is_sorted_ref, is_sorted_exec);
}


TYPED_TEST(Csr, SortSortedMatrixIsEquivalentToRef)
{
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();
    ASSERT_TRUE(this->dmtx->is_sorted_by_column_index());

    this->mtx->sort_by_column_index();
    this->dmtx->sort_by_column_index();

    ASSERT_TRUE(this->dmtx->is_sorted_by_column_index());
    // Values must be unchanged, therefore, tolerance is `0`
    GKO_ASSERT_MTX_NEAR(this->mtx, this->dmtx, 0);
}


TYPED_TEST(Csr, SortSortedMatrixIsEquivalentToRef64)
{
    using value_type = typename TestFixture::value_type;
    using Mtx64 = gko::matrix::Csr<value_type, gko::int64>;
    auto mtx = this->template gen_mtx<Mtx64>(123, 234, 0);
    auto dmtx = gko::clone(this->exec, mtx);
    ASSERT_TRUE(dmtx->is_sorted_by_column_index());

    mtx->sort_by_column_index();
    dmtx->sort_by_column_index();

    ASSERT_TRUE(dmtx->is_sorted_by_column_index());
    // Values must be unchanged, therefore, tolerance is `0`
    GKO_ASSERT_MTX_NEAR(mtx, dmtx, 0);
}


TYPED_TEST(Csr, SortUnsortedMatrixIsEquivalentToRef)
{
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();
    this->unsort_mtx();
    ASSERT_FALSE(this->dmtx->is_sorted_by_column_index());

    this->mtx->sort_by_column_index();
    this->dmtx->sort_by_column_index();

    ASSERT_TRUE(this->dmtx->is_sorted_by_column_index());
    // Values must be unchanged, therefore, tolerance is `0`
    GKO_ASSERT_MTX_NEAR(this->mtx, this->dmtx, 0);
}


TYPED_TEST(Csr, SortUnsortedMatrixIsEquivalentToRef64)
{
    using value_type = typename TestFixture::value_type;
    using Mtx64 = gko::matrix::Csr<value_type, gko::int64>;
    auto mtx = this->template gen_mtx<Mtx64>(123, 234, 0);
    gko::test::unsort_matrix(mtx, this->rand_engine);
    auto dmtx = gko::clone(this->exec, mtx);
    ASSERT_FALSE(dmtx->is_sorted_by_column_index());

    mtx->sort_by_column_index();
    dmtx->sort_by_column_index();

    ASSERT_TRUE(dmtx->is_sorted_by_column_index());
    // Values must be unchanged, therefore, tolerance is `0`
    GKO_ASSERT_MTX_NEAR(mtx, dmtx, 0);
}


TYPED_TEST(Csr, SortEmptyMatrixIsEquivalentToRef)
{
    using Mtx = typename TestFixture::Mtx;
    auto mtx = this->template gen_mtx<Mtx>(123, 234, 0, 0);
    auto dmtx = gko::clone(this->exec, mtx);

    mtx->sort_by_column_index();
    dmtx->sort_by_column_index();

    ASSERT_EQ(dmtx->get_num_stored_elements(), gko::size_type{});
    ASSERT_TRUE(dmtx->is_sorted_by_column_index());
    GKO_ASSERT_MTX_NEAR(mtx, dmtx, 0);
}


TYPED_TEST(Csr, SortZeroSizeMatrixIsEquivalentToRef)
{
    using Mtx = typename TestFixture::Mtx;
    auto mtx = Mtx::create(this->ref);
    auto dmtx = Mtx::create(this->exec);

    mtx->sort_by_column_index();
    dmtx->sort_by_column_index();

    ASSERT_EQ(dmtx->get_size(), mtx->get_size());
    ASSERT_TRUE(dmtx->is_sorted_by_column_index());
}


TYPED_TEST(Csr, SortSortedComplexMatrixIsEquivalentToRef)
{
    using value_type = typename TestFixture::value_type;
    using MtxComplex = gko::matrix::Csr<std::complex<value_type>, gko::int32>;
    auto mtx = this->template gen_mtx<MtxComplex>(123, 234, 0);
    auto dmtx = gko::clone(this->exec, mtx);
    ASSERT_TRUE(dmtx->is_sorted_by_column_index());

    mtx->sort_by_column_index();
    dmtx->sort_by_column_index();

    ASSERT_TRUE(dmtx->is_sorted_by_column_index());
    // Values must be unchanged, therefore, tolerance is `0`
    GKO_ASSERT_MTX_NEAR(mtx, dmtx, 0);
}


TYPED_TEST(Csr, SortSortedComplexMatrixIsEquivalentToRef64)
{
    using value_type = typename TestFixture::value_type;
    using MtxComplex64 = gko::matrix::Csr<std::complex<value_type>, gko::int64>;
    auto mtx = this->template gen_mtx<MtxComplex64>(123, 234, 0);
    auto dmtx = gko::clone(this->exec, mtx);
    ASSERT_TRUE(dmtx->is_sorted_by_column_index());

    mtx->sort_by_column_index();
    dmtx->sort_by_column_index();

    ASSERT_TRUE(dmtx->is_sorted_by_column_index());
    // Values must be unchanged, therefore, tolerance is `0`
    GKO_ASSERT_MTX_NEAR(mtx, dmtx, 0);
}


TYPED_TEST(Csr, SortUnsortedComplexMatrixIsEquivalentToRef)
{
    using value_type = typename TestFixture::value_type;
    using MtxComplex = gko::matrix::Csr<std::complex<value_type>, gko::int32>;
    auto mtx = this->template gen_mtx<MtxComplex>(123, 234, 0);
    gko::test::unsort_matrix(mtx, this->rand_engine);
    auto dmtx = gko::clone(this->exec, mtx);
    ASSERT_FALSE(dmtx->is_sorted_by_column_index());

    mtx->sort_by_column_index();
    dmtx->sort_by_column_index();

    ASSERT_TRUE(dmtx->is_sorted_by_column_index());
    // Values must be unchanged, therefore, tolerance is `0`
    GKO_ASSERT_MTX_NEAR(mtx, dmtx, 0);
}


TYPED_TEST(Csr, SortUnsortedComplexMatrixIsEquivalentToRef64)
{
    using value_type = typename TestFixture::value_type;
    using MtxComplex64 = gko::matrix::Csr<std::complex<value_type>, gko::int64>;
    auto mtx = this->template gen_mtx<MtxComplex64>(123, 234, 0);
    gko::test::unsort_matrix(mtx, this->rand_engine);
    auto dmtx = gko::clone(this->exec, mtx);
    ASSERT_FALSE(dmtx->is_sorted_by_column_index());

    mtx->sort_by_column_index();
    dmtx->sort_by_column_index();

    ASSERT_TRUE(dmtx->is_sorted_by_column_index());
    // Values must be unchanged, therefore, tolerance is `0`
    GKO_ASSERT_MTX_NEAR(mtx, dmtx, 0);
}


TYPED_TEST(Csr, ExtractDiagonalIsEquivalentToRef)
{
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();

    auto diag = this->mtx->extract_diagonal();
    auto ddiag = this->dmtx->extract_diagonal();

    GKO_ASSERT_MTX_NEAR(diag, ddiag, 0);
}


TYPED_TEST(Csr, InplaceAbsoluteMatrixIsEquivalentToRef)
{
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();

    this->mtx->compute_absolute_inplace();
    this->dmtx->compute_absolute_inplace();

    GKO_ASSERT_MTX_NEAR(this->mtx, this->dmtx, r<value_type>::value);
}


TYPED_TEST(Csr, OutplaceAbsoluteMatrixIsEquivalentToRef)
{
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();

    auto abs_mtx = this->mtx->compute_absolute();
    auto dabs_mtx = this->dmtx->compute_absolute();

    GKO_ASSERT_MTX_NEAR(abs_mtx, dabs_mtx, r<value_type>::value);
}


TYPED_TEST(Csr, InplaceAbsoluteComplexMatrixIsEquivalentToRef)
{
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_complex_data<
        gko::matrix::csr::spmv_strategy::classical>();

    this->complex_mtx->compute_absolute_inplace();
    this->dcomplex_mtx->compute_absolute_inplace();

    GKO_ASSERT_MTX_NEAR(this->complex_mtx, this->dcomplex_mtx,
                        r<value_type>::value);
}


TYPED_TEST(Csr, OutplaceAbsoluteComplexMatrixIsEquivalentToRef)
{
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_complex_data<
        gko::matrix::csr::spmv_strategy::classical>();

    auto abs_mtx = this->complex_mtx->compute_absolute();
    auto dabs_mtx = this->dcomplex_mtx->compute_absolute();

    GKO_ASSERT_MTX_NEAR(abs_mtx, dabs_mtx, r<value_type>::value);
}


TYPED_TEST(Csr, CalculateNnzPerRowInSpanIsEquivalentToRef)
{
    using value_type = typename TestFixture::value_type;
    using index_type = typename TestFixture::index_type;
    using row_ptr_type = typename TestFixture::row_ptr_type;
    using Mtx = typename TestFixture::Mtx;
    this->set_up_mat_data();
    gko::span rspan{7, 51};
    gko::span cspan{22, 88};
    auto size = this->mtx2->get_size();
    auto row_nnz = gko::array<row_ptr_type>(this->ref, rspan.length() + 1);
    auto drow_nnz = gko::array<row_ptr_type>(this->exec, row_nnz);

    gko::kernels::reference::csr::calculate_nonzeros_per_row_in_span(
        this->ref, this->mtx2->get_const_device_view(), rspan, cspan, row_nnz);
    gko::kernels::GKO_DEVICE_NAMESPACE::csr::calculate_nonzeros_per_row_in_span(
        this->exec, this->dmtx2->get_const_device_view(), rspan, cspan,
        drow_nnz);

    GKO_ASSERT_ARRAY_EQ(row_nnz, drow_nnz);
}


TYPED_TEST(Csr, ComputeSubmatrixIsEquivalentToRef)
{
    using Mtx = typename TestFixture::Mtx;
    using value_type = typename TestFixture::value_type;
    using index_type = typename TestFixture::index_type;
    using row_ptr_type = typename TestFixture::row_ptr_type;
    this->set_up_mat_data();
    gko::span rspan{7, 51};
    gko::span cspan{22, 88};
    auto size = this->mtx2->get_size();
    auto row_nnz = gko::array<row_ptr_type>(this->ref, rspan.length() + 1);
    row_nnz.fill(gko::zero<row_ptr_type>());
    gko::kernels::reference::csr::calculate_nonzeros_per_row_in_span(
        this->ref, this->mtx2->get_const_device_view(), rspan, cspan, row_nnz);
    gko::kernels::reference::components::prefix_sum_nonnegative(
        this->ref, row_nnz.get_data(), row_nnz.get_size());
    auto num_nnz = row_nnz.get_data()[rspan.length()];
    auto drow_nnz = gko::array<row_ptr_type>(this->exec, row_nnz);
    auto smat1 =
        Mtx::create(this->ref, gko::dim<2>(rspan.length(), cspan.length()),
                    std::move(gko::array<value_type>(this->ref, num_nnz)),
                    std::move(gko::array<index_type>(this->ref, num_nnz)),
                    std::move(row_nnz));
    auto sdmat1 =
        Mtx::create(this->exec, gko::dim<2>(rspan.length(), cspan.length()),
                    std::move(gko::array<value_type>(this->exec, num_nnz)),
                    std::move(gko::array<index_type>(this->exec, num_nnz)),
                    std::move(drow_nnz));


    gko::kernels::reference::csr::compute_submatrix(
        this->ref, this->mtx2->get_const_device_view(), rspan, cspan,
        smat1->get_device_view());
    gko::kernels::GKO_DEVICE_NAMESPACE::csr::compute_submatrix(
        this->exec, this->dmtx2->get_const_device_view(), rspan, cspan,
        sdmat1->get_device_view());

    GKO_ASSERT_MTX_NEAR(sdmat1, smat1, 0.0);
}


#ifdef GKO_COMPILING_OMP


TYPED_TEST(Csr, CalculateNnzPerRowInIndexSetIsEquivalentToRef)
{
    using value_type = typename TestFixture::value_type;
    using index_type = typename TestFixture::index_type;
    using row_ptr_type = typename TestFixture::row_ptr_type;
    using Mtx = typename TestFixture::Mtx;
    this->set_up_mat_data();
    gko::index_set<index_type> rset{
        this->ref, {42, 7, 8, 9, 10, 22, 25, 26, 34, 35, 36, 51}};
    gko::index_set<index_type> cset{this->ref,
                                    {42, 22, 24, 26, 28, 30, 81, 82, 83, 88}};
    gko::index_set<index_type> drset(this->exec, rset);
    gko::index_set<index_type> dcset(this->exec, cset);
    auto row_nnz = gko::array<row_ptr_type>(this->ref, rset.get_size() + 1);
    row_nnz.fill(gko::zero<row_ptr_type>());
    auto drow_nnz = gko::array<row_ptr_type>(this->exec, row_nnz);

    gko::kernels::reference::csr::calculate_nonzeros_per_row_in_index_set(
        this->ref, this->mtx2->get_const_device_view(), rset, cset,
        row_nnz.get_data());
    gko::kernels::GKO_DEVICE_NAMESPACE::csr::
        calculate_nonzeros_per_row_in_index_set(
            this->exec, this->dmtx2->get_const_device_view(), drset, dcset,
            drow_nnz.get_data());

    GKO_ASSERT_ARRAY_EQ(row_nnz, drow_nnz);
}


TYPED_TEST(Csr, ComputeSubmatrixFromIndexSetIsEquivalentToRef)
{
    using Mtx = typename TestFixture::Mtx;
    using value_type = typename TestFixture::value_type;
    using index_type = typename TestFixture::index_type;
    using row_ptr_type = typename TestFixture::row_ptr_type;
    this->set_up_mat_data();
    gko::index_set<index_type> rset{
        this->ref, {42, 7, 8, 9, 10, 22, 25, 26, 34, 35, 36, 51}};
    gko::index_set<index_type> cset{this->ref,
                                    {42, 22, 24, 26, 28, 30, 81, 82, 83, 88}};
    gko::index_set<index_type> drset(this->exec, rset);
    gko::index_set<index_type> dcset(this->exec, cset);
    auto row_nnz = gko::array<row_ptr_type>(this->ref, rset.get_size() + 1);
    row_nnz.fill(gko::zero<row_ptr_type>());
    gko::kernels::reference::csr::calculate_nonzeros_per_row_in_index_set(
        this->ref, this->mtx2->get_const_device_view(), rset, cset,
        row_nnz.get_data());
    gko::kernels::reference::components::prefix_sum_nonnegative(
        this->ref, row_nnz.get_data(), row_nnz.get_size());
    auto num_nnz = row_nnz.get_data()[rset.get_size()];
    auto drow_nnz = gko::array<row_ptr_type>(this->exec, row_nnz);
    auto smat1 =
        Mtx::create(this->ref, gko::dim<2>(rset.get_size(), cset.get_size()),
                    std::move(gko::array<value_type>(this->ref, num_nnz)),
                    std::move(gko::array<index_type>(this->ref, num_nnz)),
                    std::move(row_nnz));
    auto sdmat1 =
        Mtx::create(this->exec, gko::dim<2>(rset.get_size(), cset.get_size()),
                    std::move(gko::array<value_type>(this->exec, num_nnz)),
                    std::move(gko::array<index_type>(this->exec, num_nnz)),
                    std::move(drow_nnz));

    gko::kernels::reference::csr::compute_submatrix_from_index_set(
        this->ref, this->mtx2->get_const_device_view(), rset, cset,
        smat1->get_device_view());
    gko::kernels::GKO_DEVICE_NAMESPACE::csr::compute_submatrix_from_index_set(
        this->exec, this->dmtx2->get_const_device_view(), drset, dcset,
        sdmat1->get_device_view());

    GKO_ASSERT_MTX_NEAR(sdmat1, smat1, 0.0);
}


TYPED_TEST(Csr, CreateSubMatrixFromIndexSetIsEquivalentToRef)
{
    using index_type = typename TestFixture::index_type;
    this->set_up_mat_data();

    gko::index_set<index_type> rset{
        this->ref, {42, 7, 8, 9, 10, 22, 25, 26, 34, 35, 36, 51}};
    gko::index_set<index_type> cset{this->ref,
                                    {42, 22, 24, 26, 28, 30, 81, 82, 83, 88}};
    gko::index_set<index_type> drset(this->exec, rset);
    gko::index_set<index_type> dcset(this->exec, cset);
    auto smat1 = this->mtx2->create_submatrix(rset, cset);
    auto sdmat1 = this->dmtx2->create_submatrix(drset, dcset);

    GKO_ASSERT_MTX_NEAR(sdmat1, smat1, 0.0);
}


#endif  // GKO_COMPILING_OMP


TYPED_TEST(Csr, CreateSubMatrixIsEquivalentToRef)
{
    using value_type = typename TestFixture::value_type;
    using index_type = typename TestFixture::index_type;
    using Mtx = typename TestFixture::Mtx;
    this->set_up_mat_data();
    gko::span rspan{47, 81};
    gko::span cspan{2, 31};

    auto smat1 = this->mtx2->create_submatrix(rspan, cspan);
    auto sdmat1 = this->dmtx2->create_submatrix(rspan, cspan);

    GKO_ASSERT_MTX_NEAR(sdmat1, smat1, 0.0);
}


TYPED_TEST(Csr, CanDetectMissingDiagonalEntry)
{
    using Mtx = typename TestFixture::Mtx;
    using T = double;
    using Csr = Mtx;
    auto ref_mtx = this->template gen_mtx<Csr>(103, 104, 10);
    const auto rowptrs = ref_mtx->get_row_ptrs();
    const auto colidxs = ref_mtx->get_col_idxs();
    gko::utils::ensure_all_diagonal_entries(ref_mtx.get());
    // Choose the last row to ensure that kernel assign enough work
    const int testrow = 102;
    gko::utils::remove_diagonal_entry_from_row(ref_mtx.get(), testrow);
    auto mtx = gko::clone(this->exec, ref_mtx);
    bool has_diags = true;

    gko::kernels::GKO_DEVICE_NAMESPACE::csr::check_diagonal_entries_exist(
        this->exec, mtx->get_const_device_view(), has_diags);

    ASSERT_FALSE(has_diags);
}


TYPED_TEST(Csr, CanDetectWhenAllDiagonalEntriesArePresent)
{
    using Mtx = typename TestFixture::Mtx;
    using Csr = Mtx;
    auto ref_mtx = this->template gen_mtx<Csr>(103, 98, 10);
    gko::utils::ensure_all_diagonal_entries(ref_mtx.get());
    auto mtx = gko::clone(this->exec, ref_mtx);
    bool has_diags = true;

    gko::kernels::GKO_DEVICE_NAMESPACE::csr::check_diagonal_entries_exist(
        this->exec, mtx->get_const_device_view(), has_diags);

    ASSERT_TRUE(has_diags);
}


TYPED_TEST(Csr, AddScaledIdentityToNonSquare)
{
    using value_type = typename TestFixture::value_type;
    this->template set_up_apply_data<
        gko::matrix::csr::spmv_strategy::classical>();
    gko::utils::ensure_all_diagonal_entries(this->mtx.get());
    this->dmtx->copy_from(this->mtx);

    this->mtx->add_scaled_identity(this->alpha, this->beta);
    this->dmtx->add_scaled_identity(this->dalpha, this->dbeta);

    GKO_ASSERT_MTX_NEAR(this->mtx, this->dmtx, r<value_type>::value);
}
