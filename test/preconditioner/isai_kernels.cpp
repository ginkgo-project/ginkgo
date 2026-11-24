// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "core/preconditioner/isai_kernels.hpp"

#include <random>

#include <gtest/gtest.h>

#include <ginkgo/core/base/exception.hpp>
#include <ginkgo/core/base/executor.hpp>
#include <ginkgo/core/base/mtx_io.hpp>
#include <ginkgo/core/matrix/csr.hpp>
#include <ginkgo/core/matrix/identity.hpp>
#include <ginkgo/core/matrix/multivector.hpp>
#include <ginkgo/core/preconditioner/isai.hpp>

#include "core/test/utils.hpp"
#include "matrices/config.hpp"
#include "test/utils/common_fixture.hpp"


enum struct matrix_type { lower, upper, general, spd };


class Isai : public CommonTestFixture {
protected:
    using Csr = gko::matrix::Csr<value_type, index_type>;
    using MultiVector = gko::matrix::MultiVector<value_type>;
    using Dense = gko::matrix::Dense<value_type>;
    Isai() : rand_engine(42) {}

    std::unique_ptr<Csr> clone_allocations(const Csr* csr_mtx)
    {
        if (csr_mtx->get_executor() != ref) {
            return {nullptr};
        }
        const auto num_elems = csr_mtx->get_num_stored_elements();
        auto sparsity = csr_mtx->clone();

        // values are now filled with invalid data to catch potential errors
        auto begin_values = sparsity->get_values();
        auto end_values = begin_values + num_elems;
        std::fill(begin_values, end_values, -gko::one<value_type>());
        return sparsity;
    }

    void initialize_data(matrix_type type, gko::size_type n,
                         gko::size_type row_limit)
    {
        const bool for_lower_tm = type == matrix_type::lower;
        auto nz_dist = std::uniform_int_distribution<index_type>(1, row_limit);
        auto val_dist = std::uniform_real_distribution<value_type>(-1., 1.);
        mtx = Csr::create(ref);
        if (type == matrix_type::general) {
            auto dense_mtx = gko::test::generate_random_matrix<Dense>(
                n, n, nz_dist, val_dist, rand_engine, ref, gko::dim<2>{n, n});
            ensure_diagonal(dense_mtx.get());
            mtx->copy_from(dense_mtx);
        } else if (type == matrix_type::spd) {
            auto dense_mtx = gko::test::generate_random_band_matrix<Dense>(
                n, row_limit / 4, row_limit / 4, val_dist, rand_engine, ref,
                gko::dim<2>{n, n});
            auto transp = gko::as<Dense>(dense_mtx->transpose());
            auto spd_mtx = MultiVector::create(ref, gko::dim<2>{n, n});
            dense_mtx->apply(transp->as_const_multivector_view(), spd_mtx);
            spd_mtx->as_const_dense_view()->convert_to(mtx);
        } else {
            mtx = gko::test::generate_random_triangular_matrix<Csr>(
                n, true, for_lower_tm, nz_dist, val_dist, rand_engine, ref,
                gko::dim<2>{n, n});
        }
        inverse = clone_allocations(mtx.get());

        d_mtx = gko::clone(exec, mtx);
        d_inverse = gko::clone(exec, inverse);
    }

    void initialize_tridiag_data(matrix_type type, gko::size_type n)
    {
        auto val_dist = std::uniform_real_distribution<value_type>(0., 1.);
        mtx = Csr::create(ref);
        auto dense_mtx = gko::test::generate_random_band_matrix<Dense>(
            n, 1, 1, val_dist, rand_engine, ref);
        ensure_diagonal(dense_mtx.get());
        mtx->copy_from(dense_mtx);
        inverse = clone_allocations(mtx.get());

        d_mtx = gko::clone(exec, mtx);
        d_inverse = gko::clone(exec, inverse);
    }

    void ensure_diagonal(Dense* mtx)
    {
        for (int i = 0; i < mtx->get_size()[0]; ++i) {
            mtx->at(i, i) = gko::one<Dense::value_type>();
        }
    }

    // the lower triangular pattern of mtx on ref, with invalid values
    template <typename Mtx>
    std::unique_ptr<Mtx> lower_pattern(const Mtx* mtx)
    {
        using value = typename Mtx::value_type;
        using index = typename Mtx::index_type;
        gko::matrix_data<value, index> data;
        mtx->write(data);
        gko::matrix_data<value, index> lower{data.size};
        for (const auto& entry : data.nonzeros) {
            if (entry.column <= entry.row) {
                lower.nonzeros.emplace_back(entry.row, entry.column,
                                            -gko::one<value>());
            }
        }
        auto result = Mtx::create(ref);
        result->read(lower);
        return result;
    }

    // B B^H + b I with B random of bandwidth b: lower rows of length 1..2b+1
    template <typename Value, typename Index = index_type>
    std::unique_ptr<gko::matrix::Csr<Value, Index>> generate_hpd(
        gko::size_type n, gko::size_type b)
    {
        using MtxDense = gko::matrix::Dense<Value>;
        using MtxVector = gko::matrix::MultiVector<Value>;
        auto band = gko::test::generate_random_band_matrix<MtxDense>(
            n, b, b,
            std::uniform_real_distribution<gko::remove_complex<Value>>(-1., 1.),
            rand_engine, ref, gko::dim<2>{n, n});
        auto band_h = gko::as<MtxDense>(band->conj_transpose());
        auto hpd = MtxVector::create(ref, gko::dim<2>{n, n});
        band->apply(band_h->as_const_multivector_view(), hpd);
        for (gko::size_type i = 0; i < n; ++i) {
            hpd->at(i, i) += static_cast<gko::remove_complex<Value>>(b);
        }
        auto result = gko::matrix::Csr<Value, Index>::create(ref);
        hpd->as_const_dense_view()->convert_to(result);
        return result;
    }

    // runs the reference generate_spd_inverse and `device_kernel` on exec
    template <typename Mtx, typename Kernel>
    void assert_spd_inverse_matches_ref(const Mtx* a, Kernel device_kernel,
                                        gko::size_type workspace_bytes)
    {
        assert_spd_inverse_matches_ref(a, lower_pattern(a).get(), device_kernel,
                                       workspace_bytes);
    }

    template <typename Mtx, typename Kernel>
    void assert_spd_inverse_matches_ref(const Mtx* a, const Mtx* pattern,
                                        Kernel device_kernel,
                                        gko::size_type workspace_bytes)
    {
        auto ref_l = gko::clone(ref, pattern);
        auto d_a = gko::clone(exec, a);
        auto d_l = gko::clone(exec, ref_l);

        gko::kernels::reference::isai::generate_spd_inverse(
            ref, a->get_const_device_view(), ref_l->get_device_view(), 0);
        device_kernel(exec, d_a->get_const_device_view(),
                      d_l->get_device_view(), workspace_bytes);

        GKO_ASSERT_MTX_EQ_SPARSITY(d_l, ref_l);
        GKO_ASSERT_MTX_NEAR(d_l, ref_l,
                            1e3 * r<typename Mtx::value_type>::value);
    }

    std::unique_ptr<Csr> indefinite_2x2()
    {
        auto result = Csr::create(ref);
        gko::initialize<Dense>(
            std::initializer_list<std::initializer_list<value_type>>{{1., 2.},
                                                                     {2., 1.}},
            ref)
            ->convert_to(result);
        return result;
    }

    std::default_random_engine rand_engine;

    std::unique_ptr<Csr> mtx;
    std::unique_ptr<Csr> inverse;

    std::unique_ptr<Csr> d_mtx;
    std::unique_ptr<Csr> d_inverse;
};


TEST_F(Isai, IsaiGenerateLinverseShortIsEquivalentToRef)
{
    initialize_data(matrix_type::lower, 536, 31);
    const auto num_rows = mtx->get_size()[0];
    gko::array<index_type> a1(ref, num_rows + 1);
    auto a2 = a1;
    gko::array<index_type> da1(exec, num_rows + 1);
    auto da2 = da1;

    gko::kernels::reference::isai::generate_tri_inverse(
        ref, mtx->get_const_device_view(), inverse->get_device_view(),
        a1.get_data(), a2.get_data(), true);
    gko::kernels::GKO_DEVICE_NAMESPACE::isai::generate_tri_inverse(
        exec, d_mtx->get_const_device_view(), d_inverse->get_device_view(),
        da1.get_data(), da2.get_data(), true);

    GKO_ASSERT_MTX_EQ_SPARSITY(inverse, d_inverse);
    GKO_ASSERT_MTX_NEAR(inverse, d_inverse, r<value_type>::value);
    GKO_ASSERT_ARRAY_EQ(a1, da1);
    GKO_ASSERT_ARRAY_EQ(a2, da2);
    ASSERT_EQ(a1.get_const_data()[num_rows], 0);
}


TEST_F(Isai, IsaiGenerateUinverseShortIsEquivalentToRef)
{
    initialize_data(matrix_type::upper, 615, 31);
    const auto num_rows = mtx->get_size()[0];
    gko::array<index_type> a1(ref, num_rows + 1);
    auto a2 = a1;
    gko::array<index_type> da1(exec, num_rows + 1);
    auto da2 = da1;

    gko::kernels::reference::isai::generate_tri_inverse(
        ref, mtx->get_const_device_view(), inverse->get_device_view(),
        a1.get_data(), a2.get_data(), false);
    gko::kernels::GKO_DEVICE_NAMESPACE::isai::generate_tri_inverse(
        exec, d_mtx->get_const_device_view(), d_inverse->get_device_view(),
        da1.get_data(), da2.get_data(), false);

    GKO_ASSERT_MTX_EQ_SPARSITY(inverse, d_inverse);
    GKO_ASSERT_MTX_NEAR(inverse, d_inverse, r<value_type>::value);
    GKO_ASSERT_ARRAY_EQ(a1, da1);
    GKO_ASSERT_ARRAY_EQ(a2, da2);
    ASSERT_EQ(a1.get_const_data()[num_rows], 0);
}


TEST_F(Isai, IsaiGenerateAinverseShortIsEquivalentToRef)
{
    initialize_data(matrix_type::general, 615, 15);
    const auto num_rows = mtx->get_size()[0];
    gko::array<index_type> a1(ref, num_rows + 1);
    auto a2 = a1;
    gko::array<index_type> da1(exec, num_rows + 1);
    auto da2 = da1;

    gko::kernels::reference::isai::generate_general_inverse(
        ref, mtx->get_const_device_view(), inverse->get_device_view(),
        a1.get_data(), a2.get_data(), false);
    gko::kernels::GKO_DEVICE_NAMESPACE::isai::generate_general_inverse(
        exec, d_mtx->get_const_device_view(), d_inverse->get_device_view(),
        da1.get_data(), da2.get_data(), false);

    GKO_ASSERT_MTX_EQ_SPARSITY(inverse, d_inverse);
    GKO_ASSERT_MTX_NEAR(inverse, d_inverse, r<value_type>::value);
    GKO_ASSERT_ARRAY_EQ(a1, da1);
    GKO_ASSERT_ARRAY_EQ(a2, da2);
    ASSERT_EQ(a1.get_const_data()[num_rows], 0);
}


TEST_F(Isai, IsaiGenerateSpdinverseShortIsEquivalentToRef)
{
    initialize_data(matrix_type::spd, 100, 15);
    const auto num_rows = mtx->get_size()[0];
    gko::array<index_type> a1(ref, num_rows + 1);
    auto a2 = a1;
    gko::array<index_type> da1(exec, num_rows + 1);
    auto da2 = da1;

    gko::kernels::reference::isai::generate_general_inverse(
        ref, mtx->get_const_device_view(), inverse->get_device_view(),
        a1.get_data(), a2.get_data(), true);
    gko::kernels::GKO_DEVICE_NAMESPACE::isai::generate_general_inverse(
        exec, d_mtx->get_const_device_view(), d_inverse->get_device_view(),
        da1.get_data(), da2.get_data(), true);

    GKO_ASSERT_MTX_EQ_SPARSITY(inverse, d_inverse);
    GKO_ASSERT_MTX_NEAR(inverse, d_inverse, 15 * r<value_type>::value);
    GKO_ASSERT_ARRAY_EQ(a1, da1);
    GKO_ASSERT_ARRAY_EQ(a2, da2);
    ASSERT_EQ(a1.get_const_data()[num_rows], 0);
}


TEST_F(Isai, IsaiGenerateLinverseLongIsEquivalentToRef)
{
    initialize_data(matrix_type::lower, 554, 64);
    const auto num_rows = mtx->get_size()[0];
    gko::array<index_type> a1(ref, num_rows + 1);
    auto a2 = a1;
    gko::array<index_type> da1(exec, num_rows + 1);
    auto da2 = da1;

    gko::kernels::reference::isai::generate_tri_inverse(
        ref, mtx->get_const_device_view(), inverse->get_device_view(),
        a1.get_data(), a2.get_data(), true);
    gko::kernels::GKO_DEVICE_NAMESPACE::isai::generate_tri_inverse(
        exec, d_mtx->get_const_device_view(), d_inverse->get_device_view(),
        da1.get_data(), da2.get_data(), true);

    GKO_ASSERT_MTX_EQ_SPARSITY(inverse, d_inverse);
    GKO_ASSERT_MTX_NEAR(inverse, d_inverse, r<value_type>::value);
    GKO_ASSERT_ARRAY_EQ(a1, da1);
    GKO_ASSERT_ARRAY_EQ(a2, da2);
    ASSERT_GT(a1.get_const_data()[num_rows], 0);
}


TEST_F(Isai, IsaiGenerateUinverseLongIsEquivalentToRef)
{
    initialize_data(matrix_type::upper, 695, 64);
    const auto num_rows = mtx->get_size()[0];
    gko::array<index_type> a1(ref, num_rows + 1);
    auto a2 = a1;
    gko::array<index_type> da1(exec, num_rows + 1);
    auto da2 = da1;

    gko::kernels::reference::isai::generate_tri_inverse(
        ref, mtx->get_const_device_view(), inverse->get_device_view(),
        a1.get_data(), a2.get_data(), false);
    gko::kernels::GKO_DEVICE_NAMESPACE::isai::generate_tri_inverse(
        exec, d_mtx->get_const_device_view(), d_inverse->get_device_view(),
        da1.get_data(), da2.get_data(), false);

    GKO_ASSERT_MTX_EQ_SPARSITY(inverse, d_inverse);
    GKO_ASSERT_MTX_NEAR(inverse, d_inverse, r<value_type>::value);
    GKO_ASSERT_ARRAY_EQ(a1, da1);
    GKO_ASSERT_ARRAY_EQ(a2, da2);
    ASSERT_GT(a1.get_const_data()[num_rows], 0);
}


TEST_F(Isai, IsaiGenerateAinverseLongIsEquivalentToRef)
{
    initialize_data(matrix_type::general, 695, 64);
    const auto num_rows = mtx->get_size()[0];
    gko::array<index_type> a1(ref, num_rows + 1);
    auto a2 = a1;
    gko::array<index_type> da1(exec, num_rows + 1);
    auto da2 = da1;

    gko::kernels::reference::isai::generate_general_inverse(
        ref, mtx->get_const_device_view(), inverse->get_device_view(),
        a1.get_data(), a2.get_data(), false);
    gko::kernels::GKO_DEVICE_NAMESPACE::isai::generate_general_inverse(
        exec, d_mtx->get_const_device_view(), d_inverse->get_device_view(),
        da1.get_data(), da2.get_data(), false);

    GKO_ASSERT_MTX_EQ_SPARSITY(inverse, d_inverse);
    GKO_ASSERT_MTX_NEAR(inverse, d_inverse, 100 * r<value_type>::value);
    GKO_ASSERT_ARRAY_EQ(a1, da1);
    GKO_ASSERT_ARRAY_EQ(a2, da2);
    ASSERT_GT(a1.get_const_data()[num_rows], 0);
}


TEST_F(Isai, IsaiGenerateSpdinverseLongIsEquivalentToRef)
{
    initialize_data(matrix_type::spd, 100, 64);
    const auto num_rows = mtx->get_size()[0];
    gko::array<index_type> a1(ref, num_rows + 1);
    auto a2 = a1;
    gko::array<index_type> da1(exec, num_rows + 1);
    auto da2 = da1;

    gko::kernels::reference::isai::generate_general_inverse(
        ref, mtx->get_const_device_view(), inverse->get_device_view(),
        a1.get_data(), a2.get_data(), false);
    gko::kernels::GKO_DEVICE_NAMESPACE::isai::generate_general_inverse(
        exec, d_mtx->get_const_device_view(), d_inverse->get_device_view(),
        da1.get_data(), da2.get_data(), false);

    GKO_ASSERT_MTX_EQ_SPARSITY(inverse, d_inverse);
    GKO_ASSERT_MTX_NEAR(inverse, d_inverse, 10 * r<value_type>::value);
    GKO_ASSERT_ARRAY_EQ(a1, da1);
    GKO_ASSERT_ARRAY_EQ(a2, da2);
    ASSERT_GT(a1.get_const_data()[num_rows], 0);
}


TEST_F(Isai, IsaiGenerateExcessLinverseLongIsEquivalentToRef)
{
    initialize_data(matrix_type::lower, 518, 40);
    const auto num_rows = mtx->get_size()[0];
    gko::array<index_type> a1(ref, num_rows + 1);
    auto a2 = a1;
    gko::kernels::reference::isai::generate_tri_inverse(
        ref, mtx->get_const_device_view(), inverse->get_device_view(),
        a1.get_data(), a2.get_data(), true);
    gko::array<index_type> da1(exec, a1);
    gko::array<index_type> da2(exec, a2);
    auto e_dim = a1.get_data()[num_rows];
    auto e_nnz = a2.get_data()[num_rows];
    auto excess = Csr::create(ref, gko::dim<2>(e_dim, e_dim), e_nnz);
    auto e_rhs = MultiVector::create(ref, gko::dim<2>(e_dim, 1));
    auto dexcess = Csr::create(exec, gko::dim<2>(e_dim, e_dim), e_nnz);
    auto de_rhs = MultiVector::create(exec, gko::dim<2>(e_dim, 1));

    gko::kernels::reference::isai::generate_excess_system(
        ref, mtx->get_const_device_view(), inverse->get_const_device_view(),
        a1.get_const_data(), a2.get_const_data(), excess->get_device_view(),
        e_rhs->get_device_view(), 0, num_rows);
    gko::kernels::GKO_DEVICE_NAMESPACE::isai::generate_excess_system(
        exec, d_mtx->get_const_device_view(),
        d_inverse->get_const_device_view(), da1.get_const_data(),
        da2.get_const_data(), dexcess->get_device_view(),
        de_rhs->get_device_view(), 0, num_rows);

    GKO_ASSERT_MTX_EQ_SPARSITY(excess, dexcess);
    GKO_ASSERT_MTX_NEAR(excess, dexcess, 0);
    GKO_ASSERT_MTX_NEAR(e_rhs, de_rhs, 0);
    ASSERT_GT(e_dim, 0);
}


TEST_F(Isai, IsaiGenerateExcessUinverseLongIsEquivalentToRef)
{
    initialize_data(matrix_type::upper, 673, 51);
    const auto num_rows = mtx->get_size()[0];
    gko::array<index_type> a1(ref, num_rows + 1);
    auto a2 = a1;
    gko::kernels::reference::isai::generate_tri_inverse(
        ref, mtx->get_const_device_view(), inverse->get_device_view(),
        a1.get_data(), a2.get_data(), false);
    gko::array<index_type> da1(exec, a1);
    gko::array<index_type> da2(exec, a2);
    auto e_dim = a1.get_data()[num_rows];
    auto e_nnz = a2.get_data()[num_rows];
    auto excess = Csr::create(ref, gko::dim<2>(e_dim, e_dim), e_nnz);
    auto e_rhs = MultiVector::create(ref, gko::dim<2>(e_dim, 1));
    auto dexcess = Csr::create(exec, gko::dim<2>(e_dim, e_dim), e_nnz);
    auto de_rhs = MultiVector::create(exec, gko::dim<2>(e_dim, 1));

    gko::kernels::reference::isai::generate_excess_system(
        ref, mtx->get_const_device_view(), inverse->get_const_device_view(),
        a1.get_const_data(), a2.get_const_data(), excess->get_device_view(),
        e_rhs->get_device_view(), 0, num_rows);
    gko::kernels::GKO_DEVICE_NAMESPACE::isai::generate_excess_system(
        exec, d_mtx->get_const_device_view(),
        d_inverse->get_const_device_view(), da1.get_const_data(),
        da2.get_const_data(), dexcess->get_device_view(),
        de_rhs->get_device_view(), 0, num_rows);

    GKO_ASSERT_MTX_EQ_SPARSITY(excess, dexcess);
    GKO_ASSERT_MTX_NEAR(excess, dexcess, 0);
    GKO_ASSERT_MTX_NEAR(e_rhs, de_rhs, 0);
    ASSERT_GT(e_dim, 0);
}


TEST_F(Isai, IsaiGenerateExcessAinverseLongIsEquivalentToRef)
{
    initialize_data(matrix_type::general, 100, 51);
    const auto num_rows = mtx->get_size()[0];
    gko::array<index_type> a1(ref, num_rows + 1);
    auto a2 = a1;
    gko::kernels::reference::isai::generate_general_inverse(
        ref, mtx->get_const_device_view(), inverse->get_device_view(),
        a1.get_data(), a2.get_data(), false);
    gko::array<index_type> da1(exec, a1);
    gko::array<index_type> da2(exec, a2);
    auto e_dim = a1.get_data()[num_rows];
    auto e_nnz = a2.get_data()[num_rows];
    auto excess = Csr::create(ref, gko::dim<2>(e_dim, e_dim), e_nnz);
    auto e_rhs = MultiVector::create(ref, gko::dim<2>(e_dim, 1));
    auto dexcess = Csr::create(exec, gko::dim<2>(e_dim, e_dim), e_nnz);
    auto de_rhs = MultiVector::create(exec, gko::dim<2>(e_dim, 1));

    gko::kernels::reference::isai::generate_excess_system(
        ref, mtx->get_const_device_view(), inverse->get_const_device_view(),
        a1.get_const_data(), a2.get_const_data(), excess->get_device_view(),
        e_rhs->get_device_view(), 0, num_rows);
    gko::kernels::GKO_DEVICE_NAMESPACE::isai::generate_excess_system(
        exec, d_mtx->get_const_device_view(),
        d_inverse->get_const_device_view(), da1.get_const_data(),
        da2.get_const_data(), dexcess->get_device_view(),
        de_rhs->get_device_view(), 0, num_rows);

    GKO_ASSERT_MTX_EQ_SPARSITY(excess, dexcess);
    GKO_ASSERT_MTX_NEAR(excess, dexcess, 0);
    GKO_ASSERT_MTX_NEAR(e_rhs, de_rhs, 0);
    ASSERT_GT(e_dim, 0);
}


TEST_F(Isai, IsaiGenerateExcessSpdinverseLongIsEquivalentToRef)
{
    initialize_data(matrix_type::spd, 100, 64);
    const auto num_rows = mtx->get_size()[0];
    gko::array<index_type> a1(ref, num_rows + 1);
    auto a2 = a1;
    gko::kernels::reference::isai::generate_general_inverse(
        ref, mtx->get_const_device_view(), inverse->get_device_view(),
        a1.get_data(), a2.get_data(), true);
    gko::array<index_type> da1(exec, a1);
    gko::array<index_type> da2(exec, a2);
    auto e_dim = a1.get_data()[num_rows];
    auto e_nnz = a2.get_data()[num_rows];
    auto excess = Csr::create(ref, gko::dim<2>(e_dim, e_dim), e_nnz);
    auto e_rhs = MultiVector::create(ref, gko::dim<2>(e_dim, 1));
    auto dexcess = Csr::create(exec, gko::dim<2>(e_dim, e_dim), e_nnz);
    auto de_rhs = MultiVector::create(exec, gko::dim<2>(e_dim, 1));

    gko::kernels::reference::isai::generate_excess_system(
        ref, mtx->get_const_device_view(), inverse->get_const_device_view(),
        a1.get_const_data(), a2.get_const_data(), excess->get_device_view(),
        e_rhs->get_device_view(), 0, num_rows);
    gko::kernels::GKO_DEVICE_NAMESPACE::isai::generate_excess_system(
        exec, d_mtx->get_const_device_view(),
        d_inverse->get_const_device_view(), da1.get_const_data(),
        da2.get_const_data(), dexcess->get_device_view(),
        de_rhs->get_device_view(), 0, num_rows);

    GKO_ASSERT_MTX_EQ_SPARSITY(excess, dexcess);
    GKO_ASSERT_MTX_NEAR(excess, dexcess, 0);
    GKO_ASSERT_MTX_NEAR(e_rhs, de_rhs, 0);
    ASSERT_GT(e_dim, 0);
}


TEST_F(Isai, IsaiGeneratePartialExcessIsEquivalentToRef)
{
    initialize_data(matrix_type::general, 100, 64);
    const auto num_rows = mtx->get_size()[0];
    gko::array<index_type> a1(ref, num_rows + 1);
    auto a2 = a1;
    gko::kernels::reference::isai::generate_general_inverse(
        ref, mtx->get_const_device_view(), inverse->get_device_view(),
        a1.get_data(), a2.get_data(), false);
    gko::array<index_type> da1(exec, a1);
    gko::array<index_type> da2(exec, a2);
    auto e_dim = a1.get_data()[10] - a1.get_data()[5];
    auto e_nnz = a2.get_data()[10] - a2.get_data()[5];
    auto excess = Csr::create(ref, gko::dim<2>(e_dim, e_dim), e_nnz);
    auto e_rhs = MultiVector::create(ref, gko::dim<2>(e_dim, 1));
    auto dexcess = Csr::create(exec, gko::dim<2>(e_dim, e_dim), e_nnz);
    auto de_rhs = MultiVector::create(exec, gko::dim<2>(e_dim, 1));

    gko::kernels::reference::isai::generate_excess_system(
        ref, mtx->get_const_device_view(), inverse->get_const_device_view(),
        a1.get_const_data(), a2.get_const_data(), excess->get_device_view(),
        e_rhs->get_device_view(), 5u, 10u);
    gko::kernels::GKO_DEVICE_NAMESPACE::isai::generate_excess_system(
        exec, d_mtx->get_const_device_view(),
        d_inverse->get_const_device_view(), da1.get_const_data(),
        da2.get_const_data(), dexcess->get_device_view(),
        de_rhs->get_device_view(), 5u, 10u);

    GKO_ASSERT_MTX_EQ_SPARSITY(excess, dexcess);
    GKO_ASSERT_MTX_NEAR(excess, dexcess, 0);
    GKO_ASSERT_MTX_NEAR(e_rhs, de_rhs, 0);
    ASSERT_GT(e_dim, 0);
}


TEST_F(Isai, IsaiScaleExcessSolutionIsEquivalentToRef)
{
    initialize_data(matrix_type::spd, 100, 64);
    const auto num_rows = mtx->get_size()[0];
    gko::array<index_type> a1(ref, num_rows + 1);
    auto a2 = a1;
    gko::kernels::reference::isai::generate_general_inverse(
        ref, mtx->get_const_device_view(), inverse->get_device_view(),
        a1.get_data(), a2.get_data(), true);
    gko::array<index_type> da1(exec, a1);
    auto e_dim = a1.get_data()[num_rows];
    auto e_rhs = MultiVector::create(ref, gko::dim<2>(e_dim, 1));
    std::fill_n(e_rhs->get_values(), e_dim, 123456);
    auto de_rhs = gko::clone(exec, e_rhs);
    d_inverse->copy_from(inverse);

    gko::kernels::reference::isai::scale_excess_solution(
        ref, a1.get_const_data(), e_rhs->get_device_view(), 0, num_rows);
    gko::kernels::GKO_DEVICE_NAMESPACE::isai::scale_excess_solution(
        exec, da1.get_const_data(), de_rhs->get_device_view(), 0, num_rows);

    GKO_ASSERT_MTX_NEAR(e_rhs, de_rhs, 0);
}


TEST_F(Isai, IsaiScalePartialExcessSolutionIsEquivalentToRef)
{
    initialize_data(matrix_type::spd, 100, 64);
    const auto num_rows = mtx->get_size()[0];
    gko::array<index_type> a1(ref, num_rows + 1);
    auto a2 = a1;
    gko::kernels::reference::isai::generate_general_inverse(
        ref, mtx->get_const_device_view(), inverse->get_device_view(),
        a1.get_data(), a2.get_data(), true);
    gko::array<index_type> da1(exec, a1);
    auto e_dim = a1.get_data()[10] - a1.get_data()[5];
    auto e_rhs = MultiVector::create(ref, gko::dim<2>(e_dim, 1));
    std::fill_n(e_rhs->get_values(), e_dim, 123456);
    auto de_rhs = gko::clone(exec, e_rhs);

    gko::kernels::reference::isai::scale_excess_solution(
        ref, a1.get_const_data(), e_rhs->get_device_view(), 5u, 10u);
    gko::kernels::GKO_DEVICE_NAMESPACE::isai::scale_excess_solution(
        exec, da1.get_const_data(), de_rhs->get_device_view(), 5u, 10u);

    GKO_ASSERT_MTX_NEAR(e_rhs, de_rhs, 0);
}


TEST_F(Isai, IsaiScatterExcessSolutionLIsEquivalentToRef)
{
    initialize_data(matrix_type::lower, 572, 52);
    const auto num_rows = mtx->get_size()[0];
    gko::array<index_type> a1(ref, num_rows + 1);
    auto a2 = a1;
    gko::kernels::reference::isai::generate_tri_inverse(
        ref, mtx->get_const_device_view(), inverse->get_device_view(),
        a1.get_data(), a2.get_data(), true);
    gko::array<index_type> da1(exec, a1);
    auto e_dim = a1.get_data()[num_rows];
    auto e_rhs = MultiVector::create(ref, gko::dim<2>(e_dim, 1));
    std::fill_n(e_rhs->get_values(), e_dim, 123456);
    auto de_rhs = gko::clone(exec, e_rhs);
    d_inverse->copy_from(inverse);

    gko::kernels::reference::isai::scatter_excess_solution(
        ref, a1.get_const_data(), e_rhs->get_const_device_view(),
        inverse->get_device_view(), 0, num_rows);
    gko::kernels::GKO_DEVICE_NAMESPACE::isai::scatter_excess_solution(
        exec, da1.get_const_data(), de_rhs->get_const_device_view(),
        d_inverse->get_device_view(), 0, num_rows);

    GKO_ASSERT_MTX_NEAR(inverse, d_inverse, 0);
    ASSERT_GT(e_dim, 0);
}


TEST_F(Isai, IsaiScatterExcessSolutionUIsEquivalentToRef)
{
    initialize_data(matrix_type::upper, 702, 45);
    const auto num_rows = mtx->get_size()[0];
    gko::array<index_type> a1(ref, num_rows + 1);
    auto a2 = a1;
    gko::kernels::reference::isai::generate_tri_inverse(
        ref, mtx->get_const_device_view(), inverse->get_device_view(),
        a1.get_data(), a2.get_data(), false);
    gko::array<index_type> da1(exec, a1);
    auto e_dim = a1.get_data()[num_rows];
    auto e_rhs = MultiVector::create(ref, gko::dim<2>(e_dim, 1));
    std::fill_n(e_rhs->get_values(), e_dim, 123456);
    auto de_rhs = gko::clone(exec, e_rhs);
    // overwrite -1 values with inverse
    d_inverse->copy_from(inverse);

    gko::kernels::reference::isai::scatter_excess_solution(
        ref, a1.get_const_data(), e_rhs->get_const_device_view(),
        inverse->get_device_view(), 0, num_rows);
    gko::kernels::GKO_DEVICE_NAMESPACE::isai::scatter_excess_solution(
        exec, da1.get_const_data(), de_rhs->get_const_device_view(),
        d_inverse->get_device_view(), 0, num_rows);

    GKO_ASSERT_MTX_NEAR(inverse, d_inverse, 0);
    ASSERT_GT(e_dim, 0);
}


TEST_F(Isai, IsaiScatterExcessSolutionAIsEquivalentToRef)
{
    initialize_data(matrix_type::general, 702, 45);
    const auto num_rows = mtx->get_size()[0];
    gko::array<index_type> a1(ref, num_rows + 1);
    auto a2 = a1;
    gko::kernels::reference::isai::generate_general_inverse(
        ref, mtx->get_const_device_view(), inverse->get_device_view(),
        a1.get_data(), a2.get_data(), false);
    gko::array<index_type> da1(exec, a1);
    auto e_dim = a1.get_data()[num_rows];
    auto e_rhs = MultiVector::create(ref, gko::dim<2>(e_dim, 1));
    std::fill_n(e_rhs->get_values(), e_dim, 123456);
    auto de_rhs = gko::clone(exec, e_rhs);
    // overwrite -1 values with inverse
    d_inverse->copy_from(inverse);

    gko::kernels::reference::isai::scatter_excess_solution(
        ref, a1.get_const_data(), e_rhs->get_const_device_view(),
        inverse->get_device_view(), 0, num_rows);
    gko::kernels::GKO_DEVICE_NAMESPACE::isai::scatter_excess_solution(
        exec, da1.get_const_data(), de_rhs->get_const_device_view(),
        d_inverse->get_device_view(), 0, num_rows);

    GKO_ASSERT_MTX_NEAR(inverse, d_inverse, 0);
    ASSERT_GT(e_dim, 0);
}


TEST_F(Isai, IsaiScatterExcessSolutionSpdIsEquivalentToRef)
{
    initialize_data(matrix_type::spd, 100, 64);
    const auto num_rows = mtx->get_size()[0];
    gko::array<index_type> a1(ref, num_rows + 1);
    auto a2 = a1;
    gko::kernels::reference::isai::generate_general_inverse(
        ref, mtx->get_const_device_view(), inverse->get_device_view(),
        a1.get_data(), a2.get_data(), true);
    gko::array<index_type> da1(exec, a1);
    auto e_dim = a1.get_data()[num_rows];
    auto e_rhs = MultiVector::create(ref, gko::dim<2>(e_dim, 1));
    std::fill_n(e_rhs->get_values(), e_dim, 123456);
    auto de_rhs = gko::clone(exec, e_rhs);
    // overwrite -1 values with inverse
    d_inverse->copy_from(inverse);

    gko::kernels::reference::isai::scatter_excess_solution(
        ref, a1.get_const_data(), e_rhs->get_const_device_view(),
        inverse->get_device_view(), 0, num_rows);
    gko::kernels::GKO_DEVICE_NAMESPACE::isai::scatter_excess_solution(
        exec, da1.get_const_data(), de_rhs->get_const_device_view(),
        d_inverse->get_device_view(), 0, num_rows);

    GKO_ASSERT_MTX_NEAR(inverse, d_inverse, 0);
    ASSERT_GT(e_dim, 0);
}


TEST_F(Isai, IsaiScatterPartialExcessSolutionIsEquivalentToRef)
{
    initialize_data(matrix_type::spd, 100, 64);
    const auto num_rows = mtx->get_size()[0];
    gko::array<index_type> a1(ref, num_rows + 1);
    auto a2 = a1;
    gko::kernels::reference::isai::generate_general_inverse(
        ref, mtx->get_const_device_view(), inverse->get_device_view(),
        a1.get_data(), a2.get_data(), true);
    gko::array<index_type> da1(exec, a1);
    auto e_dim = a1.get_data()[10] - a1.get_data()[5];
    auto e_rhs = MultiVector::create(ref, gko::dim<2>(e_dim, 1));
    std::fill_n(e_rhs->get_values(), e_dim, 123456);
    auto de_rhs = gko::clone(exec, e_rhs);
    // overwrite -1 values with inverse
    d_inverse->copy_from(inverse);

    gko::kernels::reference::isai::scatter_excess_solution(
        ref, a1.get_const_data(), e_rhs->get_const_device_view(),
        inverse->get_device_view(), 5u, 10u);
    gko::kernels::GKO_DEVICE_NAMESPACE::isai::scatter_excess_solution(
        exec, da1.get_const_data(), de_rhs->get_const_device_view(),
        d_inverse->get_device_view(), 5u, 10u);

    GKO_ASSERT_MTX_NEAR(inverse, d_inverse, 0);
    ASSERT_GT(e_dim, 0);
}


TEST_F(Isai, IsaiGenerateGeneralWithSparsityPower8IsEquivalentToRef)
{
    using Isai =
        gko::preconditioner::Isai<gko::preconditioner::isai_type::general,
                                  value_type, index_type>;
    initialize_tridiag_data(matrix_type::general, 65);

    auto isai =
        Isai::build().with_sparsity_power(8).on(ref)->generate(mtx->clone());
    auto d_isai =
        Isai::build().with_sparsity_power(8).on(exec)->generate(d_mtx->clone());

    GKO_ASSERT_MTX_NEAR(isai->get_approximate_inverse(),
                        d_isai->get_approximate_inverse(),
                        5 * r<value_type>::value);
}


TEST_F(Isai, IsaiGenerateGeneralSparsityPowerNIsEquivalentToRef)
{
    using Isai =
        gko::preconditioner::Isai<gko::preconditioner::isai_type::general,
                                  value_type, index_type>;
    initialize_tridiag_data(matrix_type::general, 65);

    auto isai = Isai::build()
                    .with_sparsity_power(static_cast<int>(mtx->get_size()[0]))
                    .with_excess_solver_reduction(r<value_type>::value)
                    .on(ref)
                    ->generate(mtx->clone());
    auto d_isai =
        Isai::build()
            .with_sparsity_power(static_cast<int>(d_mtx->get_size()[0]))
            .with_excess_solver_reduction(r<value_type>::value)
            .on(exec)
            ->generate(d_mtx->clone());

    GKO_ASSERT_MTX_NEAR(isai->get_approximate_inverse(),
                        d_isai->get_approximate_inverse(),
                        10 * r<value_type>::value);
}


TEST_F(Isai, GenerateSpdInverseRowwiseIsEquivalentToRef)
{
    auto a = generate_hpd<value_type>(300, 80);

    assert_spd_inverse_matches_ref(
        a.get(),
        [](auto... args) {
            gko::kernels::GKO_DEVICE_NAMESPACE::isai::
                generate_spd_inverse_rowwise(args...);
        },
        0);
}


TEST_F(Isai, GenerateSpdInverseRowwiseComplexIsEquivalentToRef)
{
    auto a = generate_hpd<std::complex<value_type>>(300, 80);

    assert_spd_inverse_matches_ref(
        a.get(),
        [](auto... args) {
            gko::kernels::GKO_DEVICE_NAMESPACE::isai::
                generate_spd_inverse_rowwise(args...);
        },
        0);
}


TEST_F(Isai, GenerateSpdInverseRowwiseSmallWorkspaceIsEquivalentToRef)
{
    auto a = generate_hpd<value_type>(300, 80);

    assert_spd_inverse_matches_ref(
        a.get(),
        [](auto... args) {
            gko::kernels::GKO_DEVICE_NAMESPACE::isai::
                generate_spd_inverse_rowwise(args...);
        },
        1);
}


TEST_F(Isai, GenerateSpdInverseRowwiseFallsBackToIdentityRow)
{
    auto a = indefinite_2x2();

    assert_spd_inverse_matches_ref(
        a.get(),
        [](auto... args) {
            gko::kernels::GKO_DEVICE_NAMESPACE::isai::
                generate_spd_inverse_rowwise(args...);
        },
        0);
}


TEST_F(Isai, GenerateSpdInverseIsEquivalentToRef)
{
    auto a = generate_hpd<value_type>(300, 80);

    assert_spd_inverse_matches_ref(
        a.get(),
        [](auto... args) {
            gko::kernels::GKO_DEVICE_NAMESPACE::isai::generate_spd_inverse(
                args...);
        },
        0);
}


TEST_F(Isai, GenerateSpdInverseComplexIsEquivalentToRef)
{
    auto a = generate_hpd<std::complex<value_type>>(300, 80);

    assert_spd_inverse_matches_ref(
        a.get(),
        [](auto... args) {
            gko::kernels::GKO_DEVICE_NAMESPACE::isai::generate_spd_inverse(
                args...);
        },
        0);
}


TEST_F(Isai, GenerateSpdInverseSmallWorkspaceIsEquivalentToRef)
{
    auto a = generate_hpd<value_type>(300, 80);

    assert_spd_inverse_matches_ref(
        a.get(),
        [](auto... args) {
            gko::kernels::GKO_DEVICE_NAMESPACE::isai::generate_spd_inverse(
                args...);
        },
        1);
}


TEST_F(Isai, GenerateSpdInversePower2IsEquivalentToRef)
{
    auto a = generate_hpd<value_type>(300, 8);
    auto a2 = a->multiply(a);
    // entries of the pattern outside the pattern of a
    auto pattern = lower_pattern(a2.get());

    assert_spd_inverse_matches_ref(
        a.get(), pattern.get(),
        [](auto... args) {
            gko::kernels::GKO_DEVICE_NAMESPACE::isai::generate_spd_inverse(
                args...);
        },
        0);
}


TEST_F(Isai, GenerateSpdInverseFallsBackToIdentityRow)
{
    auto a = indefinite_2x2();

    assert_spd_inverse_matches_ref(
        a.get(),
        [](auto... args) {
            gko::kernels::GKO_DEVICE_NAMESPACE::isai::generate_spd_inverse(
                args...);
        },
        0);
}


TEST_F(Isai, GenerateSpdInverseOfEmptyMatrix)
{
    auto a = Csr::create(ref, gko::dim<2>{0, 0});

    assert_spd_inverse_matches_ref(
        a.get(),
        [](auto... args) {
            gko::kernels::GKO_DEVICE_NAMESPACE::isai::generate_spd_inverse(
                args...);
        },
        0);
}


TEST_F(Isai, GenerateSpdInverseOfDiagonalMatrix)
{
    auto a = Csr::create(ref);
    gko::initialize<Dense>({{4., 0., 0.}, {0., 9., 0.}, {0., 0., 16.}}, ref)
        ->convert_to(a);

    assert_spd_inverse_matches_ref(
        a.get(),
        [](auto... args) {
            gko::kernels::GKO_DEVICE_NAMESPACE::isai::generate_spd_inverse(
                args...);
        },
        0);
}


TEST_F(Isai, GenerateSpdInverseFloatInt64IsEquivalentToRef)
{
    // a value type smaller than the index type, rows of 1..41 entries
    auto a = generate_hpd<float, gko::int64>(100, 20);

    assert_spd_inverse_matches_ref(
        a.get(),
        [](auto... args) {
            gko::kernels::GKO_DEVICE_NAMESPACE::isai::generate_spd_inverse(
                args...);
        },
        0);
}


TEST_F(Isai, GenerateSpdInverseFallsBackToIdentityRowInLongRows)
{
    auto a = generate_hpd<value_type>(300, 80);
    // indefinite diagonals break the rows that contain them, in every tier
    for (index_type row : {40, 150}) {
        for (auto nz = a->get_const_row_ptrs()[row];
             nz < a->get_const_row_ptrs()[row + 1]; ++nz) {
            if (a->get_const_col_idxs()[nz] == row) {
                a->get_values()[nz] = -1.0;
            }
        }
    }

    assert_spd_inverse_matches_ref(
        a.get(),
        [](auto... args) {
            gko::kernels::GKO_DEVICE_NAMESPACE::isai::generate_spd_inverse(
                args...);
        },
        1);
}


TEST_F(Isai, SpdIsaiIsEquivalentToRef)
{
    using SpdIsai = gko::preconditioner::SpdIsai<value_type, index_type>;
    for (int power : {1, 2}) {
        auto a = gko::share(generate_hpd<value_type>(300, power == 1 ? 80 : 8));
        auto d_a = gko::share(gko::clone(exec, a));

        auto isai =
            SpdIsai::build().with_sparsity_power(power).on(ref)->generate(a);
        auto d_isai =
            SpdIsai::build().with_sparsity_power(power).on(exec)->generate(d_a);

        const auto ops = isai->get_approximate_inverse()->get_operators();
        const auto d_ops = d_isai->get_approximate_inverse()->get_operators();
        ASSERT_EQ(d_ops.size(), 2);
        GKO_ASSERT_MTX_NEAR(gko::as<Csr>(d_ops[1]), gko::as<Csr>(ops[1]),
                            1e3 * r<value_type>::value);
        GKO_ASSERT_MTX_NEAR(gko::as<Csr>(d_ops[0]), gko::as<Csr>(ops[0]),
                            1e3 * r<value_type>::value);
    }
}
