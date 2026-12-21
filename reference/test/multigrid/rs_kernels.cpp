// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "core/multigrid/rs_kernels.hpp"

#include <memory>

#include <gtest/gtest.h>

#include <ginkgo/core/base/array.hpp>
#include <ginkgo/core/base/executor.hpp>
#include <ginkgo/core/base/math.hpp>
#include <ginkgo/core/matrix/csr.hpp>
#include <ginkgo/core/multigrid/rs.hpp>

#include "core/test/utils.hpp"


namespace {


using value_type = double;
using index_type = int;
using csr = gko::matrix::Csr<value_type, index_type>;


class Rs : public ::testing::Test {
protected:
    Rs() : exec(gko::ReferenceExecutor::create()) {}

    // A = 5x5 Tridiagonal [ -1  2 -1 ]
    // split: 0=F, 1=C, 2=F, 3=C, 4=F
    // C-indices: 1, 3. Coarse size: 2.
    void setup_test_data()
    {
        A = csr::create(exec, gko::dim<2>{5, 5}, 13);
        A->read({{2.0, -1.0, 0.0, 0.0, 0.0},
                 {-1.0, 2.0, -1.0, 0.0, 0.0},
                 {0.0, -1.0, 2.0, -1.0, 0.0},
                 {0.0, 0.0, -1.0, 2.0, -1.0},
                 {0.0, 0.0, 0.0, -1.0, 2.0}});

        // strength mask: all 8 off-diagonals are strong
        is_strong_prefilled =
            gko::array<bool>(exec, {false, true, true, false, true, true, false,
                                    true, true, false, true, true, false});

        cf = gko::array<index_type>(exec, {-1, 1, -1, 1, -1});
    }

    std::shared_ptr<gko::ReferenceExecutor> exec;
    std::shared_ptr<csr> A;
    gko::array<bool> is_strong_prefilled;
    gko::array<index_type> cf;
};


TEST_F(Rs, ComputeSocAndRunRs)
{
    auto A = csr::create(exec, gko::dim<2>{5, 5}, 13);
    A->read({{2.0, -1.0, 0.0, 0.0, 0.0},
             {-1.0, 2.0, -1.0, 0.0, 0.0},
             {0.0, -1.0, 2.0, -1.0, 0.0},
             {0.0, 0.0, -1.0, 2.0, -1.0},
             {0.0, 0.0, 0.0, -1.0, 2.0}});

    gko::array<bool> is_strong_empty(exec, 13);
    gko::array<index_type> lambda(exec, 5);
    gko::array<index_type> cf(exec, 5);
    index_type coarse{};

    gko::kernels::reference::rs::compute_soc_and_run_rs(
        exec, A->get_const_device_view(), 0.5, is_strong_empty, lambda, cf,
        coarse);

    // all off-diagonals are strong
    std::vector<bool> expected_soc{false, true, true,  false, true, true, false,
                                   true,  true, false, true,  true, false};

    for (int i = 0; i < 13; ++i) {
        ASSERT_EQ(is_strong_empty.get_const_data()[i], expected_soc[i]);
    }
    // initial lambda: [1, 2, 2, 2, 1]. After greedy RS:
    ASSERT_EQ(cf.get_const_data()[0], -1);
    ASSERT_EQ(cf.get_const_data()[1], 1);
    ASSERT_EQ(cf.get_const_data()[2], -1);
    ASSERT_EQ(cf.get_const_data()[3], 1);
    ASSERT_EQ(cf.get_const_data()[4], -1);
    ASSERT_EQ(coarse, 2);
}


TEST_F(Rs, FillCoarseAndComputeProlongRowPtrs)
{
    this->setup_test_data();
    gko::array<index_type> f2c(exec, 5);
    gko::array<index_type> p_row_ptrs(exec, 6);
    gko::array<index_type> coarse(exec, 2);

    gko::kernels::reference::rs::fill_coarse_and_compute_prolong_row_ptrs(
        exec, cf, coarse, f2c, A->get_const_device_view(), is_strong_prefilled,
        p_row_ptrs);

    // C-points (1, 3) map to (0, 1)
    ASSERT_EQ(f2c.get_const_data()[0], -1);
    ASSERT_EQ(f2c.get_const_data()[1], 0);
    ASSERT_EQ(f2c.get_const_data()[2], -1);
    ASSERT_EQ(f2c.get_const_data()[3], 1);
    ASSERT_EQ(f2c.get_const_data()[4], -1);

    std::vector<index_type> expected_ptrs{0, 1, 2, 4, 5, 6};
    for (int i = 0; i < 6; ++i) {
        ASSERT_EQ(p_row_ptrs.get_const_data()[i], expected_ptrs[i]);
    }
}


TEST_F(Rs, ComputeInterpolation)
{
    this->setup_test_data();
    gko::array<index_type> f2c(exec, {-1, 0, -1, 1, -1});
    auto P = csr::create(exec, gko::dim<2>{5, 2}, 6);
    exec->copy_from(exec, 6, std::vector<index_type>{0, 1, 2, 4, 5, 6}.data(),
                    P->get_row_ptrs());

    gko::kernels::reference::rs::compute_interpolation(
        exec, A->get_const_device_view(), is_strong_prefilled.get_const_data(),
        cf, f2c.get_const_data(), P->get_device_view());

    auto p_vals = P->get_const_values();
    auto p_cols = P->get_const_col_idxs();

    ASSERT_EQ(p_cols[0], 0);
    ASSERT_DOUBLE_EQ(p_vals[0], 0.5);

    ASSERT_EQ(p_cols[1], 0);
    ASSERT_DOUBLE_EQ(p_vals[1], 1.0);

    ASSERT_EQ(p_cols[2], 0);
    ASSERT_DOUBLE_EQ(p_vals[2], 0.5);
    ASSERT_EQ(p_cols[3], 1);
    ASSERT_DOUBLE_EQ(p_vals[3], 0.5);

    ASSERT_EQ(p_cols[4], 1);
    ASSERT_DOUBLE_EQ(p_vals[4], 1.0);

    ASSERT_EQ(p_cols[5], 1);
    ASSERT_DOUBLE_EQ(p_vals[5], 0.5);
}


TEST_F(Rs, ComputeSocAndRunRsSplitsLikeRugeStuebenOn1DLaplacian)
{
    auto A = csr::create(exec);
    A->read({{2.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0},
             {-1.0, 2.0, -1.0, 0.0, 0.0, 0.0, 0.0},
             {0.0, -1.0, 2.0, -1.0, 0.0, 0.0, 0.0},
             {0.0, 0.0, -1.0, 2.0, -1.0, 0.0, 0.0},
             {0.0, 0.0, 0.0, -1.0, 2.0, -1.0, 0.0},
             {0.0, 0.0, 0.0, 0.0, -1.0, 2.0, -1.0},
             {0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 2.0}});
    gko::array<bool> is_strong(exec, A->get_num_stored_elements());
    gko::array<index_type> lambda(exec, 7);
    gko::array<index_type> cf(exec, 7);
    index_type coarse{};

    gko::kernels::reference::rs::compute_soc_and_run_rs(
        exec, A->get_const_device_view(), 0.5, is_strong, lambda, cf, coarse);

    // every new F-point makes its undecided neighbors more attractive as
    // C-points, so the C-points alternate with the F-points
    GKO_ASSERT_ARRAY_EQ(
        cf, gko::array<index_type>(exec, {-1, 1, -1, 1, -1, 1, -1}));
    ASSERT_EQ(coarse, 3);
}


TEST_F(Rs, ComputeSocAndRunRsMakesFPointsOfPointsThatDependOnCPoints)
{
    // with theta = 0.5, the strength is not symmetric: 0 depends on 1, 1 on 2,
    // 2 on 3 and 3 on 2. Point 2 has the most points depending on it.
    auto A = csr::create(exec);
    A->read({{3.0, -2.0, 0.0, 0.0},
             {-1.0, 5.0, -3.0, 0.0},
             {0.0, -1.0, 6.0, -4.0},
             {0.0, 0.0, -2.0, 3.0}});
    gko::array<bool> is_strong(exec, A->get_num_stored_elements());
    gko::array<index_type> lambda(exec, 4);
    gko::array<index_type> cf(exec, 4);
    index_type coarse{};

    gko::kernels::reference::rs::compute_soc_and_run_rs(
        exec, A->get_const_device_view(), 0.5, is_strong, lambda, cf, coarse);

    GKO_ASSERT_ARRAY_EQ(
        is_strong, gko::array<bool>(exec, {false, true, false, false, true,
                                           false, false, true, true, false}));
    GKO_ASSERT_ARRAY_EQ(cf, gko::array<index_type>(exec, {1, -1, 1, -1}));
    ASSERT_EQ(coarse, 2);
    // every F-point strongly depends on a C-point, so it can interpolate
    const auto row_ptrs = A->get_const_row_ptrs();
    const auto col_idxs = A->get_const_col_idxs();
    for (index_type row = 0; row < 4; ++row) {
        if (cf.get_const_data()[row] == -1) {
            bool has_strong_c_neighbor = false;
            for (auto nz = row_ptrs[row]; nz < row_ptrs[row + 1]; ++nz) {
                has_strong_c_neighbor |= is_strong.get_const_data()[nz] &&
                                         cf.get_const_data()[col_idxs[nz]] == 1;
            }
            EXPECT_TRUE(has_strong_c_neighbor) << "F-point " << row;
        }
    }
}


TEST_F(Rs, ComputeSocAndRunRsUpdatesMeasuresOfUndecidedPoints)
{
    // the 1D Laplacian, except that 4 strongly depends only on 5, while 3
    // still strongly depends on 4
    auto A = csr::create(exec);
    A->read({{2.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0},
             {-1.0, 2.0, -1.0, 0.0, 0.0, 0.0, 0.0},
             {0.0, -1.0, 2.0, -1.0, 0.0, 0.0, 0.0},
             {0.0, 0.0, -1.0, 2.0, -1.0, 0.0, 0.0},
             {0.0, 0.0, 0.0, -1.0, 4.0, -3.0, 0.0},
             {0.0, 0.0, 0.0, 0.0, -1.0, 2.0, -1.0},
             {0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 2.0}});
    gko::array<bool> is_strong(exec, A->get_num_stored_elements());
    gko::array<index_type> lambda(exec, 7);
    gko::array<index_type> cf(exec, 7);
    index_type coarse{};

    gko::kernels::reference::rs::compute_soc_and_run_rs(
        exec, A->get_const_device_view(), 0.5, is_strong, lambda, cf, coarse);

    GKO_ASSERT_ARRAY_EQ(
        is_strong,
        gko::array<bool>(exec, {false, true, true, false, true, true, false,
                                true, true, false, true, false, false, true,
                                true, false, true, true, false}));
    // 1 becomes a C-point, 0 and 2 F-points. F-point 2 raises the measure of
    // 3 to 2, the largest, so 3 becomes the next C-point. C-point 3 depends
    // on 4, which stays undecided, so the measure of 4 drops to 1. Then 5
    // becomes a C-point, and 4 and 6 F-points. Without the increment, 4 would
    // become a C-point and 3 an F-point. Without the decrement, 4 would become
    // a C-point next to C-point 3.
    GKO_ASSERT_ARRAY_EQ(
        cf, gko::array<index_type>(exec, {-1, 1, -1, 1, -1, 1, -1}));
    ASSERT_EQ(coarse, 3);
}


TEST_F(Rs, ComputeSocAndRunRsMakesIsolatedPointsFPoints)
{
    // the 1D Laplacian with the Dirichlet point 2 eliminated: 2 has no strong
    // connection, so it needs no C-point and no point needs it as a C-point
    auto A = csr::create(exec);
    A->read({{2.0, -1.0, 0.0, 0.0, 0.0},
             {-1.0, 2.0, 0.0, 0.0, 0.0},
             {0.0, 0.0, 1.0, 0.0, 0.0},
             {0.0, 0.0, 0.0, 2.0, -1.0},
             {0.0, 0.0, 0.0, -1.0, 2.0}});
    gko::array<bool> is_strong(exec, A->get_num_stored_elements());
    gko::array<index_type> lambda(exec, 5);
    gko::array<index_type> cf(exec, 5);
    index_type coarse{};

    gko::kernels::reference::rs::compute_soc_and_run_rs(
        exec, A->get_const_device_view(), 0.5, is_strong, lambda, cf, coarse);

    GKO_ASSERT_ARRAY_EQ(cf, gko::array<index_type>(exec, {1, -1, -1, 1, -1}));
    ASSERT_EQ(coarse, 2);
}


TEST_F(Rs, ComputeSocAndRunRsIgnoresExplicitZeros)
{
    // as above, but the eliminated entries are kept as explicit zeros. A zero
    // coupling is never strong, even in row 2, where it is the largest one.
    auto A = csr::create(exec);
    A->read(gko::matrix_data<value_type, index_type>{gko::dim<2>{5, 5},
                                                     {{0, 0, 2.0},
                                                      {0, 1, -1.0},
                                                      {1, 0, -1.0},
                                                      {1, 1, 2.0},
                                                      {1, 2, 0.0},
                                                      {2, 1, 0.0},
                                                      {2, 2, 1.0},
                                                      {2, 3, 0.0},
                                                      {3, 2, 0.0},
                                                      {3, 3, 2.0},
                                                      {3, 4, -1.0},
                                                      {4, 3, -1.0},
                                                      {4, 4, 2.0}}});
    ASSERT_EQ(A->get_num_stored_elements(), 13);
    gko::array<bool> is_strong(exec, A->get_num_stored_elements());
    gko::array<index_type> lambda(exec, 5);
    gko::array<index_type> cf(exec, 5);
    index_type coarse{};

    gko::kernels::reference::rs::compute_soc_and_run_rs(
        exec, A->get_const_device_view(), 0.5, is_strong, lambda, cf, coarse);

    GKO_ASSERT_ARRAY_EQ(
        is_strong,
        gko::array<bool>(exec, {false, true, true, false, false, false, false,
                                false, false, false, true, true, false}));
    GKO_ASSERT_ARRAY_EQ(cf, gko::array<index_type>(exec, {1, -1, -1, 1, -1}));
    ASSERT_EQ(coarse, 2);
}


TEST_F(Rs, ComputeInterpolationDistributesStrongFNeighborsOverCPoints)
{
    // graph Laplacian (zero row sums) where the F-points 0 and 1 are strong
    // neighbors of each other and couple differently to the C-points 2 and 3
    auto A = csr::create(exec);
    A->read({{3.0, -1.0, -1.0, -1.0},
             {-1.0, 4.0, -2.0, -1.0},
             {-1.0, -2.0, 4.0, -1.0},
             {-1.0, -1.0, -1.0, 3.0}});
    gko::array<bool> is_strong(
        exec, {false, true, true, true, true, false, true, true, true, true,
               false, true, true, true, true, false});
    gko::array<index_type> cf(exec, {-1, -1, 1, 1});
    gko::array<index_type> f2c(exec, {-1, -1, 0, 1});
    auto P = csr::create(exec, gko::dim<2>{4, 2}, 6);
    exec->copy_from(exec, 5, std::vector<index_type>{0, 2, 4, 5, 6}.data(),
                    P->get_row_ptrs());

    gko::kernels::reference::rs::compute_interpolation(
        exec, A->get_const_device_view(), is_strong.get_const_data(), cf,
        f2c.get_const_data(), P->get_device_view());

    // a_01 is distributed over 2 and 3 in proportion to a_12 : a_13 = 2 : 1,
    // and a_10 in proportion to a_02 : a_03 = 1 : 1, so each row sums to one
    GKO_ASSERT_MTX_NEAR(P,
                        l({{5.0 / 9.0, 4.0 / 9.0},
                           {5.0 / 8.0, 3.0 / 8.0},
                           {1.0, 0.0},
                           {0.0, 1.0}}),
                        r<value_type>::value);
}


TEST_F(Rs, ComputeInterpolationLumpsFNeighborWithoutCouplingToCPoints)
{
    // 1D Laplacian with Neumann ends (zero row sums), split C F F C: the
    // F-points 1 and 2 are strong neighbors that share no C-point
    auto A = csr::create(exec);
    A->read({{1.0, -1.0, 0.0, 0.0},
             {-1.0, 2.0, -1.0, 0.0},
             {0.0, -1.0, 2.0, -1.0},
             {0.0, 0.0, -1.0, 1.0}});
    gko::array<bool> is_strong(
        exec, {false, true, true, false, true, true, false, true, true, false});
    gko::array<index_type> cf(exec, {1, -1, -1, 1});
    gko::array<index_type> f2c(exec, {0, -1, -1, 1});
    auto P = csr::create(exec, gko::dim<2>{4, 2}, 4);
    exec->copy_from(exec, 5, std::vector<index_type>{0, 1, 2, 3, 4}.data(),
                    P->get_row_ptrs());

    gko::kernels::reference::rs::compute_interpolation(
        exec, A->get_const_device_view(), is_strong.get_const_data(), cf,
        f2c.get_const_data(), P->get_device_view());

    // a_12 has nowhere to go, so it is added to the diagonal: P keeps constants
    GKO_ASSERT_MTX_NEAR(P, l({{1.0, 0.0}, {1.0, 0.0}, {0.0, 1.0}, {0.0, 1.0}}),
                        r<value_type>::value);
}


TEST_F(Rs, GenerateMgLevelDropsIsolatedPoints)
{
    // the isolated point 2 is an F-point with an empty row in P, so it is not
    // part of the coarse level
    auto A = gko::share(csr::create(exec));
    A->read({{2.0, -1.0, 0.0, 0.0, 0.0},
             {-1.0, 2.0, 0.0, 0.0, 0.0},
             {0.0, 0.0, 1.0, 0.0, 0.0},
             {0.0, 0.0, 0.0, 2.0, -1.0},
             {0.0, 0.0, 0.0, -1.0, 2.0}});
    auto factory = gko::multigrid::Rs<value_type, index_type>::build()
                       .with_strength_threshold(0.5)
                       .on(exec);

    auto mg = factory->generate(A);

    auto P = gko::as<csr>(mg->get_prolong_op());
    GKO_ASSERT_MTX_NEAR(
        P, l({{1.0, 0.0}, {0.5, 0.0}, {0.0, 0.0}, {0.0, 1.0}, {0.0, 0.5}}),
        r<value_type>::value);
    ASSERT_EQ(P->get_const_row_ptrs()[2], P->get_const_row_ptrs()[3]);
    GKO_ASSERT_MTX_NEAR(
        gko::as<csr>(mg->get_restrict_op()),
        l({{1.0, 0.5, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 1.0, 0.5}}),
        r<value_type>::value);
    GKO_ASSERT_MTX_NEAR(gko::as<csr>(mg->get_coarse_op()),
                        l({{1.5, 0.0}, {0.0, 1.5}}), r<value_type>::value);
}


TEST_F(Rs, GenerateMgLevelStopsCoarseningOnDiagonalMatrix)
{
    // every point is isolated, so there is no C-point. The level keeps the
    // size, which stops the coarsening.
    auto A = gko::share(csr::create(exec));
    A->read({{2.0, 0.0, 0.0}, {0.0, 3.0, 0.0}, {0.0, 0.0, 4.0}});
    auto factory = gko::multigrid::Rs<value_type, index_type>::build().on(exec);

    auto mg = factory->generate(A);

    GKO_ASSERT_MTX_NEAR(gko::as<csr>(mg->get_prolong_op()),
                        l({{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}),
                        0.0);
    GKO_ASSERT_MTX_NEAR(gko::as<csr>(mg->get_restrict_op()),
                        l({{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}),
                        0.0);
    GKO_ASSERT_MTX_NEAR(gko::as<csr>(mg->get_coarse_op()), A, 0.0);
}


}  // namespace
