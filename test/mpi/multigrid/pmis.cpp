// SPDX-FileCopyrightText: 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <limits>
#include <memory>
#include <tuple>
#include <vector>

#include <mpi.h>

#include <gtest/gtest.h>

#include <ginkgo/config.hpp>
#include <ginkgo/core/base/array.hpp>
#include <ginkgo/core/base/matrix_data.hpp>
#include <ginkgo/core/base/segmented_array.hpp>
#include <ginkgo/core/distributed/index_map.hpp>
#include <ginkgo/core/distributed/matrix.hpp>
#include <ginkgo/core/distributed/neighborhood_communicator.hpp>
#include <ginkgo/core/distributed/partition.hpp>
#include <ginkgo/core/distributed/row_gatherer.hpp>
#include <ginkgo/core/distributed/vector.hpp>
#include <ginkgo/core/log/convergence.hpp>
#include <ginkgo/core/matrix/coo.hpp>
#include <ginkgo/core/matrix/csr.hpp>
#include <ginkgo/core/matrix/dense.hpp>
#include <ginkgo/core/multigrid/pmis.hpp>
#include <ginkgo/core/solver/cg.hpp>
#include <ginkgo/core/solver/multigrid.hpp>
#include <ginkgo/core/stop/iteration.hpp>
#include <ginkgo/core/stop/residual_norm.hpp>

#include "core/distributed/helpers.hpp"
#include "core/multigrid/pmis_halo.hpp"
#include "core/multigrid/pmis_kernels.hpp"
#include "core/test/utils.hpp"
#include "test/utils/mpi/common_fixture.hpp"


// A_c = R (A P) runs a local csr::spgemm, which has no 64-bit local index
// support on rocSPARSE or on cuSPARSE before CUDA 13. Mirrors the guard in
// test/mpi/distributed/spgemm.cpp; GKO_CUDA_TOOLKIT_VERSION_MAJOR comes from
// this test's CMakeLists, its absence meaning no support.
#if defined(GKO_COMPILING_HIP)
#define GKO_DEVICE_HAS_INT64_SPGEMM 0
#elif defined(GKO_COMPILING_CUDA)
#if defined(GKO_CUDA_TOOLKIT_VERSION_MAJOR) && \
    (GKO_CUDA_TOOLKIT_VERSION_MAJOR >= 13)
#define GKO_DEVICE_HAS_INT64_SPGEMM 1
#else
#define GKO_DEVICE_HAS_INT64_SPGEMM 0
#endif
#else
#define GKO_DEVICE_HAS_INT64_SPGEMM 1
#endif


// The same spgemm has no half or bfloat16 support on hipSPARSE: its csrgemm2
// bindings cover float, double and the two complex types only.
#if defined(GKO_COMPILING_HIP)
#define GKO_DEVICE_HAS_16BIT_SPGEMM 0
#else
#define GKO_DEVICE_HAS_16BIT_SPGEMM 1
#endif


#if !GKO_DEVICE_HAS_16BIT_SPGEMM
#define SKIP_IF_DEVICE_NO_16BIT_SPGEMM(value_type)                             \
    if (std::is_same<gko::remove_complex<value_type>, gko::half>::value ||     \
        std::is_same<gko::remove_complex<value_type>, gko::bfloat16>::value) { \
        GTEST_SKIP() << "distributed spgemm in half or bfloat16 precision is " \
                        "unsupported on this backend (hipSPARSE has no "       \
                        "16-bit spgemm)";                                      \
    }                                                                          \
    static_assert(true,                                                        \
                  "This assert is used to counter the false positive extra "   \
                  "semi-colon warnings")
#else
#define SKIP_IF_DEVICE_NO_16BIT_SPGEMM(value_type)                           \
    static_assert(true,                                                      \
                  "This assert is used to counter the false positive extra " \
                  "semi-colon warnings")
#endif


#if !GKO_DEVICE_HAS_INT64_SPGEMM
#define SKIP_IF_DEVICE_NO_INT64_SPGEMM(local_index_type)                     \
    if (sizeof(local_index_type) > 4) {                                      \
        GTEST_SKIP() << "distributed spgemm with 64-bit local indices is "   \
                        "unsupported on this backend (rocSPARSE has no "     \
                        "64-bit spgemm, cuSPARSE requires CUDA 13)";         \
    }                                                                        \
    static_assert(true,                                                      \
                  "This assert is used to counter the false positive extra " \
                  "semi-colon warnings")
#else
#define SKIP_IF_DEVICE_NO_INT64_SPGEMM(local_index_type)                     \
    static_assert(true,                                                      \
                  "This assert is used to counter the false positive extra " \
                  "semi-colon warnings")
#endif


template <typename ValueLocalGlobalIndexType>
class Pmis : public CommonMpiTestFixture {
protected:
    using value_type = typename std::tuple_element<
        0, decltype(ValueLocalGlobalIndexType())>::type;
    using local_index_type = typename std::tuple_element<
        1, decltype(ValueLocalGlobalIndexType())>::type;
    using global_index_type = typename std::tuple_element<
        2, decltype(ValueLocalGlobalIndexType())>::type;
    using dist_mtx_type =
        gko::experimental::distributed::Matrix<value_type, local_index_type,
                                               global_index_type>;
    using local_matrix_type = gko::matrix::Csr<value_type, local_index_type>;
    using Partition =
        gko::experimental::distributed::Partition<local_index_type,
                                                  global_index_type>;
    using pmis = gko::multigrid::Pmis<value_type, local_index_type>;
    using dist_vec_type = gko::experimental::distributed::Vector<value_type>;
    using local_vec_type = gko::matrix::MultiVector<value_type>;
    using real_type = gko::remove_complex<value_type>;

    // 1D Laplacian: every off-diagonal is strong at the default threshold, so
    // the weights alone decide the splitting
    template <typename IndexType>
    static gko::matrix_data<value_type, IndexType> laplace_data(int n)
    {
        gko::matrix_data<value_type, IndexType> data{gko::dim<2>(n, n)};
        for (int i = 0; i < n; i++) {
            data.nonzeros.emplace_back(i, i, value_type{2});
            if (i > 0) {
                data.nonzeros.emplace_back(i, i - 1, value_type{-1});
            }
            if (i < n - 1) {
                data.nonzeros.emplace_back(i, i + 1, value_type{-1});
            }
        }
        data.sort_row_major();
        return data;
    }

    // A chain whose strongest coupling crosses a rank boundary of the
    // {0, 4, 8, 12} partition, so rows 3, 4, 7 and 8 have their row maximum in
    // the off-diagonal block. Their weak local neighbour is not a strong
    // dependence, but would become one under a diagonal-block-only maximum.
    template <typename IndexType>
    static gko::matrix_data<value_type, IndexType> cross_boundary_data(int n)
    {
        // coupling(i) joins rows i and i + 1
        const auto coupling = [](int i) {
            return (i == 3 || i == 7) ? value_type{-10} : value_type{-1};
        };
        gko::matrix_data<value_type, IndexType> data{gko::dim<2>(n, n)};
        for (int i = 0; i < n; i++) {
            // strictly diagonally dominant
            auto diag = value_type{1};
            if (i > 0) {
                data.nonzeros.emplace_back(i, i - 1, coupling(i - 1));
                diag += gko::abs(coupling(i - 1));
            }
            if (i < n - 1) {
                data.nonzeros.emplace_back(i, i + 1, coupling(i));
                diag += gko::abs(coupling(i));
            }
            data.nonzeros.emplace_back(i, i, diag);
        }
        data.sort_row_major();
        return data;
    }

    template <typename IndexType>
    static gko::matrix_data<value_type, IndexType> banded_dense_data(int n)
    {
        const auto weak = value_type{-1} / value_type{8};
        gko::matrix_data<value_type, IndexType> data{gko::dim<2>(n, n)};
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                const auto dist = i > j ? i - j : j - i;
                if (dist == 0) {
                    data.nonzeros.emplace_back(i, j, value_type{4});
                } else if (dist <= 2) {
                    data.nonzeros.emplace_back(i, j, value_type{-1});
                } else {
                    data.nonzeros.emplace_back(i, j, weak);
                }
            }
        }
        data.sort_row_major();
        return data;
    }

    template <typename IndexType>
    static gko::matrix_data<value_type, IndexType> banded_dense_data_unsorted(
        int n)
    {
        const auto weak = value_type{-1} / value_type{8};
        gko::matrix_data<value_type, IndexType> data{gko::dim<2>(n, n)};
        for (int i = 0; i < n; i++) {
            for (int j = n - 1; j >= 0; j--) {
                const auto dist = i > j ? i - j : j - i;
                if (dist == 0) {
                    data.nonzeros.emplace_back(i, j, value_type{4});
                } else if (dist <= 2) {
                    data.nonzeros.emplace_back(i, j, value_type{-1});
                } else {
                    data.nonzeros.emplace_back(i, j, weak);
                }
            }
        }
        return data;
    }

    std::shared_ptr<dist_mtx_type> build_banded_dense()
    {
        auto mat = gko::share(dist_mtx_type::create(exec, comm));
        mat->read_distributed(
            banded_dense_data<global_index_type>(static_cast<int>(size[0])),
            row_part);
        return mat;
    }

    std::shared_ptr<local_matrix_type> build_banded_dense_serial()
    {
        auto mat = gko::share(local_matrix_type::create(exec));
        mat->read(
            banded_dense_data<local_index_type>(static_cast<int>(size[0])));
        return mat;
    }

    gko::size_type global_nnz(const dist_mtx_type* mat)
    {
        gko::size_type local =
            gko::as<local_matrix_type>(mat->get_diag_matrix())
                ->get_num_stored_elements() +
            gko::as<local_matrix_type>(mat->get_off_diag_matrix())
                ->get_num_stored_elements();
        gko::size_type global = 0;
        comm.all_reduce(ref, &local, &global, 1, MPI_SUM);
        return global;
    }

    std::shared_ptr<dist_mtx_type> build_cross_boundary()
    {
        auto mat = gko::share(dist_mtx_type::create(exec, comm));
        mat->read_distributed(
            cross_boundary_data<global_index_type>(static_cast<int>(size[0])),
            row_part);
        return mat;
    }

    std::shared_ptr<local_matrix_type> build_cross_boundary_serial()
    {
        auto mat = gko::share(local_matrix_type::create(exec));
        mat->read(
            cross_boundary_data<local_index_type>(static_cast<int>(size[0])));
        return mat;
    }

    Pmis() : size{12, 12}
    {
        const int n = static_cast<int>(size[0]);
        auto dist_input = laplace_data<global_index_type>(n);
        auto serial_input = laplace_data<local_index_type>(n);

        // contiguous and rank-ordered, which is what makes the distributed
        // coarse numbering match the serial one
        row_part = Partition::build_from_contiguous(
            exec, gko::array<global_index_type>(
                      exec, I<global_index_type>{0, 4, 8, 12}));
        dist_mat = dist_mtx_type::create(exec, comm);
        dist_mat->read_distributed(dist_input, row_part);

        serial_mat = local_matrix_type::create(exec);
        serial_mat->read(serial_input);

        // a larger stencil for the solve and hierarchy tests, in which 12
        // rows are coarsened away in one level. It follows the stencil used
        // by CgWithMg in test/mpi/solver/solver.cpp.
        const int nb = static_cast<int>(big_size[0]);
        auto big_dist = laplace_data<global_index_type>(nb);
        auto big_serial = laplace_data<local_index_type>(nb);
        gko::matrix_data<value_type, global_index_type> rhs{
            gko::dim<2>(big_size[0], 1)};
        gko::matrix_data<value_type, global_index_type> zero{
            gko::dim<2>(big_size[0], 1)};
        for (int i = 0; i < nb; i++) {
            rhs.nonzeros.emplace_back(i, 0, value_type{1});
            zero.nonzeros.emplace_back(i, 0, value_type{0});
        }
        big_part = Partition::build_from_contiguous(
            exec, gko::array<global_index_type>(
                      exec, I<global_index_type>{0, 32, 64, 96}));
        laplace_mat = dist_mtx_type::create(exec, comm);
        laplace_mat->read_distributed(big_dist, big_part);
        serial_laplace = local_matrix_type::create(exec);
        serial_laplace->read(big_serial);

        const auto nloc =
            static_cast<gko::size_type>(big_part->get_part_size(comm.rank()));
        b = dist_vec_type::create(exec, comm, gko::dim<2>{big_size[0], 1},
                                  gko::dim<2>{nloc, 1});
        b->read_distributed(rhs, big_part);
        x = dist_vec_type::create(exec, comm, gko::dim<2>{big_size[0], 1},
                                  gko::dim<2>{nloc, 1});
        x->read_distributed(zero, big_part);
    }

    // identical multigrid settings for the distributed and the serial run
    template <typename MgLevelFactory>
    static auto mg_settings(MgLevelFactory level)
    {
        return gko::solver::Multigrid::build()
            .with_max_levels(3u)
            .with_min_coarse_rows(8u)
            .with_mg_level(level)
            .with_criteria(gko::stop::Iteration::build().with_max_iters(1u));
    }

    // No smoother: this compares coarse operators, and Multigrid's default
    // Jacobi uses int32 indices, so generating it against a serial
    // Csr<value_type, int64> throws. This is a pre-existing limitation that
    // also reproduces with Pgm.
    template <typename MgLevelFactory>
    auto mg_hierarchy_settings(MgLevelFactory level)
    {
        return gko::solver::Multigrid::build()
            .with_max_levels(3u)
            .with_min_coarse_rows(8u)
            .with_mg_level(level)
            .with_pre_smoother(nullptr)
            .with_mid_smoother(nullptr)
            .with_coarsest_solver(
                gko::solver::Cg<value_type>::build()
                    .with_criteria(
                        gko::stop::Iteration::build().with_max_iters(1u))
                    .on(exec))
            .with_criteria(gko::stop::Iteration::build().with_max_iters(1u));
    }

    // For a contiguous, rank-ordered partition the coarse operator has to
    // agree with the serial one entry for entry on the rows this rank owns:
    // the draw is a pure function of the global index and the measure is
    // accumulated globally, so both runs pick the same C-points.
    void assert_coarse_matches_serial(const gko::LinOp* dist_coarse_op,
                                      const gko::LinOp* serial_coarse_op)
    {
        using entry = std::tuple<gko::size_type, gko::size_type, value_type>;
        auto dist_coarse = gko::as<dist_mtx_type>(dist_coarse_op);
        auto serial_coarse = gko::as<local_matrix_type>(serial_coarse_op);
        ASSERT_EQ(dist_coarse->get_size()[0], serial_coarse->get_size()[0]);

        // write() emits only the rows this rank owns, with global indices
        gko::matrix_data<value_type, global_index_type> dist_data;
        dist_coarse->write(dist_data);
        gko::matrix_data<value_type, local_index_type> serial_data;
        serial_coarse->write(serial_data);

        auto n_local =
            gko::as<local_matrix_type>(dist_coarse->get_diag_matrix())
                ->get_size()[0];
        gko::size_type scan = 0;
        comm.scan(ref, &n_local, &scan, 1, MPI_SUM);
        const auto offset = scan - n_local;

        std::vector<entry> mine;
        std::vector<entry> theirs;
        for (const auto& e : dist_data.nonzeros) {
            mine.emplace_back(static_cast<gko::size_type>(e.row),
                              static_cast<gko::size_type>(e.column), e.value);
        }
        for (const auto& e : serial_data.nonzeros) {
            const auto r = static_cast<gko::size_type>(e.row);
            if (r >= offset && r < offset + n_local) {
                theirs.emplace_back(r, static_cast<gko::size_type>(e.column),
                                    e.value);
            }
        }
        auto by_position = [](const entry& a, const entry& b) {
            return std::tie(std::get<0>(a), std::get<1>(a)) <
                   std::tie(std::get<0>(b), std::get<1>(b));
        };
        std::sort(mine.begin(), mine.end(), by_position);
        std::sort(theirs.begin(), theirs.end(), by_position);

        // a rank may own no rows, but across all ranks at least one entry
        // has to be compared
        gko::size_type local_entries = mine.size();
        gko::size_type global_entries = 0;
        comm.all_reduce(ref, &local_entries, &global_entries, 1, MPI_SUM);
        ASSERT_GT(global_entries, 0);
        ASSERT_EQ(mine.size(), theirs.size());
        for (gko::size_type i = 0; i < mine.size(); i++) {
            ASSERT_EQ(std::get<0>(mine[i]), std::get<0>(theirs[i]));
            ASSERT_EQ(std::get<1>(mine[i]), std::get<1>(theirs[i]));
            ASSERT_NEAR(gko::abs(std::get<2>(mine[i]) - std::get<2>(theirs[i])),
                        0.0, r<value_type>::value);
        }
    }

    struct host_rows {
        std::unique_ptr<local_matrix_type> diag;
        std::unique_ptr<local_matrix_type> off_diag;

        gko::size_type num_rows() const { return diag->get_size()[0]; }

        gko::size_type row_nnz(gko::size_type row) const
        {
            return static_cast<gko::size_type>(
                       diag->get_const_row_ptrs()[row + 1] -
                       diag->get_const_row_ptrs()[row]) +
                   static_cast<gko::size_type>(
                       off_diag->get_const_row_ptrs()[row + 1] -
                       off_diag->get_const_row_ptrs()[row]);
        }

        real_type row_abs_sum(gko::size_type row) const
        {
            auto sum = gko::zero<real_type>();
            for (auto k = diag->get_const_row_ptrs()[row];
                 k < diag->get_const_row_ptrs()[row + 1]; k++) {
                sum += gko::abs(diag->get_const_values()[k]);
            }
            for (auto k = off_diag->get_const_row_ptrs()[row];
                 k < off_diag->get_const_row_ptrs()[row + 1]; k++) {
                sum += gko::abs(off_diag->get_const_values()[k]);
            }
            return sum;
        }

        value_type row_sum(gko::size_type row) const
        {
            auto sum = gko::zero<value_type>();
            for (auto k = diag->get_const_row_ptrs()[row];
                 k < diag->get_const_row_ptrs()[row + 1]; k++) {
                sum += diag->get_const_values()[k];
            }
            for (auto k = off_diag->get_const_row_ptrs()[row];
                 k < off_diag->get_const_row_ptrs()[row + 1]; k++) {
                sum += off_diag->get_const_values()[k];
            }
            return sum;
        }
    };

    host_rows local_rows_of(const gko::LinOp* op)
    {
        auto mat = gko::as<dist_mtx_type>(op);
        return {
            gko::clone(ref, gko::as<local_matrix_type>(mat->get_diag_matrix())),
            gko::clone(ref,
                       gko::as<local_matrix_type>(mat->get_off_diag_matrix()))};
    }

    static void assert_csr_identical(const local_matrix_type* expected,
                                     const local_matrix_type* actual,
                                     const char* what)
    {
        ASSERT_EQ(actual->get_size(), expected->get_size()) << what;
        ASSERT_EQ(actual->get_num_stored_elements(),
                  expected->get_num_stored_elements())
            << what;
        for (gko::size_type i = 0; i <= expected->get_size()[0]; i++) {
            ASSERT_EQ(actual->get_const_row_ptrs()[i],
                      expected->get_const_row_ptrs()[i])
                << what << " row_ptrs[" << i << "]";
        }
        for (gko::size_type k = 0; k < expected->get_num_stored_elements();
             k++) {
            ASSERT_EQ(actual->get_const_col_idxs()[k],
                      expected->get_const_col_idxs()[k])
                << what << " col_idxs[" << k << "]";
            ASSERT_EQ(actual->get_const_values()[k],
                      expected->get_const_values()[k])
                << what << " values[" << k << "]";
        }
    }

    void SetUp() override { ASSERT_EQ(comm.size(), 3); }

    gko::dim<2> size;
    std::shared_ptr<Partition> row_part;
    std::shared_ptr<dist_mtx_type> dist_mat;
    std::shared_ptr<local_matrix_type> serial_mat;

    gko::dim<2> big_size{96, 96};
    std::shared_ptr<Partition> big_part;
    std::shared_ptr<dist_mtx_type> laplace_mat;
    std::shared_ptr<local_matrix_type> serial_laplace;
    std::shared_ptr<dist_vec_type> b;
    std::shared_ptr<dist_vec_type> x;
};

TYPED_TEST_SUITE(Pmis, gko::test::ValueLocalGlobalIndexTypes,
                 TupleTypenameNameGenerator);


TYPED_TEST(Pmis, CanGenerateFromDistributedMatrix)
{
    SKIP_IF_DEVICE_NO_INT64_SPGEMM(typename TestFixture::local_index_type);
    SKIP_IF_DEVICE_NO_16BIT_SPGEMM(typename TestFixture::value_type);
    using pmis = typename TestFixture::pmis;
    using dist_mtx_type = typename TestFixture::dist_mtx_type;

    auto level = pmis::build().on(this->exec)->generate(this->dist_mat);

    auto prolong = gko::as<dist_mtx_type>(level->get_prolong_op());
    auto restrict_op = gko::as<dist_mtx_type>(level->get_restrict_op());
    auto coarse = gko::as<dist_mtx_type>(level->get_coarse_op());
    const auto n_coarse = coarse->get_size()[0];
    ASSERT_GT(n_coarse, 0);
    ASSERT_LT(n_coarse, this->size[0]);
    ASSERT_EQ(prolong->get_size(), gko::dim<2>(this->size[0], n_coarse));
    ASSERT_EQ(restrict_op->get_size(), gko::dim<2>(n_coarse, this->size[0]));
    ASSERT_EQ(coarse->get_size(), gko::dim<2>(n_coarse, n_coarse));
}


TYPED_TEST(Pmis, LaplaceProlongationHasNoEmptyRows)
{
    SKIP_IF_DEVICE_NO_INT64_SPGEMM(typename TestFixture::local_index_type);
    SKIP_IF_DEVICE_NO_16BIT_SPGEMM(typename TestFixture::value_type);
    using pmis = typename TestFixture::pmis;
    using dist_mtx_type = typename TestFixture::dist_mtx_type;
    using local_matrix_type = typename TestFixture::local_matrix_type;

    auto level = pmis::build().on(this->exec)->generate(this->dist_mat);

    auto p = gko::as<dist_mtx_type>(level->get_prolong_op());
    auto host_diag =
        gko::clone(this->ref, gko::as<local_matrix_type>(p->get_diag_matrix()));
    auto host_off = gko::clone(
        this->ref, gko::as<local_matrix_type>(p->get_off_diag_matrix()));
    // PMIS does not guarantee a strong C-neighbour for every F-point in
    // general, but on the 1D Laplacian every F-point has one
    for (gko::size_type row = 0; row < host_diag->get_size()[0]; row++) {
        const auto n_diag = host_diag->get_const_row_ptrs()[row + 1] -
                            host_diag->get_const_row_ptrs()[row];
        const auto n_off = host_off->get_const_row_ptrs()[row + 1] -
                           host_off->get_const_row_ptrs()[row];
        ASSERT_GT(n_diag + n_off, 0)
            << "row " << row << " has no coarse parent";
    }
}


TYPED_TEST(Pmis, DistributedCoarseOperatorMatchesSerial)
{
    SKIP_IF_DEVICE_NO_INT64_SPGEMM(typename TestFixture::local_index_type);
    SKIP_IF_DEVICE_NO_16BIT_SPGEMM(typename TestFixture::value_type);
    using pmis = typename TestFixture::pmis;

    auto dist_level = pmis::build().on(this->exec)->generate(this->dist_mat);
    auto serial_level =
        pmis::build().on(this->exec)->generate(this->serial_mat);

    this->assert_coarse_matches_serial(dist_level->get_coarse_op().get(),
                                       serial_level->get_coarse_op().get());
}


TYPED_TEST(Pmis, RowMaximumSpansBothBlocks)
{
    SKIP_IF_DEVICE_NO_INT64_SPGEMM(typename TestFixture::local_index_type);
    SKIP_IF_DEVICE_NO_16BIT_SPGEMM(typename TestFixture::value_type);
    using value_type = typename TestFixture::value_type;
    using global_index_type = typename TestFixture::global_index_type;
    using local_index_type = typename TestFixture::local_index_type;
    using local_matrix_type = typename TestFixture::local_matrix_type;
    using dist_mtx_type = typename TestFixture::dist_mtx_type;
    using pmis = typename TestFixture::pmis;
    const int n = static_cast<int>(this->size[0]);
    // rows 3, 4, 7 and 8 hold their largest off-diagonal entry in the
    // off-diagonal block, so a truncated row maximum would call their weak
    // local neighbour strong and coarsen differently
    auto cross_dist = gko::share(dist_mtx_type::create(this->exec, this->comm));
    cross_dist->read_distributed(
        TestFixture::template cross_boundary_data<global_index_type>(n),
        this->row_part);
    auto cross_serial = gko::share(local_matrix_type::create(this->exec));
    cross_serial->read(
        TestFixture::template cross_boundary_data<local_index_type>(n));

    auto dist_level = pmis::build().on(this->exec)->generate(cross_dist);
    auto serial_level = pmis::build().on(this->exec)->generate(cross_serial);

    this->assert_coarse_matches_serial(dist_level->get_coarse_op().get(),
                                       serial_level->get_coarse_op().get());
}


TYPED_TEST(Pmis, WorksWithAnEmptyLocalRange)
{
    SKIP_IF_DEVICE_NO_INT64_SPGEMM(typename TestFixture::local_index_type);
    SKIP_IF_DEVICE_NO_16BIT_SPGEMM(typename TestFixture::value_type);
    using global_index_type = typename TestFixture::global_index_type;
    using local_index_type = typename TestFixture::local_index_type;
    using local_matrix_type = typename TestFixture::local_matrix_type;
    using dist_mtx_type = typename TestFixture::dist_mtx_type;
    using Partition = typename TestFixture::Partition;
    using pmis = typename TestFixture::pmis;
    const int n = static_cast<int>(this->size[0]);
    // rank 0 owns no rows: zero-length prefix sums, an empty halo and an
    // empty share of the coarse partition, while still participating in every
    // collective
    auto skewed = gko::share(Partition::build_from_contiguous(
        this->exec, gko::array<global_index_type>(
                        this->exec, I<global_index_type>{0, 0, 6, 12})));
    auto skewed_dist =
        gko::share(dist_mtx_type::create(this->exec, this->comm));
    skewed_dist->read_distributed(
        TestFixture::template laplace_data<global_index_type>(n), skewed);
    auto serial = gko::share(local_matrix_type::create(this->exec));
    serial->read(TestFixture::template laplace_data<local_index_type>(n));

    auto dist_level = pmis::build().on(this->exec)->generate(skewed_dist);
    auto serial_level = pmis::build().on(this->exec)->generate(serial);

    // still contiguous and rank-ordered, so the numbering matches the serial
    // one
    this->assert_coarse_matches_serial(dist_level->get_coarse_op().get(),
                                       serial_level->get_coarse_op().get());
    // P keeps the share of the empty rank empty while spanning all rows
    auto p = gko::as<dist_mtx_type>(dist_level->get_prolong_op());
    auto p_diag = gko::as<local_matrix_type>(p->get_diag_matrix());
    ASSERT_EQ(p->get_size()[0], this->size[0]);
    ASSERT_EQ(p_diag->get_size()[0], this->comm.rank() == 0 ? 0u : 6u);
}


TYPED_TEST(Pmis, ThrowsOnDifferentRowAndColumnPartitions)
{
    using global_index_type = typename TestFixture::global_index_type;
    using dist_mtx_type = typename TestFixture::dist_mtx_type;
    using Partition = typename TestFixture::Partition;
    using pmis = typename TestFixture::pmis;
    const int n = static_cast<int>(this->size[0]);
    // rank 0 gets a 4 x 6 diagonal block
    auto col_part = gko::share(Partition::build_from_contiguous(
        this->exec, gko::array<global_index_type>(
                        this->exec, I<global_index_type>{0, 6, 8, 12})));
    auto mat = gko::share(dist_mtx_type::create(this->exec, this->comm));
    mat->read_distributed(
        TestFixture::template laplace_data<global_index_type>(n),
        this->row_part, col_part);

    ASSERT_THROW(pmis::build().on(this->exec)->generate(mat),
                 gko::InvalidStateError);
}


TYPED_TEST(Pmis, CanGenerateFromOtherPrecision)
{
    SKIP_IF_DEVICE_NO_INT64_SPGEMM(typename TestFixture::local_index_type);
    SKIP_IF_DEVICE_NO_16BIT_SPGEMM(typename TestFixture::value_type);
    using value_type = typename TestFixture::value_type;
    using local_index_type = typename TestFixture::local_index_type;
    using global_index_type = typename TestFixture::global_index_type;
    using dist_mtx_type = typename TestFixture::dist_mtx_type;
    using other_dist_mtx_type = gko::experimental::distributed::Matrix<
        gko::next_precision<value_type>, local_index_type, global_index_type>;
    using pmis = typename TestFixture::pmis;
    // the stencil entries are exact in every precision
    auto other =
        gko::share(other_dist_mtx_type::create(this->exec, this->comm));
    this->dist_mat->convert_to(other.get());

    auto dist_level = pmis::build().on(this->exec)->generate(other);
    auto serial_level =
        pmis::build().on(this->exec)->generate(this->serial_mat);

    ASSERT_NO_THROW(gko::as<dist_mtx_type>(dist_level->get_fine_op()));
    this->assert_coarse_matches_serial(dist_level->get_coarse_op().get(),
                                       serial_level->get_coarse_op().get());
}


TYPED_TEST(Pmis, CanGenerateFromNonCsrLocalMatrices)
{
    SKIP_IF_DEVICE_NO_INT64_SPGEMM(typename TestFixture::local_index_type);
    SKIP_IF_DEVICE_NO_16BIT_SPGEMM(typename TestFixture::value_type);
    using value_type = typename TestFixture::value_type;
    using local_index_type = typename TestFixture::local_index_type;
    using global_index_type = typename TestFixture::global_index_type;
    using dist_mtx_type = typename TestFixture::dist_mtx_type;
    using pmis = typename TestFixture::pmis;
    const int n = static_cast<int>(this->size[0]);
    auto coo_dist = gko::share(dist_mtx_type::create(
        this->exec, this->comm,
        gko::matrix::Coo<value_type, local_index_type>::create(this->exec)));
    coo_dist->read_distributed(
        TestFixture::template laplace_data<global_index_type>(n),
        this->row_part);

    auto dist_level = pmis::build().on(this->exec)->generate(coo_dist);
    auto serial_level =
        pmis::build().on(this->exec)->generate(this->serial_mat);

    this->assert_coarse_matches_serial(dist_level->get_coarse_op().get(),
                                       serial_level->get_coarse_op().get());
}


TYPED_TEST(Pmis, CanGenerateFromIndexMapConstructedMatrix)
{
    SKIP_IF_DEVICE_NO_INT64_SPGEMM(typename TestFixture::local_index_type);
    SKIP_IF_DEVICE_NO_16BIT_SPGEMM(typename TestFixture::value_type);
    using value_type = typename TestFixture::value_type;
    using local_index_type = typename TestFixture::local_index_type;
    using global_index_type = typename TestFixture::global_index_type;
    using local_matrix_type = typename TestFixture::local_matrix_type;
    using dist_mtx_type = typename TestFixture::dist_mtx_type;
    using pmis = typename TestFixture::pmis;
    using map_type =
        gko::experimental::distributed::index_map<local_index_type,
                                                  global_index_type>;
    const auto rank = this->comm.rank();
    const auto data = TestFixture::template laplace_data<global_index_type>(
        static_cast<int>(this->size[0]));
    const auto bounds = this->row_part->get_range_bounds();
    const auto begin = this->exec->copy_val_to_host(bounds + rank);
    const auto end = this->exec->copy_val_to_host(bounds + rank + 1);
    const auto is_local = [&](global_index_type idx) {
        return idx >= begin && idx < end;
    };
    std::vector<global_index_type> remote;
    for (const auto& nz : data.nonzeros) {
        if (is_local(nz.row) && !is_local(nz.column)) {
            remote.push_back(nz.column);
        }
    }
    std::sort(remote.begin(), remote.end());
    remote.erase(std::unique(remote.begin(), remote.end()), remote.end());
    const auto n_loc = static_cast<gko::size_type>(end - begin);
    gko::matrix_data<value_type, local_index_type> diag_data{
        gko::dim<2>{n_loc, n_loc}};
    gko::matrix_data<value_type, local_index_type> off_diag_data{
        gko::dim<2>{n_loc, remote.size()}};
    for (const auto& nz : data.nonzeros) {
        if (!is_local(nz.row)) {
            continue;
        }
        const auto row = static_cast<local_index_type>(nz.row - begin);
        if (is_local(nz.column)) {
            diag_data.nonzeros.emplace_back(
                row, static_cast<local_index_type>(nz.column - begin),
                nz.value);
        } else {
            // the index map orders remote indices by owner, then global index
            off_diag_data.nonzeros.emplace_back(
                row,
                static_cast<local_index_type>(
                    std::lower_bound(remote.begin(), remote.end(), nz.column) -
                    remote.begin()),
                nz.value);
        }
    }
    auto diag = gko::share(local_matrix_type::create(this->exec));
    diag->read(diag_data);
    auto off_diag = gko::share(
        gko::matrix::Coo<value_type, local_index_type>::create(this->exec));
    off_diag->read(off_diag_data);
    auto mat = gko::share(dist_mtx_type::create(
        this->exec, this->comm,
        map_type{this->exec, this->row_part, rank,
                 gko::array<global_index_type>{this->exec, remote.begin(),
                                               remote.end()}},
        diag, off_diag));

    auto dist_level = pmis::build().on(this->exec)->generate(mat);
    auto serial_level =
        pmis::build().on(this->exec)->generate(this->serial_mat);

    this->assert_coarse_matches_serial(dist_level->get_coarse_op().get(),
                                       serial_level->get_coarse_op().get());
}


#if !GINKGO_HAVE_OPENMPI_PRE_4_1_X
TYPED_TEST(Pmis, KeepsCollectiveCommunicatorType)
{
    SKIP_IF_DEVICE_NO_INT64_SPGEMM(typename TestFixture::local_index_type);
    SKIP_IF_DEVICE_NO_16BIT_SPGEMM(typename TestFixture::value_type);
    using local_index_type = typename TestFixture::local_index_type;
    using global_index_type = typename TestFixture::global_index_type;
    using dist_mtx_type = typename TestFixture::dist_mtx_type;
    using pmis = typename TestFixture::pmis;
    using row_gatherer_type =
        gko::experimental::distributed::RowGatherer<local_index_type>;
    using neighborhood_type = gko::experimental::mpi::NeighborhoodCommunicator;
    const int n = static_cast<int>(this->size[0]);
    auto mat = gko::share(dist_mtx_type::create(
        this->exec,
        gko::share(row_gatherer_type::create(
            this->exec, std::make_shared<neighborhood_type>(this->comm)))));
    mat->read_distributed(
        TestFixture::template laplace_data<global_index_type>(n),
        this->row_part);

    auto level = pmis::build().on(this->exec)->generate(mat);

    for (auto op : {level->get_prolong_op(), level->get_restrict_op(),
                    level->get_coarse_op()}) {
        ASSERT_NE(dynamic_cast<const neighborhood_type*>(
                      gko::as<dist_mtx_type>(op)
                          ->get_row_gatherer()
                          ->get_collective_communicator()
                          .get()),
                  nullptr);
    }
}
#endif


TYPED_TEST(Pmis, DistributedMultigridPreconditionedCgConverges)
{
    SKIP_IF_DEVICE_NO_INT64_SPGEMM(typename TestFixture::local_index_type);
    SKIP_IF_DEVICE_NO_16BIT_SPGEMM(typename TestFixture::value_type);
    using value_type = typename TestFixture::value_type;
    // the true residual of this problem does not drop below ||b|| in half or
    // bfloat16
    SKIP_IF_HALF(value_type);
    SKIP_IF_BFLOAT16(value_type);
    using real_type = typename TestFixture::real_type;
    using local_vec_type = typename TestFixture::local_vec_type;
    using pmis = typename TestFixture::pmis;
    using cg = gko::solver::Cg<value_type>;
    const auto tol = r<value_type>::value * real_type{1e3};
    auto logger = gko::share(gko::log::Convergence<value_type>::create());

    auto solver =
        cg::build()
            .with_criteria(gko::stop::Iteration::build().with_max_iters(100u),
                           gko::stop::ResidualNorm<value_type>::build()
                               .with_baseline(gko::stop::mode::rhs_norm)
                               .with_reduction_factor(tol))
            .with_preconditioner(gko::share(
                TestFixture::mg_settings(pmis::build()).on(this->exec)))
            .on(this->exec)
            ->generate(this->laplace_mat);
    auto residual = gko::clone(this->b);
    auto one = gko::initialize<local_vec_type>({value_type{1}}, this->exec);
    auto neg_one =
        gko::initialize<local_vec_type>({value_type{-1}}, this->exec);
    auto res_norm = gko::initialize<gko::matrix::MultiVector<real_type>>(
        {real_type{0}}, this->exec);
    auto rhs_norm = gko::initialize<gko::matrix::MultiVector<real_type>>(
        {real_type{0}}, this->exec);
    solver->add_logger(logger);

    solver->apply(this->b, this->x);

    // residual = b - A x, measured relative to ||b||
    this->laplace_mat->apply(neg_one, this->x, one, residual);
    residual->compute_norm2(res_norm);
    this->b->compute_norm2(rhs_norm);
    const auto rel =
        this->exec->copy_val_to_host(res_norm->get_const_values()) /
        this->exec->copy_val_to_host(rhs_norm->get_const_values());
    ASSERT_LT(rel, tol * real_type{10});
    // unpreconditioned CG needs 48 iterations here
    ASSERT_LT(logger->get_num_iterations(), 40u);
}


TYPED_TEST(Pmis, HierarchyIsIndependentOfRankCount)
{
    SKIP_IF_DEVICE_NO_INT64_SPGEMM(typename TestFixture::local_index_type);
    SKIP_IF_DEVICE_NO_16BIT_SPGEMM(typename TestFixture::value_type);
    using pmis = typename TestFixture::pmis;
    using dist_mtx_type = typename TestFixture::dist_mtx_type;
    using local_matrix_type = typename TestFixture::local_matrix_type;

    auto dist_mg = this->mg_hierarchy_settings(pmis::build())
                       .on(this->exec)
                       ->generate(this->laplace_mat);
    auto serial_mg = this->mg_hierarchy_settings(pmis::build())
                         .on(this->exec)
                         ->generate(this->serial_laplace);

    auto dist_levels = dist_mg->get_mg_level_list();
    auto serial_levels = serial_mg->get_mg_level_list();
    // a hierarchy that stopped at level 0 would pass vacuously
    ASSERT_GE(dist_levels.size(), 2);
    ASSERT_EQ(dist_levels.size(), serial_levels.size());
    for (gko::size_type lvl = 0; lvl < dist_levels.size(); lvl++) {
        auto d_coarse =
            gko::as<dist_mtx_type>(dist_levels.at(lvl)->get_coarse_op());
        auto s_coarse =
            gko::as<local_matrix_type>(serial_levels.at(lvl)->get_coarse_op());
        // same number of coarse points at every level
        ASSERT_EQ(d_coarse->get_size(), s_coarse->get_size())
            << "level " << lvl;
        // the same global nnz, so the operator complexity matches as well
        gko::size_type local_nnz =
            gko::as<local_matrix_type>(d_coarse->get_diag_matrix())
                ->get_num_stored_elements() +
            gko::as<local_matrix_type>(d_coarse->get_off_diag_matrix())
                ->get_num_stored_elements();
        gko::size_type global_nnz = 0;
        this->comm.all_reduce(this->ref, &local_nnz, &global_nnz, 1, MPI_SUM);
        ASSERT_EQ(global_nnz, s_coarse->get_num_stored_elements())
            << "level " << lvl;
    }
}


TYPED_TEST(Pmis, CombinedIndexSpacePlacesNonLocalAfterLocal)
{
    using global_index_type = typename TestFixture::global_index_type;
    using local_index_type = typename TestFixture::local_index_type;

    const auto& imap = this->dist_mat->get_index_map();
    const auto n_loc = imap.get_local_size();
    const auto n_halo = imap.get_non_local_size();

    gko::segmented_array<global_index_type> host_remote(
        this->ref, imap.get_remote_global_idxs());
    ASSERT_EQ(host_remote.get_size(), n_halo);
    gko::array<global_index_type> remote_global(
        this->exec, host_remote.get_const_flat_data(),
        host_remote.get_const_flat_data() + host_remote.get_size());

    auto mapped = imap.map_to_local(
        remote_global, gko::experimental::distributed::index_space::combined);
    gko::array<local_index_type> host_mapped(this->ref, mapped);

    for (gko::size_type j = 0; j < n_halo; j++) {
        ASSERT_EQ(host_mapped.get_const_data()[j],
                  static_cast<local_index_type>(n_loc + j))
            << "non-local index " << j;
    }
}


TYPED_TEST(Pmis, HaloNegScaleBroadcastMatchesOwner)
{
    using value_type = typename TestFixture::value_type;
    using real_type = typename TestFixture::real_type;
    using global_index_type = typename TestFixture::global_index_type;
    using local_index_type = typename TestFixture::local_index_type;
    using local_matrix_type = typename TestFixture::local_matrix_type;

    const auto n = this->serial_mat->get_size()[0];
    gko::array<real_type> ref_neg_scale(this->ref, n);
    gko::array<real_type> ref_row_sum(this->ref, n);
    gko::array<real_type> ref_diag_abs(this->ref, n);
    ref_neg_scale.fill(gko::zero<real_type>());
    ref_row_sum.fill(gko::zero<real_type>());
    ref_diag_abs.fill(gko::zero<real_type>());
    auto serial_ref = gko::clone(this->ref, this->serial_mat);
    gko::kernels::reference::pmis::compute_row_scales(
        this->ref, serial_ref.get(), true, ref_neg_scale.get_data(),
        ref_row_sum.get_data(), ref_diag_abs.get_data());

    auto diag = gko::clone(this->ref, gko::as<local_matrix_type>(
                                          this->dist_mat->get_diag_matrix()));
    auto off_diag = gko::clone(
        this->ref,
        gko::as<local_matrix_type>(this->dist_mat->get_off_diag_matrix()));
    const auto n_loc = diag->get_size()[0];
    const auto n_halo = off_diag->get_size()[1];
    const auto n_ext = n_loc + n_halo;
    gko::array<real_type> neg_scale(this->ref, n_ext);
    gko::array<real_type> row_sum(this->ref, n_ext);
    gko::array<real_type> diag_abs(this->ref, n_ext);
    neg_scale.fill(gko::zero<real_type>());
    row_sum.fill(gko::zero<real_type>());
    diag_abs.fill(gko::zero<real_type>());
    gko::kernels::reference::pmis::compute_row_scales(
        this->ref, diag.get(), true, neg_scale.get_data(), row_sum.get_data(),
        diag_abs.get_data());
    gko::kernels::reference::pmis::compute_row_scales(
        this->ref, off_diag.get(), false, neg_scale.get_data(),
        row_sum.get_data(), diag_abs.get_data());

    auto row_gatherer = this->dist_mat->get_row_gatherer();
    auto coll_comm = row_gatherer->get_collective_communicator();
    const auto n_send = row_gatherer->get_num_send_idxs();
    gko::array<local_index_type> send_idxs(this->ref, n_send);
    this->ref->copy_from(row_gatherer->get_executor(), n_send,
                         row_gatherer->get_const_send_idxs(),
                         send_idxs.get_data());
    gko::array<real_type> send_buffer(this->ref, n_send);
    for (gko::size_type i = 0; i < n_send; i++) {
        send_buffer.get_data()[i] =
            neg_scale.get_const_data()[send_idxs.get_const_data()[i]];
    }
    auto recv = gko::experimental::distributed::detail::exchange_with_neighbors(
        this->ref, this->comm, coll_comm.get(), send_buffer);
    ASSERT_EQ(recv.get_size(), n_halo);
    this->ref->copy_from(this->ref, n_halo, recv.get_const_data(),
                         neg_scale.get_data() + n_loc);

    const auto& imap = this->dist_mat->get_index_map();
    gko::segmented_array<global_index_type> host_remote(
        this->ref, imap.get_remote_global_idxs());
    ASSERT_EQ(host_remote.get_size(), n_halo);
    for (gko::size_type j = 0; j < n_halo; j++) {
        const auto g =
            static_cast<gko::size_type>(host_remote.get_const_flat_data()[j]);
        ASSERT_LT(g, n);
        ASSERT_NEAR(neg_scale.get_const_data()[n_loc + j],
                    ref_neg_scale.get_const_data()[g], r<value_type>::value)
            << "halo local index " << j << ", global row " << g;
    }
}


TYPED_TEST(Pmis, FetchHaloRowsDropsSecondHopColumnsAndSortsSurvivors)
{
    using global_index_type = typename TestFixture::global_index_type;
    using local_matrix_type = typename TestFixture::local_matrix_type;

    auto cross_dist = this->build_cross_boundary();
    auto serial_host =
        gko::clone(this->ref, this->build_cross_boundary_serial());
    auto diag = gko::as<local_matrix_type>(cross_dist->get_diag_matrix());
    auto off_diag =
        gko::as<local_matrix_type>(cross_dist->get_off_diag_matrix());
    auto row_gatherer = cross_dist->get_row_gatherer();
    const auto n_loc = diag->get_size()[0];
    const auto n_halo = off_diag->get_size()[1];
    const auto n_ext = n_loc + n_halo;

    auto halo_rows = gko::multigrid::pmis::fetch_halo_rows(
        this->exec, row_gatherer->get_collective_communicator().get(),
        cross_dist->get_index_map(), diag.get(), off_diag.get(),
        row_gatherer->get_const_send_idxs(), row_gatherer->get_num_send_idxs());

    ASSERT_EQ(halo_rows->get_size(), gko::dim<2>(n_halo, n_ext));
    ASSERT_TRUE(halo_rows->is_sorted_by_column_index());
    auto host_halo = gko::clone(this->ref, halo_rows);
    for (gko::size_type k = 0; k < host_halo->get_num_stored_elements(); k++) {
        const auto col = host_halo->get_const_col_idxs()[k];
        ASSERT_GE(col, 0);
        ASSERT_LT(static_cast<gko::size_type>(col), n_ext);
    }

    const gko::size_type expected_halo[] = {1, 2, 1};
    const gko::size_type expected_kept[] = {2, 4, 2};
    const gko::size_type expected_dropped[] = {1, 2, 1};
    const auto rank = static_cast<gko::size_type>(this->comm.rank());
    ASSERT_EQ(n_halo, expected_halo[rank]);
    ASSERT_EQ(halo_rows->get_num_stored_elements(), expected_kept[rank]);

    gko::segmented_array<global_index_type> host_remote(
        this->ref, cross_dist->get_index_map().get_remote_global_idxs());
    ASSERT_EQ(host_remote.get_size(), n_halo);
    const auto s_row_ptrs = serial_host->get_const_row_ptrs();
    gko::size_type owner_nnz = 0;
    for (gko::size_type j = 0; j < n_halo; j++) {
        const auto g =
            static_cast<gko::size_type>(host_remote.get_const_flat_data()[j]);
        owner_nnz +=
            static_cast<gko::size_type>(s_row_ptrs[g + 1] - s_row_ptrs[g]);
    }
    gko::size_type dropped = owner_nnz - halo_rows->get_num_stored_elements();
    ASSERT_EQ(dropped, expected_dropped[rank]);
    gko::size_type global_dropped = 0;
    this->comm.all_reduce(this->ref, &dropped, &global_dropped, 1, MPI_SUM);
    ASSERT_EQ(global_dropped, gko::size_type{4});
}


TYPED_TEST(Pmis, FetchedHaloRowEntriesMatchTheOwnersRow)
{
    using value_type = typename TestFixture::value_type;
    using global_index_type = typename TestFixture::global_index_type;
    using local_index_type = typename TestFixture::local_index_type;
    using local_matrix_type = typename TestFixture::local_matrix_type;

    auto cross_dist = this->build_cross_boundary();
    auto serial_host =
        gko::clone(this->ref, this->build_cross_boundary_serial());
    auto diag = gko::as<local_matrix_type>(cross_dist->get_diag_matrix());
    auto off_diag =
        gko::as<local_matrix_type>(cross_dist->get_off_diag_matrix());
    auto row_gatherer = cross_dist->get_row_gatherer();
    const auto n_halo = off_diag->get_size()[1];

    auto halo_rows = gko::multigrid::pmis::fetch_halo_rows(
        this->exec, row_gatherer->get_collective_communicator().get(),
        cross_dist->get_index_map(), diag.get(), off_diag.get(),
        row_gatherer->get_const_send_idxs(), row_gatherer->get_num_send_idxs());

    auto host_halo = gko::clone(this->ref, halo_rows);
    const auto nnz = host_halo->get_num_stored_elements();
    ASSERT_GT(nnz, 0);
    const auto& imap = cross_dist->get_index_map();
    gko::array<local_index_type> cols(this->exec,
                                      host_halo->get_const_col_idxs(),
                                      host_halo->get_const_col_idxs() + nnz);
    const auto global_cols_dev = imap.map_to_global(
        cols, gko::experimental::distributed::index_space::combined);
    gko::array<global_index_type> global_cols(this->ref, global_cols_dev);
    gko::segmented_array<global_index_type> host_remote(
        this->ref, imap.get_remote_global_idxs());

    const auto s_row_ptrs = serial_host->get_const_row_ptrs();
    const auto s_col_idxs = serial_host->get_const_col_idxs();
    const auto s_values = serial_host->get_const_values();
    for (gko::size_type j = 0; j < n_halo; j++) {
        const auto g =
            static_cast<gko::size_type>(host_remote.get_const_flat_data()[j]);
        bool saw_diagonal = false;
        for (auto k = host_halo->get_const_row_ptrs()[j];
             k < host_halo->get_const_row_ptrs()[j + 1]; k++) {
            const auto gc =
                static_cast<gko::size_type>(global_cols.get_const_data()[k]);
            bool found = false;
            for (auto s = s_row_ptrs[g]; s < s_row_ptrs[g + 1]; s++) {
                if (static_cast<gko::size_type>(s_col_idxs[s]) == gc) {
                    found = true;
                    ASSERT_NEAR(gko::abs(host_halo->get_const_values()[k] -
                                         s_values[s]),
                                0.0, r<value_type>::value)
                        << "halo row " << j << " (global " << g
                        << "), global column " << gc;
                }
            }
            ASSERT_TRUE(found) << "halo row " << j << " (global " << g
                               << ") has no entry at global column " << gc
                               << " in the owner's row";
            saw_diagonal = saw_diagonal || gc == g;
        }
        ASSERT_TRUE(saw_diagonal)
            << "halo row " << j << " (global " << g << ") lost its diagonal";
    }
}


TYPED_TEST(Pmis, ClassicalInterpolationIsStillRejectedOnADistributedMatrix)
{
    using pmis = typename TestFixture::pmis;

    ASSERT_THROW(
        pmis::build()
            .with_interpolation(gko::multigrid::interpolation_type::classical)
            .on(this->exec)
            ->generate(this->dist_mat),
        gko::NotSupported);
}


TYPED_TEST(Pmis, ExtendedMatrixSplicesBothBlocksAndTheHaloRowsInSortedOrder)
{
    using local_matrix_type = typename TestFixture::local_matrix_type;

    auto cross_dist = this->build_cross_boundary();
    auto diag = gko::as<local_matrix_type>(cross_dist->get_diag_matrix());
    auto off_diag =
        gko::as<local_matrix_type>(cross_dist->get_off_diag_matrix());
    auto row_gatherer = cross_dist->get_row_gatherer();
    const auto n_loc = diag->get_size()[0];
    const auto n_halo = off_diag->get_size()[1];
    const auto n_ext = n_loc + n_halo;

    auto halo_rows = gko::multigrid::pmis::fetch_halo_rows(
        this->exec, row_gatherer->get_collective_communicator().get(),
        cross_dist->get_index_map(), diag.get(), off_diag.get(),
        row_gatherer->get_const_send_idxs(), row_gatherer->get_num_send_idxs());
    auto a_ext = gko::multigrid::pmis::splice_extended_matrix(
        this->exec, diag.get(), off_diag.get(), halo_rows.get());

    ASSERT_EQ(a_ext->get_size(), gko::dim<2>(n_ext, n_ext));
    ASSERT_EQ(a_ext->get_num_stored_elements(),
              diag->get_num_stored_elements() +
                  off_diag->get_num_stored_elements() +
                  halo_rows->get_num_stored_elements());
    ASSERT_TRUE(a_ext->is_sorted_by_column_index());

    auto host = gko::clone(this->ref, a_ext);
    auto host_halo = gko::clone(this->ref, halo_rows);
    const auto ptrs = host->get_const_row_ptrs();
    gko::size_type shifted = 0;
    for (gko::size_type row = 0; row < n_loc; row++) {
        for (auto k = ptrs[row]; k < ptrs[row + 1]; k++) {
            if (static_cast<gko::size_type>(host->get_const_col_idxs()[k]) >=
                n_loc) {
                shifted++;
            }
        }
    }
    ASSERT_EQ(shifted, off_diag->get_num_stored_elements());
    const auto local_nnz = static_cast<gko::size_type>(ptrs[n_loc]);
    ASSERT_EQ(local_nnz, diag->get_num_stored_elements() +
                             off_diag->get_num_stored_elements());
    for (gko::size_type k = 0; k < host_halo->get_num_stored_elements(); k++) {
        ASSERT_EQ(host->get_const_col_idxs()[local_nnz + k],
                  host_halo->get_const_col_idxs()[k])
            << "halo entry " << k;
    }
}


TYPED_TEST(Pmis, ExtendedInterpolationGeneratesAProlongationOverAllLocalRows)
{
    SKIP_IF_DEVICE_NO_INT64_SPGEMM(typename TestFixture::local_index_type);
    using dist_mtx_type = typename TestFixture::dist_mtx_type;
    using local_matrix_type = typename TestFixture::local_matrix_type;
    using pmis = typename TestFixture::pmis;

    auto ext_level =
        pmis::build()
            .with_interpolation(gko::multigrid::interpolation_type::ext_i)
            .on(this->exec)
            ->generate(this->dist_mat);
    auto direct_level = pmis::build().on(this->exec)->generate(this->dist_mat);

    auto ext_p = gko::as<dist_mtx_type>(ext_level->get_prolong_op());
    auto direct_p = gko::as<dist_mtx_type>(direct_level->get_prolong_op());
    ASSERT_EQ(ext_p->get_size()[0], this->size[0]);
    ASSERT_EQ(ext_p->get_size(), direct_p->get_size());
    ASSERT_GT(ext_p->get_size()[1], 0);
    ASSERT_LT(ext_p->get_size()[1], this->size[0]);

    auto host_diag = gko::clone(
        this->ref, gko::as<local_matrix_type>(ext_p->get_diag_matrix()));
    auto host_off = gko::clone(
        this->ref, gko::as<local_matrix_type>(ext_p->get_off_diag_matrix()));
    for (gko::size_type row = 0; row < host_diag->get_size()[0]; row++) {
        const auto n_diag = host_diag->get_const_row_ptrs()[row + 1] -
                            host_diag->get_const_row_ptrs()[row];
        const auto n_off = host_off->get_const_row_ptrs()[row + 1] -
                           host_off->get_const_row_ptrs()[row];
        ASSERT_GT(n_diag + n_off, 0)
            << "row " << row << " has no coarse parent";
    }
    for (gko::size_type k = 0; k < host_diag->get_num_stored_elements(); k++) {
        ASSERT_TRUE(gko::is_finite(host_diag->get_const_values()[k]))
            << "diagonal-block entry " << k;
    }
    for (gko::size_type k = 0; k < host_off->get_num_stored_elements(); k++) {
        ASSERT_TRUE(gko::is_finite(host_off->get_const_values()[k]))
            << "off-diagonal-block entry " << k;
    }
    ASSERT_GE(this->global_nnz(ext_p.get()), this->global_nnz(direct_p.get()));
}


TYPED_TEST(Pmis, ExtendedInterpolationOnASingleOwningRankMatchesSerial)
{
    SKIP_IF_DEVICE_NO_INT64_SPGEMM(typename TestFixture::local_index_type);
    using global_index_type = typename TestFixture::global_index_type;
    using local_index_type = typename TestFixture::local_index_type;
    using local_matrix_type = typename TestFixture::local_matrix_type;
    using dist_mtx_type = typename TestFixture::dist_mtx_type;
    using Partition = typename TestFixture::Partition;
    using pmis = typename TestFixture::pmis;
    const int n = static_cast<int>(this->size[0]);

    auto all_on_rank_zero = gko::share(Partition::build_from_contiguous(
        this->exec, gko::array<global_index_type>(
                        this->exec, I<global_index_type>{0, 12, 12, 12})));
    auto dist = gko::share(dist_mtx_type::create(this->exec, this->comm));
    dist->read_distributed(
        TestFixture::template laplace_data<global_index_type>(n),
        all_on_rank_zero);
    auto serial = gko::share(local_matrix_type::create(this->exec));
    serial->read(TestFixture::template laplace_data<local_index_type>(n));

    auto factory =
        pmis::build()
            .with_interpolation(gko::multigrid::interpolation_type::ext_i)
            .on(this->exec);
    auto dist_level = factory->generate(dist);
    auto serial_level = factory->generate(serial);

    ASSERT_EQ(
        gko::as<local_matrix_type>(dist->get_off_diag_matrix())->get_size()[1],
        0u);
    this->assert_coarse_matches_serial(dist_level->get_coarse_op().get(),
                                       serial_level->get_coarse_op().get());
}


TYPED_TEST(Pmis, ExtendedInterpolationMatchesSerialWhenEveryNodeIsAddressable)
{
    SKIP_IF_DEVICE_NO_INT64_SPGEMM(typename TestFixture::local_index_type);
    using dist_mtx_type = typename TestFixture::dist_mtx_type;
    using local_matrix_type = typename TestFixture::local_matrix_type;
    using pmis = typename TestFixture::pmis;

    auto dist = this->build_banded_dense();
    auto serial = this->build_banded_dense_serial();
    const auto n_loc =
        gko::as<local_matrix_type>(dist->get_diag_matrix())->get_size()[0];
    ASSERT_EQ(
        gko::as<local_matrix_type>(dist->get_off_diag_matrix())->get_size()[1],
        this->size[0] - n_loc);

    auto factory =
        pmis::build()
            .with_interpolation(gko::multigrid::interpolation_type::ext_i)
            .on(this->exec);
    auto dist_level = factory->generate(dist);
    auto serial_level = factory->generate(serial);

    this->assert_coarse_matches_serial(dist_level->get_coarse_op().get(),
                                       serial_level->get_coarse_op().get());

    auto dist_p = gko::as<dist_mtx_type>(dist_level->get_prolong_op());
    auto serial_p = gko::as<local_matrix_type>(serial_level->get_prolong_op());
    ASSERT_EQ(this->global_nnz(dist_p.get()),
              serial_p->get_num_stored_elements());
    ASSERT_EQ(this->global_nnz(dist_p.get()), gko::size_type{19});
    auto direct_level = pmis::build().on(this->exec)->generate(dist);
    auto direct_p = gko::as<dist_mtx_type>(direct_level->get_prolong_op());
    ASSERT_GT(this->global_nnz(dist_p.get()), this->global_nnz(direct_p.get()));
}


TYPED_TEST(Pmis, ExtendedInterpolationHandlesUnsortedInputTriplets)
{
    SKIP_IF_DEVICE_NO_INT64_SPGEMM(typename TestFixture::local_index_type);
    using global_index_type = typename TestFixture::global_index_type;
    using local_matrix_type = typename TestFixture::local_matrix_type;
    using dist_mtx_type = typename TestFixture::dist_mtx_type;
    using pmis = typename TestFixture::pmis;
    const int n = static_cast<int>(this->size[0]);

    auto unsorted = gko::share(dist_mtx_type::create(this->exec, this->comm));
    unsorted->read_distributed(
        TestFixture::template banded_dense_data_unsorted<global_index_type>(n),
        this->row_part);
    ASSERT_FALSE(gko::as<local_matrix_type>(unsorted->get_diag_matrix())
                     ->is_sorted_by_column_index());

    auto serial = this->build_banded_dense_serial();
    auto factory =
        pmis::build()
            .with_interpolation(gko::multigrid::interpolation_type::ext_i)
            .on(this->exec);
    auto dist_level = factory->generate(unsorted);
    auto serial_level = factory->generate(serial);

    this->assert_coarse_matches_serial(dist_level->get_coarse_op().get(),
                                       serial_level->get_coarse_op().get());
    auto dist_p = gko::as<dist_mtx_type>(dist_level->get_prolong_op());
    ASSERT_EQ(this->global_nnz(dist_p.get()), gko::size_type{19});
}


TYPED_TEST(Pmis, TruncationCapsEveryLocalRowAndKeepsItsRowSum)
{
    SKIP_IF_DEVICE_NO_INT64_SPGEMM(typename TestFixture::local_index_type);
    using dist_mtx_type = typename TestFixture::dist_mtx_type;
    using value_type = typename TestFixture::value_type;
    using real_type = typename TestFixture::real_type;
    using pmis = typename TestFixture::pmis;
    constexpr gko::size_type p_max_elmts = 2;
    const auto tol = std::numeric_limits<real_type>::epsilon() * real_type{16};

    auto mat = this->build_banded_dense();
    auto full_level =
        pmis::build()
            .with_interpolation(gko::multigrid::interpolation_type::ext_i)
            .on(this->exec)
            ->generate(mat);
    auto trunc_level =
        pmis::build()
            .with_interpolation(gko::multigrid::interpolation_type::ext_i)
            .with_p_max_elmts(p_max_elmts)
            .on(this->exec)
            ->generate(mat);
    auto full_p = gko::as<dist_mtx_type>(full_level->get_prolong_op());
    auto trunc_p = gko::as<dist_mtx_type>(trunc_level->get_prolong_op());
    auto full = this->local_rows_of(full_p.get());
    auto trunc = this->local_rows_of(trunc_p.get());

    gko::size_type truncated_rows = 0;
    gko::size_type expected_nnz = 0;
    for (gko::size_type row = 0; row < trunc.num_rows(); row++) {
        expected_nnz += std::min(full.row_nnz(row), p_max_elmts);
        if (trunc.row_nnz(row) < full.row_nnz(row)) {
            truncated_rows++;
        }
    }
    gko::size_type local_totals[2] = {truncated_rows, expected_nnz};
    gko::size_type global_totals[2] = {0, 0};
    this->comm.all_reduce(this->ref, local_totals, global_totals, 2, MPI_SUM);
    const auto full_global_nnz = this->global_nnz(full_p.get());
    const auto trunc_global_nnz = this->global_nnz(trunc_p.get());

    ASSERT_EQ(trunc_p->get_size(), full_p->get_size());
    ASSERT_EQ(trunc.num_rows(), full.num_rows());
    for (gko::size_type row = 0; row < full.num_rows(); row++) {
        const auto n_full = full.row_nnz(row);
        const auto n_trunc = trunc.row_nnz(row);
        ASSERT_EQ(n_trunc, std::min(n_full, p_max_elmts))
            << "rank " << this->comm.rank() << " row " << row;
        if (n_trunc == n_full) {
            continue;
        }
        const auto full_sum = full.row_sum(row);
        const auto trunc_sum = trunc.row_sum(row);
        ASSERT_NE(trunc_sum, gko::zero<value_type>())
            << "rank " << this->comm.rank() << " row " << row;
        ASSERT_LE(gko::abs(trunc_sum - full_sum), tol * full.row_abs_sum(row))
            << "rank " << this->comm.rank() << " row " << row;
    }
    ASSERT_GT(global_totals[0], 0);
    ASSERT_EQ(trunc_global_nnz, global_totals[1]);
    ASSERT_LT(trunc_global_nnz, full_global_nnz);
}


TYPED_TEST(Pmis, PMaxElmtsZeroAndAnOversizedCapLeaveProlongationAlone)
{
    SKIP_IF_DEVICE_NO_INT64_SPGEMM(typename TestFixture::local_index_type);
    using pmis = typename TestFixture::pmis;

    auto mat = this->build_banded_dense();
    auto generate_with = [&](gko::size_type p_max_elmts) {
        return pmis::build()
            .with_interpolation(gko::multigrid::interpolation_type::ext_i)
            .with_p_max_elmts(p_max_elmts)
            .on(this->exec)
            ->generate(mat);
    };
    auto default_level =
        pmis::build()
            .with_interpolation(gko::multigrid::interpolation_type::ext_i)
            .on(this->exec)
            ->generate(mat);
    auto zero_level = generate_with(0);
    auto wide_level = generate_with(1000);
    auto expected = this->local_rows_of(default_level->get_prolong_op().get());
    auto zeroed = this->local_rows_of(zero_level->get_prolong_op().get());
    auto wide = this->local_rows_of(wide_level->get_prolong_op().get());

    for (gko::size_type row = 0; row < expected.num_rows(); row++) {
        ASSERT_LT(expected.row_nnz(row), gko::size_type{1000});
    }
    this->assert_csr_identical(expected.diag.get(), zeroed.diag.get(),
                               "p_max_elmts = 0, diagonal block");
    this->assert_csr_identical(expected.off_diag.get(), zeroed.off_diag.get(),
                               "p_max_elmts = 0, off-diagonal block");
    this->assert_csr_identical(expected.diag.get(), wide.diag.get(),
                               "oversized p_max_elmts, diagonal block");
    this->assert_csr_identical(expected.off_diag.get(), wide.off_diag.get(),
                               "oversized p_max_elmts, off-diagonal block");
}
