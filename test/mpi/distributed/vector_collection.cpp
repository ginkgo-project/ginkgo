// SPDX-FileCopyrightText: 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "core/base/vector_collection.hpp"

#include <memory>
#include <random>
#include <vector>

#include <mpi.h>

#include <gtest/gtest.h>

#include <ginkgo/core/base/math.hpp>
#include <ginkgo/core/distributed/vector.hpp>
#include <ginkgo/core/matrix/multivector.hpp>

#include "core/test/utils.hpp"
#include "test/utils/mpi/common_fixture.hpp"


class VectorCollection : public CommonMpiTestFixture {
protected:
    using local_vec_type = gko::matrix::MultiVector<value_type>;
    using dist_vec_type = gko::distributed::Vector<value_type>;
    using norm_type = gko::matrix::MultiVector<gko::remove_complex<value_type>>;
    using collection_type = gko::VectorCollection<value_type>;

    VectorCollection() : engine(42 + comm.rank()) {}

    std::unique_ptr<dist_vec_type> gen_vector(gko::size_type local_rows,
                                              gko::size_type num_cols)
    {
        auto local = gko::test::generate_random_matrix<local_vec_type>(
            local_rows, num_cols,
            std::uniform_int_distribution<>(num_cols, num_cols),
            std::normal_distribution<>(-1.0, 1.0), engine, ref);
        return dist_vec_type::create(exec, comm,
                                     gko::clone(exec, std::move(local)));
    }

    // creates a collection of distributed vectors with `local_rows` rows on
    // this rank, and the expected norms computed one vector at a time
    void set_up_data(gko::size_type collection_size, gko::size_type local_rows,
                     gko::size_type num_cols)
    {
        std::vector<std::unique_ptr<dist_vec_type>> vectors;
        for (gko::size_type i = 0; i < collection_size; ++i) {
            vectors.push_back(gen_vector(local_rows, num_cols));
        }
        collection = collection_type::create_with_config_of(vectors.front(),
                                                            collection_size);
        expected =
            norm_type::create(ref, gko::dim<2>{1, collection_size * num_cols});
        auto norm = norm_type::create(exec, gko::dim<2>{1, num_cols});
        for (gko::size_type i = 0; i < collection_size; ++i) {
            collection->at(i)->copy_from(vectors[i]);
            vectors[i]->compute_norm2(norm);
            auto host_norm = gko::clone(ref, norm);
            for (gko::size_type j = 0; j < num_cols; ++j) {
                expected->at(0, i * num_cols + j) = host_norm->at(0, j);
            }
        }
        result =
            norm_type::create(exec, gko::dim<2>{1, collection_size * num_cols});
    }

    std::default_random_engine engine;
    std::unique_ptr<collection_type> collection;
    std::unique_ptr<norm_type> expected;
    std::unique_ptr<norm_type> result;
};


TEST_F(VectorCollection, ComputeNorm2IsSameAsDistributedVector)
{
    set_up_data(4, 25, 3);

    gko::compute_norm2<value_type>(collection, result);

    GKO_ASSERT_MTX_NEAR(result, expected, r<value_type>::value);
}


TEST_F(VectorCollection, ComputeNorm2OfSingleColumnsIsSameAsDistributedVector)
{
    set_up_data(5, 40, 1);

    gko::compute_norm2<value_type>(collection, result);

    GKO_ASSERT_MTX_NEAR(result, expected, r<value_type>::value);
}


TEST_F(VectorCollection, ComputeNorm2WithUnevenLocalSizesIsSameAsDistributed)
{
    // rank 1 owns no rows, the others different numbers of rows
    const gko::size_type local_rows[] = {13, 0, 7};
    set_up_data(3, local_rows[comm.rank() % 3], 2);

    gko::compute_norm2<value_type>(collection, result);

    GKO_ASSERT_MTX_NEAR(result, expected, r<value_type>::value);
}


TEST_F(VectorCollection, ComputeNorm2IsSameOnAllRanks)
{
    set_up_data(3, 20, 2);

    gko::compute_norm2<value_type>(collection, result);

    auto host_result = gko::clone(ref, result);
    auto root_result = gko::clone(host_result);
    comm.broadcast(ref, root_result->get_values(),
                   static_cast<int>(root_result->get_size()[1]), 0);
    GKO_ASSERT_MTX_NEAR(host_result, root_result, 0.0);
}
