// SPDX-FileCopyrightText: 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "core/base/vector_collection_kernels.hpp"

#include <memory>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include <ginkgo/core/base/math.hpp>
#include <ginkgo/core/matrix/multivector.hpp>

#include "core/base/vector_collection.hpp"
#include "core/test/utils.hpp"
#include "test/utils/common_fixture.hpp"


template <typename T>
class VectorCollection : public CommonTestFixture {
protected:
    using value_type = T;
    using Mtx = gko::matrix::MultiVector<value_type>;
    using NormVector =
        gko::matrix::MultiVector<gko::remove_complex<value_type>>;
    using Collection = gko::VectorCollection<value_type>;

    VectorCollection() : rand_engine(15) {}

    std::unique_ptr<Mtx> gen_mtx(gko::size_type num_rows,
                                 gko::size_type num_cols)
    {
        return gko::test::generate_random_matrix<Mtx>(
            num_rows, num_cols,
            std::uniform_int_distribution<>(num_cols, num_cols),
            std::normal_distribution<>(-1.0, 1.0), rand_engine, ref);
    }

    void set_up_data(gko::size_type collection_size, gko::size_type num_rows,
                     gko::size_type num_cols)
    {
        auto blueprint = gen_mtx(num_rows, num_cols);
        collection =
            Collection::create_with_config_of(blueprint, collection_size);
        dcollection = Collection::create_with_config_of(
            gko::clone(exec, blueprint), collection_size);
        for (gko::size_type i = 0; i < collection_size; ++i) {
            auto vec = gen_mtx(num_rows, num_cols);
            collection->at(i)->copy_from(vec);
            dcollection->at(i)->copy_from(vec);
        }
        auto norm_size = gko::dim<2>{1, collection_size * num_cols};
        result = NormVector::create(ref, norm_size);
        dresult = NormVector::create(exec, norm_size);
    }

    std::default_random_engine rand_engine;
    std::unique_ptr<Collection> collection;
    std::unique_ptr<Collection> dcollection;
    std::unique_ptr<NormVector> result;
    std::unique_ptr<NormVector> dresult;
};

TYPED_TEST_SUITE(VectorCollection, gko::test::ValueTypes,
                 TypenameNameGenerator);


TYPED_TEST(VectorCollection, ComputeNorm2SingleColumnIsEquivalentToRef)
{
    using value_type = typename TestFixture::value_type;
    // the sequential bfloat16 accumulation in the reference kernel is too
    // inaccurate for these vector lengths
    SKIP_IF_BFLOAT16(value_type);
    this->set_up_data(5, 1000, 1);

    gko::compute_norm2<value_type>(this->collection, this->result);
    gko::compute_norm2<value_type>(this->dcollection, this->dresult);

    GKO_ASSERT_MTX_NEAR(this->result, this->dresult, r<value_type>::value);
}


TYPED_TEST(VectorCollection, ComputeNorm2MultipleColumnsIsEquivalentToRef)
{
    using value_type = typename TestFixture::value_type;
    // the sequential bfloat16 accumulation in the reference kernel is too
    // inaccurate for these vector lengths
    SKIP_IF_BFLOAT16(value_type);
    this->set_up_data(7, 1000, 3);

    gko::compute_norm2<value_type>(this->collection, this->result);
    gko::compute_norm2<value_type>(this->dcollection, this->dresult);

    GKO_ASSERT_MTX_NEAR(this->result, this->dresult, r<value_type>::value);
}


TYPED_TEST(VectorCollection, ComputeNorm2SingleVectorIsEquivalentToRef)
{
    using value_type = typename TestFixture::value_type;
    // the sequential bfloat16 accumulation in the reference kernel is too
    // inaccurate for these vector lengths
    SKIP_IF_BFLOAT16(value_type);
    this->set_up_data(1, 1234, 2);

    gko::compute_norm2<value_type>(this->collection, this->result);
    gko::compute_norm2<value_type>(this->dcollection, this->dresult);

    GKO_ASSERT_MTX_NEAR(this->result, this->dresult, r<value_type>::value);
}


TYPED_TEST(VectorCollection, ComputeNorm2EmptyVectorsIsEquivalentToRef)
{
    using value_type = typename TestFixture::value_type;
    this->set_up_data(3, 0, 2);

    gko::compute_norm2<value_type>(this->collection, this->result);
    gko::compute_norm2<value_type>(this->dcollection, this->dresult);

    GKO_ASSERT_MTX_NEAR(this->result, this->dresult, 0.0);
}


TYPED_TEST(VectorCollection, ComputeSquaredNorm2IsEquivalentToRef)
{
    using value_type = typename TestFixture::value_type;
    // the sequential bfloat16 accumulation in the reference kernel is too
    // inaccurate for these vector lengths
    SKIP_IF_BFLOAT16(value_type);
    this->set_up_data(7, 1000, 3);
    gko::array<char> tmp{this->ref};
    gko::array<char> dtmp{this->exec};

    gko::kernels::reference::vector_collection::compute_squared_norm2(
        this->ref, this->collection->get_const_device_view(),
        this->result->get_device_view(), tmp);
    gko::kernels::GKO_DEVICE_NAMESPACE::vector_collection::
        compute_squared_norm2(this->exec,
                              this->dcollection->get_const_device_view(),
                              this->dresult->get_device_view(), dtmp);

    GKO_ASSERT_MTX_NEAR(this->result, this->dresult, r<value_type>::value);
}
