// SPDX-FileCopyrightText: 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "core/base/vector_collection_kernels.hpp"

#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include <ginkgo/core/base/array.hpp>
#include <ginkgo/core/base/executor.hpp>
#include <ginkgo/core/base/math.hpp>
#include <ginkgo/core/matrix/multivector.hpp>

#include "core/base/vector_collection.hpp"
#include "core/test/utils.hpp"


template <typename T>
class VectorCollection : public ::testing::Test {
protected:
    using value_type = T;
    using real_type = gko::remove_complex<value_type>;
    using Mtx = gko::matrix::MultiVector<value_type>;
    using NormVector = gko::matrix::MultiVector<real_type>;
    using Collection = gko::VectorCollection<value_type>;

    VectorCollection() : exec(gko::ReferenceExecutor::create()) {}

    std::unique_ptr<Collection> create_collection(
        const std::vector<std::shared_ptr<Mtx>>& vectors)
    {
        auto collection =
            Collection::create_with_config_of(vectors.front(), vectors.size());
        for (gko::size_type i = 0; i < vectors.size(); ++i) {
            collection->at(i)->copy_from(vectors[i]);
        }
        return collection;
    }

    std::shared_ptr<const gko::ReferenceExecutor> exec;
};

TYPED_TEST_SUITE(VectorCollection, gko::test::ValueTypes,
                 TypenameNameGenerator);


TYPED_TEST(VectorCollection, ComputesNorm2)
{
    using Mtx = typename TestFixture::Mtx;
    using T = typename TestFixture::value_type;
    using T_nc = typename TestFixture::real_type;
    using NormVector = typename TestFixture::NormVector;
    std::vector<std::shared_ptr<Mtx>> vectors{
        gko::initialize<Mtx>({I<T>{1.0, 0.0}, I<T>{2.0, 3.0}, I<T>{2.0, 4.0}},
                             this->exec),
        gko::initialize<Mtx>({I<T>{2.0, 0.0}, I<T>{3.0, 0.0}, I<T>{6.0, 0.0}},
                             this->exec),
        gko::initialize<Mtx>({I<T>{4.0, 1.0}, I<T>{4.0, -4.0}, I<T>{-7.0, 8.0}},
                             this->exec)};
    auto collection = this->create_collection(vectors);
    auto result = NormVector::create(this->exec, gko::dim<2>{1, 6});
    gko::array<char> tmp{this->exec};

    gko::kernels::reference::vector_collection::compute_norm2(
        this->exec, collection->get_const_device_view(),
        result->get_device_view(), tmp);

    EXPECT_EQ(result->at(0, 0), T_nc{3.0});
    EXPECT_EQ(result->at(0, 1), T_nc{5.0});
    EXPECT_EQ(result->at(0, 2), T_nc{7.0});
    EXPECT_EQ(result->at(0, 3), T_nc{0.0});
    EXPECT_EQ(result->at(0, 4), T_nc{9.0});
    EXPECT_EQ(result->at(0, 5), T_nc{9.0});
}


TYPED_TEST(VectorCollection, ComputesNorm2OfSingleColumnVectors)
{
    using Mtx = typename TestFixture::Mtx;
    using T = typename TestFixture::value_type;
    using T_nc = typename TestFixture::real_type;
    using NormVector = typename TestFixture::NormVector;
    std::vector<std::shared_ptr<Mtx>> vectors{
        gko::initialize<Mtx>({3.0, 4.0}, this->exec),
        gko::initialize<Mtx>({-6.0, 8.0}, this->exec)};
    auto collection = this->create_collection(vectors);
    auto result = NormVector::create(this->exec, gko::dim<2>{1, 2});

    gko::compute_norm2<T>(collection, result);

    EXPECT_EQ(result->at(0, 0), T_nc{5.0});
    EXPECT_EQ(result->at(0, 1), T_nc{10.0});
}


TYPED_TEST(VectorCollection, ComputesNorm2OfStridedVectors)
{
    using Mtx = typename TestFixture::Mtx;
    using T = typename TestFixture::value_type;
    using T_nc = typename TestFixture::real_type;
    using NormVector = typename TestFixture::NormVector;
    auto blueprint = Mtx::create(this->exec, gko::dim<2>{2, 2}, 4);
    auto collection =
        TestFixture::Collection::create_with_config_of(blueprint, 2);
    collection->at(0)->copy_from(
        gko::initialize<Mtx>({I<T>{3.0, 0.0}, I<T>{4.0, 1.0}}, this->exec));
    collection->at(1)->copy_from(
        gko::initialize<Mtx>({I<T>{6.0, 2.0}, I<T>{8.0, 0.0}}, this->exec));
    auto result = NormVector::create(this->exec, gko::dim<2>{1, 4});

    gko::compute_norm2<T>(collection, result);

    EXPECT_EQ(result->at(0, 0), T_nc{5.0});
    EXPECT_EQ(result->at(0, 1), T_nc{1.0});
    EXPECT_EQ(result->at(0, 2), T_nc{10.0});
    EXPECT_EQ(result->at(0, 3), T_nc{2.0});
}


TYPED_TEST(VectorCollection, ComputesNorm2OfEmptyCollection)
{
    using Mtx = typename TestFixture::Mtx;
    using NormVector = typename TestFixture::NormVector;
    using T = typename TestFixture::value_type;
    auto collection = TestFixture::Collection::create_with_config_of(
        Mtx::create(this->exec, gko::dim<2>{3, 2}), 0);
    auto result = NormVector::create(this->exec, gko::dim<2>{1, 0});

    ASSERT_NO_THROW(gko::compute_norm2<T>(collection, result));
}
