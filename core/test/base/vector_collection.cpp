// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "core/base/vector_collection.hpp"

#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include <ginkgo/core/base/executor.hpp>
#include <ginkgo/core/matrix/multivector.hpp>

#include "core/test/utils.hpp"


class VectorCollection : public ::testing::Test {
protected:
    using value_type = double;
    using Vec = gko::matrix::MultiVector<value_type>;

    VectorCollection()
        : exec(gko::ReferenceExecutor::create()),
          mtx(gko::initialize<Vec>({{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}}, exec)),
          vectors{gko::initialize<Vec>({{1.0, 2.0}, {3.0, 4.0}}, exec),
                  gko::initialize<Vec>({{5.0, 6.0}, {7.0, 8.0}}, exec),
                  gko::initialize<Vec>({{9.0, 10.0}, {11.0, 12.0}}, exec)}
    {}

    template <typename Iterator>
    std::unique_ptr<gko::VectorCollection<value_type>> create_collection(
        Iterator&& begin, Iterator&& end)
    {
        if (begin == end) {
            return gko::VectorCollection<value_type>::create_with_config_of(
                Vec::create(exec), 0);
        }

        auto size = std::distance(begin, end);
        auto collection =
            gko::VectorCollection<value_type>::create_with_config_of(*begin,
                                                                     size);

        for (auto i : gko::irange(static_cast<int64_t>(size))) {
            collection->at(i)->copy_from(*begin++);
        }

        return collection;
    }

    static void assert_equal(const gko::AbstractMultiVector* result,
                             const gko::AbstractMultiVector* expected)
    {
        auto result_vec = dynamic_cast<const Vec*>(result);
        auto expected_vec = dynamic_cast<const Vec*>(expected);
        ASSERT_NE(result_vec, nullptr);
        ASSERT_NE(expected_vec, nullptr);
        GKO_EXPECT_MTX_NEAR(result_vec->as_const_dense_view(),
                            expected_vec->as_const_dense_view(), 0.0);
    }

    std::shared_ptr<const gko::Executor> exec;
    std::unique_ptr<Vec> mtx;
    std::vector<std::shared_ptr<const Vec>> vectors;
};


TEST_F(VectorCollection, CanCreateFromBlueprint)
{
    auto collection =
        gko::VectorCollection<value_type>::create_with_config_of(mtx, 4);

    ASSERT_EQ(collection->get_executor(), exec);
    ASSERT_EQ(collection->get_size(), 4);
    ASSERT_EQ(collection->get_element_size(), gko::dim<2>(2, 3));
    for (gko::size_type i = 0; i < 4; ++i) {
        auto element = collection->at(i);
        ASSERT_TRUE(dynamic_cast<Vec*>(element));
        ASSERT_EQ(element->get_size(), gko::dim<2>(2, 3));
        ASSERT_EQ(element->get_local_size(), gko::dim<2>(2, 3));
        ASSERT_EQ(element->get_executor(), exec);
    }
}


TEST_F(VectorCollection, CanAccessVector)
{
    auto collection = create_collection(vectors.begin(), vectors.end());

    auto element = collection->at(1);
    auto element_vec = dynamic_cast<Vec*>(element);
    element_vec->at(1, 0) = -1.0;

    auto modified = collection->at(1);
    auto modified_vec = dynamic_cast<Vec*>(modified);
    ASSERT_NE(modified_vec, nullptr);
    ASSERT_EQ(modified_vec->get_size(), gko::dim<2>(2, 2));
    EXPECT_EQ(modified_vec->at(0, 0), 5.0);
    EXPECT_EQ(modified_vec->at(0, 1), 6.0);
    EXPECT_EQ(modified_vec->at(1, 0), -1.0);
    EXPECT_EQ(modified_vec->at(1, 1), 8.0);
    assert_equal(collection->at(0), vectors[0].get());
    assert_equal(collection->at(2), vectors[2].get());
}


TEST_F(VectorCollection, ThrowsOnResizingAccessedVector)
{
    auto collection = create_collection(vectors.begin(), vectors.end());

    ASSERT_THROW(collection->at(1)->copy_from(mtx), gko::NotSupported);
}


TEST_F(VectorCollection, CanAccessVectorConst)
{
    std::unique_ptr<const gko::VectorCollection<value_type>> collection =
        create_collection(vectors.begin(), vectors.end());

    for (gko::size_type i = 0; i < 3; ++i) {
        const gko::AbstractMultiVector* element = collection->at(i);
        assert_equal(element, vectors[i].get());
    }
}


TEST_F(VectorCollection, CanGetDeviceView)
{
    auto collection = create_collection(vectors.begin(), vectors.end());

    auto view = collection->get_device_view();
    view(2, 0, 1) = -1.0;

    ASSERT_EQ(view.size, 3);
    ASSERT_EQ(view.element_size, gko::dim<2>(2, 2));
    EXPECT_EQ(view(0, 0, 0), 1.0);
    EXPECT_EQ(view(0, 1, 1), 4.0);
    EXPECT_EQ(view(1, 0, 1), 6.0);
    EXPECT_EQ(view(1, 1, 0), 7.0);
    EXPECT_EQ(view(2, 1, 1), 12.0);
    auto element = view.at(2);
    ASSERT_EQ(element.size, gko::dim<2>(2, 2));
    EXPECT_EQ(element(0, 0), 9.0);
    EXPECT_EQ(element(0, 1), -1.0);
    EXPECT_EQ(dynamic_cast<Vec*>(collection->at(2))->at(0, 1), -1.0);
}


TEST_F(VectorCollection, CanGetDeviceViewConst)
{
    auto collection = create_collection(vectors.begin(), vectors.end());

    auto view = collection->get_const_device_view();

    static_assert(
        std::is_same_v<decltype(view),
                       gko::matrix::view::vector_collection<const value_type>>);
    ASSERT_EQ(view.size, 3);
    ASSERT_EQ(view.element_size, gko::dim<2>(2, 2));
    for (gko::size_type i = 0; i < 3; ++i) {
        auto expected = dynamic_cast<const Vec*>(vectors[i].get());
        for (gko::size_type row = 0; row < 2; ++row) {
            for (gko::size_type col = 0; col < 2; ++col) {
                EXPECT_EQ(view(i, row, col), expected->at(row, col));
            }
        }
    }
}


TEST_F(VectorCollection, CanConvertTo)
{
    auto collection = create_collection(vectors.begin(), vectors.end());
    auto result =
        gko::VectorCollection<value_type>::create_with_config_of(mtx, 1);

    collection->convert_to(result);

    ASSERT_EQ(result->get_executor(), exec);
    ASSERT_EQ(result->get_size(), 3);
    ASSERT_EQ(result->get_element_size(), gko::dim<2>(2, 2));
    for (gko::size_type i = 0; i < 3; ++i) {
        ASSERT_NE(result->at(i), collection->at(i));
        assert_equal(result->at(i), vectors[i].get());
    }
    auto view = result->get_device_view();
    ASSERT_EQ(view.size, 3);
    ASSERT_EQ(view.element_size, gko::dim<2>(2, 2));
    EXPECT_EQ(view(0, 0, 0), 1.0);
    EXPECT_EQ(view(1, 0, 1), 6.0);
    EXPECT_EQ(view(2, 1, 1), 12.0);
}


TEST_F(VectorCollection, ConvertToCreatesIndependentCopy)
{
    auto collection = create_collection(vectors.begin(), vectors.end());
    auto result =
        gko::VectorCollection<value_type>::create_with_config_of(mtx, 0);

    collection->convert_to(result);
    collection->get_device_view()(1, 0, 0) = -1.0;
    result->get_device_view()(2, 1, 1) = -2.0;

    EXPECT_EQ(dynamic_cast<Vec*>(result->at(1))->at(0, 0), 5.0);
    EXPECT_EQ(dynamic_cast<Vec*>(collection->at(2))->at(1, 1), 12.0);
    EXPECT_EQ(dynamic_cast<Vec*>(result->at(2))->at(1, 1), -2.0);
}


TEST_F(VectorCollection, CanConvertToEmpty)
{
    auto collection = create_collection(vectors.end(), vectors.end());
    auto result = create_collection(vectors.begin(), vectors.end());

    collection->convert_to(result);

    ASSERT_EQ(result->get_size(), 0);
    ASSERT_EQ(result->get_element_size(), gko::dim<2>{});
    ASSERT_EQ(result->get_device_view().size, 0);
}


TEST_F(VectorCollection, CanMoveTo)
{
    auto collection = create_collection(vectors.begin(), vectors.end());
    std::vector<gko::AbstractMultiVector*> elements;
    for (gko::size_type i = 0; i < 3; ++i) {
        elements.push_back(collection->at(i));
    }
    auto result =
        gko::VectorCollection<value_type>::create_with_config_of(mtx, 1);

    collection->move_to(result);

    ASSERT_EQ(result->get_size(), 3);
    ASSERT_EQ(result->get_element_size(), gko::dim<2>(2, 2));
    for (gko::size_type i = 0; i < 3; ++i) {
        ASSERT_EQ(result->at(i), elements[i]);
        assert_equal(result->at(i), vectors[i].get());
    }
    auto view = result->get_device_view();
    ASSERT_EQ(view.size, 3);
    EXPECT_EQ(view(0, 0, 0), 1.0);
    EXPECT_EQ(view(1, 0, 1), 6.0);
    EXPECT_EQ(view(2, 1, 1), 12.0);
    ASSERT_EQ(collection->get_size(), 0);
    ASSERT_EQ(collection->get_element_size(), gko::dim<2>{});
    ASSERT_EQ(collection->get_device_view().size, 0);
}


TEST_F(VectorCollection, CanCopyFromViaConvertTo)
{
    auto collection = create_collection(vectors.begin(), vectors.end());
    auto result =
        gko::VectorCollection<value_type>::create_with_config_of(mtx, 0);

    result->copy_from(collection);

    ASSERT_EQ(result->get_size(), 3);
    for (gko::size_type i = 0; i < 3; ++i) {
        assert_equal(result->at(i), vectors[i].get());
    }
}


TEST_F(VectorCollection, CanMoveFromViaMoveTo)
{
    auto collection = create_collection(vectors.begin(), vectors.end());
    auto result =
        gko::VectorCollection<value_type>::create_with_config_of(mtx, 0);

    result->move_from(collection);

    ASSERT_EQ(result->get_size(), 3);
    for (gko::size_type i = 0; i < 3; ++i) {
        assert_equal(result->at(i), vectors[i].get());
    }
    ASSERT_EQ(collection->get_size(), 0);
}


TEST_F(VectorCollection, CanCreateSubcollection)
{
    auto collection = create_collection(vectors.begin(), vectors.end());

    auto subcollection = collection->create_subcollection(gko::span{1, 3});

    ASSERT_EQ(subcollection->get_executor(), exec);
    ASSERT_EQ(subcollection->get_size(), 2);
    ASSERT_EQ(subcollection->get_element_size(), gko::dim<2>(2, 2));
    for (gko::size_type i = 0; i < 2; ++i) {
        ASSERT_EQ(subcollection->at(i), collection->at(i + 1));
        assert_equal(subcollection->at(i), vectors[i + 1].get());
    }
    auto view = subcollection->get_device_view();
    auto const_view = subcollection->get_const_device_view();
    ASSERT_EQ(view.size, 2);
    ASSERT_EQ(view.element_size, gko::dim<2>(2, 2));
    ASSERT_EQ(const_view.size, 2);
    ASSERT_EQ(const_view.element_size, gko::dim<2>(2, 2));
    EXPECT_EQ(view(0, 0, 0), 5.0);
    EXPECT_EQ(view(0, 1, 1), 8.0);
    EXPECT_EQ(view(1, 0, 1), 10.0);
    EXPECT_EQ(view(1, 1, 0), 11.0);
    EXPECT_EQ(const_view(0, 0, 1), 6.0);
    EXPECT_EQ(const_view(1, 1, 1), 12.0);
}


TEST_F(VectorCollection, CanCreateSubcollectionOfFullRange)
{
    auto collection = create_collection(vectors.begin(), vectors.end());

    auto subcollection = collection->create_subcollection(gko::span{0, 3});

    ASSERT_EQ(subcollection->get_size(), 3);
    ASSERT_EQ(subcollection->get_element_size(), gko::dim<2>(2, 2));
    for (gko::size_type i = 0; i < 3; ++i) {
        ASSERT_EQ(subcollection->at(i), collection->at(i));
    }
}


TEST_F(VectorCollection, CanCreateEmptySubcollection)
{
    auto collection = create_collection(vectors.begin(), vectors.end());

    auto subcollection = collection->create_subcollection(gko::span{1, 1});

    ASSERT_EQ(subcollection->get_size(), 0);
    ASSERT_EQ(subcollection->get_device_view().size, 0);
}


TEST_F(VectorCollection, SubcollectionSharesDataWithCollection)
{
    auto collection = create_collection(vectors.begin(), vectors.end());

    auto subcollection = collection->create_subcollection(gko::span{1, 3});
    subcollection->get_device_view()(1, 0, 0) = -1.0;
    collection->get_device_view()(1, 1, 1) = -2.0;

    EXPECT_EQ(collection->get_device_view()(2, 0, 0), -1.0);
    EXPECT_EQ(subcollection->get_device_view()(0, 1, 1), -2.0);
}


TEST_F(VectorCollection, CopyOfSubcollectionIsIndependent)
{
    auto collection = create_collection(vectors.begin(), vectors.end());
    auto subcollection = collection->create_subcollection(gko::span{0, 2});
    auto result = gko::VectorCollection<value_type>::create(exec);

    result->copy_from(subcollection);
    collection->get_device_view()(0, 0, 0) = -1.0;

    ASSERT_EQ(result->get_size(), 2);
    ASSERT_EQ(result->get_element_size(), gko::dim<2>(2, 2));
    for (gko::size_type i = 0; i < 2; ++i) {
        ASSERT_NE(result->at(i), collection->at(i));
        assert_equal(result->at(i), vectors[i].get());
    }
}


TEST_F(VectorCollection, ThrowsOnInvalidSubcollectionSpan)
{
    auto collection = create_collection(vectors.begin(), vectors.end());

    ASSERT_THROW(collection->create_subcollection(gko::span{2, 4}),
                 gko::InvalidStateError);
    ASSERT_THROW(collection->create_subcollection(gko::span{4, 4}),
                 gko::InvalidStateError);
    ASSERT_THROW(collection->create_subcollection(gko::span{2, 1}),
                 gko::InvalidStateError);
}


TEST_F(VectorCollection, CanCreateSubcollectionOfSubcollection)
{
    auto collection = create_collection(vectors.begin(), vectors.end());
    auto subcollection = collection->create_subcollection(gko::span{1, 3});

    auto subsubcollection =
        subcollection->create_subcollection(gko::span{1, 2});

    ASSERT_EQ(subsubcollection->get_size(), 1);
    ASSERT_EQ(subsubcollection->get_element_size(), gko::dim<2>(2, 2));
    ASSERT_EQ(subsubcollection->at(0), collection->at(2));
    assert_equal(subsubcollection->at(0), vectors[2].get());
    auto view = subsubcollection->get_device_view();
    ASSERT_EQ(view.size, 1);
    EXPECT_EQ(view(0, 0, 0), 9.0);
    EXPECT_EQ(view(0, 1, 1), 12.0);
}


TEST_F(VectorCollection, SubcollectionElementsShareDataWithCollection)
{
    auto collection = create_collection(vectors.begin(), vectors.end());

    auto subcollection = collection->create_subcollection(gko::span{1, 3});
    dynamic_cast<Vec*>(subcollection->at(0))->at(0, 1) = -1.0;
    dynamic_cast<Vec*>(collection->at(2))->at(1, 0) = -2.0;

    EXPECT_EQ(dynamic_cast<Vec*>(collection->at(1))->at(0, 1), -1.0);
    EXPECT_EQ(collection->get_device_view()(1, 0, 1), -1.0);
    EXPECT_EQ(dynamic_cast<Vec*>(subcollection->at(1))->at(1, 0), -2.0);
    EXPECT_EQ(subcollection->get_device_view()(1, 1, 0), -2.0);
}


TEST_F(VectorCollection, SubcollectionOutlivesCollection)
{
    auto collection = create_collection(vectors.begin(), vectors.end());
    auto subcollection = collection->create_subcollection(gko::span{0, 2});

    collection.reset();

    ASSERT_EQ(subcollection->get_size(), 2);
    for (gko::size_type i = 0; i < 2; ++i) {
        assert_equal(subcollection->at(i), vectors[i].get());
    }
}
