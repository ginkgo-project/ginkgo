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
#include "core/test/utils/dummy_vector.hpp"


/**
 * A vector type that is neither matrix::MultiVector nor distributed::Vector.
 * It stores its data in a MultiVector, so that it can be used in a
 * VectorCollection, and counts the calls to compute_norm2.
 */
template <typename ValueType>
class WrappedVector : public AbstractDummyVector<WrappedVector<ValueType>> {
public:
    using inner_type = gko::matrix::MultiVector<ValueType>;

    WrappedVector(std::shared_ptr<inner_type> inner,
                  std::shared_ptr<int> num_norm2_calls)
        : AbstractDummyVector<WrappedVector>(
              inner->get_executor(), inner->get_size(), inner->get_size(),
              inner->get_precision()),
          inner_{std::move(inner)},
          num_norm2_calls_{std::move(num_norm2_calls)}
    {}

    inner_type* get_inner() { return inner_.get(); }

    int num_calls = 0;

protected:
    [[nodiscard]] std::unique_ptr<gko::AbstractMultiVector>
    create_generic_with_same_config_impl() const override
    {
        return std::make_unique<WrappedVector>(
            inner_type::create(inner_->get_executor(), inner_->get_size(),
                               inner_->get_stride()),
            num_norm2_calls_);
    }

    void compute_norm2_impl(gko::AbstractMultiVector* result,
                            gko::array<char>& tmp) const override
    {
        ++*num_norm2_calls_;
        inner_->compute_norm2(result, tmp);
    }

    [[nodiscard]] std::variant<
#if GINKGO_ENABLE_HALF
        gko::AbstractMultiVector::device_view<gko::half>,
        gko::AbstractMultiVector::device_view<std::complex<gko::half>>,
#endif
#if GINKGO_ENABLE_BFLOAT16
        gko::AbstractMultiVector::device_view<gko::bfloat16>,
        gko::AbstractMultiVector::device_view<std::complex<gko::bfloat16>>,
#endif
        gko::AbstractMultiVector::device_view<float>,
        gko::AbstractMultiVector::device_view<std::complex<float>>,
        gko::AbstractMultiVector::device_view<double>,
        gko::AbstractMultiVector::device_view<std::complex<double>>>
    get_local_device_view_generic_impl() override
    {
        return inner_->template get_local_device_view<ValueType>();
    }

    [[nodiscard]] std::variant<
#if GINKGO_ENABLE_HALF
        gko::AbstractMultiVector::device_view<const gko::half>,
        gko::AbstractMultiVector::device_view<const std::complex<gko::half>>,
#endif
#if GINKGO_ENABLE_BFLOAT16
        gko::AbstractMultiVector::device_view<const gko::bfloat16>,
        gko::AbstractMultiVector::device_view<
            const std::complex<gko::bfloat16>>,
#endif
        gko::AbstractMultiVector::device_view<const float>,
        gko::AbstractMultiVector::device_view<const std::complex<float>>,
        gko::AbstractMultiVector::device_view<const double>,
        gko::AbstractMultiVector::device_view<const std::complex<double>>>
    get_const_local_device_view_generic_impl() const override
    {
        return inner_->template get_const_local_device_view<ValueType>();
    }

    [[nodiscard]] std::unique_ptr<gko::AbstractMultiVector>
    create_column_view_generic_impl(gko::span columns) override
    {
        return std::make_unique<WrappedVector>(
            inner_->create_column_view(columns), num_norm2_calls_);
    }

    [[nodiscard]] std::unique_ptr<const gko::AbstractMultiVector>
    create_column_view_generic_impl(gko::span columns) const override
    {
        return std::make_unique<WrappedVector>(
            inner_->create_column_view(columns), num_norm2_calls_);
    }

private:
    std::shared_ptr<inner_type> inner_;
    std::shared_ptr<int> num_norm2_calls_;
};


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


TYPED_TEST(VectorCollection, ComputesSquaredNorm2)
{
    using Mtx = typename TestFixture::Mtx;
    using T = typename TestFixture::value_type;
    using T_nc = typename TestFixture::real_type;
    using NormVector = typename TestFixture::NormVector;
    std::vector<std::shared_ptr<Mtx>> vectors{
        gko::initialize<Mtx>({I<T>{1.0, 0.0}, I<T>{2.0, 3.0}, I<T>{2.0, 4.0}},
                             this->exec),
        gko::initialize<Mtx>({I<T>{4.0, 1.0}, I<T>{4.0, -4.0}, I<T>{-7.0, 8.0}},
                             this->exec)};
    auto collection = this->create_collection(vectors);
    auto result = NormVector::create(this->exec, gko::dim<2>{1, 4});
    gko::array<char> tmp{this->exec};

    gko::kernels::reference::vector_collection::compute_squared_norm2(
        this->exec, collection->get_const_device_view(),
        result->get_device_view(), tmp);

    EXPECT_EQ(result->at(0, 0), T_nc{9.0});
    EXPECT_EQ(result->at(0, 1), T_nc{25.0});
    EXPECT_EQ(result->at(0, 2), T_nc{81.0});
    EXPECT_EQ(result->at(0, 3), T_nc{81.0});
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


TYPED_TEST(VectorCollection, ComputesNorm2OfOtherVectorTypes)
{
    using Mtx = typename TestFixture::Mtx;
    using T = typename TestFixture::value_type;
    using T_nc = typename TestFixture::real_type;
    using NormVector = typename TestFixture::NormVector;
    using Wrapped = WrappedVector<T>;
    auto num_norm2_calls = std::make_shared<int>(0);
    auto blueprint = std::make_unique<Wrapped>(
        Mtx::create(this->exec, gko::dim<2>{3, 2}), num_norm2_calls);
    auto collection =
        TestFixture::Collection::create_with_config_of(blueprint, 3);
    const std::vector<std::shared_ptr<Mtx>> values{
        gko::initialize<Mtx>({I<T>{1.0, 0.0}, I<T>{2.0, 3.0}, I<T>{2.0, 4.0}},
                             this->exec),
        gko::initialize<Mtx>({I<T>{2.0, 0.0}, I<T>{3.0, 0.0}, I<T>{6.0, 0.0}},
                             this->exec),
        gko::initialize<Mtx>({I<T>{4.0, 1.0}, I<T>{4.0, -4.0}, I<T>{-7.0, 8.0}},
                             this->exec)};
    for (gko::size_type i = 0; i < values.size(); ++i) {
        auto element = dynamic_cast<Wrapped*>(collection->at(i));
        ASSERT_NE(element, nullptr);
        element->get_inner()->copy_from(values[i]);
    }
    auto result = NormVector::create(this->exec, gko::dim<2>{1, 6});

    gko::compute_norm2<T>(collection, result);

    EXPECT_EQ(*num_norm2_calls, 3);
    EXPECT_EQ(result->at(0, 0), T_nc{3.0});
    EXPECT_EQ(result->at(0, 1), T_nc{5.0});
    EXPECT_EQ(result->at(0, 2), T_nc{7.0});
    EXPECT_EQ(result->at(0, 3), T_nc{0.0});
    EXPECT_EQ(result->at(0, 4), T_nc{9.0});
    EXPECT_EQ(result->at(0, 5), T_nc{9.0});
}


TYPED_TEST(VectorCollection, ComputeNorm2ThrowsOnWrongResultSize)
{
    using Mtx = typename TestFixture::Mtx;
    using T = typename TestFixture::value_type;
    using NormVector = typename TestFixture::NormVector;
    auto collection = TestFixture::Collection::create_with_config_of(
        Mtx::create(this->exec, gko::dim<2>{3, 2}), 2);
    auto result = NormVector::create(this->exec, gko::dim<2>{1, 2});

    ASSERT_THROW(gko::compute_norm2<T>(collection, result),
                 gko::DimensionMismatch);
}
