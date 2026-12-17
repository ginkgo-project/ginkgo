// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include <gtest/gtest.h>

#include <ginkgo/core/matrix/dense.hpp>
#include <ginkgo/core/matrix/identity.hpp>
#include <ginkgo/core/matrix/multivector.hpp>

#include "core/test/utils.hpp"


namespace {


template <typename T>
class Identity : public ::testing::Test {
protected:
    using value_type = T;
    using Id = gko::matrix::Identity;
    using Vec = gko::matrix::MultiVector<value_type>;
    using MixedVec = gko::matrix::MultiVector<gko::next_precision<value_type>>;

    Identity() : exec(gko::ReferenceExecutor::create()) {}

    std::shared_ptr<const gko::Executor> exec;
};


TYPED_TEST_SUITE(Identity, gko::test::ValueTypes, TypenameNameGenerator);


TYPED_TEST(Identity, AppliesToVector)
{
    using Id = typename TestFixture::Id;
    using Vec = typename TestFixture::Vec;
    auto identity = Id::create(this->exec, 3);
    auto x = gko::initialize<Vec>({3.0, -1.0, 2.0}, this->exec);
    auto b = gko::initialize<Vec>({2.0, 1.0, 5.0}, this->exec);

    identity->apply(b, x);

    GKO_ASSERT_MTX_NEAR(x, l({2.0, 1.0, 5.0}), 0.0);
}


TYPED_TEST(Identity, AppliesToMultipleVectors)
{
    using Id = typename TestFixture::Id;
    using Vec = typename TestFixture::Vec;
    using T = typename TestFixture::value_type;
    auto identity = Id::create(this->exec, 3);
    auto x = Vec::create(this->exec, gko::dim<2>{3, 2}, 3);
    auto b = gko::initialize<Vec>(
        3, {I<T>{2.0, 3.0}, I<T>{1.0, 2.0}, I<T>{5.0, -1.0}}, this->exec);

    identity->apply(b, x);

    GKO_ASSERT_MTX_NEAR(x, l({{2.0, 3.0}, {1.0, 2.0}, {5.0, -1.0}}), 0.0);
}


TYPED_TEST(Identity, AppliesToMixedVector)
{
    using Id = typename TestFixture::Id;
    using Vec = typename TestFixture::Vec;
    using MixedVec = typename TestFixture::MixedVec;
    auto identity = Id::create(this->exec, 3);
    auto x = gko::initialize<Vec>({3.0, -1.0, 2.0}, this->exec);
    auto b = gko::initialize<MixedVec>({2.0, 1.0, 5.0}, this->exec);

    identity->apply(b, x);

    GKO_ASSERT_MTX_NEAR(x, l({2.0, 1.0, 5.0}), 0.0);
}


TYPED_TEST(Identity, AppliesLinearCombinationToVector)
{
    using Id = typename TestFixture::Id;
    using Vec = typename TestFixture::Vec;
    auto identity = Id::create(this->exec, 3);
    auto alpha = gko::initialize<Vec>({2.0}, this->exec);
    auto beta = gko::initialize<Vec>({1.0}, this->exec);
    auto x = gko::initialize<Vec>({3.0, -1.0, 2.0}, this->exec);
    auto b = gko::initialize<Vec>({2.0, 1.0, 5.0}, this->exec);

    identity->apply(alpha, b, beta, x);

    GKO_ASSERT_MTX_NEAR(x, l({7.0, 1.0, 12.0}), 0.0);
}


TYPED_TEST(Identity, AppliesLinearCombinationToMixedVector)
{
    using Id = typename TestFixture::Id;
    using Vec = typename TestFixture::Vec;
    using MixedVec = typename TestFixture::MixedVec;
    auto identity = Id::create(this->exec, 3);
    auto alpha = gko::initialize<MixedVec>({2.0}, this->exec);
    auto beta = gko::initialize<Vec>({1.0}, this->exec);
    auto x = gko::initialize<Vec>({3.0, -1.0, 2.0}, this->exec);
    auto b = gko::initialize<MixedVec>({2.0, 1.0, 5.0}, this->exec);

    identity->apply(alpha, b, beta, x);

    GKO_ASSERT_MTX_NEAR(x, l({7.0, 1.0, 12.0}), 0.0);
}


TYPED_TEST(Identity, AppliesLinearCombinationToMultipleVectors)
{
    using Id = typename TestFixture::Id;
    using Vec = typename TestFixture::Vec;
    using T = typename TestFixture::value_type;
    auto identity = Id::create(this->exec, 3);
    auto alpha = gko::initialize<Vec>({2.0}, this->exec);
    auto beta = gko::initialize<Vec>({1.0}, this->exec);
    auto x = gko::initialize<Vec>(
        3, {I<T>{3.0, 0.5}, I<T>{-1.0, 2.5}, I<T>{2.0, 3.5}}, this->exec);
    auto b = gko::initialize<Vec>(
        3, {I<T>{2.0, 3.0}, I<T>{1.0, 2.0}, I<T>{5.0, -1.0}}, this->exec);

    identity->apply(alpha, b, beta, x);

    GKO_ASSERT_MTX_NEAR(x, l({{7.0, 6.5}, {1.0, 6.5}, {12.0, 1.5}}), 0.0);
}


template <typename T>
class IdentityComplex : public ::testing::Test {
protected:
    using value_type = T;
    using Id = gko::matrix::Identity;
    using Vec = gko::matrix::MultiVector<value_type>;
    using RealVec = gko::matrix::MultiVector<gko::remove_complex<value_type>>;

    IdentityComplex() : exec(gko::ReferenceExecutor::create()) {}

    std::shared_ptr<const gko::Executor> exec;
};


TYPED_TEST_SUITE(IdentityComplex, gko::test::ComplexValueTypes,
                 TypenameNameGenerator);


TYPED_TEST(IdentityComplex, AppliesLinearCombinationWithRealScalars)
{
    using Id = typename TestFixture::Id;
    using Vec = typename TestFixture::Vec;
    using RealVec = typename TestFixture::RealVec;
    using T = typename TestFixture::value_type;
    auto identity = Id::create(this->exec, 3);
    auto alpha = gko::initialize<RealVec>({2.0}, this->exec);
    auto beta = gko::initialize<RealVec>({1.0}, this->exec);
    auto x = gko::initialize<Vec>({T{3.0, 0.0}, T{-1.0, 2.0}, T{2.0, 1.0}},
                                  this->exec);
    auto b = gko::initialize<Vec>({T{2.0, 1.0}, T{1.0, -1.0}, T{5.0, 0.0}},
                                  this->exec);

    identity->apply(alpha, b, beta, x);

    GKO_ASSERT_MTX_NEAR(x, l<T>({T{7.0, 2.0}, T{1.0, 0.0}, T{12.0, 1.0}}), 0.0);
}


TYPED_TEST(IdentityComplex, ApplyToMixedRealAndComplexVectorsThrows)
{
    using Id = typename TestFixture::Id;
    using Vec = typename TestFixture::Vec;
    using RealVec = typename TestFixture::RealVec;
    auto identity = Id::create(this->exec, 3);
    auto alpha = gko::initialize<Vec>({2.0}, this->exec);
    auto beta = gko::initialize<Vec>({1.0}, this->exec);
    auto real_alpha = gko::initialize<RealVec>({2.0}, this->exec);
    auto real_beta = gko::initialize<RealVec>({1.0}, this->exec);
    auto x = gko::initialize<Vec>({3.0, -1.0, 2.0}, this->exec);
    auto b = gko::initialize<Vec>({2.0, 1.0, 5.0}, this->exec);
    auto real_x = gko::initialize<RealVec>({3.0, -1.0, 2.0}, this->exec);
    auto real_b = gko::initialize<RealVec>({2.0, 1.0, 5.0}, this->exec);

    ASSERT_THROW(identity->apply(b, real_x), gko::NotSupported);
    ASSERT_THROW(identity->apply(real_b, x), gko::NotSupported);
    ASSERT_THROW(identity->apply(alpha, real_b, beta, real_x),
                 gko::NotImplemented);
    ASSERT_THROW(identity->apply(real_alpha, b, real_beta, real_x),
                 gko::NotImplemented);
    ASSERT_THROW(identity->apply(real_alpha, real_b, real_beta, x),
                 gko::NotImplemented);
}


}  // namespace
