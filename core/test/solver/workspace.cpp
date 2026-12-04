// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include <typeinfo>

#include <gtest/gtest-death-test.h>
#include <gtest/gtest.h>

#include <ginkgo/core/base/executor.hpp>
#include <ginkgo/core/matrix/multivector.hpp>
#include <ginkgo/core/solver/workspace.hpp>

#include "core/base/vector_collection.hpp"
#include "core/solver/solver_base.hpp"
#include "core/test/utils.hpp"
#include "core/test/utils/dummy_vector.hpp"


class Vector1 : public AbstractDummyVector<Vector1>,
                public gko::EnableCreateMethod<Vector1> {
public:
    using EnableCreateMethod::create;

    Vector1(std::shared_ptr<const gko::Executor> exec, gko::dim<2> size = {},
            gko::size_type stride = 0)
        : AbstractDummyVector(exec, size, size, gko::precision::fp64),
          stride_{stride}
    {}

    gko::size_type get_stride() { return stride_; }

protected:
    gko::size_type stride_;
};


class Vector2 : public AbstractDummyVector<Vector2>,
                public gko::EnableCreateMethod<Vector2> {
public:
    using EnableCreateMethod::create;

    Vector2(std::shared_ptr<const gko::Executor> exec, gko::dim<2> size = {},
            gko::size_type stride = 0)
        : AbstractDummyVector(exec, size, size, gko::precision::fp64),
          stride_{stride}
    {}

    gko::size_type get_stride() { return stride_; }

protected:
    gko::size_type stride_;
};


class DerivedVector : public Vector1,
                      public gko::EnableCreateMethod<DerivedVector> {
public:
    using EnableCreateMethod<DerivedVector>::create;

    DerivedVector(std::shared_ptr<const gko::Executor> exec,
                  gko::dim<2> size = {}, gko::size_type stride = 0)
        : Vector1(exec, size, stride)
    {}
};


class Workspace : public ::testing::Test {
protected:
    Workspace() : exec(gko::ReferenceExecutor::create()) {}

    std::shared_ptr<const gko::Executor> exec;
};


TEST_F(Workspace, AnyArrayDefaultConstructedIsEmpty)
{
    gko::solver::detail::any_array array;

    ASSERT_TRUE(array.empty());
    ASSERT_FALSE(array.template contains<int>());
}


TEST_F(Workspace, AnyArrayDefaultConstructedIsEmptyAfterClear)
{
    gko::solver::detail::any_array array;

    array.clear();

    ASSERT_TRUE(array.empty());
    ASSERT_FALSE(array.template contains<int>());
}


TEST_F(Workspace, AnyArrayInitWorks)
{
    gko::solver::detail::any_array array;

    auto& arr = array.template init<int>(exec, 1);

    ASSERT_FALSE(array.empty());
    ASSERT_TRUE(array.template contains<int>());
    ASSERT_FALSE(array.template contains<double>());
    ASSERT_EQ(&array.template get<int>(), &arr);
    ASSERT_EQ(arr.get_size(), 1);
    ASSERT_EQ(arr.get_executor(), exec);
}


TEST_F(Workspace, AnyArrayClearAfterInitWorks)
{
    gko::solver::detail::any_array array;
    auto& arr = array.template init<int>(exec, 1);

    array.clear();

    ASSERT_TRUE(array.empty());
    ASSERT_FALSE(array.template contains<int>());
}


TEST_F(Workspace, CanCreateArrays)
{
    gko::solver::detail::workspace ws{exec};
    ws.set_size(0, 2);

    auto& arr1 = ws.create_or_get_array<int>(1, 2);
    auto& arr2 = ws.create_or_get_array<double>(0, 3);

    ASSERT_EQ(arr1.get_size(), 2);
    ASSERT_EQ(arr2.get_size(), 3);
    ASSERT_EQ(arr1.get_executor(), exec);
    ASSERT_EQ(arr2.get_executor(), exec);
}


TEST_F(Workspace, CanReuseArrays)
{
    gko::solver::detail::workspace ws{exec};
    ws.set_size(0, 2);
    auto& arr1 = ws.create_or_get_array<int>(1, 2);
    auto& arr2 = ws.create_or_get_array<double>(0, 3);

    auto& arr1_reuse = ws.create_or_get_array<int>(1, 2);
    auto& arr2_reuse = ws.create_or_get_array<double>(0, 3);

    ASSERT_EQ(arr1.get_size(), 2);
    ASSERT_EQ(arr2.get_size(), 3);
    ASSERT_EQ(arr1.get_executor(), exec);
    ASSERT_EQ(arr2.get_executor(), exec);
    ASSERT_EQ(&arr1, &arr1_reuse);
    ASSERT_EQ(&arr2, &arr2_reuse);
}


TEST_F(Workspace, CanResizeArrays)
{
    gko::solver::detail::workspace ws{exec};
    ws.set_size(0, 2);
    auto& arr1 = ws.create_or_get_array<int>(1, 2);
    auto& arr2 = ws.create_or_get_array<double>(0, 3);

    auto& arr1_reuse = ws.create_or_get_array<int>(1, 4);
    auto& arr2_reuse = ws.create_or_get_array<double>(0, 5);

    ASSERT_EQ(arr1.get_size(), 4);
    ASSERT_EQ(arr2.get_size(), 5);
    ASSERT_EQ(arr1.get_executor(), exec);
    ASSERT_EQ(arr2.get_executor(), exec);
    ASSERT_EQ(&arr1, &arr1_reuse);
    ASSERT_EQ(&arr2, &arr2_reuse);
}


#ifndef NDEBUG


TEST_F(Workspace, AbortsOnDifferentArrayTypes)
{
    gko::solver::detail::workspace ws{exec};
    ws.set_size(0, 1);
    ws.create_or_get_array<double>(0, 3);

    GKO_EXPECT_ASSERTION_FAILURE(ws.create_or_get_array<int>(0, 4));
}


#endif


TEST_F(Workspace, CanCreateOperators)
{
    gko::solver::detail::workspace ws{exec};
    ws.set_size(2, 0);
    const gko::dim<2> size1{1, 2};
    const gko::dim<2> size2{5};
    const gko::size_type stride1 = 3;
    const gko::size_type stride2 = 6;

    auto op1 = ws.create_or_get_vector(
        1, [&] { return Vector1::create(exec, size1, stride1); },
        typeid(Vector1), size1);
    auto op2 = ws.create_or_get_vector(
        0, [&] { return Vector2::create(exec, size2, stride2); },
        typeid(Vector2), size2);

    ASSERT_EQ(op1->get_executor(), exec);
    ASSERT_EQ(op2->get_executor(), exec);
    ASSERT_EQ(op1->get_size(), size1);
    ASSERT_EQ(op2->get_size(), size2);
    GKO_ASSERT_DYNAMIC_TYPE(op1, Vector1);
    GKO_ASSERT_DYNAMIC_TYPE(op2, Vector2);
    ASSERT_EQ(gko::as<Vector1>(op1)->get_stride(), stride1);
    ASSERT_EQ(gko::as<Vector2>(op2)->get_stride(), stride2);
    ASSERT_EQ(op1, ws.get_vector(1));
    ASSERT_EQ(op2, ws.get_vector(0));
}


TEST_F(Workspace, CanReuseOperators)
{
    gko::solver::detail::workspace ws{exec};
    ws.set_size(1, 0);
    auto op1 = ws.create_or_get_vector(0, [&] { return Vector1::create(exec); },
                                       typeid(Vector1), {});

    auto op1_reuse = ws.create_or_get_vector(
        0, [&] { return Vector1::create(exec); }, typeid(Vector1), {});

    ASSERT_EQ(op1, op1_reuse);
}


TEST_F(Workspace, ChecksExactOperatorType)
{
    gko::solver::detail::workspace ws{exec};
    ws.set_size(1, 0);
    ws.create_or_get_vector(0, [&] { return Vector1::create(exec); },
                            typeid(Vector1), {});

    auto op1 = ws.create_or_get_vector(
        0, [&] { return std::make_unique<DerivedVector>(exec); },
        typeid(DerivedVector), {});

    GKO_ASSERT_DYNAMIC_TYPE(op1, DerivedVector);
}


TEST_F(Workspace, ChecksOperatorSize)
{
    gko::solver::detail::workspace ws{exec};
    ws.set_size(1, 0);
    const gko::dim<2> size{1, 2};
    ws.create_or_get_vector(0, [&] { return Vector1::create(exec); },
                            typeid(Vector1), {});

    auto op1 = ws.create_or_get_vector(
        0, [&] { return Vector1::create(exec, size); }, typeid(Vector1), size);

    ASSERT_EQ(op1->get_size(), size);
}


TEST_F(Workspace, ClearResetsOperators)
{
    gko::solver::detail::workspace ws{exec};
    ws.set_size(1, 0);
    auto op1 = ws.create_or_get_vector(0, [&] { return Vector1::create(exec); },
                                       typeid(Vector1), {});

    ws.clear();

    ASSERT_EQ(ws.get_vector(0), nullptr);
}


TEST_F(Workspace, MoveResetsOperators)
{
    gko::solver::detail::workspace ws{exec};
    ws.set_size(1, 0);
    auto op1 = ws.create_or_get_vector(0, [&] { return Vector1::create(exec); },
                                       typeid(Vector1), {});

    gko::solver::detail::workspace ws2{std::move(ws)};

    ASSERT_EQ(ws.get_vector(0), nullptr);
}


TEST_F(Workspace, AnyVectorCollectionDefaultConstructedIsEmpty)
{
    gko::solver::detail::any_vector_collection vc;

    ASSERT_TRUE(vc.empty());
    ASSERT_FALSE(vc.template contains<double>());
}


TEST_F(Workspace, AnyVectorCollectionDefaultConstructedIsEmptyAfterClear)
{
    gko::solver::detail::any_vector_collection vc;

    vc.clear();

    ASSERT_TRUE(vc.empty());
    ASSERT_FALSE(vc.template contains<double>());
}


TEST_F(Workspace, AnyVectorCollectionInitWorks)
{
    gko::solver::detail::any_vector_collection any_vc;
    auto blueprint = gko::matrix::MultiVector<double>::create(exec, {3, 2});

    auto vc = any_vc.template init<double>(blueprint, 4);

    ASSERT_FALSE(any_vc.empty());
    ASSERT_TRUE(any_vc.template contains<double>());
    ASSERT_FALSE(any_vc.template contains<float>());
    ASSERT_EQ(any_vc.template get<double>(), vc);
    ASSERT_EQ(vc->get_executor(), exec);
    ASSERT_EQ(vc->get_size(), 4);
    ASSERT_EQ(vc->get_element_size(), gko::dim<2>(3, 2));
    for (gko::size_type i = 0; i < 4; ++i) {
        GKO_ASSERT_DYNAMIC_TYPE(vc->at(i), gko::matrix::MultiVector<double>);
        ASSERT_EQ(vc->at(i)->get_size(), gko::dim<2>(3, 2));
    }
}


TEST_F(Workspace, AnyVectorCollectionClearAfterInitWorks)
{
    gko::solver::detail::any_vector_collection any_vc;
    auto blueprint = gko::matrix::MultiVector<double>::create(exec, {3, 2});
    any_vc.template init<double>(blueprint, 4);

    any_vc.clear();

    ASSERT_TRUE(any_vc.empty());
    ASSERT_FALSE(any_vc.template contains<double>());
}


TEST_F(Workspace, CanCreateVectorCollections)
{
    gko::solver::detail::workspace ws{exec};
    ws.set_size(2, 0);
    auto blueprint1 = gko::matrix::MultiVector<double>::create(exec, {3, 2});
    auto blueprint2 = gko::matrix::MultiVector<float>::create(exec, {5, 1});

    auto vc1 = ws.create_or_get_vector_collection<double>(1, blueprint1, 2);
    auto vc2 = ws.create_or_get_vector_collection<float>(0, blueprint2, 3);

    ASSERT_EQ(vc1->get_executor(), exec);
    ASSERT_EQ(vc2->get_executor(), exec);
    ASSERT_EQ(vc1->get_size(), 2);
    ASSERT_EQ(vc2->get_size(), 3);
    ASSERT_EQ(vc1->get_element_size(), gko::dim<2>(3, 2));
    ASSERT_EQ(vc2->get_element_size(), gko::dim<2>(5, 1));
    GKO_ASSERT_DYNAMIC_TYPE(vc1->at(0), gko::matrix::MultiVector<double>);
    GKO_ASSERT_DYNAMIC_TYPE(vc2->at(0), gko::matrix::MultiVector<float>);
}


TEST_F(Workspace, CanReuseVectorCollections)
{
    gko::solver::detail::workspace ws{exec};
    ws.set_size(1, 0);
    auto blueprint = gko::matrix::MultiVector<double>::create(exec, {3, 2});
    auto vc = ws.create_or_get_vector_collection<double>(0, blueprint, 2);
    auto vec0 = vc->at(0);

    auto vc_reuse = ws.create_or_get_vector_collection<double>(0, blueprint, 2);

    ASSERT_EQ(vc, vc_reuse);
    ASSERT_EQ(vec0, vc_reuse->at(0));
}


TEST_F(Workspace, CanReuseVectorCollectionsWithDifferentBlueprintObject)
{
    gko::solver::detail::workspace ws{exec};
    ws.set_size(1, 0);
    auto blueprint = gko::matrix::MultiVector<double>::create(exec, {3, 2});
    auto other_blueprint =
        gko::matrix::MultiVector<double>::create(exec, {3, 2});
    auto vc = ws.create_or_get_vector_collection<double>(0, blueprint, 2);

    auto vc_reuse =
        ws.create_or_get_vector_collection<double>(0, other_blueprint, 2);

    ASSERT_EQ(vc, vc_reuse);
}


TEST_F(Workspace, ChecksVectorCollectionSize)
{
    gko::solver::detail::workspace ws{exec};
    ws.set_size(1, 0);
    auto blueprint = gko::matrix::MultiVector<double>::create(exec, {3, 2});
    ws.create_or_get_vector_collection<double>(0, blueprint, 2);

    auto vc = ws.create_or_get_vector_collection<double>(0, blueprint, 4);

    ASSERT_EQ(vc->get_size(), 4);
    ASSERT_EQ(vc->get_element_size(), gko::dim<2>(3, 2));
}


TEST_F(Workspace, ChecksVectorCollectionElementSize)
{
    gko::solver::detail::workspace ws{exec};
    ws.set_size(1, 0);
    auto blueprint = gko::matrix::MultiVector<double>::create(exec, {3, 2});
    auto other_blueprint =
        gko::matrix::MultiVector<double>::create(exec, {4, 1});
    ws.create_or_get_vector_collection<double>(0, blueprint, 2);

    auto vc = ws.create_or_get_vector_collection<double>(0, other_blueprint, 2);

    ASSERT_EQ(vc->get_size(), 2);
    ASSERT_EQ(vc->get_element_size(), gko::dim<2>(4, 1));
    ASSERT_EQ(vc->at(0)->get_size(), gko::dim<2>(4, 1));
}


TEST_F(Workspace, CanCreateEmptyVectorCollection)
{
    gko::solver::detail::workspace ws{exec};
    ws.set_size(1, 0);
    auto blueprint = gko::matrix::MultiVector<double>::create(exec, {3, 2});

    auto vc = ws.create_or_get_vector_collection<double>(0, blueprint, 0);
    auto vc_reuse = ws.create_or_get_vector_collection<double>(0, blueprint, 0);

    ASSERT_EQ(vc->get_size(), 0);
    ASSERT_EQ(vc, vc_reuse);
}


TEST_F(Workspace, ClearResetsVectorCollections)
{
    gko::solver::detail::workspace ws{exec};
    ws.set_size(1, 0);
    auto blueprint = gko::matrix::MultiVector<double>::create(exec, {3, 2});
    ws.create_or_get_vector_collection<double>(0, blueprint, 2);

    ws.clear();
    auto float_blueprint =
        gko::matrix::MultiVector<float>::create(exec, {3, 2});
    auto vc = ws.create_or_get_vector_collection<float>(0, float_blueprint, 3);

    ASSERT_EQ(vc->get_size(), 3);
    GKO_ASSERT_DYNAMIC_TYPE(vc->at(0), gko::matrix::MultiVector<float>);
}


#ifndef NDEBUG


TEST_F(Workspace, AbortsOnDifferentVectorCollectionTypes)
{
    gko::solver::detail::workspace ws{exec};
    ws.set_size(1, 0);
    auto blueprint = gko::matrix::MultiVector<double>::create(exec, {3, 2});
    ws.create_or_get_vector_collection<double>(0, blueprint, 2);

    GKO_EXPECT_ASSERTION_FAILURE(
        ws.create_or_get_vector_collection<float>(0, blueprint, 2));
}


#endif
