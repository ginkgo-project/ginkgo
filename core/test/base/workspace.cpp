// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include <typeinfo>

#include <gtest/gtest-death-test.h>
#include <gtest/gtest.h>

#include <ginkgo/core/base/executor.hpp>
#include <ginkgo/core/base/workspace.hpp>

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
    gko::detail::any_array array;

    ASSERT_TRUE(array.empty());
    ASSERT_FALSE(array.template contains<int>());
}


TEST_F(Workspace, AnyArrayDefaultConstructedIsEmptyAfterClear)
{
    gko::detail::any_array array;

    array.clear();

    ASSERT_TRUE(array.empty());
    ASSERT_FALSE(array.template contains<int>());
}


TEST_F(Workspace, AnyArrayInitWorks)
{
    gko::detail::any_array array;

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
    gko::detail::any_array array;
    auto& arr = array.template init<int>(exec, 1);

    array.clear();

    ASSERT_TRUE(array.empty());
    ASSERT_FALSE(array.template contains<int>());
}


TEST_F(Workspace, CreatedWorkspaceHasNoSlots)
{
    auto ws = gko::Workspace::create(exec);

    ASSERT_EQ(ws->get_num_operators(), 0);
    ASSERT_EQ(ws->get_num_arrays(), 0);
}


TEST_F(Workspace, SetSizeSetsTheNumberOfSlots)
{
    auto ws = gko::Workspace::create(exec);

    ws->set_size(2, 3);

    ASSERT_EQ(ws->get_num_operators(), 2);
    ASSERT_EQ(ws->get_num_arrays(), 3);
}


TEST_F(Workspace, CanCreateArrays)
{
    auto ws_ptr = gko::Workspace::create(exec);
    auto& ws = *ws_ptr;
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
    auto ws_ptr = gko::Workspace::create(exec);
    auto& ws = *ws_ptr;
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
    auto ws_ptr = gko::Workspace::create(exec);
    auto& ws = *ws_ptr;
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
    auto ws_ptr = gko::Workspace::create(exec);
    auto& ws = *ws_ptr;
    ws.set_size(0, 1);
    ws.create_or_get_array<double>(0, 3);

    GKO_EXPECT_ASSERTION_FAILURE(ws.create_or_get_array<int>(0, 4));
}


#endif


TEST_F(Workspace, CanCreateOperators)
{
    auto ws_ptr = gko::Workspace::create(exec);
    auto& ws = *ws_ptr;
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
    auto ws_ptr = gko::Workspace::create(exec);
    auto& ws = *ws_ptr;
    ws.set_size(1, 0);
    auto op1 = ws.create_or_get_vector(0, [&] { return Vector1::create(exec); },
                                       typeid(Vector1), {});

    auto op1_reuse = ws.create_or_get_vector(
        0, [&] { return Vector1::create(exec); }, typeid(Vector1), {});

    ASSERT_EQ(op1, op1_reuse);
}


TEST_F(Workspace, ChecksExactOperatorType)
{
    auto ws_ptr = gko::Workspace::create(exec);
    auto& ws = *ws_ptr;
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
    auto ws_ptr = gko::Workspace::create(exec);
    auto& ws = *ws_ptr;
    ws.set_size(1, 0);
    const gko::dim<2> size{1, 2};
    ws.create_or_get_vector(0, [&] { return Vector1::create(exec); },
                            typeid(Vector1), {});

    auto op1 = ws.create_or_get_vector(
        0, [&] { return Vector1::create(exec, size); }, typeid(Vector1), size);

    ASSERT_EQ(op1->get_size(), size);
}


TEST_F(Workspace, CreateIfReusesWhileThePredicateIsFalse)
{
    auto ws = gko::Workspace::create(exec);
    ws->set_size(1, 0);
    auto never = [](const gko::AbstractMultiVector&) { return false; };
    auto op1 = ws->create_or_get_vector_if(
        0, never, [&] { return Vector1::create(exec); });

    auto op1_reuse = ws->create_or_get_vector_if(
        0, never, [&] { return Vector2::create(exec); });

    ASSERT_EQ(op1, op1_reuse);
    GKO_ASSERT_DYNAMIC_TYPE(op1_reuse, Vector1);
}


TEST_F(Workspace, CreateIfRecreatesWhenThePredicateHolds)
{
    auto ws = gko::Workspace::create(exec);
    ws->set_size(1, 0);
    auto op1 = ws->create_or_get_vector_if(
        0, [](const gko::AbstractMultiVector&) { return false; },
        [&] { return Vector1::create(exec); });
    const gko::AbstractMultiVector* checked = nullptr;

    auto op2 = ws->create_or_get_vector_if(
        0,
        [&](const gko::AbstractMultiVector& op) {
            checked = &op;
            return true;
        },
        [&] { return Vector2::create(exec); });

    ASSERT_EQ(checked, op1);
    GKO_ASSERT_DYNAMIC_TYPE(op2, Vector2);
    ASSERT_EQ(ws->get_vector(0), op2);
}


TEST_F(Workspace, CreateIfCreatesEmptySlotWithoutCheckingThePredicate)
{
    auto ws = gko::Workspace::create(exec);
    ws->set_size(1, 0);
    bool checked = false;

    auto op = ws->create_or_get_vector_if(
        0,
        [&](const gko::AbstractMultiVector&) {
            checked = true;
            return false;
        },
        [&] { return Vector1::create(exec); });

    ASSERT_FALSE(checked);
    GKO_ASSERT_DYNAMIC_TYPE(op, Vector1);
}


TEST_F(Workspace, ClearResetsOperators)
{
    auto ws_ptr = gko::Workspace::create(exec);
    auto& ws = *ws_ptr;
    ws.set_size(1, 0);
    auto op1 = ws.create_or_get_vector(0, [&] { return Vector1::create(exec); },
                                       typeid(Vector1), {});

    ws.clear();

    ASSERT_EQ(ws.get_vector(0), nullptr);
}


TEST_F(Workspace, IsNotEmptyWithAnOperator)
{
    auto ws_ptr = gko::Workspace::create(exec);
    auto& ws = *ws_ptr;
    ws.set_size(1, 1);
    ws.create_or_get_vector(0, [&] { return Vector1::create(exec); },
                            typeid(Vector1), {});

    ASSERT_FALSE(ws.empty());
}


TEST_F(Workspace, IsNotEmptyWithAnArray)
{
    auto ws_ptr = gko::Workspace::create(exec);
    auto& ws = *ws_ptr;
    ws.set_size(1, 1);
    ws.create_or_get_array<int>(0, 2);

    ASSERT_FALSE(ws.empty());
}


TEST_F(Workspace, MoveTransfersOperatorsToDestination)
{
    auto ws_ptr = gko::Workspace::create(exec);
    auto& ws = *ws_ptr;
    ws.set_size(1, 0);
    auto op1 = ws.create_or_get_vector(0, [&] { return Vector1::create(exec); },
                                       typeid(Vector1), {});

    gko::Workspace ws2{std::move(ws)};

    ASSERT_EQ(ws2.get_vector(0), op1);
}


TEST_F(Workspace, SetExecutorChangesExecutor)
{
    auto exec1 = gko::ReferenceExecutor::create();
    auto exec2 = gko::ReferenceExecutor::create();
    auto ws_ptr = gko::Workspace::create(exec1);
    auto& ws = *ws_ptr;

    ws.set_executor(exec2);

    ASSERT_EQ(ws.get_executor(), exec2);
}


TEST_F(Workspace, SetExecutorClearsSlotsWhenExecutorChanges)
{
    auto exec1 = gko::ReferenceExecutor::create();
    auto exec2 = gko::ReferenceExecutor::create();
    auto ws_ptr = gko::Workspace::create(exec1);
    auto& ws = *ws_ptr;
    ws.set_size(1, 0);
    ws.create_or_get_vector(0, [&] { return Vector1::create(exec1); },
                            typeid(Vector1), {});

    ws.set_executor(exec2);

    ASSERT_EQ(ws.get_executor(), exec2);
    ASSERT_EQ(ws.get_vector(0), nullptr);
}


TEST_F(Workspace, SetExecutorPreservesSlotsWhenExecutorUnchanged)
{
    auto ws_ptr = gko::Workspace::create(exec);
    auto& ws = *ws_ptr;
    ws.set_size(1, 0);
    auto op1 = ws.create_or_get_vector(0, [&] { return Vector1::create(exec); },
                                       typeid(Vector1), {});

    ws.set_executor(exec);

    ASSERT_EQ(ws.get_vector(0), op1);
}


TEST_F(Workspace, ClaimByOtherTypeClearsSlotsButKeepsChildren)
{
    auto ws = gko::Workspace::create(exec);
    gko::detail::claim_workspace(*ws, typeid(Vector1));
    ws->set_size(1, 1);
    ws->create_or_get_vector(
        0,
        [&] {
            return Vector1::create(exec, gko::dim<2>{2, 1});
        },
        typeid(Vector1), gko::dim<2>{2, 1});
    ws->create_or_get_array<double>(0, 3);
    auto* child = ws->get_or_create_child("child");

    gko::detail::claim_workspace(*ws, typeid(Vector2));

    ASSERT_TRUE(ws->empty());
    ASSERT_EQ(ws->get_child("child"), child);
}


TEST_F(Workspace, ClaimBySameTypeKeepsSlots)
{
    auto ws = gko::Workspace::create(exec);
    gko::detail::claim_workspace(*ws, typeid(Vector1));
    ws->set_size(1, 0);
    auto* op = ws->create_or_get_vector(
        0,
        [&] {
            return Vector1::create(exec, gko::dim<2>{2, 1});
        },
        typeid(Vector1), gko::dim<2>{2, 1});

    gko::detail::claim_workspace(*ws, typeid(Vector1));

    ASSERT_EQ(ws->get_vector(0), op);
}
