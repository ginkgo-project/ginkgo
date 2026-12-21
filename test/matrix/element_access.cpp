// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include <gtest/gtest.h>

#include <ginkgo/core/base/batch_dim.hpp>
#include <ginkgo/core/base/batch_multi_vector.hpp>
#include <ginkgo/core/base/exception.hpp>
#include <ginkgo/core/matrix/batch_dense.hpp>
#include <ginkgo/core/matrix/dense.hpp>
#include <ginkgo/core/matrix/ell.hpp>
#include <ginkgo/core/matrix/hybrid.hpp>
#include <ginkgo/core/matrix/multivector.hpp>
#include <ginkgo/core/matrix/sellp.hpp>

#include "test/utils/common_fixture.hpp"


class ElementAccess : public CommonTestFixture {
protected:
    // element access throws exactly when the host cannot access the memory
    template <typename Access>
    void assert_host_access(Access access)
    {
        if (exec->is_accessible_from_host()) {
            ASSERT_NO_THROW(access());
        } else {
            ASSERT_THROW(access(), gko::NotSupported);
        }
    }
};


TEST_F(ElementAccess, DenseAtRequiresHostAccessibleMemory)
{
    auto mtx = gko::matrix::Dense<value_type>::create(exec, gko::dim<2>{2, 3});
    const auto* const_mtx = mtx.get();

    assert_host_access([&] { mtx->at(1, 2) = value_type{1}; });
    assert_host_access([&] { return const_mtx->at(1, 2); });
}


TEST_F(ElementAccess, MultiVectorAtRequiresHostAccessibleMemory)
{
    auto vec =
        gko::matrix::MultiVector<value_type>::create(exec, gko::dim<2>{2, 3});
    const auto* const_vec = vec.get();

    assert_host_access([&] { vec->at(1, 2) = value_type{1}; });
    assert_host_access([&] { return const_vec->at(1, 2); });
    assert_host_access([&] { vec->at(5) = value_type{1}; });
    assert_host_access([&] { return const_vec->at(5); });
}


TEST_F(ElementAccess, BatchMultiVectorAtRequiresHostAccessibleMemory)
{
    auto vec = gko::batch::MultiVector<value_type>::create(
        exec, gko::batch_dim<2>(2, gko::dim<2>{2, 3}));
    const auto* const_vec = vec.get();

    assert_host_access([&] { vec->at(1, 1, 2) = value_type{1}; });
    assert_host_access([&] { return const_vec->at(1, 1, 2); });
    assert_host_access([&] { vec->at(1, 5) = value_type{1}; });
    assert_host_access([&] { return const_vec->at(1, 5); });
}


TEST_F(ElementAccess, BatchDenseAtRequiresHostAccessibleMemory)
{
    auto mtx = gko::batch::matrix::Dense<value_type>::create(
        exec, gko::batch_dim<2>(2, gko::dim<2>{2, 3}));
    const auto* const_mtx = mtx.get();

    assert_host_access([&] { mtx->at(1, 1, 2) = value_type{1}; });
    assert_host_access([&] { return const_mtx->at(1, 1, 2); });
    assert_host_access([&] { mtx->at(1, 5) = value_type{1}; });
    assert_host_access([&] { return const_mtx->at(1, 5); });
}


TEST_F(ElementAccess, EllValAtAndColAtRequireHostAccessibleMemory)
{
    auto mtx = gko::matrix::Ell<value_type, index_type>::create(
        exec, gko::dim<2>{2, 3}, 2);
    const auto* const_mtx = mtx.get();

    assert_host_access([&] { mtx->val_at(1, 1) = value_type{1}; });
    assert_host_access([&] { return const_mtx->val_at(1, 1); });
    assert_host_access([&] { mtx->col_at(1, 1) = index_type{2}; });
    assert_host_access([&] { return const_mtx->col_at(1, 1); });
}


TEST_F(ElementAccess, HybridEllValAtAndColAtRequireHostAccessibleMemory)
{
    auto mtx = gko::matrix::Hybrid<value_type, index_type>::create(
        exec, gko::dim<2>{2, 3}, 2);
    const auto* const_mtx = mtx.get();

    assert_host_access([&] { mtx->ell_val_at(1, 1) = value_type{1}; });
    assert_host_access([&] { return const_mtx->ell_val_at(1, 1); });
    assert_host_access([&] { mtx->ell_col_at(1, 1) = index_type{2}; });
    assert_host_access([&] { return const_mtx->ell_col_at(1, 1); });
}


TEST_F(ElementAccess, SellpValAtAndColAtRequireHostAccessibleMemory)
{
    auto mtx = gko::matrix::Sellp<value_type, index_type>::create(
        exec, gko::dim<2>{2, 3}, 2);
    const auto* const_mtx = mtx.get();

    assert_host_access([&] { mtx->val_at(1, 0, 1) = value_type{1}; });
    assert_host_access([&] { return const_mtx->val_at(1, 0, 1); });
    assert_host_access([&] { mtx->col_at(1, 0, 1) = index_type{2}; });
    assert_host_access([&] { return const_mtx->col_at(1, 0, 1); });
}


#if defined(GKO_COMPILING_CUDA) || defined(GKO_COMPILING_HIP)


TEST_F(ElementAccess, AtWorksWithUnifiedMemory)
{
#ifdef GKO_COMPILING_CUDA
    using unified_allocator = gko::CudaUnifiedAllocator;
#else
    using unified_allocator = gko::HipUnifiedAllocator;
#endif
    auto unified_exec = gko::EXEC_TYPE::create(
        exec->get_device_id(), ref,
        std::make_shared<unified_allocator>(exec->get_device_id()));
    auto vec = gko::matrix::MultiVector<value_type>::create(unified_exec,
                                                            gko::dim<2>{2, 3});

    vec->at(1, 2) = value_type{1};

    ASSERT_EQ(vec->at(1, 2), value_type{1});
}


#endif
