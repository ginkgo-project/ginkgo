// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include <gtest/gtest.h>

#include <ginkgo/core/base/executor.hpp>

#include "core/test/matrix/fbcsr_sample.hpp"
#include "core/test/utils.hpp"


namespace {


class Fbcsr : public ::testing::Test {
protected:
#if GKO_DPCPP_SINGLE_MODE
    using vtype = float;
#else
    using vtype = double;
#endif  // GKO_DPCPP_SINGLE_MODE
    using Mtx = gko::matrix::Fbcsr<vtype>;

    void SetUp()
    {
        ASSERT_GT(gko::SyclExecutor::get_num_devices("all"), 0);
        ref = gko::ReferenceExecutor::create();
        sycl = gko::SyclExecutor::create(0, ref);
    }

    void TearDown()
    {
        if (sycl != nullptr) {
            ASSERT_NO_THROW(sycl->synchronize());
        }
    }

    std::shared_ptr<gko::ReferenceExecutor> ref;
    std::shared_ptr<const gko::SyclExecutor> sycl;

    std::unique_ptr<Mtx> mtx;
};


TEST_F(Fbcsr, CanWriteFromMatrixOnDevice)
{
    using value_type = Mtx::value_type;
    using index_type = Mtx::index_type;
    using MatData = gko::matrix_data<value_type, index_type>;
    gko::testing::FbcsrSample<value_type, index_type> sample(ref);
    auto refmat = sample.generate_fbcsr();
    auto syclmat = gko::clone(sycl, refmat);
    MatData refdata;
    MatData sycldata;

    refmat->write(refdata);
    syclmat->write(sycldata);

    ASSERT_TRUE(refdata.nonzeros == sycldata.nonzeros);
}


}  // namespace
