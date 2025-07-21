// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include <gtest/gtest.h>

#include <ginkgo/core/stop/iteration.hpp>


namespace {


constexpr gko::size_type test_iterations = 10;


class Iteration : public ::testing::Test {
protected:
    Iteration() : exec_{gko::ReferenceExecutor::create()}
    {
        factory_ = gko::stop::Iteration::build()
                       .with_max_iters(test_iterations)
                       .on(exec_);
    }

    std::unique_ptr<gko::stop::Iteration::Factory> factory_;
    std::shared_ptr<const gko::Executor> exec_;
};


TEST_F(Iteration, SimplifiedInterface)
{
    auto factory = gko::stop::max_iters(test_iterations).on(exec_);
    ASSERT_EQ(factory->get_parameters().max_iters, test_iterations);
}


TEST_F(Iteration, WaitsTillIteration)
{
    gko::array<bool> stop_indicators(exec_->get_master(), 2);
    stop_indicators.get_data()[0] = false;
    gko::array<gko::stopping_status> stop_status(exec_, 1);
    stop_status.get_data()[0].reset();
    constexpr gko::uint8 RelativeStoppingId{1};
    auto criterion = factory_->generate(nullptr, nullptr, nullptr);

    ASSERT_FALSE(criterion->update()
                     .num_iterations(test_iterations - 1)
                     .check(RelativeStoppingId, true, &stop_status,
                            stop_indicators.get_data()));
    ASSERT_TRUE(criterion->update()
                    .num_iterations(test_iterations)
                    .check(RelativeStoppingId, true, &stop_status,
                           stop_indicators.get_data()));
    ASSERT_TRUE(criterion->update()
                    .num_iterations(test_iterations + 1)
                    .check(RelativeStoppingId, true, &stop_status,
                           stop_indicators.get_data()));
}


}  // namespace
