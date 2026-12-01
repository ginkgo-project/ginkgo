// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "ginkgo/core/stop/iteration.hpp"

#include "core/stop/iteration.hpp"


namespace gko {
namespace stop {


stopping_indicators Iteration::check_impl(uint8 stoppingId, bool setFinalized,
                                          array<stopping_status>* stop_status,
                                          const Updater& updater)
{
    stopping_indicators indicators{};
    if (updater.num_iterations_ >= parameters_.max_iters) {
        this->set_all_statuses(stoppingId, setFinalized, stop_status);
        indicators.all_converged = true;
        indicators.one_changed = true;
    }
    return indicators;
}


deferred_factory_parameter<const Iteration::Factory> max_iters(size_type count)
{
    return Iteration::build().with_max_iters(count);
}


deferred_factory_parameter<const CriterionFactory> min_iters(
    size_type count,
    deferred_factory_parameter<const CriterionFactory> criterion)
{
    return MinIterationWrapper::build()
        .with_min_iters(count)
        .with_inner_criterion(std::move(criterion));
}


}  // namespace stop
}  // namespace gko
