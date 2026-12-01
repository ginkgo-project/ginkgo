// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "ginkgo/core/stop/time.hpp"

#include <chrono>

#include <ginkgo/core/base/abstract_factory.hpp>


namespace gko {
namespace stop {


stopping_indicators Time::check_impl(uint8 stoppingId, bool setFinalized,
                                     array<stopping_status>* stop_status,
                                     const Updater& updater)
{
    stopping_indicators indicators{};
    if (clock::now() - start_ >= time_limit_) {
        this->set_all_statuses(stoppingId, setFinalized, stop_status);
        indicators.all_converged = true;
        indicators.one_changed = true;
    }
    return indicators;
}


deferred_factory_parameter<Time::Factory> time_limit(
    std::chrono::nanoseconds time)
{
    return Time::build().with_time_limit(time);
}


}  // namespace stop
}  // namespace gko
