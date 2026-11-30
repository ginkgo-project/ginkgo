// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "ginkgo/core/stop/combined.hpp"


namespace gko {
namespace stop {


Combined::Combined(std::shared_ptr<const gko::Executor> exec)
    : Criterion(std::move(exec))
{}


Combined::Combined(const Combined::Factory* factory, const CriterionArgs& args)
    : Criterion(factory->get_executor()), parameters_{factory->get_parameters()}
{
    for (const auto& f : parameters_.criteria) {
        // Ignore the nullptr from the list
        if (f != nullptr) {
            criteria_.push_back(f->generate(args));
        }
    }
    // If the list are empty or all nullptr, throw gko::NotSupported
    if (criteria_.size() == 0) {
        GKO_NOT_SUPPORTED(this);
    }
}


stopping_indicators Combined::check_impl(uint8 stoppingId, bool setFinalized,
                                         array<stopping_status>* stop_status,
                                         const Updater& updater)
{
    stopping_indicators indicators{};
    gko::uint8 ids{1};
    for (auto& c : criteria_) {
        auto local_indicators =
            c->check(ids, setFinalized, stop_status, updater);
        indicators.one_changed |= local_indicators.one_changed;
        if (local_indicators.all_converged) {
            indicators.all_converged = true;
            break;
        }
        ids++;
    }
    return indicators;
}


Combined::Factory::Factory(std::shared_ptr<const ::gko::Executor> exec)
    : Base(std::move(exec))
{}


Combined::Factory::Factory(std::shared_ptr<const ::gko::Executor> exec,
                           const Combined::parameters_type& parameters)
    : Base(std::move(exec), parameters)
{}


Combined::Factory& Combined::Factory::operator=(const Combined::Factory& other)
{
    if (this != &other) {
        parameters_type new_parameters;
        new_parameters.criteria.clear();
        for (auto criterion : other.get_parameters().criteria) {
            new_parameters.criteria.push_back(
                gko::clone(this->get_executor(), criterion));
        }
        Base::operator=(Factory(this->get_executor(), new_parameters));
    }
    return *this;
}


}  // namespace stop
}  // namespace gko
