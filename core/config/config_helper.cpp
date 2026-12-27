// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "core/config/config_helper.hpp"

#include <exception>

#include <ginkgo/core/base/exception_helpers.hpp>
#include <ginkgo/core/base/lin_op.hpp>
#include <ginkgo/core/config/registry.hpp>

#include "core/config/registry_accessor.hpp"
#include "type_descriptor_helper.hpp"

namespace gko {
namespace config {


template <>
deferred_factory_parameter<const LinOpFactory>
parse_or_get_factory<const LinOpFactory>(const pnode& config,
                                         const registry& context,
                                         const type_descriptor& td)
{
    if (config.get_tag() == pnode::tag_t::string) {
        return detail::registry_accessor::get_data<LinOpFactory>(
            context, config.get_string());
    } else if (config.get_tag() == pnode::tag_t::map) {
        return parse(config, context, td);
    } else {
        GKO_INVALID_STATE("The type of config is not valid.");
    }
}


config_check_decorator::config_check_decorator(
    const pnode& config, const std::set<std::string>& additional_allowed_keys)
    : allowed_keys_(additional_allowed_keys), config_(config)
{
    // we allow value_type in all class such that they can change their
    // own/child value_type
    allowed_keys_.insert("value_type");
    // type for choose the class
    allowed_keys_.insert("type");
}


config_check_decorator::~config_check_decorator() noexcept(false)
{
    // throwing during unwinding would terminate
    if (std::uncaught_exceptions() > 0) {
        return;
    }
    if (config_.get_tag() != pnode::tag_t::map) {
        // we only check the key in the map
        return;
    }
    const auto& map = config_.get_map();
    auto set_output = [](auto& set) {
        std::string output = "[";
        for (const auto& item : set) {
            output = output + " " + item;
        }
        output += " ]";
        return output;
    };
    for (const auto& item : map) {
        auto search = allowed_keys_.find(item.first);
        GKO_THROW_IF_INVALID(
            search != allowed_keys_.end(),
            item.first + " is not a allowed key. The allowed keys here is " +
                set_output(allowed_keys_));
    }
}


const pnode& config_check_decorator::get(const std::string& key)
{
    allowed_keys_.insert(key);
    if (auto keys = detail::requested_keys()) {
        keys->insert(key);
    }
    return config_.get(key);
}


namespace detail {


std::set<std::string>*& requested_keys()
{
    thread_local std::set<std::string>* keys = nullptr;
    return keys;
}


}  // namespace detail

}  // namespace config
}  // namespace gko
