// SPDX-FileCopyrightText: 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include <ginkgo/core/solver/direct.hpp>

#include "core/config/component_entries.hpp"
#include "core/config/config_helper.hpp"
#include "core/config/dispatch.hpp"
#include "core/config/parse_macro.hpp"


namespace gko {
namespace config {


GKO_PARSE_VALUE_AND_INDEX_TYPE(Direct, gko::experimental::solver::Direct);


void add_direct_entries(configuration_map& map)
{
    map.emplace("solver::Direct", parse<LinOpFactoryType::Direct>);
}


}  // namespace config
}  // namespace gko
