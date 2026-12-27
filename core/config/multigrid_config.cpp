// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include <ginkgo/core/multigrid/pgm.hpp>
#include <ginkgo/core/multigrid/pmis.hpp>
#include <ginkgo/core/multigrid/rs.hpp>
#include <ginkgo/core/multigrid/uniform_coarsening.hpp>
#include <ginkgo/core/solver/multigrid.hpp>

#include "core/config/component_entries.hpp"
#include "core/config/parse_macro.hpp"


namespace gko {
namespace config {


GKO_PARSE_VALUE_AND_INDEX_TYPE(Pgm, gko::multigrid::Pgm);
GKO_PARSE_VALUE_AND_INDEX_TYPE(Pmis, gko::multigrid::Pmis);
GKO_PARSE_VALUE_AND_INDEX_TYPE(Rs, gko::multigrid::Rs);
GKO_PARSE_VALUE_AND_INDEX_TYPE(UniformCoarsening,
                               gko::multigrid::UniformCoarsening);


template <>
deferred_factory_parameter<gko::LinOpFactory>
parse<LinOpFactoryType::Multigrid>(const pnode& config, const registry& context,
                                   const gko::config::type_descriptor& td)
{
    auto updated = update_type(config, td);
    return solver::Multigrid::parse(config, context, updated);
}


void add_multigrid_entries(configuration_map& map)
{
    map.emplace("solver::Multigrid", parse<LinOpFactoryType::Multigrid>);
    map.emplace("multigrid::Pgm", parse<LinOpFactoryType::Pgm>);
    map.emplace("multigrid::Pmis", parse<LinOpFactoryType::Pmis>);
    map.emplace("multigrid::Rs", parse<LinOpFactoryType::Rs>);
    map.emplace("multigrid::UniformCoarsening",
                parse<LinOpFactoryType::UniformCoarsening>);
}


}  // namespace config
}  // namespace gko
