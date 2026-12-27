// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include <ginkgo/core/base/exception_helpers.hpp>
#include <ginkgo/core/config/config.hpp>
#include <ginkgo/core/config/registry.hpp>
#include <ginkgo/core/preconditioner/gauss_seidel.hpp>
#include <ginkgo/core/preconditioner/ic.hpp>
#include <ginkgo/core/preconditioner/jacobi.hpp>
#include <ginkgo/core/preconditioner/sor.hpp>

#include "core/config/component_entries.hpp"
#include "core/config/config_helper.hpp"
#include "core/config/dispatch.hpp"
#include "core/config/parse_macro.hpp"
#include "core/config/type_descriptor_helper.hpp"


namespace gko {
namespace config {


GKO_PARSE_VALUE_AND_INDEX_TYPE_BASE(GaussSeidel,
                                    gko::preconditioner::GaussSeidel);
GKO_PARSE_VALUE_AND_INDEX_TYPE(Jacobi, gko::preconditioner::Jacobi);
GKO_PARSE_VALUE_AND_INDEX_TYPE_BASE(Sor, gko::preconditioner::Sor);
GKO_PARSE_VALUE_AND_INDEX_TYPE(Ic, gko::preconditioner::Ic);


void add_preconditioner_entries(configuration_map& map)
{
    map.emplace("preconditioner::GaussSeidel",
                parse<LinOpFactoryType::GaussSeidel>);
    map.emplace("preconditioner::Ic", parse<LinOpFactoryType::Ic>);
    map.emplace("preconditioner::Ilu", parse<LinOpFactoryType::Ilu>);
    map.emplace("preconditioner::Isai", parse<LinOpFactoryType::Isai>);
    map.emplace("preconditioner::Jacobi", parse<LinOpFactoryType::Jacobi>);
    map.emplace("preconditioner::Sor", parse<LinOpFactoryType::Sor>);
}


}  // namespace config
}  // namespace gko
