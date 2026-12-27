// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "core/config/solver_config.hpp"

#include <ginkgo/core/base/exception_helpers.hpp>
#include <ginkgo/core/config/config.hpp>
#include <ginkgo/core/config/registry.hpp>
#include <ginkgo/core/preconditioner/nullspace_projection.hpp>
#include <ginkgo/core/solver/bicg.hpp>
#include <ginkgo/core/solver/bicgstab.hpp>
#include <ginkgo/core/solver/cb_gmres.hpp>
#include <ginkgo/core/solver/cg.hpp>
#include <ginkgo/core/solver/cgs.hpp>
#include <ginkgo/core/solver/chebyshev.hpp>
#include <ginkgo/core/solver/fcg.hpp>
#include <ginkgo/core/solver/gcr.hpp>
#include <ginkgo/core/solver/gmres.hpp>
#include <ginkgo/core/solver/idr.hpp>
#include <ginkgo/core/solver/ir.hpp>
#include <ginkgo/core/solver/minres.hpp>
#include <ginkgo/core/solver/pipe_cg.hpp>
#include <ginkgo/core/solver/triangular.hpp>

#include "core/config/component_entries.hpp"
#include "core/config/config_helper.hpp"
#include "core/config/dispatch.hpp"
#include "core/config/parse_macro.hpp"


namespace gko {
namespace config {


GKO_PARSE_VALUE_TYPE(Cg, gko::solver::Cg);
GKO_PARSE_VALUE_TYPE(Bicg, gko::solver::Bicg);
GKO_PARSE_VALUE_TYPE(Bicgstab, gko::solver::Bicgstab);
GKO_PARSE_VALUE_TYPE(Cgs, gko::solver::Cgs);
GKO_PARSE_VALUE_TYPE(Fcg, gko::solver::Fcg);
GKO_PARSE_VALUE_TYPE(Ir, gko::solver::Ir);
GKO_PARSE_VALUE_TYPE(Idr, gko::solver::Idr);
GKO_PARSE_VALUE_TYPE(Gcr, gko::solver::Gcr);
GKO_PARSE_VALUE_TYPE(Gmres, gko::solver::Gmres);
GKO_PARSE_VALUE_TYPE_BASE(CbGmres, gko::solver::CbGmres);
GKO_PARSE_VALUE_TYPE(Minres, gko::solver::Minres);
GKO_PARSE_VALUE_TYPE(PipeCg, gko::solver::PipeCg);
GKO_PARSE_VALUE_AND_INDEX_TYPE(LowerTrs, gko::solver::LowerTrs);
GKO_PARSE_VALUE_AND_INDEX_TYPE(UpperTrs, gko::solver::UpperTrs);
GKO_PARSE_VALUE_TYPE(Chebyshev, gko::solver::Chebyshev);
GKO_PARSE_VALUE_TYPE(NullspaceProjection,
                     gko::preconditioner::NullspaceProjection);


void add_solver_entries(configuration_map& map)
{
    map.emplace("solver::Cg", parse<LinOpFactoryType::Cg>);
    map.emplace("solver::Bicg", parse<LinOpFactoryType::Bicg>);
    map.emplace("solver::Bicgstab", parse<LinOpFactoryType::Bicgstab>);
    map.emplace("solver::Fcg", parse<LinOpFactoryType::Fcg>);
    map.emplace("solver::PipeCg", parse<LinOpFactoryType::PipeCg>);
    map.emplace("solver::Cgs", parse<LinOpFactoryType::Cgs>);
    map.emplace("solver::Ir", parse<LinOpFactoryType::Ir>);
    map.emplace("solver::Idr", parse<LinOpFactoryType::Idr>);
    map.emplace("solver::Gcr", parse<LinOpFactoryType::Gcr>);
    map.emplace("solver::Gmres", parse<LinOpFactoryType::Gmres>);
    map.emplace("solver::CbGmres", parse<LinOpFactoryType::CbGmres>);
    map.emplace("solver::Minres", parse<LinOpFactoryType::Minres>);
    map.emplace("solver::LowerTrs", parse<LinOpFactoryType::LowerTrs>);
    map.emplace("solver::UpperTrs", parse<LinOpFactoryType::UpperTrs>);
    map.emplace("solver::Chebyshev", parse<LinOpFactoryType::Chebyshev>);
    map.emplace("preconditioner::NullspaceProjection",
                parse<LinOpFactoryType::NullspaceProjection>);
}


}  // namespace config
}  // namespace gko
