// SPDX-FileCopyrightText: 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_CORE_CONFIG_COMPONENT_ENTRIES_HPP_
#define GKO_CORE_CONFIG_COMPONENT_ENTRIES_HPP_


#include <ginkgo/core/config/registry.hpp>


namespace gko {
namespace config {


/**
 * Each function is defined in the library of its component and adds the
 * component's entries to the map. Only the functions of enabled components
 * exist.
 */
void add_solver_entries(configuration_map& map);

void add_direct_entries(configuration_map& map);

void add_factorization_entries(configuration_map& map);

void add_preconditioner_entries(configuration_map& map);

void add_multigrid_entries(configuration_map& map);

void add_schwarz_entries(configuration_map& map);


}  // namespace config
}  // namespace gko


#endif  // GKO_CORE_CONFIG_COMPONENT_ENTRIES_HPP_
