// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include <ginkgo/core/base/workspace.hpp>
#include <ginkgo/core/solver/solver_base.hpp>


namespace gko {
namespace solver {
namespace detail {


SolverBaseLinOp::SolverBaseLinOp(std::shared_ptr<const Executor> exec)
    : WorkspaceHolder(std::move(exec))
{}


SolverBaseLinOp::SolverBaseLinOp(std::shared_ptr<const Executor> exec,
                                 LinOpGenerateComponents& components)
    : WorkspaceHolder(std::move(exec), components)
{}


}  // namespace detail
}  // namespace solver
}  // namespace gko
