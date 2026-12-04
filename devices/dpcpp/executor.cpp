// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "ginkgo/core/base/executor.hpp"

#include <cstdlib>
#include <cstring>

#include <ginkgo/core/base/exception.hpp>
#include <ginkgo/core/base/exception_helpers.hpp>


namespace gko {


std::shared_ptr<Executor> SyclExecutor::get_master() noexcept
{
    return master_;
}


std::shared_ptr<const Executor> SyclExecutor::get_master() const noexcept
{
    return master_;
}


}  // namespace gko
