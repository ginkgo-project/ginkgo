// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "ginkgo/core/base/executor.hpp"

#include <ginkgo/core/base/exception.hpp>
#include <ginkgo/core/base/exception_helpers.hpp>
#include <ginkgo/core/base/name_demangling.hpp>


namespace gko {


#define GKO_DEFINE_RUN_OVERLOAD(_type, ...)                    \
    void Operation::run(std::shared_ptr<const _type> executor) \
        const GKO_NOT_IMPLEMENTED

GKO_ENABLE_FOR_ALL_EXECUTORS(GKO_DEFINE_RUN_OVERLOAD);

#undef GKO_DEFINE_RUN_OVERLOAD


const char* Operation::get_name() const noexcept
{
    static auto name = name_demangling::get_dynamic_type(*this);
    return name.c_str();
}


}  // namespace gko
