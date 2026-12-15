// SPDX-FileCopyrightText: 2025 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_DPCPP_BASE_BF16_ALIAS_HPP_
#define GKO_DPCPP_BASE_BF16_ALIAS_HPP_

#include <ginkgo/config.hpp>

#if GKO_SYCL_ACPP
#include <ginkgo/core/base/bfloat16.hpp>
#else
#include <sycl/ext/oneapi/bfloat16.hpp>
#endif

namespace gko {


#if GKO_SYCL_ACPP
// AdaptiveCpp has no bfloat16 type; use Ginkgo's software implementation
using vendor_bf16 = gko::bfloat16;
#else
using vendor_bf16 = sycl::ext::oneapi::bfloat16;
#endif


}


#endif  // GKO_DPCPP_BASE_BF16_ALIAS_HPP_
