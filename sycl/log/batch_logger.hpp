// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_DPCPP_LOG_BATCH_LOGGER_HPP_
#define GKO_DPCPP_LOG_BATCH_LOGGER_HPP_


#include <ginkgo/config.hpp>
#include <ginkgo/core/base/exception_helpers.hpp>
#include <ginkgo/core/base/types.hpp>

#include "sycl/base/config.hpp"
#include "sycl/base/dim3.sycl.hpp"
#include "sycl/base/dpct.hpp"


namespace gko {
namespace kernels {
namespace dpcpp {
namespace batch_log {


/**
 * @see reference/log/batch_logger.hpp
 */
template <typename RealType>
class SimpleFinalLogger final {
public:
    using real_type = remove_complex<RealType>;
    using idx_type = int;

    SimpleFinalLogger(real_type* const batch_residuals,
                      idx_type* const batch_iters)
        : final_residuals_{batch_residuals}, final_iters_{batch_iters}
    {}

    __dpct_inline__ void log_iteration(const size_type batch_idx,
                                       const int iter, const real_type res_norm)
    {
        final_iters_[batch_idx] = iter;
        final_residuals_[batch_idx] = res_norm;
    }

private:
    real_type* const final_residuals_;
    idx_type* const final_iters_;
};


}  // namespace batch_log
}  // namespace dpcpp
}  // namespace kernels
}  // namespace gko

#endif  // GKO_DPCPP_LOG_BATCH_LOGGER_HPP_
