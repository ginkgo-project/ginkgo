// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "core/stop/residual_norm_kernels.hpp"

#include <algorithm>

#include <ginkgo/core/base/array.hpp>
#include <ginkgo/core/base/exception_helpers.hpp>
#include <ginkgo/core/base/math.hpp>
#include <ginkgo/core/base/types.hpp>


namespace gko {
namespace kernels {
namespace reference {
/**
 * @brief The Residual norm stopping criterion.
 * @ref resnorm
 */
namespace residual_norm {


template <typename ValueType>
void residual_norm(std::shared_ptr<const ReferenceExecutor> exec,
                   matrix::view::dense<const ValueType> tau,
                   matrix::view::dense<const ValueType> orig_tau,
                   ValueType rel_residual_goal, uint8 stoppingId,
                   bool setFinalized, array<stopping_status>& stop_status,
                   array<stopping_indicators>& device_storage,
                   stopping_indicators* indicators)
{
    static_assert(is_complex_s<ValueType>::value == false,
                  "ValueType must not be complex in this function!");
    indicators->all_converged = true;
    indicators->one_changed = false;
    for (size_type i = 0; i < tau.size[1]; ++i) {
        if (tau(0, i) <= rel_residual_goal * orig_tau(0, i)) {
            stop_status.get_data()[i].converge(stoppingId, setFinalized);
            indicators->one_changed = true;
        }
    }
    for (size_type i = 0; i < stop_status.get_size(); ++i) {
        if (!stop_status.get_const_data()[i].has_stopped()) {
            indicators->all_converged = false;
            break;
        }
    }
}

GKO_INSTANTIATE_FOR_EACH_NON_COMPLEX_VALUE_TYPE(
    GKO_DECLARE_RESIDUAL_NORM_KERNEL);


}  // namespace residual_norm


/**
 * @brief The Implicit Residual norm stopping criterion.
 * @ref implicit_resnorm
 */
namespace implicit_residual_norm {


template <typename ValueType>
void implicit_residual_norm(
    std::shared_ptr<const ReferenceExecutor> exec,
    matrix::view::dense<const ValueType> tau,
    matrix::view::dense<const remove_complex<ValueType>> orig_tau,
    remove_complex<ValueType> rel_residual_goal, uint8 stoppingId,
    bool setFinalized, array<stopping_status>& stop_status,
    array<stopping_indicators>& device_storage, stopping_indicators* indicators)
{
    indicators->all_converged = true;
    indicators->one_changed = false;
    for (size_type i = 0; i < tau.size[1]; ++i) {
        if (sqrt(abs(tau(0, i))) <= rel_residual_goal * orig_tau(0, i)) {
            stop_status.get_data()[i].converge(stoppingId, setFinalized);
            indicators->one_changed = true;
        }
    }
    for (size_type i = 0; i < stop_status.get_size(); ++i) {
        if (!stop_status.get_const_data()[i].has_stopped()) {
            indicators->all_converged = false;
            break;
        }
    }
}

GKO_INSTANTIATE_FOR_EACH_VALUE_TYPE(GKO_DECLARE_IMPLICIT_RESIDUAL_NORM_KERNEL);


}  // namespace implicit_residual_norm
}  // namespace reference
}  // namespace kernels
}  // namespace gko
