// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "core/stop/residual_norm_kernels.hpp"

#include <sycl/sycl.hpp>

#include <ginkgo/core/base/exception_helpers.hpp>
#include <ginkgo/core/base/math.hpp>
#include <ginkgo/core/stop/residual_norm.hpp>

#include "core/base/array_access.hpp"
#include "sycl/base/dim3.sycl.hpp"
#include "sycl/base/math.hpp"
#include "sycl/base/types.hpp"
#include "sycl/components/thread_ids.sycl.hpp"


namespace gko {
namespace kernels {
namespace dpcpp {
namespace {


void init_kernel(std::shared_ptr<const SyclExecutor> exec,
                 stopping_indicators* device_storage)
{
    exec->get_queue()->submit([&](::sycl::handler& cgh) {
        cgh.parallel_for(::sycl::range<1>{1}, [=](::sycl::id<1>) {
            device_storage->all_converged = true;
            device_storage->one_changed = false;
        });
    });
}


}  // namespace


/**
 * @brief The Residual norm stopping criterion namespace.
 * @ref resnorm
 */
namespace residual_norm {


template <typename ValueType>
void residual_norm(std::shared_ptr<const SyclExecutor> exec,
                   matrix::view::dense<const ValueType> tau,
                   matrix::view::dense<const ValueType> orig_tau,
                   ValueType rel_residual_goal, uint8 stoppingId,
                   bool setFinalized, array<stopping_status>& stop_status,
                   array<stopping_indicators>& device_storage,
                   stopping_indicators* indicators)
{
    static_assert(is_complex_s<ValueType>::value == false,
                  "ValueType must not be complex in this function!");
    auto device_storage_val = device_storage.get_data();
    init_kernel(exec, device_storage_val);

    auto orig_tau_val = orig_tau.values;
    auto tau_val = as_device_type(tau.values);
    auto stop_status_val = stop_status.get_data();
    exec->get_queue()->submit([&](::sycl::handler& cgh) {
        cgh.parallel_for(
            ::sycl::range<1>{tau.size[1]}, [=](::sycl::id<1> idx_id) {
                const auto tidx = idx_id[0];
                if (tau_val[tidx] <= rel_residual_goal * orig_tau_val[tidx]) {
                    stop_status_val[tidx].converge(stoppingId, setFinalized);
                    device_storage_val->one_changed = true;
                }
                // because only false is written to all_converged, write
                // conflicts should not cause any problem
                else if (!stop_status_val[tidx].has_stopped()) {
                    device_storage_val->all_converged = false;
                }
            });
    });

    *indicators = get_element(device_storage, 0);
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
    std::shared_ptr<const SyclExecutor> exec,
    matrix::view::dense<const ValueType> tau,
    matrix::view::dense<const remove_complex<ValueType>> orig_tau,
    remove_complex<ValueType> rel_residual_goal, uint8 stoppingId,
    bool setFinalized, array<stopping_status>& stop_status,
    array<stopping_indicators>& device_storage, stopping_indicators* indicators)
{
    auto device_storage_val = device_storage.get_data();
    init_kernel(exec, device_storage_val);

    auto orig_tau_val = orig_tau.values;
    auto tau_val = as_device_type(tau.values);
    auto stop_status_val = stop_status.get_data();
    exec->get_queue()->submit([&](::sycl::handler& cgh) {
        cgh.parallel_for(
            ::sycl::range<1>{tau.size[1]}, [=](::sycl::id<1> idx_id) {
                const auto tidx = idx_id[0];
                if (gko::sqrt(gko::abs(tau_val[tidx])) <=
                    rel_residual_goal * orig_tau_val[tidx]) {
                    stop_status_val[tidx].converge(stoppingId, setFinalized);
                    device_storage_val->one_changed = true;
                }
                // because only false is written to all_converged, write
                // conflicts should not cause any problem
                else if (!stop_status_val[tidx].has_stopped()) {
                    device_storage_val->all_converged = false;
                }
            });
    });

    *indicators = get_element(device_storage, 0);
}

GKO_INSTANTIATE_FOR_EACH_VALUE_TYPE(GKO_DECLARE_IMPLICIT_RESIDUAL_NORM_KERNEL);


}  // namespace implicit_residual_norm
}  // namespace dpcpp
}  // namespace kernels
}  // namespace gko
