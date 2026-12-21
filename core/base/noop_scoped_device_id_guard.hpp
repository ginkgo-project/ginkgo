// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_CORE_BASE_NOOP_SCOPED_DEVICE_ID_GUARD_HPP
#define GKO_CORE_BASE_NOOP_SCOPED_DEVICE_ID_GUARD_HPP


#include <ginkgo/core/base/scoped_device_id_guard.hpp>


namespace gko {
namespace detail {


/**
 * An implementation of generic_scoped_device_id_guard that does nothing.
 *
 * This is used for OmpExecutor and SyclExecutor, since they don't require
 * setting a device id.
 */
class noop_scoped_device_id_guard : public generic_scoped_device_id_guard {};


}  // namespace detail
}  // namespace gko


#endif  // GKO_CORE_BASE_NOOP_SCOPED_DEVICE_ID_GUARD_HPP
