// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_PUBLIC_CORE_BASE_FWD_DECLS_HPP_
#define GKO_PUBLIC_CORE_BASE_FWD_DECLS_HPP_


#include <ginkgo/config.hpp>


struct cublasContext;

struct cusparseContext;

struct CUstream_st;

struct CUevent_st;

struct hipblasContext;

struct hipsparseContext;

struct ihipStream_t;

struct ihipEvent_t;


#if GKO_SYCL_ACPP
// AdaptiveCpp defines its classes in hipsycl::sycl and exposes them through
// `namespace sycl { using namespace hipsycl::sycl; }`
namespace hipsycl {
namespace sycl {


class queue;
class event;


}  // namespace sycl
}  // namespace hipsycl


namespace sycl {
using namespace hipsycl::sycl;
}  // namespace sycl
#else
namespace sycl {
inline namespace _V1 {


class queue;
class event;


}  // namespace _V1
}  // namespace sycl
#endif


#endif  // GKO_PUBLIC_CORE_BASE_FWD_DECLS_HPP_
