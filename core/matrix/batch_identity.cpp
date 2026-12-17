// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "ginkgo/core/matrix/batch_identity.hpp"

#include <algorithm>
#include <type_traits>

#include <ginkgo/core/base/array.hpp>
#include <ginkgo/core/base/batch_dim.hpp>
#include <ginkgo/core/base/batch_multi_vector.hpp>
#include <ginkgo/core/base/exception.hpp>
#include <ginkgo/core/base/exception_helpers.hpp>
#include <ginkgo/core/base/executor.hpp>
#include <ginkgo/core/base/math.hpp>
#include <ginkgo/core/base/utils.hpp>
#include <ginkgo/core/matrix/identity.hpp>


namespace gko {
namespace batch {
namespace matrix {


Identity::Identity(std::shared_ptr<const Executor> exec,
                   const batch_dim<2>& size)
    : BatchLinOp(exec, size)
{
    GKO_ASSERT_BATCH_HAS_SQUARE_DIMENSIONS(this->get_size());
}


std::unique_ptr<Identity> Identity::create(std::shared_ptr<const Executor> exec,
                                           const batch_dim<2>& size)
{
    return std::unique_ptr<Identity>{new Identity{exec, size}};
}


template <typename ValueType>
void Identity::apply_impl(const MultiVector<ValueType>* b,
                          MultiVector<ValueType>* x) const
{
    this->validate_application_parameters(b, x);
    auto exec = this->get_executor();
    make_temporary_clone(exec, x)->copy_from(
        make_temporary_clone(exec, b).get());
}


template <typename ValueType>
void Identity::apply_impl(const MultiVector<ValueType>* alpha,
                          const MultiVector<ValueType>* b,
                          const MultiVector<ValueType>* beta,
                          MultiVector<ValueType>* x) const
{
    this->validate_application_parameters(alpha, b, beta, x);
    auto exec = this->get_executor();
    auto x_clone = make_temporary_clone(exec, x);
    x_clone->scale(make_temporary_clone(exec, beta).get());
    x_clone->add_scaled(make_temporary_clone(exec, alpha).get(),
                        make_temporary_clone(exec, b).get());
}


void Identity::convert_to(Identity* result) const
{
    if (this != result) {
        result->set_size(this->get_size());
    }
}


void Identity::move_to(Identity* result)
{
    if (this != result) {
        result->set_size(this->get_size());
    }
}


#define GKO_DECLARE_BATCH_IDENTITY_APPLY(ValueType)            \
    void Identity::apply_impl(const MultiVector<ValueType>* b, \
                              MultiVector<ValueType>* x) const
GKO_INSTANTIATE_FOR_EACH_VALUE_TYPE(GKO_DECLARE_BATCH_IDENTITY_APPLY);
#define GKO_DECLARE_BATCH_IDENTITY_ADVANCED_APPLY(ValueType)                  \
    void Identity::apply_impl(                                                \
        const MultiVector<ValueType>* alpha, const MultiVector<ValueType>* b, \
        const MultiVector<ValueType>* beta, MultiVector<ValueType>* x) const
GKO_INSTANTIATE_FOR_EACH_VALUE_TYPE(GKO_DECLARE_BATCH_IDENTITY_ADVANCED_APPLY);


}  // namespace matrix
}  // namespace batch
}  // namespace gko
