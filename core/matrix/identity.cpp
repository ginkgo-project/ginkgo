// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "ginkgo/core/matrix/identity.hpp"

#include <ginkgo/core/base/exception_helpers.hpp>
#include <ginkgo/core/matrix/multivector.hpp>


namespace gko {
namespace matrix {


void Identity::apply_impl(const AbstractMultiVector* b,
                          AbstractMultiVector* x) const
{
    x->copy_from(b);
}


void Identity::apply_impl(const AbstractMultiVector* alpha,
                          const AbstractMultiVector* b,
                          const AbstractMultiVector* beta,
                          AbstractMultiVector* x) const
{
    x->scale(beta);
    x->add_scaled(alpha, b);
}


std::unique_ptr<LinOp> IdentityFactory::generate_impl(
    std::shared_ptr<const LinOp> base) const
{
    GKO_ASSERT_EQUAL_DIMENSIONS(base, transpose(base->get_size()));
    return Identity::create(this->get_executor(), base->get_size()[0]);
}


std::unique_ptr<LinOp> Identity::transpose() const { return this->clone(); }


std::unique_ptr<LinOp> Identity::conj_transpose() const
{
    return this->clone();
}


Identity::Identity(std::shared_ptr<const Executor> exec, size_type size)
    : LinOp(exec, dim<2>{size})
{}


std::unique_ptr<Identity> Identity::create(std::shared_ptr<const Executor> exec,
                                           size_type size)
{
    return std::unique_ptr<Identity>{new Identity{exec, size}};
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
        this->set_size({});
    }
}


}  // namespace matrix
}  // namespace gko
