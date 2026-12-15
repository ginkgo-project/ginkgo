// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_PUBLIC_CORE_MATRIX_IDENTITY_HPP_
#define GKO_PUBLIC_CORE_MATRIX_IDENTITY_HPP_


#include <ginkgo/core/base/lin_op.hpp>


namespace gko {
namespace matrix {


/**
 * This class is a utility which efficiently implements the identity matrix (a
 * linear operator which maps each vector to itself).
 *
 * Thus, objects of the Identity class always represent a square matrix, and
 * don't require any storage for their values. The apply method is implemented
 * as a simple copy (or a linear combination).
 *
 * @note This class is useful when composing it with other operators. For
 *       example, it can be used instead of a preconditioner in Krylov solvers,
 *       if one wants to run a "plain" solver, without using a preconditioner.
 *
 * The Identity has no value type: it can be applied to vectors of any
 * precision, and the result is computed in the precision of the output vector.
 *
 * @ingroup mat_formats
 * @ingroup LinOp
 */
class Identity : public LinOp,
                 public EnableCloneable<Identity>,
                 public Transposable {
    friend class EnableCloneable<Identity>;

public:
    using ConvertibleTo<Identity>::convert_to;
    using ConvertibleTo<Identity>::move_to;

    using transposed_type = Identity;

    void convert_to(Identity* result) const override;

    void move_to(Identity* result) override;

    std::unique_ptr<LinOp> transpose() const override;

    std::unique_ptr<LinOp> conj_transpose() const override;

    /**
     * Creates an Identity matrix of the specified size.
     *
     * @param exec  the executor where the Identity operator will be stored
     * @param size  size of the matrix
     */
    static std::unique_ptr<Identity> create(
        std::shared_ptr<const Executor> exec, size_type size = 0);

protected:
    explicit Identity(std::shared_ptr<const Executor> exec, size_type size = 0);

    void apply_impl(const AbstractMultiVector* b,
                    AbstractMultiVector* x) const override;

    void apply_impl(const AbstractMultiVector* alpha,
                    const AbstractMultiVector* b,
                    const AbstractMultiVector* beta,
                    AbstractMultiVector* x) const override;
};


/**
 * This factory is a utility which can be used to generate Identity operators.
 *
 * The factory will generate the Identity matrix with the same dimension as
 * the passed in operator. It will throw an exception if the operator is not
 * square.
 *
 * @ingroup mat_formats
 * @ingroup LinOp
 */
class IdentityFactory : public LinOpFactory {
public:
    /**
     * Creates a new Identity factory.
     *
     * @param exec  the executor where the Identity operator will be stored
     *
     * @return a unique pointer to the newly created factory
     */
    static std::unique_ptr<IdentityFactory> create(
        std::shared_ptr<const Executor> exec)
    {
        return std::unique_ptr<IdentityFactory>(
            new IdentityFactory(std::move(exec)));
    }

protected:
    std::unique_ptr<LinOp> generate_impl(
        std::shared_ptr<const LinOp> base) const override;

    IdentityFactory(std::shared_ptr<const Executor> exec) : LinOpFactory(exec)
    {}
};


}  // namespace matrix
}  // namespace gko


#endif  // GKO_PUBLIC_CORE_MATRIX_IDENTITY_HPP_
