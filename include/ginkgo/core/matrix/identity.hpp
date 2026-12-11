// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_PUBLIC_CORE_MATRIX_IDENTITY_HPP_
#define GKO_PUBLIC_CORE_MATRIX_IDENTITY_HPP_


#include <ginkgo/core/base/lin_op.hpp>

#include "ginkgo/core/config/config.hpp"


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
 * @tparam ValueType  precision of matrix elements
 *
 * @ingroup mat_formats
 * @ingroup LinOp
 */
template <typename ValueType = default_precision>
class Identity : public LinOp,
                 public EnableCloneable<Identity<ValueType>>,
                 public Transposable {
    friend class EnableCloneable<Identity>;
    GKO_ASSERT_SUPPORTED_VALUE_TYPE;

public:
    using ConvertibleTo<Identity>::convert_to;
    using ConvertibleTo<Identity>::move_to;

    using value_type = ValueType;
    using transposed_type = Identity<ValueType>;

    void convert_to(Identity* result) const override;

    void move_to(Identity* result) override;

    std::unique_ptr<LinOp> transpose() const override;

    std::unique_ptr<LinOp> conj_transpose() const override;

    /**
     * Creates an Identity matrix of the specified size.
     *
     * @param exec  the executor where the Identity operator will be stored
     * @param size  size of the matrix (must be square)
     */
    GKO_DEPRECATED("use the version taking a size_type instead of dim<2>")
    static std::unique_ptr<Identity> create(
        std::shared_ptr<const Executor> exec, dim<2> size);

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
 * @tparam ValueType  precision of matrix elements
 *
 * @ingroup mat_formats
 * @ingroup LinOp
 */
template <typename ValueType = default_precision>
class IdentityFactory : public LinOpFactory {
public:
    using value_type = ValueType;

    struct parameters_type
        : enable_parameters_type<parameters_type, IdentityFactory> {};

    /**
     * Create the parameters from the property_tree.
     * Because this is directly tied to the specific type, the value/index type
     * settings within config are ignored and type_descriptor is only used
     * for children configs.
     *
     * @param config  the property tree for setting
     * @param context  the registry
     * @param td_for_child  the type descriptor for children configs. The
     *                      default uses the value type of this class.
     *
     * @return parameters
     */
    static parameters_type parse(const config::pnode& config,
                                 const config::registry& context,
                                 const config::type_descriptor& td_for_child =
                                     config::make_type_descriptor<ValueType>());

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
    friend class enable_parameters_type<parameters_type, IdentityFactory>;

    std::unique_ptr<LinOp> generate_impl(
        std::shared_ptr<const LinOp> base) const override;

    explicit IdentityFactory(std::shared_ptr<const Executor> exec,
                             const parameters_type& params = {})
        : LinOpFactory(exec)
    {}
};


}  // namespace matrix
}  // namespace gko


#endif  // GKO_PUBLIC_CORE_MATRIX_IDENTITY_HPP_
