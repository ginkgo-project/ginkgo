// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_PUBLIC_CORE_MATRIX_BATCH_IDENTITY_HPP_
#define GKO_PUBLIC_CORE_MATRIX_BATCH_IDENTITY_HPP_


#include <ginkgo/core/base/batch_lin_op.hpp>
#include <ginkgo/core/base/batch_multi_vector.hpp>
#include <ginkgo/core/base/executor.hpp>
#include <ginkgo/core/base/types.hpp>
#include <ginkgo/core/base/utils.hpp>
#include <ginkgo/core/matrix/identity.hpp>


namespace gko {
namespace batch {
namespace matrix {


/**
 * The batch Identity matrix, which represents a batch of Identity matrices.
 *
 * The Identity has no value type: it can be applied to multi-vectors of any
 * value type.
 *
 * @ingroup mat_formats
 * @ingroup BatchLinOp
 */
class Identity final : public BatchLinOp, public EnableCloneable<Identity> {
    friend class EnableCloneable<Identity>;

public:
    using ConvertibleTo<Identity>::convert_to;
    using ConvertibleTo<Identity>::move_to;

    using index_type = int32;
    using unbatch_type = gko::matrix::Identity;

    void convert_to(Identity* result) const override;

    void move_to(Identity* result) override;

    /**
     * Apply the matrix to a multi-vector. Represents the matrix vector
     * multiplication, x = I * b, where x and b are both multi-vectors.
     *
     * @tparam InPtr  a (smart) pointer to a const MultiVector<ValueType>
     * @tparam OutPtr  a (smart) pointer to a MultiVector<ValueType> with the
     *                 same ValueType as the input
     *
     * @param b  the multi-vector to be applied to
     * @param x  the output multi-vector
     */
    template <typename InPtr, typename OutPtr>
    void apply(InPtr&& b, OutPtr&& x) const
    {
        using value_type = typename gko::detail::pointee<OutPtr>::value_type;
        this->apply_impl(ptr_param<const MultiVector<value_type>>{b}.get(),
                         ptr_param<MultiVector<value_type>>{x}.get());
    }

    /**
     * Apply the matrix to a multi-vector with a linear combination of the given
     * input vector. Represents the matrix vector multiplication, x = alpha * I
     * * b + beta * x, where x and b are both multi-vectors.
     *
     * @tparam AlphaPtr  a (smart) pointer to a const MultiVector<ValueType>
     * @tparam InPtr  a (smart) pointer to a const MultiVector<ValueType>
     * @tparam BetaPtr  a (smart) pointer to a const MultiVector<ValueType>
     * @tparam OutPtr  a (smart) pointer to a MultiVector<ValueType> with the
     *                 same ValueType as the other parameters
     *
     * @param alpha  the scalar to scale the matrix-vector product with
     * @param b      the multi-vector to be applied to
     * @param beta   the scalar to scale the x vector with
     * @param x      the output multi-vector
     */
    template <typename AlphaPtr, typename InPtr, typename BetaPtr,
              typename OutPtr>
    void apply(AlphaPtr&& alpha, InPtr&& b, BetaPtr&& beta, OutPtr&& x) const
    {
        using value_type = typename gko::detail::pointee<OutPtr>::value_type;
        this->apply_impl(ptr_param<const MultiVector<value_type>>{alpha}.get(),
                         ptr_param<const MultiVector<value_type>>{b}.get(),
                         ptr_param<const MultiVector<value_type>>{beta}.get(),
                         ptr_param<MultiVector<value_type>>{x}.get());
    }

    /**
     * Creates an Identity matrix of the specified size.
     *
     * @param exec  Executor associated to the matrix
     * @param size  size of the batch matrices in a batch_dim object
     *
     * @return A smart pointer to the newly created matrix.
     */
    static std::unique_ptr<Identity> create(
        std::shared_ptr<const Executor> exec,
        const batch_dim<2>& size = batch_dim<2>{});

private:
    Identity(std::shared_ptr<const Executor> exec,
             const batch_dim<2>& size = batch_dim<2>{});

    template <typename ValueType>
    void apply_impl(const MultiVector<ValueType>* b,
                    MultiVector<ValueType>* x) const;

    template <typename ValueType>
    void apply_impl(const MultiVector<ValueType>* alpha,
                    const MultiVector<ValueType>* b,
                    const MultiVector<ValueType>* beta,
                    MultiVector<ValueType>* x) const;
};


}  // namespace matrix
}  // namespace batch
}  // namespace gko


#endif  // GKO_PUBLIC_CORE_MATRIX_BATCH_IDENTITY_HPP_
