// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_PUBLIC_CORE_MULTIGRID_RS_HPP_
#define GKO_PUBLIC_CORE_MULTIGRID_RS_HPP_


#include <ginkgo/core/base/composition.hpp>
#include <ginkgo/core/base/exception_helpers.hpp>
#include <ginkgo/core/base/lin_op.hpp>
#include <ginkgo/core/base/types.hpp>
#include <ginkgo/core/config/config.hpp>
#include <ginkgo/core/matrix/csr.hpp>
#include <ginkgo/core/multigrid/multigrid_level.hpp>

#include "ginkgo/core/base/math.hpp"


namespace gko {
namespace multigrid {


/**
 * Rs implements the Ruge–Stueben (classical) Algebraic Multigrid (AMG)
 * coarsening strategy for M-matrices. Given a sparse system \f$Ax = b\f$,
 * it produces one level of an AMG hierarchy: a C/F splitting, a prolongation
 * operator \f$P\f$, and a coarse-grid operator \f$A_c = R A P\f$.
 *
 * Coarsening proceeds in three steps. First, neighbour \f$j\f$ is marked as
 * *strongly influencing* row \f$i\f$ when \f$a_{ij} < 0\f$ and \f$-a_{ij} \ge
 * \theta \cdot \max_{k \neq i}(-a_{ik})\f$. Second, the first pass of the
 * Ruge-Stueben C/F splitting repeatedly makes a C-point of the undecided node
 * that the most undecided nodes strongly depend on, counting F-points twice,
 * and makes F-points of the undecided nodes that strongly depend on it. Nodes
 * without strong connections in either direction become F-points that
 * interpolate from no node, and every other F-point strongly depends on at
 * least one C-point. If there is no C-point, for example for a diagonal
 * matrix, the level is the identity, which stops the coarsening. Third, we
 * create the coarse grid and compute the interpolation with the Ruge-Stueben
 * standard interpolation formula: each F-point interpolates from the C-points
 * it strongly depends on, and its strong couplings to F-points are distributed
 * over these C-points.
 *
 * Ruge, J. W., & Stueben, K. (1987). Algebraic multigrid, Multigrid Methods
 * (Vol. 3, pp. 73–130). Society for Industrial and Applied Mathematics.
 * https://doi.org/10.1137/1.9781611971057.ch4
 *
 * @tparam ValueType  precision of matrix elements
 * @tparam IndexType  precision of matrix indexes
 *
 * @ingroup MultigridLevel
 * @ingroup Multigrid
 * @ingroup LinOp
 */
template <typename ValueType = default_precision, typename IndexType = int32>
class Rs : public LinOp, public EnableMultigridLevel<ValueType> {
    GKO_ASSERT_SUPPORTED_VALUE_AND_INDEX_TYPE;

public:
    using value_type = ValueType;
    using index_type = IndexType;

    /**
     * Returns the system operator (matrix) of the linear system.
     *
     * @return the system operator (matrix)
     */
    std::shared_ptr<const LinOp> get_system_matrix() const
    {
        return system_matrix_;
    }


    GKO_CREATE_FACTORY_PARAMETERS(parameters, Factory)
    {
        // Strength-of-connection threshold, theta
        double GKO_FACTORY_PARAMETER_SCALAR(strength_threshold, 0.25);

        // Skips Csr sorting if set to true
        bool GKO_FACTORY_PARAMETER_SCALAR(skip_sorting, false);

        // RS-coarsening only works for M-matrices. If this is true, skips this
        // (potentially heavy) check
        bool GKO_FACTORY_PARAMETER_SCALAR(skip_m_matrix_check, false);
    };
    GKO_ENABLE_LIN_OP_FACTORY(Rs, parameters, Factory);
    GKO_ENABLE_BUILD_METHOD(Factory);

    static parameters_type parse(
        const config::pnode& config, const config::registry& context,
        const config::type_descriptor& td_for_child =
            config::make_type_descriptor<ValueType, IndexType>());

protected:
    void apply_impl(const AbstractMultiVector* b,
                    AbstractMultiVector* x) const override
    {
        this->get_composition()->apply(b, x);
    }

    void apply_impl(const AbstractMultiVector* alpha,
                    const AbstractMultiVector* b,
                    const AbstractMultiVector* beta,
                    AbstractMultiVector* x) const override
    {
        this->get_composition()->apply(alpha, b, beta, x);
    }

    explicit Rs(std::shared_ptr<const Executor> exec) : LinOp(std::move(exec))
    {}

    explicit Rs(const Factory* factory,
                std::shared_ptr<const LinOp> system_matrix)
        : LinOp(factory->get_executor(), system_matrix->get_size()),
          EnableMultigridLevel<ValueType>(system_matrix),
          parameters_{factory->get_parameters()},
          system_matrix_{system_matrix}
    {
        if (system_matrix_->get_size()[0] != 0) {
            // generate on the existing matrix
            this->generate();
        }
    }

    void generate();

private:
    std::shared_ptr<const LinOp> system_matrix_{};
};


}  // namespace multigrid
}  // namespace gko


#endif  // GKO_PUBLIC_CORE_MULTIGRID_RS_HPP_
