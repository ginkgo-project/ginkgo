// SPDX-FileCopyrightText: 2025 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_PUBLIC_CORE_MULTIGRID_PMIS_HPP_
#define GKO_PUBLIC_CORE_MULTIGRID_PMIS_HPP_


#include <ginkgo/core/base/composition.hpp>
#include <ginkgo/core/base/lin_op.hpp>
#include <ginkgo/core/base/types.hpp>
#include <ginkgo/core/config/config.hpp>
#include <ginkgo/core/config/registry.hpp>
#include <ginkgo/core/config/type_descriptor.hpp>
#include <ginkgo/core/distributed/matrix.hpp>
#include <ginkgo/core/multigrid/multigrid_level.hpp>


namespace gko {
namespace multigrid {


/**
 * Selects how a Pmis level builds its prolongation from the C/F splitting.
 *
 * - `direct`: each F-point interpolates from its strong C-neighbours only.
 * - `classical`: Ruge-Stueben interpolation, which also distributes each strong
 *   F-neighbour's coupling over the C-points the two rows share. A row whose
 *   denominator is numerically unsafe falls back to the direct formula. Not
 *   available for distributed matrices.
 * - `ext_i`: extended+i interpolation, which interpolates from the strong
 *   C-neighbours of the row and of its strong F-neighbours, so it does not
 *   need common C-points. A row whose denominator is numerically unsafe falls
 *   back to the direct formula. On a distributed matrix, C-points two hops
 *   away on another rank are left out, so the result can depend on the
 *   partition.
 */
enum class interpolation_type { direct, classical, ext_i };


/**
 * Parallel modified independent set (Pmis) is the classical coarsening method
 * introduced in the paper H. De Sterck et al., "Reducing complexity in parallel
 * algebraic multigrid preconditioners".
 *
 * Pmis creates the coarse- and fine-points group according to the matrix value
 * not the structure.
 *
 * @note The restriction is \f$P^T\f$ and the coarse operator the Galerkin
 *       product \f$P^T A P\f$, which assumes a symmetric positive definite
 *       system. Non-symmetric systems still coarsen, but without a
 *       convergence guarantee.
 *
 * @note If no coarse point is selected, for example because every row is
 *       fully summed, the level uses the identity as prolongation and
 *       restriction and does not reduce the size. `Multigrid` stops there.
 *
 * @tparam ValueType  precision of matrix elements
 * @tparam IndexType  precision of matrix indices
 *
 * @ingroup MultigridLevel
 * @ingroup Multigrid
 * @ingroup LinOp
 */
template <typename ValueType = default_precision, typename IndexType = int32>
class Pmis : public LinOp, public EnableMultigridLevel<ValueType> {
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
        /**
         * strength_threshold gives the threshold to decide which elements
         * strongly depend on another element: i strongly depends on j if
         * -s_i real(mtx(i, j)) > strength_threshold * max(0, max (k!=i)
         * -s_i real(mtx(i, k))), where s_i is the sign of real(mtx(i, i)),
         * taken as 1 for a zero diagonal. So only an off-diagonal whose sign
         * opposes the diagonal's can be strong, and a negative definite matrix
         * coarsens like its negation. This value is usually chosen between
         * 0.25 and 0.5.
         */
        remove_complex<ValueType> GKO_FACTORY_PARAMETER_SCALAR(
            strength_threshold, remove_complex<ValueType>{0.25});

        /**
         * A row i with |sum_j mtx(i, j)| > max_row_sum * |mtx(i, i)| has no
         * strong dependency. It has to be in (0, 1], and 1 disables the filter.
         */
        remove_complex<ValueType> GKO_FACTORY_PARAMETER_SCALAR(
            max_row_sum, remove_complex<ValueType>{0.9});

        /**
         * If p_max_elmts > 0, each row of the prolongation keeps only its
         * p_max_elmts entries of largest magnitude, rescaled to the row's
         * original sum unless the kept entries sum to zero. 0 disables it.
         */
        size_type GKO_FACTORY_PARAMETER_SCALAR(p_max_elmts, size_type{0});


        /**
         * The `system_matrix`, which will be given to this factory, must be
         * sorted (first by row, then by column) in order for the algorithm
         * to work. If it is known that the matrix will be sorted, this
         * parameter can be set to `true` to skip the sorting (therefore,
         * shortening the runtime).
         * However, if it is unknown or if the matrix is known to be not sorted,
         * it must remain `false`, otherwise, this multigrid_level might be
         * incorrect.
         */
        bool GKO_FACTORY_PARAMETER_SCALAR(skip_sorting, false);

        /** The interpolation scheme used to build the prolongation. */
        interpolation_type GKO_FACTORY_PARAMETER_SCALAR(
            interpolation, interpolation_type::direct);
    };
    GKO_ENABLE_LIN_OP_FACTORY(Pmis, parameters, Factory);
    GKO_ENABLE_BUILD_METHOD(Factory);

    /**
     * Create the parameters from the property_tree.
     * Because this is directly tied to the specific type, the value/index type
     * settings within config are ignored and type_descriptor is only used
     * for children configs.
     *
     * @param config  the property tree for setting
     * @param context  the registry
     * @param td_for_child  the type descriptor for children configs. The
     *                      default uses the value/index type of this class.
     *
     * @return parameters
     */
    static parameters_type parse(
        const config::pnode& config, const config::registry& context,
        const config::type_descriptor& td_for_child =
            config::make_type_descriptor<ValueType, IndexType>());

protected:
    void apply_impl(const AbstractMultiVector* b,
                    AbstractMultiVector* x) const override;

    void apply_impl(const AbstractMultiVector* alpha,
                    const AbstractMultiVector* b,
                    const AbstractMultiVector* beta,
                    AbstractMultiVector* x) const override;

    explicit Pmis(std::shared_ptr<const Executor> exec);

    explicit Pmis(const Factory* factory,
                  std::shared_ptr<const LinOp> system_matrix);

    void generate();

private:
    std::shared_ptr<const LinOp> system_matrix_{};
};


}  // namespace multigrid
}  // namespace gko


#endif  // GKO_PUBLIC_CORE_MULTIGRID_PMIS_HPP_
