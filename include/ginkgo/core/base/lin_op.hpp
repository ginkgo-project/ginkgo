// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_PUBLIC_CORE_BASE_LIN_OP_HPP_
#define GKO_PUBLIC_CORE_BASE_LIN_OP_HPP_


#include <memory>
#include <type_traits>
#include <utility>

#include <ginkgo/core/base/abstract_factory.hpp>
#include <ginkgo/core/base/device_matrix_data.hpp>
#include <ginkgo/core/base/dim.hpp>
#include <ginkgo/core/base/exception_helpers.hpp>
#include <ginkgo/core/base/math.hpp>
#include <ginkgo/core/base/matrix_assembly_data.hpp>
#include <ginkgo/core/base/matrix_data.hpp>
#include <ginkgo/core/base/multivector.hpp>
#include <ginkgo/core/base/polymorphic_object.hpp>
#include <ginkgo/core/base/types.hpp>
#include <ginkgo/core/base/utils.hpp>
#include <ginkgo/core/log/logger.hpp>


namespace gko {


class LinOp;
class LinOpFactory;
class Workspace;
struct LinOpGenerateComponents;


namespace detail {


/**
 * Internal: generate a LinOp that borrows a non-owning Workspace view.
 * Called by LinOps that generate inner LinOps (multigrid, IR, preconditioned
 * Krylov solvers, preconditioners) to wire them into a child node of their
 * own workspace.
 * External callers should not use this — the borrowed view's lifetime is
 * the responsibility of the outer solver, not the caller.
 */
std::unique_ptr<LinOp> generate_with_view(const LinOpFactory* factory,
                                          std::shared_ptr<const LinOp> input,
                                          Workspace* view);


/**
 * Internal: generates a LinOp from `components` as they are, keeping the
 * workspace they carry (owned, borrowed or none). Used by factories that
 * delegate to another factory.
 */
std::unique_ptr<LinOp> generate_with_components(
    const LinOpFactory* factory, LinOpGenerateComponents components);


// gives generate_reuse_with_view() access to LinOpFactory
class LinOpFactoryAccessor;


}  // namespace detail


namespace matrix {


template <typename ValueType>
class Diagonal;

template <typename ValueType>
class Dense;


}  // namespace matrix


namespace detail {


template <typename T>
struct is_dense_ptr : std::false_type {};

template <typename T>
struct is_dense_ptr<const T&> : is_dense_ptr<std::decay_t<T>> {};

template <typename T>
struct is_dense_ptr<T&> : is_dense_ptr<std::decay_t<T>> {};

template <typename ValueType>
struct is_dense_ptr<matrix::Dense<ValueType>*> : std::true_type {};

template <typename ValueType>
struct is_dense_ptr<const matrix::Dense<ValueType>*> : std::true_type {};

template <typename ValueType>
struct is_dense_ptr<std::shared_ptr<matrix::Dense<ValueType>>>
    : std::true_type {};

template <typename ValueType>
struct is_dense_ptr<std::shared_ptr<const matrix::Dense<ValueType>>>
    : std::true_type {};

template <typename ValueType>
struct is_dense_ptr<std::unique_ptr<matrix::Dense<ValueType>>>
    : std::true_type {};

template <typename ValueType>
struct is_dense_ptr<std::unique_ptr<const matrix::Dense<ValueType>>>
    : std::true_type {};


}  // namespace detail


template <typename T>
constexpr bool is_dense_ptr = detail::is_dense_ptr<T>::value;


/**
 * @addtogroup LinOp
 *
 * @section linop_concept Linear operator as a concept
 *
 * The linear operator (LinOp) is a base class for all linear algebra objects
 * in Ginkgo. The main benefit of having a single base class for the
 * entire collection of linear algebra objects (as opposed to having separate
 * hierarchies for matrices, solvers and preconditioners) is the generality
 * it provides.
 *
 * First, since all subclasses provide a common interface, the library users are
 * exposed to a smaller set of routines. For example, a
 * matrix-vector product, a preconditioner application, or even a system solve
 * are just different terms given to the operation of applying a certain linear
 * operator to a vector. As such, Ginkgo uses the same routine name,
 * LinOp::apply() for each of these operations, where the actual
 * operation performed depends on the type of linear operator involved in
 * the operation.
 *
 * Second, a common interface often allows for writing more generic code. If a
 * user's routine requires only operations provided by the LinOp interface,
 * the same code can be used for any kind of linear operators, independent of
 * whether these are matrices, solvers or preconditioners. This feature is also
 * extensively used in Ginkgo itself. For example, a preconditioner used
 * inside a Krylov solver is a LinOp. This allows the user to supply a wide
 * variety of preconditioners: either the ones which were designed to be used
 * in this scenario (like ILU or block-Jacobi), a user-supplied matrix which is
 * known to be a good preconditioner for the specific problem,
 * or even another solver (e.g., if constructing a flexible GMRES solver).
 *
 * A key observation for providing a unified interface for matrices, solvers,
 * and preconditioners is that the most common operation performed on all of
 * them can be expressed as an application of a linear operator to a vector:
 *
 * +   the sparse matrix-vector product with a matrix \f$A\f$ is a linear
 *     operator application \f$y = Ax\f$;
 * +   the application of a preconditioner is a linear operator application
 *     \f$y = M^{-1}x\f$, where \f$M\f$ is an approximation of the original
 *     system matrix \f$A\f$ (thus a preconditioner represents an "approximate
 *     inverse" operator \f$M^{-1}\f$).
 * +   the system solve \f$Ax = b\f$ can be viewed as linear operator
 *     application
 *     \f$x = A^{-1}b\f$ (it goes without saying that the implementation of
 *     linear system solves does not follow this conceptual idea), so a linear
 *     system solver can be viewed as a representation of the operator
 *     \f$A^{-1}\f$.
 *
 * Finally, direct manipulation of LinOp objects is rarely required in
 * simple scenarios. As an illustrative example, one could construct a
 * fixed-point iteration routine \f$x_{k+1} = Lx_k + b\f$ as follows:
 *
 * ```cpp
 * std::unique_ptr<matrix::MultiVector<>> calculate_fixed_point(
 *         int iters, const LinOp *L, const matrix::MultiVector<> *x0
 *         const matrix::MultiVector<> *b)
 * {
 *     auto x = gko::clone(x0);
 *     auto tmp = gko::clone(x0);
 *     auto one = MultiVector<>::create(L->get_executor(), {1.0,});
 *     for (int i = 0; i < iters; ++i) {
 *         L->apply(tmp, x);
 *         x->add_scaled(one, b);
 *         tmp->copy_from(x);
 *     }
 *     return x;
 * }
 * ```
 *
 * Here, if \f$L\f$ is a matrix, LinOp::apply() refers to the matrix vector
 * product, and `L->apply(a, b)` computes \f$b = L \cdot a\f$.
 * `x->add_scaled(one, b)` is the `axpy` vector update \f$x:=x+b\f$.
 *
 * The interesting part of this example is the apply() routine at line 5 of the
 * function body. Since this routine is part of the LinOp base class, the
 * fixed-point iteration routine can calculate a fixed point not only for
 * matrices, but for any type of linear operator.
 *
 * @ref LinOp
 */
class LinOp : public PolymorphicObject {
public:
    /**
     * Applies a linear operator to a vector (or a sequence of vectors).
     *
     * Performs the operation x = op(b), where op is this linear operator.
     *
     * @param b  the input vector(s) on which the operator is applied
     * @param x  the output vector(s) where the result is stored
     *
     * @throws DimensionMismatch if the dimensions of b and x are not compatible
     *                           with this operator
     */
    void apply(ptr_param<const AbstractMultiVector> b,
               ptr_param<AbstractMultiVector> x) const
    {
        this->template log<log::Logger::linop_apply_started>(this, b.get(),
                                                             x.get());
        this->validate_application_parameters(b.get(), x.get());
        auto exec = this->get_executor();
        this->apply_impl(make_temporary_clone(exec, b).get(),
                         make_temporary_clone(exec, x).get());
        this->template log<log::Logger::linop_apply_completed>(this, b.get(),
                                                               x.get());
    }

    /**
     * Performs the operation x = alpha * op(b) + beta * x.
     *
     * @note If b or x contains NaNs/Infs, then the result can also contain
     *       NaNs/Infs even if alpha|beta == 0. This can occur if x is
     *       uninitialized. Some implementations may remove the NaNs/Infs if the
     *       corresponding scalars are zero.
     *
     * @param alpha  scaling of the result of op(b)
     * @param b  vector(s) on which the operator is applied
     * @param beta  scaling of the input x
     * @param x  output vector(s)
     *
     * @throws DimensionMismatch if the dimensions of b and x are not compatible
     *                           with this operator
     * @throws NotSupported if alpha and beta are not a 1x1 matrix::MultiVector
     */
    void apply(ptr_param<const AbstractMultiVector> alpha,
               ptr_param<const AbstractMultiVector> b,
               ptr_param<const AbstractMultiVector> beta,
               ptr_param<AbstractMultiVector> x) const
    {
        this->template log<log::Logger::linop_advanced_apply_started>(
            this, alpha.get(), b.get(), beta.get(), x.get());
        this->validate_application_parameters(alpha.get(), b.get(), beta.get(),
                                              x.get());
        auto exec = this->get_executor();
        this->apply_impl(make_temporary_clone(exec, alpha).get(),
                         make_temporary_clone(exec, b).get(),
                         make_temporary_clone(exec, beta).get(),
                         make_temporary_clone(exec, x).get());
        this->template log<log::Logger::linop_advanced_apply_completed>(
            this, alpha.get(), b.get(), beta.get(), x.get());
    }

    template <typename DenseIn, typename DenseOut,
              typename = std::enable_if_t<is_dense_ptr<DenseIn> &&
                                          is_dense_ptr<DenseOut>>>
    [[deprecated(
        "Use apply(ptr_param<const AbstractMultiVector> b, "
        "ptr_param<AbstractMultiVector> x) by storing vectors as "
        "matrix::MultiVector")]] void
    apply(const DenseIn& b, DenseOut&& x) const
    {
        apply(b->as_const_multivector_view(), x->as_multivector_view());
    }

    template <typename DenseAlpha, typename DenseIn, typename DenseBeta,
              typename DenseOut,
              typename = std::enable_if_t<
                  is_dense_ptr<DenseAlpha> && is_dense_ptr<DenseIn> &&
                  is_dense_ptr<DenseBeta> && is_dense_ptr<DenseOut>>>
    [[deprecated(
        "Use apply(ptr_param<const AbstractMultiVector> alpha, ptr_param<const "
        "AbstractMultiVector> b, ptr_param<const AbstractMultiVector> beta, "
        "ptr_param<AbstractMultiVector> x) by storing vectors as "
        "matrix::MultiVector")]] void
    apply(const DenseAlpha& alpha, const DenseIn& b, const DenseBeta& beta,
          DenseOut&& x) const
    {
        apply(alpha->as_const_multivector_view(),
              b->as_const_multivector_view(), beta->as_const_multivector_view(),
              x->as_multivector_view());
    }

    /**
     * Returns the size of the operator.
     *
     * @return size of the operator
     */
    const dim<2>& get_size() const noexcept { return size_; }

    /**
     * Returns true if the linear operator uses the data given in x as
     * an initial guess. Returns false otherwise.
     *
     * @return true if the linear operator uses the data given in x as
     *         an initial guess. Returns false otherwise.
     */
    virtual bool apply_uses_initial_guess() const { return false; }

protected:
    /**
     * Creates a linear operator.
     *
     * @param exec  the executor where all the operations are performed
     * @param size  the size of the operator
     */
    explicit LinOp(std::shared_ptr<const Executor> exec,
                   const dim<2>& size = dim<2>{})
        : PolymorphicObject(exec), size_{size}
    {}

    /**
     * Sets the size of the operator.
     *
     * @param value  the new size of the operator
     */
    void set_size(const dim<2>& value) noexcept { size_ = value; }

    /**
     * Implementers of LinOp should override this function instead
     * of apply(const AbstractMultiVector *, AbstractMultiVector *).
     *
     * Performs the operation x = op(b), where op is this linear operator.
     *
     * @param b  the input vector(s) on which the operator is applied
     * @param x  the output vector(s) where the result is stored
     */
    virtual void apply_impl(const AbstractMultiVector* b,
                            AbstractMultiVector* x) const = 0;

    /**
     * Implementers of LinOp should override this function instead
     * of apply(const AbstractMultiVector *, const AbstractMultiVector *,
     * const AbstractMultiVector *, AbstractMultiVector *).
     *
     * A default implementation is provided for this function, based on
     * apply_impl(const AbstractMultiVector*, AbstractMultiVector*).
     *
     * @param alpha  scaling of the result of op(b)
     * @param b  vector(s) on which the operator is applied
     * @param beta  scaling of the input x
     * @param x  output vector(s)
     */
    virtual void apply_impl(const AbstractMultiVector* alpha,
                            const AbstractMultiVector* b,
                            const AbstractMultiVector* beta,
                            AbstractMultiVector* x) const;

    /**
     * Throws a DimensionMismatch exception if the parameters to `apply` are of
     * the wrong size.
     *
     * @param b  vector(s) on which the operator is applied
     * @param x  output vector(s)
     */
    void validate_application_parameters(const AbstractMultiVector* b,
                                         const AbstractMultiVector* x) const;

    /**
     * @copydoc validate_application_parameters
     */
    void validate_application_parameters(const LinOp* b, const LinOp* x) const
    {
        GKO_ASSERT_CONFORMANT(this, b);
        GKO_ASSERT_EQUAL_ROWS(this, x);
        GKO_ASSERT_EQUAL_COLS(b, x);
    }

    /**
     * Throws a DimensionMismatch exception if the parameters to `apply` are of
     * the wrong size.
     *
     * @param alpha  scaling of the result of op(b)
     * @param b  vector(s) on which the operator is applied
     * @param beta  scaling of the input x
     * @param x  output vector(s)
     */
    void validate_application_parameters(const AbstractMultiVector* alpha,
                                         const AbstractMultiVector* b,
                                         const AbstractMultiVector* beta,
                                         const AbstractMultiVector* x) const
    {
        this->validate_application_parameters(b, x);
        GKO_ASSERT_EQUAL_DIMENSIONS(alpha, dim<2>(1, 1));
        GKO_ASSERT_EQUAL_DIMENSIONS(beta, dim<2>(1, 1));
    }

private:
    dim<2> size_{};
};


/**
 * The inputs a LinOpFactory generates a LinOp from, i.e. the ComponentsType of
 * its AbstractFactory: the system matrix, e.g. the matrix a solver solves with
 * or a preconditioner approximates the inverse of, and optionally a workspace
 * for the temporaries of the LinOp.
 *
 * Each instance is constructed in exactly one of three states:
 *   - no workspace,
 *   - owning workspace (transferred to the factory),
 *   - non-owning workspace view (borrowed by an inner solver).
 * The state is fixed at construction; the workspace storage is private so
 * the two cases cannot coexist or be set after the fact.
 */
struct LinOpGenerateComponents {
    std::shared_ptr<const LinOp> system_matrix;

    LinOpGenerateComponents(std::shared_ptr<const LinOp> matrix);
    LinOpGenerateComponents(std::shared_ptr<const LinOp> matrix,
                            std::unique_ptr<gko::Workspace> ws);
    ~LinOpGenerateComponents();
    LinOpGenerateComponents(LinOpGenerateComponents&&) noexcept;
    LinOpGenerateComponents& operator=(LinOpGenerateComponents&&) noexcept;

    // Non-copyable (unique_ptr member)
    LinOpGenerateComponents(const LinOpGenerateComponents&) = delete;
    LinOpGenerateComponents& operator=(const LinOpGenerateComponents&) = delete;

    bool has_owned_workspace() const { return owned_workspace_ != nullptr; }
    bool has_view_workspace() const { return view_workspace_ != nullptr; }

    std::unique_ptr<gko::Workspace> take_owned_workspace();

    gko::Workspace* get_view_workspace() const { return view_workspace_.get(); }

private:
    LinOpGenerateComponents(std::shared_ptr<const LinOp> matrix,
                            gko::Workspace* view);

    friend std::unique_ptr<LinOp> gko::detail::generate_with_view(
        const LinOpFactory*, std::shared_ptr<const LinOp>, gko::Workspace*);
    friend class gko::detail::LinOpFactoryAccessor;

    std::unique_ptr<gko::Workspace> owned_workspace_;
    // shares the ownership of the borrowed (child) node
    std::shared_ptr<gko::Workspace> view_workspace_;
};


/**
 * A LinOpFactory represents a higher order mapping which transforms one
 * linear operator into another.
 *
 * In Ginkgo, every linear solver is viewed as a mapping. For example,
 * given an s.p.d linear system \f$Ax = b\f$, the solution \f$x = A^{-1}b\f$
 * can be computed using the CG method. This algorithm can be represented in
 * terms of linear operators and mappings between them as follows:
 *
 * -   A Cg::Factory is a higher order mapping which, given an input operator
 *     \f$A\f$, returns a new linear operator \f$A^{-1}\f$ stored in "CG
 *     format"
 * -   Storing the operator \f$A^{-1}\f$ in "CG format" means that the data
 *     structure used to store the operator is just a simple pointer to the
 *     original matrix \f$A\f$. The application \f$x = A^{-1}b\f$ of such an
 *     operator can then be implemented by solving the linear system
 *     \f$Ax = b\f$ using the CG method. This is achieved in code by having a
 *     special class for each of those "formats" (e.g. the "Cg" class defines
 *     such a format for the CG solver).
 *
 * Another example of a LinOpFactory is a preconditioner. A preconditioner for
 * a linear operator \f$A\f$ is a linear operator \f$M^{-1}\f$, which
 * approximates \f$A^{-1}\f$. In addition, it is stored in a way such that
 * both the data of \f$M^{-1}\f$ is cheap to compute from \f$A\f$, and the
 * operation \f$x = M^{-1}b\f$ can be computed quickly. These operators are
 * useful to accelerate the convergence of  Krylov solvers.
 * Thus, a preconditioner also fits into the LinOpFactory framework:
 *
 * -   The factory maps a linear operator \f$A\f$ into a preconditioner
 *     \f$M^{-1}\f$ which is stored in suitable format (e.g. as a product of
 *     two factors in case of ILU preconditioners).
 * -   The resulting linear operator implements the application operation
 *     \f$x = M^{-1}b\f$ depending on the format the preconditioner is stored
 *     in (e.g. as two triangular solves in case of ILU)
 *
 * Example: using CG in Ginkgo
 * ---------------------------
 *
 * ```c++
 * // Suppose A is a matrix, b a rhs vector, and x an initial guess
 * // Create a CG which runs for at most 1000 iterations, and stops after
 * // reducing the residual norm by 6 orders of magnitude
 * auto cg_factory = solver::Cg<>::build()
 *     .with_max_iters(1000)
 *     .with_rel_residual_goal(1e-6)
 *     .on(cuda);
 * // create a linear operator which represents the solver
 * auto cg = cg_factory->generate(A);
 * // solve the system
 * cg->apply(b, x);
 * ```
 *
 * @ingroup LinOp
 */
class LinOpFactory : public AbstractFactory<LinOp, LinOpGenerateComponents> {
public:
    using AbstractFactory<LinOp, LinOpGenerateComponents>::AbstractFactory;

    std::unique_ptr<LinOp> generate(std::shared_ptr<const LinOp> input) const;

    /**
     * Generate a solver that owns the given workspace. After this call returns,
     * the workspace lives inside the returned solver — any raw Workspace*
     * obtained before the move is dangling once the solver is destroyed. Use
     * gko::invalidate_and_extract_workspace() to recover it safely.
     */
    std::unique_ptr<LinOp> generate(std::shared_ptr<const LinOp> input,
                                    std::unique_ptr<gko::Workspace> ws) const;

    // Deleted: external code must transfer ownership of the workspace via the
    // unique_ptr overload above. The non-owning view path is reserved for
    // internal solver composition (see gko::detail::generate_with_view).
    // Without this delete, `factory->generate(matrix, ws.get())` would silently
    // bind to the AbstractFactory variadic template fallback and produce a
    // solver holding a dangling Workspace* once the caller's unique_ptr drops.
    std::unique_ptr<LinOp> generate(std::shared_ptr<const LinOp>,
                                    gko::Workspace*) const = delete;

    friend std::unique_ptr<LinOp> gko::detail::generate_with_view(
        const LinOpFactory*, std::shared_ptr<const LinOp>, gko::Workspace*);
    friend std::unique_ptr<LinOp> gko::detail::generate_with_components(
        const LinOpFactory*, LinOpGenerateComponents);
    friend class gko::detail::LinOpFactoryAccessor;

    /**
     * Opaque base for the data a factory records in generate_reuse() to speed
     * up later generations. Factories supporting reuse derive from it.
     *
     * @note This interface is experimental.
     */
    class ReuseData {
    public:
        ReuseData();

        virtual ~ReuseData();

        ReuseData(const ReuseData&) = delete;

        ReuseData(ReuseData&&) = delete;

        ReuseData& operator=(const ReuseData&) = delete;

        ReuseData& operator=(ReuseData&&) = delete;
    };

    /**
     * Creates an empty ReuseData. The default implementation returns a plain
     * ReuseData.
     */
    virtual std::unique_ptr<ReuseData> create_empty_reuse_data() const;

    /**
     * Generates a LinOp like generate(), reusing what earlier calls recorded
     * in `reuse_data`.
     *
     * A ReuseData is empty when it comes from create_empty_reuse_data() and
     * initialized after the first successful generate_reuse(). With an empty
     * `reuse_data`, this is a full generation that also fills it. Once
     * initialized, the input must have the same size and sparsity pattern.
     * What is reused is up to the factory and may depend on values, so the
     * result can differ from generate(). Factories without reuse support just
     * call generate().
     *
     * As with generate(), the result is independent of `reuse_data` and of
     * earlier results: it may outlive `reuse_data`, and later calls leave it
     * unchanged. One ReuseData serves a whole sequence of generations:
     *
     * ```c++
     * auto reuse_data = factory->create_empty_reuse_data();
     * auto solver = factory->generate_reuse(matrix, *reuse_data);
     * // change the values of matrix, keeping its sparsity pattern
     * solver = factory->generate_reuse(matrix, *reuse_data);
     * ```
     *
     * If this throws, an empty `reuse_data` stays empty and an initialized one
     * stays usable.
     *
     * @param input  the input, copied to this factory's executor if needed
     * @param reuse_data  created by this factory, or by one with the same type,
     *                    parameters and executor
     *
     * @return the generated LinOp, with this factory's loggers
     *
     * @throw NotSupported  if `reuse_data` has the wrong type for this factory
     * @throw DimensionMismatch  if a dimension of `input`, like its size or
     *                           its number of stored elements, differs from
     *                           the input `reuse_data` was initialized with
     * @throw InvalidStateError  if `input` does not fit `reuse_data` otherwise
     *
     * @note This interface is experimental.
     */
    std::unique_ptr<LinOp> generate_reuse(std::shared_ptr<const LinOp> input,
                                          ReuseData& reuse_data) const;

    /**
     * Like generate_reuse(input, reuse_data), but the generated LinOp owns the
     * given workspace, as with generate(input, ws). Handing it the workspace
     * of the previous result also avoids allocating the temporaries again:
     *
     * ```c++
     * auto solver = factory->generate_reuse(matrix, *reuse_data,
     * std::move(ws)); ws =
     * gko::invalidate_and_extract_workspace(std::move(solver)); solver =
     * factory->generate_reuse(matrix, *reuse_data, std::move(ws));
     * ```
     *
     * @note This interface is experimental.
     */
    std::unique_ptr<LinOp> generate_reuse(
        std::shared_ptr<const LinOp> input, ReuseData& reuse_data,
        std::unique_ptr<gko::Workspace> ws) const;

    /**
     * Throws if `input` can't be used with `reuse_data`. generate_reuse()
     * calls this first, also while `reuse_data` is still empty, so overrides
     * have to accept any input then. Checks that need a converted input may
     * run during the generation instead. The default implementation, used by
     * factories without reuse support, accepts any input, since they generate
     * from scratch.
     *
     * @throw DimensionMismatch  if a dimension of `input` differs from the
     *                           input `reuse_data` was initialized with
     * @throw InvalidStateError  if `input` does not fit `reuse_data` otherwise
     */
    virtual void check_reuse_consistent(const LinOp* input,
                                        const ReuseData& reuse_data) const;

protected:
    /**
     * Implements generate_reuse(); the system matrix of `components` is on
     * this factory's executor and has passed check_reuse_consistent(), and its
     * workspace is the one given to generate_reuse(), if any. The default
     * implementation ignores `reuse_data` and calls generate_impl().
     *
     * Overrides have to keep the guarantees of generate_reuse(): on throwing,
     * leave an empty `reuse_data` empty and an initialized one usable (e.g.
     * store new data only after success), and return results that neither
     * need `reuse_data` to stay alive nor change with later calls (e.g. share
     * data with it only through shared ownership).
     */
    virtual std::unique_ptr<LinOp> generate_reuse_impl(
        LinOpGenerateComponents components, ReuseData& reuse_data) const;

private:
    std::unique_ptr<LinOp> generate_reuse_with_components(
        LinOpGenerateComponents components, ReuseData& reuse_data) const;
};


namespace detail {


/**
 * Internal: like generate_with_view(), but through
 * LinOpFactory::generate_reuse() with `reuse_data`. Declared here, since
 * LinOpFactory::ReuseData can't be named before LinOpFactory.
 */
std::unique_ptr<LinOp> generate_reuse_with_view(
    const LinOpFactory* factory, std::shared_ptr<const LinOp> input,
    LinOpFactory::ReuseData& reuse_data, Workspace* view);


}  // namespace detail


/**
 * Linear operators which support transposition should implement the
 * Transposable interface.
 *
 * It provides two functionalities, the normal transpose and the
 * conjugate transpose.
 *
 * The normal transpose returns the transpose of the linear operator without
 * changing any of its elements representing the operation, \f$B = A^{T}\f$.
 *
 * The conjugate transpose returns the conjugate of each of the elements and
 * additionally transposes the linear operator representing the operation, \f$B
 * = A^{H}\f$.
 *
 * Example: Transposing a Csr matrix:
 * ------------------------------------
 *
 * ```c++
 * //Transposing an object of LinOp type.
 * //The object you want to transpose.
 * auto op = matrix::Csr::create(exec);
 * //Transpose the object by first converting it to a transposable type.
 * auto trans = op->transpose();
 * ```
 */
class Transposable {
public:
    virtual ~Transposable() = default;

    /**
     * Returns a LinOp representing the transpose of the Transposable object.
     *
     * @return a pointer to the new transposed object
     */
    virtual std::unique_ptr<LinOp> transpose() const = 0;

    /**
     * Returns a LinOp representing the conjugate transpose of the Transposable
     * object.
     *
     * @return a pointer to the new conjugate transposed object
     */
    virtual std::unique_ptr<LinOp> conj_transpose() const = 0;
};


/**
 * Linear operators which support permutation should implement the
 * Permutable interface.
 *
 * It provides functions to permute the rows and columns of a LinOp,
 * independently or symmetrically, and with a regular or inverted permutation.
 *
 * After a regular row permutation with permutation array `perm` the row `i` in
 * the output LinOp contains the row `perm[i]` from the input LinOp.
 * After an inverse row permutation, the row `perm[i]` in the output LinOp
 * contains the row `i` from the input LinOp.
 * Equivalently, after a column permutation, the output stores in column `i`
 * the column `perm[i]` from the input, and an inverse column permutation
 * stores in column `perm[i]` the column `i` from the input.
 * A symmetric permutation is functionally equivalent to calling
 * `as<Permutable>(A->row_permute(perm))->column_permute(perm)`, but the
 * implementation can provide better performance due to kernel fusion.
 *
 * Example: Permuting a Csr matrix:
 * ------------------------------------
 *
 * ```c++
 * //Permuting an object of LinOp type.
 * //The object you want to permute.
 * auto op = matrix::Csr::create(exec);
 * //Permute the object by first converting it to a Permutable type.
 * auto perm = op->row_permute(permutation_indices);
 * ```
 */
template <typename IndexType>
class Permutable {
public:
    virtual ~Permutable() = default;

    /**
     * Returns a LinOp representing the symmetric row and column permutation of
     * the Permutable object.
     * In the resulting LinOp, the entry at location `(i,j)` contains the input
     * value `(perm[i],perm[j])`.
     *
     * From the linear algebra perspective, with \f$P_{ij} = \delta_{i
     * \pi(i)}\f$, this represents the operation \f$P A P^T\f$.
     *
     * @param permutation_indices  the array of indices containing the
     *                             permutation order.
     *
     * @return a pointer to the new permuted object
     */
    virtual std::unique_ptr<LinOp> permute(
        const array<IndexType>* permutation_indices) const
    {
        return as<Permutable>(this->row_permute(permutation_indices))
            ->column_permute(permutation_indices);
    }

    /**
     * Returns a LinOp representing the symmetric inverse row and column
     * permutation of the Permutable object.
     * In the resulting LinOp, the entry at location `(perm[i],perm[j])`
     * contains the input value `(i,j)`.
     *
     * From the linear algebra perspective, with \f$P_{ij} = \delta_{i
     * \pi(i)}\f$, this represents the operation \f$P^{-1} A P^{-T}\f$.
     *
     * @param permutation_indices  the array of indices containing the
     *                             permutation order.
     *
     * @return a pointer to the new permuted object
     */
    virtual std::unique_ptr<LinOp> inverse_permute(
        const array<IndexType>* permutation_indices) const
    {
        return as<Permutable>(this->inverse_row_permute(permutation_indices))
            ->inverse_column_permute(permutation_indices);
    }

    /**
     * Returns a LinOp representing the row permutation of the Permutable
     * object.
     * In the resulting LinOp, the row `i` contains the input row `perm[i]`.
     *
     * From the linear algebra perspective, with \f$P_{ij} = \delta_{i
     * \pi(i)}\f$, this represents the operation \f$P A\f$.
     *
     * @param permutation_indices  the array of indices containing the
     *                             permutation order.
     *
     * @return a pointer to the new permuted object
     */
    virtual std::unique_ptr<LinOp> row_permute(
        const array<IndexType>* permutation_indices) const = 0;

    /**
     * Returns a LinOp representing the column permutation of the Permutable
     * object.
     * In the resulting LinOp, the column `i` contains the input column
     * `perm[i]`.
     *
     * From the linear algebra perspective, with \f$P_{ij} = \delta_{i
     * \pi(i)}\f$, this represents the operation \f$A P^T\f$.
     *
     * @param permutation_indices  the array of indices containing the
     *                             permutation order `perm`.
     *
     * @return a pointer to the new column permuted object
     */
    virtual std::unique_ptr<LinOp> column_permute(
        const array<IndexType>* permutation_indices) const = 0;

    /**
     * Returns a LinOp representing the row permutation of the inverse permuted
     * object.
     * In the resulting LinOp, the row `perm[i]` contains the input row `i`.
     *
     * From the linear algebra perspective, with \f$P_{ij} = \delta_{i
     * \pi(i)}\f$, this represents the operation \f$P^{-1} A\f$.
     *
     * @param permutation_indices  the array of indices containing the
     *                             permutation order `perm`.
     *
     * @return a pointer to the new inverse permuted object
     */
    virtual std::unique_ptr<LinOp> inverse_row_permute(
        const array<IndexType>* permutation_indices) const = 0;

    /**
     * Returns a LinOp representing the row permutation of the inverse permuted
     * object.
     * In the resulting LinOp, the column `perm[i]` contains the input column
     * `i`.
     *
     * From the linear algebra perspective, with \f$P_{ij} = \delta_{i
     * \pi(i)}\f$, this represents the operation \f$A P^{-T}\f$.
     *
     * @param permutation_indices  the array of indices containing the
     *                             permutation order `perm`.
     *
     * @return a pointer to the new inverse permuted object
     */
    virtual std::unique_ptr<LinOp> inverse_column_permute(
        const array<IndexType>* permutation_indices) const = 0;
};


/**
 * A LinOp implementing this interface can read its data from a matrix_data
 * structure.
 *
 * @ingroup LinOp
 */
template <typename ValueType, typename IndexType>
class ReadableFromMatrixData {
public:
    using value_type = ValueType;
    using index_type = IndexType;

    virtual ~ReadableFromMatrixData() = default;

    /**
     * Reads a matrix from a matrix_data structure.
     *
     * @param data  the matrix_data structure
     */
    virtual void read(const matrix_data<ValueType, IndexType>& data) = 0;

    /**
     * Reads a matrix from a matrix_assembly_data structure.
     *
     * @param data  the matrix_assembly_data structure
     */
    void read(const matrix_assembly_data<ValueType, IndexType>& data)
    {
        this->read(data.get_ordered_data());
    }

    /**
     * Reads a matrix from a device_matrix_data structure.
     *
     * @param data  the device_matrix_data structure.
     */
    virtual void read(const device_matrix_data<ValueType, IndexType>& data)
    {
        this->read(data.copy_to_host());
    }

    /**
     * Reads a matrix from a device_matrix_data structure.
     * The structure may be emptied by this function.
     *
     * @param data  the device_matrix_data structure.
     */
    virtual void read(device_matrix_data<ValueType, IndexType>&& data)
    {
        this->read(data.copy_to_host());
        data.empty_out();
    }
};


/**
 * A LinOp implementing this interface can write its data to a matrix_data
 * structure.
 *
 * @ingroup LinOp
 */
template <typename ValueType, typename IndexType>
class WritableToMatrixData {
public:
    using value_type = ValueType;
    using index_type = IndexType;

    virtual ~WritableToMatrixData() = default;

    /**
     * Writes a matrix to a matrix_data structure.
     *
     * @param data  the matrix_data structure
     */
    virtual void write(matrix_data<ValueType, IndexType>& data) const = 0;

    /**
     * Writes a matrix to a device_matrix_data structure.
     *
     * The entries are written on the executor of the output data. The default
     * implementation goes through the host; formats that can produce the
     * entries on the executor should override this.
     *
     * @param data  the device_matrix_data structure
     */
    virtual void write(device_matrix_data<ValueType, IndexType>& data) const
    {
        matrix_data<ValueType, IndexType> host_data;
        this->write(host_data);
        data = device_matrix_data<ValueType, IndexType>::create_from_host(
            data.get_executor(), host_data);
    }
};


/**
 * A LinOp implementing this interface can be preconditioned.
 *
 * @ingroup precond
 * @ingroup LinOp
 */
class Preconditionable {
public:
    virtual ~Preconditionable() = default;

    /**
     * Returns the preconditioner operator used by the Preconditionable.
     *
     * @return the preconditioner operator used by the Preconditionable
     */
    virtual std::shared_ptr<const LinOp> get_preconditioner() const
    {
        return preconditioner_;
    }

    /**
     * Sets the preconditioner operator used by the Preconditionable.
     *
     * @param new_precond  the new preconditioner operator used by the
     *                     Preconditionable
     */
    virtual void set_preconditioner(std::shared_ptr<const LinOp> new_precond)
    {
        preconditioner_ = new_precond;
    }

private:
    std::shared_ptr<const LinOp> preconditioner_{};
};


/**
 * The diagonal of a LinOp can be extracted. It will be implemented by
 * DiagonalExtractable<ValueType>, so the class does not need to implement it.
 * extract_diagonal_linop returns a linop which extracts the elements whose col
 * and row index are the same and stores the result in a min(nrows, ncols) x 1
 * dense matrix.
 *
 * @ingroup LinOp
 */
class DiagonalLinOpExtractable {
public:
    virtual ~DiagonalLinOpExtractable() = default;

    /**
     * Extracts the diagonal entries of the matrix into a vector.
     *
     * @return linop  the linop of diagonal format
     */
    virtual std::unique_ptr<LinOp> extract_diagonal_linop() const = 0;
};


/**
 * The diagonal of a LinOp implementing this interface can be extracted.
 * extract_diagonal extracts the elements whose col and row index are the
 * same and stores the result in a min(nrows, ncols) x 1 dense matrix.
 *
 * @ingroup LinOp
 */
template <typename ValueType>
class DiagonalExtractable : public DiagonalLinOpExtractable {
public:
    using value_type = ValueType;

    virtual ~DiagonalExtractable() = default;

    std::unique_ptr<LinOp> extract_diagonal_linop() const override;

    /**
     * Extracts the diagonal entries of the matrix into a vector.
     *
     * @param diag  the vector into which the diagonal will be written
     */
    virtual std::unique_ptr<matrix::Diagonal<ValueType>> extract_diagonal()
        const = 0;
};


/**
 * The AbsoluteComputable is an interface that allows to get the component wise
 * absolute of a LinOp. Use EnableAbsoluteComputation<AbsoluteLinOp> to
 * implement this interface.
 */
class AbsoluteComputable {
public:
    virtual ~AbsoluteComputable() = default;

    /**
     * Gets the absolute LinOp
     *
     * @return a pointer to the new absolute LinOp
     */
    virtual std::unique_ptr<LinOp> compute_absolute_linop() const = 0;

    /**
     * Compute absolute inplace on each element.
     */
    virtual void compute_absolute_inplace() = 0;
};


/**
 * The EnableAbsoluteComputation mixin provides the default implementations of
 * `compute_absolute_linop` and the absolute interface. `compute_absolute` gets
 * a new AbsoluteLinOp. `compute_absolute_inplace` applies absolute
 * inplace, so it still keeps the value_type of the class.
 *
 * @tparam AbsoluteLinOp  the absolute LinOp which is being returned
 *                        [CRTP parameter]
 *
 * @ingroup LinOp
 */
template <typename AbsoluteLinOp>
class EnableAbsoluteComputation : public AbsoluteComputable {
public:
    using absolute_type = AbsoluteLinOp;

    virtual ~EnableAbsoluteComputation() = default;

    std::unique_ptr<LinOp> compute_absolute_linop() const override
    {
        return this->compute_absolute();
    }

    /**
     * Gets the AbsoluteLinOp
     *
     * @return a pointer to the new absolute object
     */
    virtual std::unique_ptr<absolute_type> compute_absolute() const = 0;
};


/**
 * Adds the operation M <- a I + b M for matrix M, identity
 * operator I and scalars a and b, where M is the calling object.
 */
class ScaledIdentityAddable {
public:
    virtual ~ScaledIdentityAddable() = default;

    /**
     * Scales this and adds another scalar times the identity to it.
     *
     * @param a  Scalar to multiply the identity operator before adding.
     * @param b  Scalar to multiply this before adding the scaled identity to
     *           it.
     */
    void add_scaled_identity(ptr_param<const AbstractMultiVector> a,
                             ptr_param<const AbstractMultiVector> b);

private:
    virtual void add_scaled_identity_impl(const AbstractMultiVector* a,
                                          const AbstractMultiVector* b) = 0;
};


/**
 * This is an alias for the EnableDefaultFactory mixin, which correctly sets the
 * template parameters to enable a subclass of LinOpFactory.
 *
 * @tparam ConcreteFactory  the concrete factory which is being implemented
 *                          [CRTP parameter]
 * @tparam ConcreteLinOp  the concrete LinOp type which this factory produces,
 *                        needs to have a constructor which takes a
 *                        const ConcreteFactory *, and a
 *                        LinOpGenerateComponents as parameters.
 * @tparam ParametersType  a subclass of enable_parameters_type template which
 *                         defines all of the parameters of the factory
 * @tparam PolymorphicBase  parent of ConcreteFactory in the polymorphic
 *                          hierarchy, has to be a subclass of LinOpFactory
 *
 * @ingroup LinOp
 */
template <typename ConcreteFactory, typename ConcreteLinOp,
          typename ParametersType, typename PolymorphicBase = LinOpFactory>
using EnableDefaultLinOpFactory =
    EnableDefaultFactory<ConcreteFactory, ConcreteLinOp, ParametersType,
                         PolymorphicBase>;


/**
 * EnableDefaultLinOpFactory with LinOpFactory::generate_reuse() support,
 * usually used through #GKO_ENABLE_LIN_OP_FACTORY_WITH_REUSE. ReuseDataType
 * has to be default-constructible and derived from LinOpFactory::ReuseData,
 * and ConcreteLinOp has to provide
 * - a constructor `(const ConcreteFactory*, LinOpGenerateComponents,
 *   ReuseDataType&)` keeping the guarantees of
 *   LinOpFactory::generate_reuse_impl();
 * - `static void check_reuse_consistent(const ConcreteFactory*,
 *   const LinOp*, const ReuseDataType&)`, accepting any input while the
 *   data is empty.
 *
 * ReuseDataType only has to be complete where the factory's member functions
 * are used. The other template parameters are the same as for
 * EnableDefaultLinOpFactory.
 *
 * @note This interface is experimental.
 *
 * @ingroup LinOp
 */
template <typename ConcreteFactory, typename ConcreteLinOp,
          typename ParametersType, typename ReuseDataType,
          typename PolymorphicBase = LinOpFactory>
class EnableDefaultReusableLinOpFactory
    : public EnableDefaultLinOpFactory<ConcreteFactory, ConcreteLinOp,
                                       ParametersType, PolymorphicBase> {
    using base_type =
        EnableDefaultLinOpFactory<ConcreteFactory, ConcreteLinOp,
                                  ParametersType, PolymorphicBase>;

public:
    /** LinOpFactory::generate_reuse(), returning the concrete LinOp type. */
    std::unique_ptr<ConcreteLinOp> generate_reuse(
        std::shared_ptr<const LinOp> input,
        LinOpFactory::ReuseData& reuse_data) const
    {
        return std::unique_ptr<ConcreteLinOp>(static_cast<ConcreteLinOp*>(
            this->LinOpFactory::generate_reuse(std::move(input), reuse_data)
                .release()));
    }

    /**
     * LinOpFactory::generate_reuse() with a workspace, returning the concrete
     * LinOp type.
     */
    std::unique_ptr<ConcreteLinOp> generate_reuse(
        std::shared_ptr<const LinOp> input, LinOpFactory::ReuseData& reuse_data,
        std::unique_ptr<gko::Workspace> ws) const
    {
        return std::unique_ptr<ConcreteLinOp>(static_cast<ConcreteLinOp*>(
            this->LinOpFactory::generate_reuse(std::move(input), reuse_data,
                                               std::move(ws))
                .release()));
    }

    std::unique_ptr<LinOpFactory::ReuseData> create_empty_reuse_data()
        const override
    {
        return std::make_unique<ReuseDataType>();
    }

    void check_reuse_consistent(
        const LinOp* input,
        const LinOpFactory::ReuseData& reuse_data) const override
    {
        ConcreteLinOp::check_reuse_consistent(
            static_cast<const ConcreteFactory*>(this), input,
            *as<ReuseDataType>(&reuse_data));
    }

protected:
    explicit EnableDefaultReusableLinOpFactory(
        std::shared_ptr<const Executor> exec,
        const ParametersType& parameters = {})
        : base_type(std::move(exec), parameters)
    {}

    std::unique_ptr<LinOp> generate_reuse_impl(
        LinOpGenerateComponents components,
        LinOpFactory::ReuseData& reuse_data) const override
    {
        return std::unique_ptr<LinOp>(new ConcreteLinOp(
            static_cast<const ConcreteFactory*>(this), std::move(components),
            *as<ReuseDataType>(&reuse_data)));
    }
};


/**
 * This macro will generate a default implementation of a LinOpFactory for the
 * LinOp subclass it is defined in.
 *
 * It is required to first call the macro #GKO_CREATE_FACTORY_PARAMETERS()
 * before this one in order to instantiate the parameters type first.
 *
 * The list of parameters for the factory should be defined in a code block
 * after the macro definition, and should contain a list of
 * GKO_FACTORY_PARAMETER_* declarations. The class should provide a constructor
 * with signature
 * _lin_op(const _factory_name *, LinOpGenerateComponents)
 * which the factory will use a callback to construct the object.
 *
 * A minimal example of a linear operator is the following:
 *
 * ```c++
 * struct MyLinOp : public LinOp {
 *     GKO_ENABLE_LIN_OP_FACTORY(MyLinOp, my_parameters, Factory) {
 *         // a factory parameter named "my_value", of type int and default
 *         // value of 5
 *         int GKO_FACTORY_PARAMETER_SCALAR(my_value, 5);
 *         // a factory parameter named `my_pair` of type `std::pair<int,int>`
 *         // and default value {5, 5}
 *         std::pair<int, int> GKO_FACTORY_PARAMETER_VECTOR(my_pair, 5, 5);
 *     };
 *     // constructor needed by LinOp
 *     explicit MyLinOp(std::shared_ptr<const Executor> exec) {
 *         : LinOp(exec) {}
 *     // constructor needed by the factory
 *     explicit MyLinOp(const Factory *factory,
 *                      LinOpGenerateComponents components)
 *         : LinOp(factory->get_executor(),
 *                 components.system_matrix->get_size()),
 *           // store factory's parameters locally
 *           my_parameters_{factory->get_parameters()},
 *     {
 *          int value = my_parameters_.my_value;
 *          // do something with value
 *     }
 * ```
 *
 * MyLinOp can then be created as follows:
 *
 * ```c++
 * auto exec = gko::ReferenceExecutor::create();
 * // create a factory with default `my_value` parameter
 * auto fact = MyLinOp::build().on(exec);
 * // create a operator using the factory:
 * auto my_op = fact->generate(gko::matrix::Identity::create(exec, 2));
 * std::cout << my_op->get_my_parameters().my_value;  // prints 5
 *
 * // create a factory with custom `my_value` parameter
 * auto fact = MyLinOp::build().with_my_value(0).on(exec);
 * // create a operator using the factory:
 * auto my_op = fact->generate(gko::matrix::Identity::create(exec, 2));
 * std::cout << my_op->get_my_parameters().my_value;  // prints 0
 * ```
 *
 * @note It is possible to combine both the #GKO_CREATE_FACTORY_PARAMETER_*()
 * macros with this one in a unique macro for class __templates__ (not with
 * regular classes). Splitting this into two distinct macros allows to use them
 * in all contexts. See <https://stackoverflow.com/q/50202718/9385966> for more
 * details.
 *
 * @param _lin_op  concrete operator for which the factory is to be created
 *                 [CRTP parameter]
 * @param _parameters_name  name of the parameters member in the class
 *                          (its type is `<_parameters_name>_type`, the
 *                          protected member's name is `<_parameters_name>_`,
 *                          and the public getter's name is
 *                          `get_<_parameters_name>()`)
 * @param _factory_name  name of the generated factory type
 *
 * @ingroup LinOp
 */
#define GKO_ENABLE_LIN_OP_FACTORY(_lin_op, _parameters_name, _factory_name)  \
public:                                                                      \
    const _parameters_name##_type& get_##_parameters_name() const            \
    {                                                                        \
        return _parameters_name##_;                                          \
    }                                                                        \
                                                                             \
    class _factory_name                                                      \
        : public ::gko::EnableDefaultLinOpFactory<_factory_name, _lin_op,    \
                                                  _parameters_name##_type> { \
        friend class ::gko::enable_parameters_type<_parameters_name##_type,  \
                                                   _factory_name>;           \
        explicit _factory_name(std::shared_ptr<const ::gko::Executor> exec)  \
            : ::gko::EnableDefaultLinOpFactory<_factory_name, _lin_op,       \
                                               _parameters_name##_type>(     \
                  std::move(exec))                                           \
        {}                                                                   \
        explicit _factory_name(std::shared_ptr<const ::gko::Executor> exec,  \
                               const _parameters_name##_type& parameters)    \
            : ::gko::EnableDefaultLinOpFactory<_factory_name, _lin_op,       \
                                               _parameters_name##_type>(     \
                  std::move(exec), parameters)                               \
        {}                                                                   \
    };                                                                       \
    friend ::gko::EnableDefaultLinOpFactory<_factory_name, _lin_op,          \
                                            _parameters_name##_type>;        \
                                                                             \
                                                                             \
private:                                                                     \
    _parameters_name##_type _parameters_name##_;                             \
                                                                             \
public:                                                                      \
    static_assert(true,                                                      \
                  "This assert is used to counter the false positive extra " \
                  "semi-colon warnings")


/**
 * Like #GKO_ENABLE_LIN_OP_FACTORY, but the factory also supports
 * LinOpFactory::generate_reuse(), with `_reuse_data_type` as its ReuseData.
 * The LinOp additionally provides what EnableDefaultReusableLinOpFactory
 * requires, which may be private. The reuse data type can be defined after
 * the macro, but has to be declared before it:
 *
 * ```c++
 * class MyLinOp : public LinOp {
 * public:
 *     GKO_CREATE_FACTORY_PARAMETERS(parameters, Factory) { ... };
 *     class reuse_data_type;
 *     GKO_ENABLE_LIN_OP_FACTORY_WITH_REUSE(MyLinOp, parameters, Factory,
 *                                          reuse_data_type);
 *     GKO_ENABLE_BUILD_METHOD(Factory);
 *
 *     class reuse_data_type : public LinOpFactory::ReuseData { ... };
 *
 * private:
 *     // used by generate() and generate_reuse()
 *     MyLinOp(const Factory*, LinOpGenerateComponents);
 *     MyLinOp(const Factory*, LinOpGenerateComponents, reuse_data_type&);
 *     static void check_reuse_consistent(const Factory*, const LinOp*,
 *                                        const reuse_data_type&);
 * };
 * ```
 *
 * @param _lin_op  concrete operator for which the factory is to be created
 * @param _parameters_name  name of the parameters member in the class
 * @param _factory_name  name of the generated factory type
 * @param _reuse_data_type  the ReuseData type of the factory
 *
 * @note This interface is experimental.
 *
 * @ingroup LinOp
 */
#define GKO_ENABLE_LIN_OP_FACTORY_WITH_REUSE(_lin_op, _parameters_name,        \
                                             _factory_name, _reuse_data_type)  \
public:                                                                        \
    const _parameters_name##_type& get_##_parameters_name() const              \
    {                                                                          \
        return _parameters_name##_;                                            \
    }                                                                          \
                                                                               \
    class _factory_name : public ::gko::EnableDefaultReusableLinOpFactory<     \
                              _factory_name, _lin_op, _parameters_name##_type, \
                              _reuse_data_type> {                              \
        friend class ::gko::enable_parameters_type<_parameters_name##_type,    \
                                                   _factory_name>;             \
        explicit _factory_name(std::shared_ptr<const ::gko::Executor> exec)    \
            : ::gko::EnableDefaultReusableLinOpFactory<                        \
                  _factory_name, _lin_op, _parameters_name##_type,             \
                  _reuse_data_type>(std::move(exec))                           \
        {}                                                                     \
        explicit _factory_name(std::shared_ptr<const ::gko::Executor> exec,    \
                               const _parameters_name##_type& parameters)      \
            : ::gko::EnableDefaultReusableLinOpFactory<                        \
                  _factory_name, _lin_op, _parameters_name##_type,             \
                  _reuse_data_type>(std::move(exec), parameters)               \
        {}                                                                     \
    };                                                                         \
    friend ::gko::EnableDefaultLinOpFactory<_factory_name, _lin_op,            \
                                            _parameters_name##_type>;          \
    friend ::gko::EnableDefaultReusableLinOpFactory<                           \
        _factory_name, _lin_op, _parameters_name##_type, _reuse_data_type>;    \
                                                                               \
                                                                               \
private:                                                                       \
    _parameters_name##_type _parameters_name##_;                               \
                                                                               \
public:                                                                        \
    static_assert(true,                                                        \
                  "This assert is used to counter the false positive extra "   \
                  "semi-colon warnings")


}  // namespace gko


#endif  // GKO_PUBLIC_CORE_BASE_LIN_OP_HPP_
