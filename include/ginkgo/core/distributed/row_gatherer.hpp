// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_PUBLIC_CORE_DISTRIBUTED_ROW_GATHERER_HPP_
#define GKO_PUBLIC_CORE_DISTRIBUTED_ROW_GATHERER_HPP_


#include <ginkgo/config.hpp>


#if GINKGO_BUILD_MPI


#include <ginkgo/core/base/dense_cache.hpp>
#include <ginkgo/core/base/event.hpp>
#include <ginkgo/core/base/lin_op.hpp>
#include <ginkgo/core/base/mpi.hpp>
#include <ginkgo/core/distributed/base.hpp>
#include <ginkgo/core/distributed/collective_communicator.hpp>
#include <ginkgo/core/distributed/index_map.hpp>


namespace gko {
namespace distributed {


template <typename LocalIndexType>
class RowGatherer;

template <typename LocalIndexType>
class RowScatterer;


namespace detail {


// give access to test function on protected function
template <typename LocalIndexType>
std::shared_ptr<const gko::detail::Event> apply_prepare(
    const RowGatherer<LocalIndexType>* rg,
    ptr_param<const AbstractMultiVector> b);

// give access to test function on protected function
template <typename LocalIndexType>
std::shared_ptr<const gko::detail::Event> apply_prepare(
    const RowGatherer<LocalIndexType>* rg,
    ptr_param<const AbstractMultiVector> b,
    gko::detail::GenericDenseCache& workspace);

// give access to test function on protected function
template <typename LocalIndexType>
experimental::mpi::request apply_finalize(
    const RowGatherer<LocalIndexType>* rg,
    ptr_param<const AbstractMultiVector> b, ptr_param<AbstractMultiVector> x,
    std::shared_ptr<const gko::detail::Event>);

// give access to test function on protected function
template <typename LocalIndexType>
experimental::mpi::request apply_finalize(
    const RowGatherer<LocalIndexType>* rg,
    ptr_param<const AbstractMultiVector> b, ptr_param<AbstractMultiVector> x,
    std::shared_ptr<const gko::detail::Event>,
    gko::detail::GenericDenseCache& workspace);


}  // namespace detail


/**
 * The distributed::RowGatherer gathers the rows of distributed::Vector that
 * are located on other processes.
 *
 * This is the transpose of the RowScatterer operation:
 * - RowGatherer does:  y_local = R * x_distributed  (gather remote values)
 * - RowScatterer does: x_distributed += R^T * y_local (scatter and accumulate)
 *
 * Example usage:
 * ```c++
 * auto coll_comm = std::make_shared<mpi::neighborhood_communicator>(comm,
 *                                                                   imap);
 * auto rg = distributed::RowGatherer<int32>::create(exec, coll_comm, imap);
 *
 * auto b = distributed::Vector<double>::create(...);
 * auto x = distributed::Vector<double>::create(...);
 *
 * auto req = rg->apply_async(b, x);
 * // users can do some computation that doesn't modify b, or access x
 * req.wait();
 * // x now contains the gathered rows of b
 * ```
 *
 * @note The output vector for the apply_async functions *must* use an executor
 *       that is compatible with the MPI implementation. In particular, if the
 *       MPI implementation is not GPU aware, then the output vector *must* use
 *       a CPU executor. Otherwise, an exception will be thrown.
 *
 * @tparam LocalIndexType  the index type for the stored indices
 */
template <typename LocalIndexType = int32>
class RowGatherer final : public PolymorphicObject,
                          public EnableCloneable<RowGatherer<LocalIndexType>>,
                          public DistributedBase {
    friend class EnableCloneable<RowGatherer>;
    template <typename ValueT, typename LocalIndexT, typename GlobalIndexT>
    friend class Matrix;
    // for test purpose
    friend std::shared_ptr<const gko::detail::Event>
    detail::apply_prepare<LocalIndexType>(
        const RowGatherer* rg, ptr_param<const AbstractMultiVector> b);
    friend std::shared_ptr<const gko::detail::Event>
    detail::apply_prepare<LocalIndexType>(
        const RowGatherer* rg, ptr_param<const AbstractMultiVector> b,
        gko::detail::GenericDenseCache& workspace);
    friend experimental::mpi::request detail::apply_finalize<LocalIndexType>(
        const RowGatherer* rg, ptr_param<const AbstractMultiVector> b,
        ptr_param<AbstractMultiVector> x,
        std::shared_ptr<const gko::detail::Event>);
    friend experimental::mpi::request detail::apply_finalize<LocalIndexType>(
        const RowGatherer* rg, ptr_param<const AbstractMultiVector> b,
        ptr_param<AbstractMultiVector> x,
        std::shared_ptr<const gko::detail::Event>,
        gko::detail::GenericDenseCache& workspace);

public:
    /**
     * Asynchronous version of LinOp::apply.
     *
     * @warning Only one mpi::request can be active at any given time. Calling
     *          this function again without waiting on the previous mpi::request
     *          will lead to undefined behavior.
     *
     * @param b  the input distributed::Vector.
     * @param x  the output distributed::Vector with the rows gathered from b.
     *           Its executor has to be compatible with the MPI
     *           implementation, see the class documentation. It must have
     *           the same value type as b.
     *
     * @return  a mpi::request for this task. The task is guaranteed to
     *          be completed only after `.wait()` has been called on it.
     */
    [[nodiscard]] experimental::mpi::request apply_async(
        ptr_param<const AbstractMultiVector> b,
        ptr_param<AbstractMultiVector> x) const;

    /**
     * Asynchronous version of LinOp::apply.
     *
     * @warning Calling this multiple times with the same workspace and without
     *          waiting on each previous request will lead to incorrect
     *          data transfers.
     *
     * @param b  the input distributed::Vector.
     * @param x  the output distributed::Vector with the rows gathered from b.
     *           Its executor has to be compatible with the MPI
     *           implementation, see the class documentation. It must have
     *           the same value type as b.
     * @param workspace  a workspace to store temporary data for the operation.
     *                   This might not be modified before the request is
     *                   waited on.
     *
     * @return  a mpi::request for this task. The task is guaranteed to
     *          be completed only after `.wait()` has been called on it.
     */
    [[nodiscard]] experimental::mpi::request apply_async(
        ptr_param<const AbstractMultiVector> b,
        ptr_param<AbstractMultiVector> x,
        gko::detail::GenericDenseCache& workspace) const;

    /**
     * Returns the size of the row gatherer.
     */
    dim<2> get_size() const;

    /**
     * Get the used collective communicator.
     */
    std::shared_ptr<const experimental::mpi::CollectiveCommunicator>
    get_collective_communicator() const;

    /**
     * Read access to the (local) rows indices
     */
    const LocalIndexType* get_const_send_idxs() const;

    /**
     * Returns the number of (local) row indices.
     */
    size_type get_num_send_idxs() const;

    /**
     * Creates a distributed::RowGatherer from a given collective communicator
     * and index map.
     *
     * @TODO: using a segmented array instead of the imap would probably be
     *        more general
     *
     * @tparam GlobalIndexType  the global index type of the index map
     *
     * @param exec  the executor
     * @param coll_comm  the collective communicator
     * @param imap  the index map defining which rows to gather
     *
     * @note The coll_comm and imap have to be compatible. The coll_comm must
     *       send and recv exactly as many rows as the imap defines.
     * @note This is a collective operation, all participating processes have
     *       to execute this operation.
     *
     * @return  a shared_ptr to the created distributed::RowGatherer
     */
    template <typename GlobalIndexType = int64,
              typename = std::enable_if_t<sizeof(GlobalIndexType) >=
                                          sizeof(LocalIndexType)>>
    static std::unique_ptr<RowGatherer> create(
        std::shared_ptr<const Executor> exec,
        std::shared_ptr<const experimental::mpi::CollectiveCommunicator>
            coll_comm,
        const index_map<LocalIndexType, GlobalIndexType>& imap)
    {
        return std::unique_ptr<RowGatherer>(
            new RowGatherer(std::move(exec), std::move(coll_comm), imap));
    }

    /**
     * Creates a distributed::RowGatherer from an existing RowScatterer.
     *
     * The gatherer is the transpose of the scatterer: it inverts the
     * communication pattern and gathers the values from the positions into
     * which the scatterer accumulates.
     *
     * @param exec  the executor
     * @param scatterer  the RowScatterer to create the inverse from
     *
     * @return  a unique_ptr to the created distributed::RowGatherer
     */
    static std::unique_ptr<RowGatherer> create_from_scatterer(
        std::shared_ptr<const Executor> exec,
        ptr_param<const RowScatterer<LocalIndexType>> scatterer);

    /**
     * Create method for an empty RowGatherer.
     */
    static std::unique_ptr<RowGatherer> create(
        std::shared_ptr<const Executor> exec,
        experimental::mpi::communicator comm);

    /**
     * Create method for an empty RowGatherer with an template for the
     * collective communicator.
     *
     * This is mainly used for creating a new RowGatherer with the same runtime
     * type for the collective communicator, e.g.:
     * ```c++
     * auto rg = RowGatherer<>::create(
     *   exec, std::make_shared<mpi::NeighborhoodCommunicator>(comm));
     * ...
     * rg = RowGatherer<>::create(
     *   exec,
     *   rg->get_collective_communicator()->create_with_same_type(comm, &imap),
     *   imap);
     * ```
     */
    static std::unique_ptr<RowGatherer> create(
        std::shared_ptr<const Executor> exec,
        std::shared_ptr<const experimental::mpi::CollectiveCommunicator>
            coll_comm_template);

    RowGatherer(const RowGatherer& o);

    RowGatherer(RowGatherer&& o);

    RowGatherer& operator=(const RowGatherer& o);

    RowGatherer& operator=(RowGatherer&& o);

protected:
    std::shared_ptr<const gko::detail::Event> apply_prepare(
        ptr_param<const AbstractMultiVector> b) const;

    std::shared_ptr<const gko::detail::Event> apply_prepare(
        ptr_param<const AbstractMultiVector> b,
        gko::detail::GenericDenseCache& workspace) const;

    experimental::mpi::request apply_finalize(
        ptr_param<const AbstractMultiVector> b,
        ptr_param<AbstractMultiVector> x,
        std::shared_ptr<const gko::detail::Event>) const;

    experimental::mpi::request apply_finalize(
        ptr_param<const AbstractMultiVector> b,
        ptr_param<AbstractMultiVector> x,
        std::shared_ptr<const gko::detail::Event>,
        gko::detail::GenericDenseCache& workspace) const;

private:
    /**
     * @copydoc RowGatherer::create(std::shared_ptr<const
     *          Executor>, std::shared_ptr<const mpi::CollectiveCommunicator>,
     *          const index_map<LocalIndexType, GlobalIndexType>&)
     */
    template <typename GlobalIndexType>
    RowGatherer(std::shared_ptr<const Executor> exec,
                std::shared_ptr<const experimental::mpi::CollectiveCommunicator>
                    coll_comm,
                const index_map<LocalIndexType, GlobalIndexType>& imap);

    /**
     * @copydoc RowGatherer::create(std::shared_ptr<const
     *          Executor>, mpi::communicator)
     */
    RowGatherer(std::shared_ptr<const Executor> exec,
                experimental::mpi::communicator comm);

    /**
     * @copydoc RowGatherer::create(std::shared_ptr<const
     *          Executor>, std::shared_ptr<const mpi::CollectiveCommunicator>)
     */
    RowGatherer(std::shared_ptr<const Executor> exec,
                std::shared_ptr<const experimental::mpi::CollectiveCommunicator>
                    coll_comm_template);

    RowGatherer(std::shared_ptr<const Executor> exec,
                std::shared_ptr<const experimental::mpi::CollectiveCommunicator>
                    coll_comm,
                array<LocalIndexType> send_idxs, dim<2> size);

    dim<2> size_;
    std::shared_ptr<const experimental::mpi::CollectiveCommunicator> coll_comm_;
    array<LocalIndexType> send_idxs_;
    mutable gko::detail::GenericDenseCache send_cache_;
};


}  // namespace distributed
}  // namespace gko

#endif
#endif  // GKO_PUBLIC_CORE_DISTRIBUTED_ROW_GATHERER_HPP_
