// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_CORE_DISTRIBUTED_HELPERS_HPP_
#define GKO_CORE_DISTRIBUTED_HELPERS_HPP_


#include <memory>

#include <ginkgo/config.hpp>
#include <ginkgo/core/base/dense_cache.hpp>
#include <ginkgo/core/base/exception_helpers.hpp>
#include <ginkgo/core/distributed/collective_communicator.hpp>
#include <ginkgo/core/distributed/matrix.hpp>
#include <ginkgo/core/distributed/vector.hpp>
#include <ginkgo/core/matrix/multivector.hpp>

#include "core/base/dispatch_helper.hpp"

#if GINKGO_BUILD_MPI
#include <ginkgo/core/base/mpi.hpp>

#include "core/mpi/mpi_op.hpp"
#endif


namespace gko {
namespace distributed {
namespace detail {
#if GINKGO_BUILD_MPI


template <typename ValueType>
matrix::MultiVector<ValueType>* get_local_mutable(Vector<ValueType>* mtx)
{
    return const_cast<matrix::MultiVector<ValueType>*>(mtx->get_local_vector());
}


template <typename ValueType>
const matrix::MultiVector<ValueType>* get_local(const Vector<ValueType>* mtx)
{
    return mtx->get_local_vector();
}


/**
 * Reduces the entries of `values` over all ranks of `comm` in place. If the
 * MPI implementation cannot access the memory of the executor of `values`, the
 * data is communicated through `host_buffer`.
 *
 * @param comm  the communicator
 * @param values  the values to reduce, stored contiguously (stride equal to
 *                the number of columns)
 * @param host_buffer  the host buffer used if necessary
 * @param op  the MPI reduction operation
 */
template <typename ValueType>
void all_reduce(const mpi::communicator& comm,
                matrix::MultiVector<ValueType>* values,
                const ::gko::detail::DenseCache<ValueType>& host_buffer,
                MPI_Op op)
{
    GKO_ASSERT(values->get_stride() == values->get_size()[1] ||
               values->get_size()[0] <= 1);
    auto exec = values->get_executor();
    const auto count =
        static_cast<int>(values->get_size()[0] * values->get_size()[1]);
    exec->synchronize();
    if (mpi::requires_host_buffer(exec, comm)) {
        host_buffer.init(exec->get_host(), values->get_size());
        host_buffer->copy_from(values);
        comm.all_reduce(exec->get_host(), host_buffer->get_values(), count, op);
        values->copy_from(host_buffer.get());
    } else {
        comm.all_reduce(exec, values->get_values(), count, op);
    }
}


/**
 * Sums the entries of `values` over all ranks of `comm` in place, see
 * all_reduce.
 */
template <typename ValueType>
void all_reduce_sum(const mpi::communicator& comm,
                    matrix::MultiVector<ValueType>* values,
                    const ::gko::detail::DenseCache<ValueType>& host_buffer)
{
    auto sum_op = mpi::sum<ValueType>();
    all_reduce(comm, values, host_buffer, sum_op.get_op());
}


/**
 * Returns the sum of `value` over all processes of `comm`.
 */
template <typename T>
T global_add(std::shared_ptr<const Executor> exec,
             const mpi::communicator& comm, const T& value)
{
    T result;
    comm.all_reduce(std::move(exec), &value, &result, 1, MPI_SUM);
    return result;
}


#endif


template <typename Arg>
bool is_distributed(Arg* linop)
{
#if GINKGO_BUILD_MPI
    return dynamic_cast<const DistributedBase*>(linop);
#else
    return false;
#endif
}


template <typename Arg, typename... Rest>
bool is_distributed(Arg* linop, Rest*... rest)
{
#if GINKGO_BUILD_MPI
    bool is_distributed_value = dynamic_cast<const DistributedBase*>(linop);
    GKO_ASSERT(is_distributed_value == is_distributed(rest...));
    return is_distributed_value;
#else
    return false;
#endif
}


#if GINKGO_BUILD_MPI


/**
 * Specialization of run for distributed matrices.
 */
template <typename T, typename F, typename... Args>
auto run_matrix(T* linop, F&& f, Args&&... args)
{
    using namespace gko::detail;
    return run<
        with_same_constness_t<Matrix<double, int32, int32>, T>,
        with_same_constness_t<Matrix<double, int32, int64>, T>,
        with_same_constness_t<Matrix<double, int64, int64>, T>,
        with_same_constness_t<Matrix<float, int32, int32>, T>,
        with_same_constness_t<Matrix<float, int32, int64>, T>,
        with_same_constness_t<Matrix<float, int64, int64>, T>,
#if GINKGO_ENABLE_HALF
        with_same_constness_t<Matrix<float16, int32, int32>, T>,
        with_same_constness_t<Matrix<float16, int32, int64>, T>,
        with_same_constness_t<Matrix<float16, int64, int64>, T>,
        with_same_constness_t<Matrix<std::complex<float16>, int32, int32>, T>,
        with_same_constness_t<Matrix<std::complex<float16>, int32, int64>, T>,
        with_same_constness_t<Matrix<std::complex<float16>, int64, int64>, T>,
#endif
#if GINKGO_ENABLE_BFLOAT16
        with_same_constness_t<Matrix<bfloat16, int32, int32>, T>,
        with_same_constness_t<Matrix<bfloat16, int32, int64>, T>,
        with_same_constness_t<Matrix<bfloat16, int64, int64>, T>,
        with_same_constness_t<Matrix<std::complex<bfloat16>, int32, int32>, T>,
        with_same_constness_t<Matrix<std::complex<bfloat16>, int32, int64>, T>,
        with_same_constness_t<Matrix<std::complex<bfloat16>, int64, int64>, T>,
#endif
        with_same_constness_t<Matrix<std::complex<double>, int32, int32>, T>,
        with_same_constness_t<Matrix<std::complex<double>, int32, int64>, T>,
        with_same_constness_t<Matrix<std::complex<double>, int64, int64>, T>,
        with_same_constness_t<Matrix<std::complex<float>, int32, int32>, T>,
        with_same_constness_t<Matrix<std::complex<float>, int32, int64>, T>,
        with_same_constness_t<Matrix<std::complex<float>, int64, int64>, T>>(
        linop, std::forward<F>(f), std::forward<Args>(args)...);
}


#endif


inline const LinOp* get_local(const LinOp* mtx)
{
#if GINKGO_BUILD_MPI
    if (is_distributed(mtx)) {
        return run_matrix(mtx, [](auto concrete) {
            return concrete->get_diag_matrix().get();
        });
    }
#endif
    {
        return mtx;
    }
}


#if GINKGO_BUILD_MPI


/**
 * Reusable buffers for exchange_with_neighbors, so that a loop which exchanges
 * in every iteration allocates only once.
 */
template <typename ValueType>
struct neighbor_exchange_buffers {
    explicit neighbor_exchange_buffers(std::shared_ptr<const Executor> exec)
        : recv{exec}, host_send{exec->get_host()}, host_recv{exec->get_host()}
    {}

    array<ValueType> recv;
    array<ValueType> host_send;
    array<ValueType> host_recv;
};


/**
 * Exchanges one value per halo index with the neighboring ranks.
 *
 * Distributed coarsening schemes use this to communicate a single value per
 * non-local index, such as the aggregate an index was assigned to (Pgm), or
 * the measure and the C/F status of a node (Pmis).
 *
 * The direction is fixed: the send buffer must match the communicator's send
 * size. To send halo contributions back to their owners, pass a communicator
 * obtained from CollectiveCommunicator::create_inverse(), which swaps the send
 * and receive roles.
 *
 * @param send_buffer  one value per send index of the collective communicator,
 *                     in its send index order
 * @param buffers      reusable buffers, shared across calls
 *
 * @return buffers.recv, one value per receive index in receive order
 */
template <typename ValueType>
const array<ValueType>& exchange_with_neighbors(
    std::shared_ptr<const Executor> exec, const mpi::communicator& comm,
    const mpi::CollectiveCommunicator* coll_comm,
    const array<ValueType>& send_buffer,
    neighbor_exchange_buffers<ValueType>& buffers)
{
    const auto total_send_size =
        static_cast<size_type>(coll_comm->get_send_size());
    const auto total_recv_size =
        static_cast<size_type>(coll_comm->get_recv_size());
    GKO_ASSERT_EQ(send_buffer.get_size(), total_send_size);
    buffers.recv.resize_and_reset(total_recv_size);

    // not every executor/MPI combination can send from device memory
    auto use_host_buffer = mpi::requires_host_buffer(exec, comm);
    if (use_host_buffer) {
        buffers.host_send.resize_and_reset(total_send_size);
        buffers.host_recv.resize_and_reset(total_recv_size);
        exec->get_host()->copy_from(exec, total_send_size,
                                    send_buffer.get_const_data(),
                                    buffers.host_send.get_data());
    }

    const auto send_ptr = use_host_buffer ? buffers.host_send.get_const_data()
                                          : send_buffer.get_const_data();
    auto recv_ptr = use_host_buffer ? buffers.host_recv.get_data()
                                    : buffers.recv.get_data();
    exec->synchronize();
    coll_comm
        ->i_all_to_all_v(use_host_buffer ? exec->get_host() : exec, send_ptr,
                         recv_ptr)
        .wait();
    if (use_host_buffer) {
        exec->copy_from(exec->get_host(), total_recv_size, recv_ptr,
                        buffers.recv.get_data());
    }
    return buffers.recv;
}


/**
 * Overload that allocates its own buffers.
 */
template <typename ValueType>
array<ValueType> exchange_with_neighbors(
    std::shared_ptr<const Executor> exec, const mpi::communicator& comm,
    const mpi::CollectiveCommunicator* coll_comm,
    const array<ValueType>& send_buffer)
{
    neighbor_exchange_buffers<ValueType> buffers{exec};
    exchange_with_neighbors(exec, comm, coll_comm, send_buffer, buffers);
    return std::move(buffers.recv);
}


#endif  // GINKGO_BUILD_MPI


}  // namespace detail
}  // namespace distributed
}  // namespace gko


#endif  // GKO_CORE_DISTRIBUTED_HELPERS_HPP_
