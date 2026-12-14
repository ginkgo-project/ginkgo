// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "ginkgo/core/distributed/neighborhood_communicator.hpp"

#include <algorithm>
#include <numeric>
#include <utility>

#include "core/base/allocator.hpp"
#include "core/distributed/inverse_envelope.hpp"


namespace gko {
namespace mpi {
namespace {


constexpr int envelope_tag = 4712;


}  // namespace


// Personalized census (Hoefler, Siebert, Lumsdaine, PPoPP 2010): a collective
// counts each rank's sources, then the sizes go point-to-point.
std::tuple<std::vector<comm_index_type>, std::vector<comm_index_type>>
communicate_inverse_envelope(std::shared_ptr<const Executor> exec,
                             communicator comm,
                             const std::vector<comm_index_type>& ids,
                             const std::vector<comm_index_type>& sizes)
{
    auto host_exec = exec->get_host();
    vector<comm_index_type> targets(host_exec);
    vector<comm_index_type> target_sizes(host_exec);
    for (size_type i = 0; i < ids.size(); ++i) {
        if (sizes[i] > 0) {
            targets.push_back(ids[i]);
            target_sizes.push_back(sizes[i]);
        }
    }
    vector<int> is_target(comm.size(), 0, host_exec);
    for (auto target : targets) {
        is_target[target] = 1;
    }
    // the collective also keeps messages of consecutive calls apart
    int num_sources = 0;
    GKO_ASSERT_NO_MPI_ERRORS(MPI_Reduce_scatter_block(
        is_target.data(), &num_sources, 1, MPI_INT, MPI_SUM, comm.get()));
    vector<MPI_Request> requests(targets.size(), {host_exec});
    for (size_type i = 0; i < targets.size(); ++i) {
        GKO_ASSERT_NO_MPI_ERRORS(MPI_Isend(&target_sizes[i], 1, MPI_INT,
                                           targets[i], envelope_tag, comm.get(),
                                           &requests[i]));
    }
    vector<std::pair<comm_index_type, comm_index_type>> sources(num_sources,
                                                                {host_exec});
    for (auto& source : sources) {
        MPI_Status status;
        GKO_ASSERT_NO_MPI_ERRORS(MPI_Recv(&source.second, 1, MPI_INT,
                                          MPI_ANY_SOURCE, envelope_tag,
                                          comm.get(), &status));
        source.first = status.MPI_SOURCE;
    }
    GKO_ASSERT_NO_MPI_ERRORS(MPI_Waitall(static_cast<int>(requests.size()),
                                         requests.data(), MPI_STATUSES_IGNORE));
    std::sort(sources.begin(), sources.end());
    std::vector<comm_index_type> inverse_ids;
    std::vector<comm_index_type> inverse_sizes;
    for (const auto& source : sources) {
        inverse_ids.push_back(source.first);
        inverse_sizes.push_back(source.second);
    }
    return std::make_tuple(std::move(inverse_ids), std::move(inverse_sizes));
}


/**
 * Creates a distributed graph communicator based on the input sources and
 * destinations.
 *
 * The graph is unweighted and has the same rank ordering as the input
 * communicator.
 */
communicator create_neighborhood_comm(
    communicator base, const std::vector<comm_index_type>& sources,
    const std::vector<comm_index_type>& destinations)
{
    auto in_degree = static_cast<comm_index_type>(sources.size());
    auto out_degree = static_cast<comm_index_type>(destinations.size());

    // adjacent constructor guarantees that querying sources/destinations
    // will result in the array having the same order as defined here
    MPI_Comm graph_comm;
    MPI_Info info;
    GKO_ASSERT_NO_MPI_ERRORS(MPI_Info_dup(MPI_INFO_ENV, &info));
    GKO_ASSERT_NO_MPI_ERRORS(MPI_Dist_graph_create_adjacent(
        base.get(), in_degree, sources.data(), MPI_UNWEIGHTED, out_degree,
        destinations.data(), MPI_UNWEIGHTED, info, false, &graph_comm));
    GKO_ASSERT_NO_MPI_ERRORS(MPI_Info_free(&info));

    return communicator::create_owning(graph_comm, base.force_host_buffer());
}


std::unique_ptr<CollectiveCommunicator>
NeighborhoodCommunicator::create_inverse() const
{
    auto base_comm = this->get_base_communicator();
    comm_index_type num_sources;
    comm_index_type num_destinations;
    comm_index_type weighted;
    GKO_ASSERT_NO_MPI_ERRORS(MPI_Dist_graph_neighbors_count(
        comm_.get(), &num_sources, &num_destinations, &weighted));

    std::vector<comm_index_type> sources(num_sources);
    std::vector<comm_index_type> destinations(num_destinations);
    GKO_ASSERT_NO_MPI_ERRORS(MPI_Dist_graph_neighbors(
        comm_.get(), num_sources, sources.data(), MPI_UNWEIGHTED,
        num_destinations, destinations.data(), MPI_UNWEIGHTED));

    auto inv = std::make_unique<NeighborhoodCommunicator>(base_comm);
    inv->comm_ = create_neighborhood_comm(base_comm, destinations, sources);
    inv->send_sizes_ = recv_sizes_;
    inv->send_offsets_ = recv_offsets_;
    inv->recv_sizes_ = send_sizes_;
    inv->recv_offsets_ = send_offsets_;
    return inv;
}


std::pair<std::unique_ptr<CollectiveCommunicator>, std::vector<comm_index_type>>
NeighborhoodCommunicator::resize(
    std::shared_ptr<const Executor> exec,
    const std::vector<comm_index_type>& send_factors) const
{
    GKO_THROW_IF_INVALID(send_factors.size() == this->get_send_size(),
                         "Invalid send_factors size");

    std::vector<comm_index_type> recv_factors(this->get_recv_size());

    this->i_all_to_all_v(exec->get_host(), send_factors.data(),
                         recv_factors.data())
        .wait();

    // Start from a copy so the new communicator keeps this one's neighbors;
    // only the sizes change below. Constructing from comm_ instead would build
    // an empty topology on top of the graph communicator -- that constructor
    // always does, and comm_ is not the base communicator either -- so the
    // resized communicator would exchange nothing.
    auto resized_comm = std::make_unique<NeighborhoodCommunicator>(*this);

    // in-degree and out-degree are independent, so the two loops cannot share
    // a bound
    for (size_type segment = 0; segment + 1 < send_offsets_.size(); ++segment) {
        resized_comm->send_sizes_[segment] =
            std::accumulate(send_factors.begin() + send_offsets_[segment],
                            send_factors.begin() + send_offsets_[segment + 1],
                            comm_index_type{0});
    }
    for (size_type segment = 0; segment + 1 < recv_offsets_.size(); ++segment) {
        resized_comm->recv_sizes_[segment] =
            std::accumulate(recv_factors.begin() + recv_offsets_[segment],
                            recv_factors.begin() + recv_offsets_[segment + 1],
                            comm_index_type{0});
    }
    std::inclusive_scan(resized_comm->send_sizes_.begin(),
                        resized_comm->send_sizes_.end(),
                        resized_comm->send_offsets_.begin() + 1, std::plus{},
                        comm_index_type{0});
    std::inclusive_scan(resized_comm->recv_sizes_.begin(),
                        resized_comm->recv_sizes_.end(),
                        resized_comm->recv_offsets_.begin() + 1, std::plus{},
                        comm_index_type{0});

    return {std::move(resized_comm), recv_factors};
}


comm_index_type NeighborhoodCommunicator::get_recv_size() const
{
    return recv_offsets_.back();
}


comm_index_type NeighborhoodCommunicator::get_send_size() const
{
    return send_offsets_.back();
}


NeighborhoodCommunicator::NeighborhoodCommunicator(communicator base)
    : CollectiveCommunicator(std::move(base)),
      comm_(MPI_COMM_NULL),
      send_offsets_(1),
      recv_offsets_(1)
{
    if (this->get_base_communicator().get() != MPI_COMM_NULL) {
        // ensure that comm_ always has the correct topology
        std::vector<comm_index_type> non_nullptr(1);
        non_nullptr.resize(0);
        comm_ = create_neighborhood_comm(this->get_base_communicator(),
                                         non_nullptr, non_nullptr);
    }
}


request NeighborhoodCommunicator::i_all_to_all_v_impl(
    std::shared_ptr<const Executor> exec, const void* send_buffer,
    MPI_Datatype send_type, void* recv_buffer, MPI_Datatype recv_type) const
{
#if GINKGO_HAVE_OPENMPI_PRE_4_1_X
    GKO_NOT_IMPLEMENTED;
#else
    auto guard = exec->get_scoped_device_id_guard();
    request req;
    GKO_ASSERT_NO_MPI_ERRORS(MPI_Ineighbor_alltoallv(
        send_buffer, send_sizes_.data(), send_offsets_.data(), send_type,
        recv_buffer, recv_sizes_.data(), recv_offsets_.data(), recv_type,
        comm_.get(), req.get()));
    return req;
#endif
}


std::unique_ptr<CollectiveCommunicator>
NeighborhoodCommunicator::create_with_same_type(communicator base,
                                                index_map_ptr imap) const
{
    return std::visit(
        [base](const auto* imap) {
            return std::unique_ptr<CollectiveCommunicator>(
                new NeighborhoodCommunicator(base, *imap));
        },
        imap);
}


NeighborhoodCommunicator::NeighborhoodCommunicator(
    NeighborhoodCommunicator&& other)
    : NeighborhoodCommunicator(other.get_base_communicator())
{
    *this = std::move(other);
}


NeighborhoodCommunicator& NeighborhoodCommunicator::operator=(
    NeighborhoodCommunicator&& other)
{
    if (this != &other) {
        comm_ = std::exchange(other.comm_, MPI_COMM_NULL);
        send_sizes_ =
            std::exchange(other.send_sizes_, std::vector<comm_index_type>{});
        send_offsets_ =
            std::exchange(other.send_offsets_, std::vector<comm_index_type>{0});
        recv_sizes_ =
            std::exchange(other.recv_sizes_, std::vector<comm_index_type>{});
        recv_offsets_ =
            std::exchange(other.recv_offsets_, std::vector<comm_index_type>{0});
    }
    return *this;
}


bool operator==(const NeighborhoodCommunicator& a,
                const NeighborhoodCommunicator& b)
{
    return (a.comm_.is_identical(b.comm_) || a.comm_.is_congruent(b.comm_)) &&
           a.send_sizes_ == b.send_sizes_ && a.recv_sizes_ == b.recv_sizes_ &&
           a.send_offsets_ == b.send_offsets_ &&
           a.recv_offsets_ == b.recv_offsets_;
}


bool operator!=(const NeighborhoodCommunicator& a,
                const NeighborhoodCommunicator& b)
{
    return !(a == b);
}


template <typename LocalIndexType, typename GlobalIndexType>
NeighborhoodCommunicator::NeighborhoodCommunicator(
    communicator base,
    const distributed::index_map<LocalIndexType, GlobalIndexType>& imap)
    : CollectiveCommunicator(base),
      comm_(MPI_COMM_NULL),
      recv_sizes_(imap.get_remote_target_ids().get_size()),
      recv_offsets_(recv_sizes_.size() + 1),
      send_offsets_(1)
{
    auto exec = imap.get_executor();
    if (!exec) {
        return;
    }
    auto host_exec = exec->get_host();

    auto recv_target_ids_arr =
        make_temporary_clone(host_exec, &imap.get_remote_target_ids());
    auto remote_idx_offsets_arr = make_temporary_clone(
        host_exec, &imap.get_remote_global_idxs().get_offsets());
    std::vector<comm_index_type> recv_target_ids(
        recv_target_ids_arr->get_size());
    std::copy_n(recv_target_ids_arr->get_const_data(),
                recv_target_ids_arr->get_size(), recv_target_ids.begin());
    for (size_type seg_id = 0;
         seg_id < imap.get_remote_global_idxs().get_segment_count(); ++seg_id) {
        recv_sizes_[seg_id] =
            remote_idx_offsets_arr->get_const_data()[seg_id + 1] -
            remote_idx_offsets_arr->get_const_data()[seg_id];
    }
    auto send_envelope =
        communicate_inverse_envelope(exec, base, recv_target_ids, recv_sizes_);
    const auto& send_target_ids = std::get<0>(send_envelope);
    send_sizes_ = std::move(std::get<1>(send_envelope));

    send_offsets_.resize(send_sizes_.size() + 1);
    std::partial_sum(send_sizes_.begin(), send_sizes_.end(),
                     send_offsets_.begin() + 1);
    std::partial_sum(recv_sizes_.begin(), recv_sizes_.end(),
                     recv_offsets_.begin() + 1);

    comm_ = create_neighborhood_comm(base, recv_target_ids, send_target_ids);
}


#define GKO_DECLARE_NEIGHBORHOOD_CONSTRUCTOR(LocalIndexType, GlobalIndexType) \
    NeighborhoodCommunicator::NeighborhoodCommunicator(                       \
        communicator base,                                                    \
        const distributed::index_map<LocalIndexType, GlobalIndexType>& imap)

GKO_INSTANTIATE_FOR_EACH_LOCAL_GLOBAL_INDEX_TYPE(
    GKO_DECLARE_NEIGHBORHOOD_CONSTRUCTOR);

#undef GKO_DECLARE_NEIGHBORHOOD_CONSTRUCTOR


}  // namespace mpi
}  // namespace gko
