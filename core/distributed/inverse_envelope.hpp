// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_CORE_DISTRIBUTED_INVERSE_ENVELOPE_HPP_
#define GKO_CORE_DISTRIBUTED_INVERSE_ENVELOPE_HPP_


#include <memory>
#include <tuple>
#include <vector>

#include <ginkgo/config.hpp>
#include <ginkgo/core/base/executor.hpp>
#include <ginkgo/core/base/mpi.hpp>


#if GINKGO_BUILD_MPI


namespace gko {
namespace mpi {


/**
 * @brief Computes the inverse envelope (source ids, sizes) for a given
 *        one-directional communication pattern.
 *
 * @param exec  the executor, only its host executor is used
 * @param comm  communicator
 * @param ids  target ids of the one-directional operation, without duplicates
 * @param sizes  number of elements sent to each id
 *
 * @return the ids of the ranks that send to this rank, in ascending order,
 *         and the number of elements each of them sends. Ranks sending zero
 *         elements are left out.
 */
std::tuple<std::vector<comm_index_type>, std::vector<comm_index_type>>
communicate_inverse_envelope(std::shared_ptr<const Executor> exec,
                             communicator comm,
                             const std::vector<comm_index_type>& ids,
                             const std::vector<comm_index_type>& sizes);


}  // namespace mpi
}  // namespace gko


#endif  // GINKGO_BUILD_MPI
#endif  // GKO_CORE_DISTRIBUTED_INVERSE_ENVELOPE_HPP_
