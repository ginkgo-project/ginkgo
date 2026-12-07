// SPDX-FileCopyrightText: 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "core/base/vector_collection.hpp"

#include <ginkgo/core/base/dense_cache.hpp>
#include <ginkgo/core/base/exception_helpers.hpp>
#include <ginkgo/core/distributed/vector.hpp>
#include <ginkgo/core/matrix/multivector.hpp>

#include "core/base/vector_collection_kernels.hpp"
#include "core/distributed/helpers.hpp"
#include "core/matrix/multivector_kernels.hpp"


namespace gko {
namespace vector_collection {
namespace {


GKO_REGISTER_OPERATION(compute_norm2, vector_collection::compute_norm2);
GKO_REGISTER_OPERATION(compute_squared_norm2,
                       vector_collection::compute_squared_norm2);
GKO_REGISTER_OPERATION(compute_sqrt, multivector::compute_sqrt);


}  // anonymous namespace
}  // namespace vector_collection


template <typename ValueType>
void compute_norm2(
    ptr_param<const VectorCollection<ValueType>> collection,
    ptr_param<matrix::MultiVector<remove_complex<ValueType>>> result)
{
    const auto num_vectors = collection->get_size();
    const auto num_cols = collection->get_element_size()[1];
    GKO_ASSERT_EQUAL_DIMENSIONS(result.get(),
                                dim<2>(1, num_vectors * num_cols));
    if (num_vectors == 0) {
        return;
    }
    auto exec = collection->get_executor();
    const auto first = collection->at(0);
    if (dynamic_cast<const matrix::MultiVector<ValueType>*>(first)) {
        array<char> tmp(exec);
        exec->run(vector_collection::make_compute_norm2(
            collection->get_const_device_view(), result->get_device_view(),
            tmp));
        return;
    }
#if GINKGO_BUILD_MPI
    if (auto dist_first =
            dynamic_cast<const distributed::Vector<ValueType>*>(first)) {
        array<char> tmp(exec);
        exec->run(vector_collection::make_compute_squared_norm2(
            collection->get_const_device_view(), result->get_device_view(),
            tmp));
        gko::detail::DenseCache<remove_complex<ValueType>> host_buffer;
        distributed::detail::all_reduce_sum(dist_first->get_communicator(),
                                            result.get(), host_buffer);
        exec->run(
            vector_collection::make_compute_sqrt(result->get_device_view()));
        return;
    }
#endif
    for (size_type i = 0; i < num_vectors; ++i) {
        auto result_view =
            result->create_column_view(span{i * num_cols, (i + 1) * num_cols});
        collection->at(i)->compute_norm2(result_view);
    }
}

#define GKO_DECLARE_VECTOR_COLLECTION_COMPUTE_NORM2(ValueType)   \
    void compute_norm2(                                          \
        ptr_param<const VectorCollection<ValueType>> collection, \
        ptr_param<matrix::MultiVector<remove_complex<ValueType>>> result)

GKO_INSTANTIATE_FOR_EACH_VALUE_TYPE(
    GKO_DECLARE_VECTOR_COLLECTION_COMPUTE_NORM2);


}  // namespace gko
