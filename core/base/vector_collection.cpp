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
void VectorCollection<ValueType>::convert_to(VectorCollection* result) const
{
    if (this == result) {
        return;
    }

    result->size_ = size_;
    result->element_size_ = element_size_;
    result->element_local_size_ = element_local_size_;
    result->vectors_.clear();
    result->vector_views_.clear();

    vector<ValueType*> result_vectors_ptrs(result->get_executor()->get_host());

    for (auto& vec : vectors_) {
        result->vectors_.emplace_back(clone(result->get_executor(), vec));
        result->vector_views_.emplace_back(
            result->vectors_.back()->create_column_view(
                {0ul, element_size_[1]}));
        result_vectors_ptrs.push_back(
            result->vectors_.back()
                ->template get_local_device_view<ValueType>()
                .values);
    }

    result->vectors_ptrs_ =
        array<ValueType*>(result->get_executor(), result_vectors_ptrs.begin(),
                          result_vectors_ptrs.end());
}


template <typename ValueType>
void VectorCollection<ValueType>::move_to(VectorCollection* result)
{
    if (this == result) {
        return;
    }

    if (this->get_executor() != result->get_executor()) {
        this->convert_to(result);
    } else {
        result->vectors_ = std::move(vectors_);
        result->vector_views_ = std::move(vector_views_);
        result->vectors_ptrs_ = std::move(vectors_ptrs_);
    }

    result->size_ = std::exchange(size_, 0);
    result->element_size_ = std::exchange(element_size_, dim<2>{});
    result->element_local_size_ = std::exchange(element_local_size_, dim<2>{});
    this->vectors_ = std::vector<std::shared_ptr<AbstractMultiVector>>{};
    this->vector_views_ = std::vector<std::shared_ptr<AbstractMultiVector>>{};
    this->vectors_ptrs_ = array<ValueType*>{this->get_executor()};
}


template <typename ValueType>
std::unique_ptr<VectorCollection<ValueType>>
VectorCollection<ValueType>::create(std::shared_ptr<const Executor> exec)
{
    return std::unique_ptr<VectorCollection>(
        new VectorCollection(std::move(exec)));
}


template <typename ValueType>
std::unique_ptr<VectorCollection<ValueType>>
VectorCollection<ValueType>::create_with_config_of(
    ptr_param<const AbstractMultiVector> blueprint, size_type collection_size)
{
    return std::unique_ptr<VectorCollection>(
        new VectorCollection(blueprint, collection_size));
}


template <typename ValueType>
const std::vector<std::shared_ptr<AbstractMultiVector>>&
VectorCollection<ValueType>::get_vectors() const noexcept
{
    return vector_views_;
}


template <typename ValueType>
std::unique_ptr<VectorCollection<ValueType>>
VectorCollection<ValueType>::create_subcollection(span selection)
{
    if (!selection.is_valid() || selection.end > size_) {
        GKO_INVALID_STATE("Requested subcollection with invalid span");
    }
    auto exec = this->get_executor();
    auto subcollection =
        std::unique_ptr<VectorCollection>(new VectorCollection(exec));
    subcollection->size_ = selection.length();
    subcollection->element_size_ = element_size_;
    subcollection->element_local_size_ = element_local_size_;
    subcollection->vectors_ =
        std::vector(vectors_.begin() + static_cast<ptrdiff_t>(selection.begin),
                    vectors_.begin() + static_cast<ptrdiff_t>(selection.end));
    subcollection->vector_views_ = std::vector(
        vector_views_.begin() + static_cast<ptrdiff_t>(selection.begin),
        vector_views_.begin() + static_cast<ptrdiff_t>(selection.end));
    subcollection->vectors_ptrs_ = make_array_view(
        exec, selection.length(), vectors_ptrs_.get_data() + selection.begin);
    return subcollection;
}


template <typename ValueType>
AbstractMultiVector* VectorCollection<ValueType>::at(size_type index)
{
    return vector_views_.at(index).get();
}


template <typename ValueType>
const AbstractMultiVector* VectorCollection<ValueType>::at(
    size_type index) const
{
    return vector_views_.at(index).get();
}


template <typename ValueType>
size_type VectorCollection<ValueType>::get_size() const
{
    return size_;
}


template <typename ValueType>
dim<2> VectorCollection<ValueType>::get_element_size() const
{
    return element_size_;
}


template <typename ValueType>
typename VectorCollection<ValueType>::device_view
VectorCollection<ValueType>::get_device_view()
{
    auto stride = size_ > 0 ? vectors_.front()
                                  ->template get_local_device_view<ValueType>()
                                  .stride
                            : 0;
    return {size_, element_local_size_, stride, vectors_ptrs_.get_data()};
}


template <typename ValueType>
typename VectorCollection<ValueType>::const_device_view
VectorCollection<ValueType>::get_const_device_view() const
{
    auto stride = size_ > 0 ? vectors_.front()
                                  ->template get_local_device_view<ValueType>()
                                  .stride
                            : 0;
    return {size_, element_local_size_, stride, vectors_ptrs_.get_const_data()};
}


template <typename ValueType>
VectorCollection<ValueType>::VectorCollection(
    std::shared_ptr<const Executor> exec)
    : PolymorphicObject(exec),
      size_(),
      element_size_(),
      element_local_size_(),
      vectors_(),
      vector_views_(),
      vectors_ptrs_(exec)
{}


template <typename ValueType>
VectorCollection<ValueType>::VectorCollection(
    ptr_param<const AbstractMultiVector> blueprint, size_type collection_size)
    : PolymorphicObject(blueprint->get_executor()),
      size_{collection_size},
      element_size_{blueprint->get_size()},
      vectors_(),
      vector_views_()
{
    element_local_size_ =
        blueprint->template get_const_local_device_view<ValueType>().size;
    vector<ValueType*> vectors_ptrs_host(this->get_executor()->get_host());
    for (auto _ : irange(static_cast<int64_t>(collection_size))) {
        vectors_.emplace_back(
            AbstractMultiVector::create_with_config_of(blueprint));
        vector_views_.emplace_back(
            vectors_.back()->create_column_view({0ul, element_size_[1]}));
        vectors_ptrs_host.push_back(
            vectors_.back()
                ->template get_local_device_view<ValueType>()
                .values);
    }
    vectors_ptrs_ =
        array<ValueType*>(this->get_executor(), vectors_ptrs_host.begin(),
                          vectors_ptrs_host.end());
}


#define GKO_DECLARE_VECTOR_COLLECTION(ValueType) \
    class VectorCollection<ValueType>

GKO_INSTANTIATE_FOR_EACH_VALUE_TYPE(GKO_DECLARE_VECTOR_COLLECTION);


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
    const auto result_tmp = make_temporary_output_clone(exec, result);
    const auto first = collection->at(0);
    if (dynamic_cast<const matrix::MultiVector<ValueType>*>(first)) {
        array<char> tmp(exec);
        exec->run(vector_collection::make_compute_norm2(
            collection->get_const_device_view(), result_tmp->get_device_view(),
            tmp));
        return;
    }
#if GINKGO_BUILD_MPI
    if (auto dist_first =
            dynamic_cast<const distributed::Vector<ValueType>*>(first)) {
        array<char> tmp(exec);
        exec->run(vector_collection::make_compute_squared_norm2(
            collection->get_const_device_view(), result_tmp->get_device_view(),
            tmp));
        gko::detail::DenseCache<remove_complex<ValueType>> host_buffer;
        distributed::detail::all_reduce_sum(dist_first->get_communicator(),
                                            result_tmp.get(), host_buffer);
        exec->run(vector_collection::make_compute_sqrt(
            result_tmp->get_device_view()));
        return;
    }
#endif
    for (size_type i = 0; i < num_vectors; ++i) {
        auto result_view = result_tmp->create_column_view(
            span{i * num_cols, (i + 1) * num_cols});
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
