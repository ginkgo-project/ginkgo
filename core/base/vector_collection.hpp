// SPDX-FileCopyrightText: 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <ginkgo/core/base/multivector.hpp>
#include <ginkgo/core/base/polymorphic_object.hpp>
#include <ginkgo/core/base/range.hpp>
#include <ginkgo/core/matrix/device_views.hpp>

#include "core/base/allocator.hpp"
#include "core/base/index_range.hpp"


namespace gko {


/**
 * A class representing a collection of vectors.
 *
 * The vectors are stored non-overlapping. The storage of each vector is
 * fully distinct from any other vector's storage.
 *
 * @tparam ValueType ValueType of the vectors in the collection.
 */
template <typename ValueType>
class VectorCollection : public PolymorphicObject,
                         public EnableCloneable<VectorCollection<ValueType>> {
    friend class EnableCloneable<VectorCollection>;

public:
    using device_view = matrix::view::vector_collection<ValueType>;
    using const_device_view = matrix::view::vector_collection<const ValueType>;

    using ConvertibleTo<VectorCollection>::convert_to;
    using ConvertibleTo<VectorCollection>::move_to;

    /** Copies the vectors from this collection to the given collection. */
    void convert_to(VectorCollection* result) const override
    {
        if (this == result) {
            return;
        }

        result->size_ = size_;
        result->element_size_ = element_size_;
        result->element_local_size_ = element_local_size_;
        result->vectors_.clear();

        vector<ValueType*> result_vectors_ptrs(
            result->get_executor()->get_master());

        for (auto& vec : vectors_) {
            result->vectors_.emplace_back(clone(result->get_executor(), vec));
            result_vectors_ptrs.push_back(
                result->vectors_.back()
                    ->template get_local_device_view<ValueType>()
                    .values);
        }

        result->vectors_ptrs_ = array<ValueType*>(result->get_executor(),
                                                  result_vectors_ptrs.begin(),
                                                  result_vectors_ptrs.end());
    }

    /** Moves the vectors from this collection to the given collection. */
    void move_to(VectorCollection* result) override
    {
        if (this == result) {
            return;
        }

        result->size_ = std::exchange(size_, 0);
        result->element_size_ = std::exchange(element_size_, dim<2>{});
        result->element_local_size_ =
            std::exchange(element_local_size_, dim<2>{});
        result->vectors_ = std::exchange(
            vectors_,
            vector<std::shared_ptr<AbstractMultiVector>>{this->get_executor()});
        result->vectors_ptrs_ = std::move(vectors_ptrs_);
    }

    /** Creates an empty collection. */
    static auto create(std::shared_ptr<const Executor> exec)
        -> std::unique_ptr<VectorCollection>
    {
        return std::unique_ptr<VectorCollection>(
            new VectorCollection(std::move(exec)));
    }

    /**
     * Creates a collection of vectors with the same configuration as the given
     * vector.
     *
     * @param blueprint The vector whose configuration is used for all vectors
     *                  in the collection.
     * @param collection_size The number of vectors in the collection.
     * @return A unique pointer to the created collection.
     */
    static auto create_with_config_of(
        ptr_param<const AbstractMultiVector> blueprint,
        size_type collection_size) -> std::unique_ptr<VectorCollection>
    {
        return std::unique_ptr<VectorCollection>(
            new VectorCollection(blueprint, collection_size));
    }

    /**
     * Creates a subcollection view of vectors from this collection.
     *
     * @param selection The contiguous span of vectors to include in the
     *                  subcollection.
     * @return A unique pointer to the created subcollection.
     */
    auto create_subcollection(span selection)
        -> std::unique_ptr<VectorCollection>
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
        subcollection->vectors_ = vector<std::shared_ptr<AbstractMultiVector>>(
            vectors_.begin() + static_cast<ptrdiff_t>(selection.begin),
            vectors_.begin() + static_cast<ptrdiff_t>(selection.end), exec);
        subcollection->vectors_ptrs_ =
            make_array_view(exec, selection.length(),
                            vectors_ptrs_.get_data() + selection.begin);
        return subcollection;
    }

    /** Returns the vector at the given index. */
    auto at(size_type index) -> AbstractMultiVector*
    {
        return vectors_.at(index).get();
    }

    /** @copydoc at(size_type) */
    auto at(size_type index) const -> const AbstractMultiVector*
    {
        return vectors_.at(index).get();
    }

    /** Returns the number of vectors in the collection. */
    auto get_size() const -> size_type { return size_; }

    /** Returns the size of each vector in the collection. */
    auto get_element_size() const -> dim<2> { return element_size_; }

    /** Returns a device view of the collection. */
    device_view get_device_view()
    {
        auto stride = size_ > 0
                          ? vectors_.front()
                                ->template get_local_device_view<ValueType>()
                                .stride
                          : 0;
        return {size_, element_local_size_, stride, vectors_ptrs_.get_data()};
    }

    /** @copydoc get_device_view */
    const_device_view get_const_device_view() const
    {
        auto stride = size_ > 0
                          ? vectors_.front()
                                ->template get_local_device_view<ValueType>()
                                .stride
                          : 0;
        return {size_, element_local_size_, stride,
                vectors_ptrs_.get_const_data()};
    }

    VectorCollection& operator=(const VectorCollection& other)
    {
        other.convert_to(this);
        return *this;
    }

    VectorCollection& operator=(VectorCollection&& other)
    {
        other.move_to(this);
        return *this;
    }

private:
    VectorCollection(std::shared_ptr<const Executor> exec)
        : PolymorphicObject(exec),
          size_(),
          element_size_(),
          element_local_size_(),
          vectors_(exec),
          vectors_ptrs_(exec)
    {}

    VectorCollection(ptr_param<const AbstractMultiVector> blueprint,
                     size_type collection_size)
        : PolymorphicObject(blueprint->get_executor()),
          size_{collection_size},
          element_size_{blueprint->get_size()},
          vectors_(this->get_executor()->get_master())
    {
        element_local_size_ =
            blueprint->template get_const_local_device_view<ValueType>().size;
        vector<ValueType*> vectors_ptrs_host(
            this->get_executor()->get_master());
        for (auto _ : irange(static_cast<int64_t>(collection_size))) {
            vectors_.emplace_back(
                AbstractMultiVector::create_with_config_of(blueprint));
            vectors_ptrs_host.push_back(
                vectors_.back()
                    ->template get_local_device_view<ValueType>()
                    .values);
        }
        vectors_ptrs_ =
            array<ValueType*>(this->get_executor(), vectors_ptrs_host.begin(),
                              vectors_ptrs_host.end());
    }

    size_type size_;
    dim<2> element_size_;
    dim<2> element_local_size_;
    vector<std::shared_ptr<AbstractMultiVector>> vectors_;
    array<ValueType*> vectors_ptrs_;
};


/**
 * Computes the column-wise 2-norms of all vectors in the collection.
 *
 * The result has to be of size `1 x (collection->get_size() *
 * collection->get_element_size()[1])`. The norm of column `j` of vector `l` is
 * stored at `result->at(0, l * collection->get_element_size()[1] + j)`.
 *
 * If the vectors are matrix::MultiVector or distributed::Vector, the norms are
 * computed with a single kernel over the whole collection (followed by a
 * single global reduction in the distributed case). Otherwise, the
 * compute_norm2 method of each vector is used.
 */
template <typename ValueType>
void compute_norm2(
    ptr_param<const VectorCollection<ValueType>> collection,
    ptr_param<matrix::MultiVector<remove_complex<ValueType>>> result);


}  // namespace gko
