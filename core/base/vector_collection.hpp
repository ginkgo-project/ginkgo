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
#include "core/matrix/vector_collection.hpp"


namespace gko {


/**
 * A class representing a collection of vectors.
 *
 * The vectors are stored non-overlapping. The storage of each vector is
 * fully distinct from any other vector's storage. All vectors have the same
 * configuration, i.e. the same size, stride, precision, etc.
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
    void convert_to(VectorCollection* result) const override;

    /** Moves the vectors from this collection to the given collection. */
    void move_to(VectorCollection* result) override;

    /** Creates an empty collection. */
    static std::unique_ptr<VectorCollection> create(
        std::shared_ptr<const Executor> exec);

    /**
     * Creates a collection of vectors with the same configuration as the given
     * vector.
     *
     * @param blueprint The vector whose configuration is used for all vectors
     *                  in the collection.
     * @param collection_size The number of vectors in the collection.
     * @return A unique pointer to the created collection.
     */
    static std::unique_ptr<VectorCollection> create_with_config_of(
        ptr_param<const AbstractMultiVector> blueprint,
        size_type collection_size);

    /** Returns views of the stored vectors. */
    const std::vector<std::shared_ptr<AbstractMultiVector>>& get_vectors()
        const noexcept;

    /**
     * Creates a subcollection view of vectors from this collection.
     *
     * @param selection The contiguous span of vectors to include in the
     *                  subcollection.
     * @return A unique pointer to the created subcollection.
     */
    std::unique_ptr<VectorCollection> create_subcollection(span selection);

    /** Returns a view of the vector at the given index. */
    AbstractMultiVector* at(size_type index);

    /** @copydoc at(size_type) */
    const AbstractMultiVector* at(size_type index) const;

    /** Returns the number of vectors in the collection. */
    size_type get_size() const;

    /** Returns the size of each vector in the collection. */
    dim<2> get_element_size() const;

    /** Returns a device view of the collection. */
    device_view get_device_view();

    /** @copydoc get_device_view */
    const_device_view get_const_device_view() const;

private:
    VectorCollection(std::shared_ptr<const Executor> exec);

    VectorCollection(ptr_param<const AbstractMultiVector> blueprint,
                     size_type collection_size);

    size_type size_;
    dim<2> element_size_;
    dim<2> element_local_size_;
    std::vector<std::shared_ptr<AbstractMultiVector>> vectors_;
    std::vector<std::shared_ptr<AbstractMultiVector>> vector_views_;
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
