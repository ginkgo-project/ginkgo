// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_PUBLIC_CORE_DISTRIBUTED_VECTOR_HPP_
#define GKO_PUBLIC_CORE_DISTRIBUTED_VECTOR_HPP_


#include <ginkgo/config.hpp>


#if GINKGO_BUILD_MPI


#include <ginkgo/core/base/dense_cache.hpp>
#include <ginkgo/core/base/mpi.hpp>
#include <ginkgo/core/base/temporary_conversion.hpp>
#include <ginkgo/core/distributed/base.hpp>
#include <ginkgo/core/matrix/multivector.hpp>


namespace gko {
namespace distributed {
namespace detail {


template <typename ValueType>
class VectorCache;


}  // namespace detail


template <typename LocalIndexType, typename GlobalIndexType>
class Partition;


/**
 * Vector is a format which explicitly stores (multiple) distributed column
 * vectors in a dense storage format.
 *
 * The (multi-)vector is distributed by row, which is described by a
 * Partition. The local vectors are stored using the matrix::MultiVector format.
 * The vector should be filled using the read_distributed method, e.g.
 * ```
 * auto part = Partition<...>::build_from_mapping(...);
 * auto vector = Vector<...>::create(exec, comm);
 * vector->read_distributed(matrix_data, part);
 * ```
 * Using this approach the size of the global vectors, as well as the size of
 * the local vectors, will be automatically inferred. It is possible to create a
 * vector with specified global and local sizes and fill the local vectors using
 * the accessor get_local_vector.
 *
 * @note Operations between two vectors (axpy, dot product, etc.) are only valid
 * if both vectors where created using the same partition.
 *
 * @tparam ValueType  The precision of vector elements.
 *
 * @ingroup distributed
 */
template <typename ValueType = double>
class Vector : public EnableMultiVector<Vector<ValueType>>,
               public ConvertibleTo<Vector<next_precision<ValueType>>>,
#if GINKGO_ENABLE_HALF || GINKGO_ENABLE_BFLOAT16
               public ConvertibleTo<Vector<next_precision<ValueType, 2>>>,
#endif
#if GINKGO_ENABLE_HALF && GINKGO_ENABLE_BFLOAT16
               public ConvertibleTo<Vector<next_precision<ValueType, 3>>>,
#endif
               public DistributedBase {
    friend class EnableMultiVector<Vector>;
    friend class Vector<to_complex<ValueType>>;
    friend class Vector<remove_complex<ValueType>>;
    friend class Vector<previous_precision<ValueType>>;
    friend class detail::VectorCache<ValueType>;
    GKO_ASSERT_SUPPORTED_VALUE_TYPE;

public:
    using ConvertibleTo<Vector>::convert_to;
    using ConvertibleTo<Vector>::move_to;
    using ConvertibleTo<Vector<next_precision<ValueType>>>::convert_to;
    using ConvertibleTo<Vector<next_precision<ValueType>>>::move_to;

    using value_type = typename EnableMultiVector<Vector>::value_type;
    using absolute_type = typename EnableMultiVector<Vector>::absolute_type;
    using real_type = typename EnableMultiVector<Vector>::real_type;
    using complex_type = typename EnableMultiVector<Vector>::complex_type;
    using norm_type = typename EnableMultiVector<Vector>::norm_type;
    using device_view = typename EnableMultiVector<Vector>::device_view;
    using const_device_view =
        typename EnableMultiVector<Vector>::const_device_view;
    using local_vector_type = gko::matrix::MultiVector<value_type>;

    void convert_to(Vector* result) const override;

    void move_to(Vector* result) override;

    /**
     * Reads a vector from the device_matrix_data structure and a global row
     * partition.
     *
     * The number of rows of the matrix data is ignored, only its number of
     * columns is relevant. Both the number of local and global rows are
     * inferred from the row partition.
     *
     * @note The matrix data can contain entries for rows other than those owned
     *        by the process. Entries for those rows are discarded.
     *
     * @param data  The device_matrix_data structure
     * @param partition  The global row partition
     */
    void read_distributed(const device_matrix_data<ValueType, int64>& data,
                          ptr_param<const Partition<int64, int64>> partition);

    void read_distributed(const device_matrix_data<ValueType, int64>& data,
                          ptr_param<const Partition<int32, int64>> partition);

    void read_distributed(const device_matrix_data<ValueType, int32>& data,
                          ptr_param<const Partition<int32, int32>> partition);

    /**
     * Reads a vector from the matrix_data structure and a global row
     * partition.
     *
     * See read_distributed().
     *
     * @note For efficiency it is advised to use the device_matrix_data
     * overload.
     */
    void read_distributed(const matrix_data<ValueType, int64>& data,
                          ptr_param<const Partition<int64, int64>> partition);

    void read_distributed(const matrix_data<ValueType, int64>& data,
                          ptr_param<const Partition<int32, int64>> partition);

    void read_distributed(const matrix_data<ValueType, int32>& data,
                          ptr_param<const Partition<int32, int32>> partition);

    void convert_to(Vector<next_precision<ValueType>>* result) const override;

    void move_to(Vector<next_precision<ValueType>>* result) override;

#if GINKGO_ENABLE_HALF || GINKGO_ENABLE_BFLOAT16
    friend class Vector<previous_precision<ValueType, 2>>;
    using ConvertibleTo<Vector<next_precision<ValueType, 2>>>::convert_to;
    using ConvertibleTo<Vector<next_precision<ValueType, 2>>>::move_to;

    void convert_to(
        Vector<next_precision<ValueType, 2>>* result) const override;

    void move_to(Vector<next_precision<ValueType, 2>>* result) override;
#endif

#if GINKGO_ENABLE_HALF && GINKGO_ENABLE_BFLOAT16
    friend class Vector<previous_precision<ValueType, 3>>;
    using ConvertibleTo<Vector<next_precision<ValueType, 3>>>::convert_to;
    using ConvertibleTo<Vector<next_precision<ValueType, 3>>>::move_to;

    void convert_to(
        Vector<next_precision<ValueType, 3>>* result) const override;

    void move_to(Vector<next_precision<ValueType, 3>>* result) override;
#endif

    /**
     * Computes the column-wise mean of this (multi-)vector using a global
     * reduction.
     *
     * @param result  a row MultiVector, used to store the mean
     *                (the number of columns in result must match the number
     *                of columns of this)
     */
    void compute_mean(ptr_param<AbstractMultiVector> result) const;

    /**
     * Computes the column-wise arithmetic mean of this (multi-)vector using a
     * global reduction.
     *
     * @param result  a row MultiVector, used to store the mean
     *                (the number of columns in result must match the number
     *                of columns of this)
     * @param tmp  the temporary storage to use for partial sums during the
     *             reduction computation. It may be resized and/or reset to the
     *             correct executor.
     */
    void compute_mean(ptr_param<AbstractMultiVector> result,
                      array<char>& tmp) const;

    /**
     * Returns a single element of the multi-vector.
     *
     * @param row  the local row of the requested element
     * @param col  the local column of the requested element
     *
     * @note  the method has to be called on the same Executor the multi-vector
     * is stored at (e.g. trying to call this method on a GPU multi-vector from
     *        the OMP results in a runtime error)
     */
    value_type& at_local(size_type row, size_type col) noexcept;

    /**
     * @copydoc Vector::at(size_type, size_type)
     */
    value_type at_local(size_type row, size_type col) const noexcept;

    /**
     * Returns a single element of the multi-vector.
     *
     * Useful for iterating across all elements of the multi-vector.
     * However, it is less efficient than the two-parameter variant of this
     * method.
     *
     * @param idx  a linear index of the requested element
     *             (ignoring the stride)
     *
     * @note  the method has to be called on the same Executor the matrix is
     *        stored at (e.g. trying to call this method on a GPU matrix from
     *        the OMP results in a runtime error)
     */
    value_type& at_local(size_type idx) noexcept;

    /**
     * @copydoc Vector::at(size_type)
     */
    value_type at_local(size_type idx) const noexcept;

    /**
     * Returns a pointer to the array of local values of the multi-vector.
     *
     * @return the pointer to the array of local values
     */
    value_type* get_local_values();

    /**
     * @copydoc get_local_values()
     *
     * @note This is the constant version of the function, which can be
     *       significantly more memory efficient than the non-constant version,
     *       so always prefer this version.
     */
    const value_type* get_const_local_values() const;

    /**
     * Direct (read) access to the underlying local local_vector_type vectors.
     *
     * @return a constant pointer to the underlying local_vector_type vectors
     */
    const local_vector_type* get_local_vector() const;

    size_type get_stride() const noexcept { return local_.get_stride(); }

    /**
     * Converts the vector to the target precision type.
     *
     * @note This overload will include a copy-back operation when the temporary
     *       conversion is destroyed, if OtherValueType != ValueType.
     *
     * @tparam OtherValueType The target precision type. If ValueType is real,
     *                         OtherValueType must be real. If ValueType is
     *                         complex, OtherValueType must be complex.
     *
     * @return Temporary conversion to the target precision type.
     */
    template <typename OtherValueType,
              typename = std::enable_if_t<is_complex<ValueType>() ==
                                          is_complex<OtherValueType>()>>
    [[nodiscard]] temporary_conversion<Vector<OtherValueType>> as_precision();

    /**
     * Converts the vector to the target precision type.
     *
     * @note This overload will include a copy-back operation when the temporary
     *       conversion is destroyed, if OtherValueType != ValueType.
     *
     * @tparam OtherValueType The target precision type. If ValueType is real,
     *                         OtherValueType must be real. If ValueType is
     *                         complex, OtherValueType must be complex.
     *
     * @return Temporary conversion to the target precision type.
     */
    template <typename OtherValueType,
              typename = std::enable_if_t<is_complex<ValueType>() ==
                                          is_complex<OtherValueType>()>>
    [[nodiscard]] temporary_conversion<const Vector<OtherValueType>>
    as_precision() const;

    /**
     * Creates an empty distributed vector with a specified size
     *
     * @param exec  Executor associated with vector
     * @param comm  Communicator associated with vector
     * @param global_size  Global size of the vector
     * @param local_size  Processor-local size of the vector
     * @param stride  Stride of the local vector.
     *
     * @return A smart pointer to the newly created vector.
     */
    static std::unique_ptr<Vector> create(std::shared_ptr<const Executor> exec,
                                          mpi::communicator comm,
                                          dim<2> global_size, dim<2> local_size,
                                          size_type stride);

    /**
     * Creates an empty distributed vector with a specified size
     *
     * @param exec  Executor associated with vector
     * @param comm  Communicator associated with vector
     * @param global_size  Global size of the vector
     * @param local_size  Processor-local size of the vector, uses local_size[1]
     *                    as the stride
     *
     * @return A smart pointer to the newly created vector.
     */
    static std::unique_ptr<Vector> create(std::shared_ptr<const Executor> exec,
                                          mpi::communicator comm,
                                          dim<2> global_size = {},
                                          dim<2> local_size = {});

    /**
     * Creates a distributed vector from local vectors with a specified size.
     *
     * @note  The data form the local_vector will be moved into the new
     *        distributed vector. You could either move in a std::unique_ptr
     *        directly, copy a local vector with gko::clone, or create a
     *        unique non-owning view of a given local vector with
     *        gko::make_dense_view.
     *
     * @param exec  Executor associated with this vector
     * @param comm  Communicator associated with this vector
     * @param global_size  The global size of the vector
     * @param local_vector  The underlying local vector, the data will be moved
     *                      into this
     *
     * @return A smart pointer to the newly created vector.
     */
    static std::unique_ptr<Vector> create(
        std::shared_ptr<const Executor> exec, mpi::communicator comm,
        dim<2> global_size, std::unique_ptr<local_vector_type> local_vector);

    /**
     * Creates a distributed vector from local vectors. The global size will
     * be deduced from the local sizes, which will incur a collective
     * communication.
     *
     * @note  The data form the local_vector will be moved into the new
     *        distributed vector. You could either move in a std::unique_ptr
     *        directly, copy a local vector with gko::clone, or create a
     *        unique non-owning view of a given local vector with
     *        gko::make_dense_view.
     *
     * @param exec  Executor associated with this vector
     * @param comm  Communicator associated with this vector
     * @param local_vector  The underlying local vector, the data will be moved
     *                      into this.
     *
     * @return A smart pointer to the newly created vector.
     */
    static std::unique_ptr<Vector> create(
        std::shared_ptr<const Executor> exec, mpi::communicator comm,
        std::unique_ptr<local_vector_type> local_vector);

    /**
     * Creates a constant (immutable) distributed Vector from a constant local
     * vector.
     *
     * @param exec  Executor associated with this vector
     * @param comm  Communicator associated with this vector
     * @param global_size  The global size of the vector
     * @param local_vector  The underlying local vector, of which a view is
     *                      created
     *
     * @return A smart pointer to the newly created vector.
     */
    static std::unique_ptr<const Vector> create_const(
        std::shared_ptr<const Executor> exec, mpi::communicator comm,
        dim<2> global_size,
        std::unique_ptr<const local_vector_type> local_vector);

    /**
     * Creates a constant (immutable) distributed Vector from a constant local
     * vector. The global size will be deduced from the local sizes, which will
     * incur a collective communication.
     *
     * @param exec  Executor associated with this vector
     * @param comm  Communicator associated with this vector
     * @param local_vector  The underlying local vector, of which a view is
     *                      created
     *
     * @return A smart pointer to the newly created vector.
     */
    static std::unique_ptr<const Vector> create_const(
        std::shared_ptr<const Executor> exec, mpi::communicator comm,
        std::unique_ptr<const local_vector_type> local_vector);

protected:
    Vector(std::shared_ptr<const Executor> exec, mpi::communicator comm,
           dim<2> global_size, dim<2> local_size, size_type stride);

    explicit Vector(std::shared_ptr<const Executor> exec,
                    mpi::communicator comm, dim<2> global_size = {},
                    dim<2> local_size = {});

    Vector(std::shared_ptr<const Executor> exec, mpi::communicator comm,
           dim<2> global_size, std::unique_ptr<local_vector_type> local_vector);

    Vector(std::shared_ptr<const Executor> exec, mpi::communicator comm,
           std::unique_ptr<local_vector_type> local_vector);

    void resize(dim<2> global_size, dim<2> local_size);

    template <typename LocalIndexType, typename GlobalIndexType>
    void read_distributed_impl(
        const device_matrix_data<ValueType, GlobalIndexType>& data,
        const Partition<LocalIndexType, GlobalIndexType>* partition);

    void compute_absolute_inplace_impl() override;

    [[nodiscard]] std::unique_ptr<Vector> create_with_same_config_impl()
        const override;

    [[nodiscard]] std::unique_ptr<Cloneable> create_default_impl()
        const override;

    [[nodiscard]] std::unique_ptr<Cloneable> create_default_impl(
        std::shared_ptr<const Executor> exec) const override;

    [[nodiscard]] std::unique_ptr<Vector> create_subview_impl(
        local_span rows, local_span columns) override;

    [[nodiscard]] std::unique_ptr<const Vector> create_subview_impl(
        local_span rows, local_span columns) const override;

    [[nodiscard]] std::unique_ptr<Vector> create_subview_impl(
        local_span rows, local_span columns, dim<2> global_size) override;

    [[nodiscard]] std::unique_ptr<const Vector> create_subview_impl(
        local_span rows, local_span columns, dim<2> global_size) const override;

    [[nodiscard]] std::unique_ptr<Vector> create_column_view_impl(
        span columns) override;

    [[nodiscard]] std::unique_ptr<const Vector> create_column_view_impl(
        span columns) const override;

    [[nodiscard]] std::unique_ptr<const real_type> create_real_view_impl()
        const override;

    [[nodiscard]] std::unique_ptr<real_type> create_real_view_impl() override;

    [[nodiscard]] std::unique_ptr<absolute_type> compute_absolute_impl()
        const override;

    void compute_absolute_impl(absolute_type* result) const override;

    [[nodiscard]] std::unique_ptr<complex_type> make_complex_impl()
        const override;

    [[nodiscard]] std::unique_ptr<real_type> get_real_impl() const override;

    [[nodiscard]] std::unique_ptr<real_type> get_imag_impl() const override;

    void make_complex_impl(complex_type* result) const override;

    void get_real_impl(real_type* result) const override;

    void get_imag_impl(real_type* result) const override;

    void fill_impl(value_type value) override;

    void scale_impl(scaling_param<value_type> alpha) override;

    void inv_scale_impl(scaling_param<value_type> alpha) override;

    void add_scaled_impl(scaling_param<value_type> alpha,
                         const Vector* b) override;

    void sub_scaled_impl(scaling_param<value_type> alpha,
                         const Vector* b) override;

    void compute_dot_impl(const Vector* b,
                          matrix::MultiVector<value_type>* result,
                          array<char>& tmp) const override;

    void compute_conj_dot_impl(const Vector* b,
                               matrix::MultiVector<value_type>* result,
                               array<char>& tmp) const override;

    void compute_norm2_impl(norm_type* result, array<char>& tmp) const override;

    void compute_squared_norm2_impl(norm_type* result,
                                    array<char>& tmp) const override;

    void compute_norm1_impl(norm_type* result, array<char>& tmp) const override;

    device_view get_local_device_view_impl() override;

    const_device_view get_const_local_device_view_impl() const override;

private:
    local_vector_type local_;
    ::gko::detail::DenseCache<ValueType> host_reduction_buffer_;
    ::gko::detail::DenseCache<remove_complex<ValueType>> host_norm_buffer_;
};


}  // namespace distributed


namespace detail {


/**
 * Specialization for distributed::Vector.
 *
 * This creates a distributed::Vector using both the executor and the
 * communicator of the source object.
 *
 * @tparam ValueType ValueType of the target distributed::Vector.
 */
template <typename ValueType>
struct conversion_target_helper<distributed::Vector<ValueType>> {
    template <typename SourceValueType,
              typename = std::enable_if_t<is_complex<ValueType>() ==
                                          is_complex<SourceValueType>()>>
    static std::unique_ptr<distributed::Vector<ValueType>> create_empty(
        const distributed::Vector<SourceValueType>* source)
    {
        return distributed::Vector<ValueType>::create(
            source->get_executor(), source->get_communicator());
    }
};


}  // namespace detail
}  // namespace gko


#endif  // GINKGO_BUILD_MPI


#endif  // GKO_PUBLIC_CORE_DISTRIBUTED_VECTOR_HPP_
