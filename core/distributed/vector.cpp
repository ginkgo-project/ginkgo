// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "ginkgo/core/distributed/vector.hpp"

#include <ginkgo/core/distributed/partition.hpp>
#include <ginkgo/core/matrix/dense.hpp>

#include "core/distributed/helpers.hpp"
#include "core/distributed/vector_kernels.hpp"
#include "core/matrix/multivector_kernels.hpp"


namespace gko {
namespace distributed {
namespace vector {
namespace {


GKO_REGISTER_OPERATION(compute_squared_norm2,
                       multivector::compute_squared_norm2);
GKO_REGISTER_OPERATION(compute_sqrt, multivector::compute_sqrt);
GKO_REGISTER_OPERATION(outplace_absolute_dense,
                       multivector::outplace_absolute_dense);
GKO_REGISTER_OPERATION(build_local, distributed_vector::build_local);


}  // namespace
}  // namespace vector


dim<2> compute_global_size(std::shared_ptr<const Executor> exec,
                           mpi::communicator comm, dim<2> local_size)
{
    size_type num_global_rows = local_size[0];
    comm.all_reduce(std::move(exec), &num_global_rows, 1, MPI_SUM);
    return {num_global_rows, local_size[1]};
}

template <typename ValueType>
Vector<ValueType>::Vector(std::shared_ptr<const Executor> exec,
                          mpi::communicator comm, dim<2> global_size,
                          dim<2> local_size)
    : Vector(exec, comm, global_size, local_size, local_size[1])
{}


template <typename ValueType>
Vector<ValueType>::Vector(std::shared_ptr<const Executor> exec,
                          mpi::communicator comm, dim<2> global_size,
                          dim<2> local_size, size_type stride)
    : EnableMultiVector<Vector>{exec, global_size, local_size},
      DistributedBase{comm},
      local_{exec, local_size, stride}
{
    GKO_ASSERT_EQUAL_COLS(global_size, local_size);
}

template <typename ValueType>
Vector<ValueType>::Vector(std::shared_ptr<const Executor> exec,
                          mpi::communicator comm, dim<2> global_size,
                          std::unique_ptr<local_vector_type> local_vector)
    : EnableMultiVector<Vector>{exec, global_size, local_vector->get_size()},
      DistributedBase{comm},
      local_{exec}
{
    local_vector->move_to(&local_);
}


template <typename ValueType>
Vector<ValueType>::Vector(std::shared_ptr<const Executor> exec,
                          mpi::communicator comm,
                          std::unique_ptr<local_vector_type> local_vector)
    : EnableMultiVector<Vector>{exec,
                                compute_global_size(exec, comm,
                                                    local_vector->get_size()),
                                local_vector->get_size()},
      DistributedBase{comm},
      local_{exec}
{
    local_vector->move_to(&local_);
}

template <typename ValueType>
std::unique_ptr<Vector<ValueType>> Vector<ValueType>::create(
    std::shared_ptr<const Executor> exec, mpi::communicator comm,
    dim<2> global_size, dim<2> local_size, size_type stride)
{
    return std::unique_ptr<Vector>{
        new Vector{exec, comm, global_size, local_size, stride}};
}


template <typename ValueType>
std::unique_ptr<Vector<ValueType>> Vector<ValueType>::create(
    std::shared_ptr<const Executor> exec, mpi::communicator comm,
    dim<2> global_size, dim<2> local_size)
{
    return std::unique_ptr<Vector>{
        new Vector{exec, comm, global_size, local_size}};
}


template <typename ValueType>
std::unique_ptr<Vector<ValueType>> Vector<ValueType>::create(
    std::shared_ptr<const Executor> exec, mpi::communicator comm,
    dim<2> global_size, std::unique_ptr<local_vector_type> local_vector)
{
    return std::unique_ptr<Vector>{
        new Vector{exec, comm, global_size, std::move(local_vector)}};
}


template <typename ValueType>
std::unique_ptr<Vector<ValueType>> Vector<ValueType>::create(
    std::shared_ptr<const Executor> exec, mpi::communicator comm,
    std::unique_ptr<local_vector_type> local_vector)
{
    return std::unique_ptr<Vector>{
        new Vector{exec, comm, std::move(local_vector)}};
}


template <typename ValueType>
std::unique_ptr<const Vector<ValueType>> Vector<ValueType>::create_const(
    std::shared_ptr<const Executor> exec, mpi::communicator comm,
    dim<2> global_size, std::unique_ptr<const local_vector_type> local_vector)
{
    auto non_const_local_vector =
        const_cast<local_vector_type*>(local_vector.release());

    return std::unique_ptr<const Vector>(
        new Vector(std::move(exec), std::move(comm), global_size,
                   std::unique_ptr<local_vector_type>{non_const_local_vector}));
}


template <typename ValueType>
std::unique_ptr<const Vector<ValueType>> Vector<ValueType>::create_const(
    std::shared_ptr<const Executor> exec, mpi::communicator comm,
    std::unique_ptr<const local_vector_type> local_vector)
{
    auto global_size =
        compute_global_size(exec, comm, local_vector->get_size());
    return Vector::create_const(std::move(exec), std::move(comm), global_size,
                                std::move(local_vector));
}


template <typename ValueType>
template <typename LocalIndexType, typename GlobalIndexType>
void Vector<ValueType>::read_distributed_impl(
    const device_matrix_data<ValueType, GlobalIndexType>& data,
    const Partition<LocalIndexType, GlobalIndexType>* partition)
{
    auto exec = this->get_executor();
    auto global_cols = data.get_size()[1];
    this->resize(
        dim<2>(partition->get_size(), global_cols),
        dim<2>(partition->get_part_size(this->get_communicator().rank()),
               global_cols));

    auto rank = this->get_communicator().rank();
    local_.fill(zero<ValueType>());
    exec->run(vector::make_build_local(
        data, make_temporary_clone(exec, partition).get(), rank,
        local_.get_device_view()));
}


template <typename ValueType>
void Vector<ValueType>::compute_absolute_inplace_impl()
{
    local_.compute_absolute_inplace();
}


template <typename ValueType>
std::unique_ptr<Vector<ValueType>>
Vector<ValueType>::create_with_same_config_impl() const
{
    return Vector::create(
        this->get_executor(), this->get_communicator(), this->get_size(),
        this->get_local_vector()->get_size(), this->get_stride());
}


template <typename ValueType>
std::unique_ptr<Cloneable> Vector<ValueType>::create_default_impl() const
{
    return Vector::create(this->get_executor(), this->get_communicator());
}


template <typename ValueType>
std::unique_ptr<Cloneable> Vector<ValueType>::create_default_impl(
    std::shared_ptr<const Executor> exec) const
{
    return Vector::create(std::move(exec), this->get_communicator());
}


template <typename ValueType>
std::unique_ptr<Vector<ValueType>> Vector<ValueType>::create_subview_impl(
    local_span rows, local_span columns)
{
    auto exec = this->get_executor();
    auto comm = this->get_communicator();
    auto global_rows = rows.length();
    comm.all_reduce(exec, &global_rows, 1, MPI_SUM);
    return create_subview_impl(rows, columns, {global_rows, columns.length()});
}


template <typename ValueType>
std::unique_ptr<const Vector<ValueType>> Vector<ValueType>::create_subview_impl(
    local_span rows, local_span columns) const
{
    auto exec = this->get_executor();
    auto comm = this->get_communicator();
    auto global_rows = rows.length();
    comm.all_reduce(exec, &global_rows, 1, MPI_SUM);
    return create_subview_impl(rows, columns, {global_rows, columns.length()});
}


template <typename ValueType>
std::unique_ptr<Vector<ValueType>> Vector<ValueType>::create_subview_impl(
    local_span rows, local_span columns, dim<2> global_size)
{
    return create(this->get_executor(), this->get_communicator(), global_size,
                  local_.create_subview(rows, columns));
}


template <typename ValueType>
std::unique_ptr<const Vector<ValueType>> Vector<ValueType>::create_subview_impl(
    local_span rows, local_span columns, dim<2> global_size) const
{
    return create_const(this->get_executor(), this->get_communicator(),
                        global_size, local_.create_subview(rows, columns));
}


template <typename ValueType>
std::unique_ptr<Vector<ValueType>> Vector<ValueType>::create_column_view_impl(
    span columns)
{
    return create(this->get_executor(), this->get_communicator(),
                  dim<2>{this->get_size()[0], columns.length()},
                  local_.create_column_view(columns));
}


template <typename ValueType>
std::unique_ptr<const Vector<ValueType>>
Vector<ValueType>::create_column_view_impl(span columns) const
{
    return create_const(this->get_executor(), this->get_communicator(),
                        dim<2>{this->get_size()[0], columns.length()},
                        local_.create_column_view(columns));
}


template <typename ValueType>
std::unique_ptr<const typename Vector<ValueType>::real_type>
Vector<ValueType>::create_real_view_impl() const
{
    const auto num_global_rows = this->get_size()[0];
    const auto num_cols = is_complex<value_type>() ? 2 * this->get_size()[1]
                                                   : this->get_size()[1];

    return real_type::create_const(
        this->get_executor(), this->get_communicator(),
        dim<2>{num_global_rows, num_cols}, local_.create_real_view());
}


template <typename ValueType>
std::unique_ptr<typename Vector<ValueType>::real_type>
Vector<ValueType>::create_real_view_impl()
{
    const auto num_global_rows = this->get_size()[0];
    const auto num_cols = is_complex<value_type>() ? 2 * this->get_size()[1]
                                                   : this->get_size()[1];

    return real_type::create(this->get_executor(), this->get_communicator(),
                             dim<2>{num_global_rows, num_cols},
                             local_.create_real_view());
}


template <typename ValueType>
std::unique_ptr<typename Vector<ValueType>::absolute_type>
Vector<ValueType>::compute_absolute_impl() const
{
    auto exec = this->get_executor();

    auto result =
        absolute_type::create(exec, this->get_communicator(), this->get_size(),
                              this->get_local_vector()->get_size());

    exec->run(vector::make_outplace_absolute_dense(
        this->get_local_vector()->get_const_device_view(),
        result->local_.get_device_view()));

    return result;
}


template <typename ValueType>
void Vector<ValueType>::compute_absolute_impl(absolute_type* result) const
{
    local_.compute_absolute(&result->local_);
}


template <typename ValueType>
std::unique_ptr<typename Vector<ValueType>::complex_type>
Vector<ValueType>::make_complex_impl() const
{
    auto result = complex_type::create(
        this->get_executor(), this->get_communicator(), this->get_size(),
        this->get_local_vector()->get_size(),
        this->get_local_vector()->get_stride());
    this->make_complex(result);
    return result;
}


template <typename ValueType>
std::unique_ptr<typename Vector<ValueType>::real_type>
Vector<ValueType>::get_real_impl() const
{
    auto result = real_type::create(this->get_executor(),
                                    this->get_communicator(), this->get_size(),
                                    this->get_local_vector()->get_size(),
                                    this->get_local_vector()->get_stride());
    this->get_real(result);
    return result;
}


template <typename ValueType>
std::unique_ptr<typename Vector<ValueType>::real_type>
Vector<ValueType>::get_imag_impl() const
{
    auto result = real_type::create(this->get_executor(),
                                    this->get_communicator(), this->get_size(),
                                    this->get_local_vector()->get_size(),
                                    this->get_local_vector()->get_stride());
    this->get_imag(result);
    return result;
}


template <typename ValueType>
void Vector<ValueType>::make_complex_impl(complex_type* result) const
{
    this->get_local_vector()->make_complex(&result->local_);
}


template <typename ValueType>
void Vector<ValueType>::get_real_impl(real_type* result) const
{
    this->get_local_vector()->get_real(&result->local_);
}


template <typename ValueType>
void Vector<ValueType>::get_imag_impl(real_type* result) const
{
    this->get_local_vector()->get_imag(&result->local_);
}


template <typename ValueType>
void Vector<ValueType>::fill_impl(value_type value)
{
    local_.fill(value);
}


template <typename ValueType>
void Vector<ValueType>::scale_impl(scaling_param<value_type> alpha)
{
    std::visit([this](auto alpha_v) { local_.scale(alpha_v); }, alpha.variant);
}


template <typename ValueType>
void Vector<ValueType>::inv_scale_impl(scaling_param<value_type> alpha)
{
    std::visit([this](auto alpha_v) { local_.inv_scale(alpha_v); },
               alpha.variant);
}


template <typename ValueType>
void Vector<ValueType>::add_scaled_impl(scaling_param<value_type> alpha,
                                        const Vector<ValueType>* b)
{
    std::visit(
        [this, b](auto alpha_v) {
            local_.add_scaled(alpha_v, b->get_local_vector());
        },
        alpha.variant);
}


template <typename ValueType>
void Vector<ValueType>::sub_scaled_impl(scaling_param<value_type> alpha,
                                        const Vector<ValueType>* b)
{
    std::visit(
        [this, b](auto alpha_v) {
            local_.sub_scaled(alpha_v, b->get_local_vector());
        },
        alpha.variant);
}


template <typename ValueType>
void Vector<ValueType>::compute_dot_impl(
    const Vector<ValueType>* b, matrix::MultiVector<value_type>* result,
    array<char>& tmp) const
{
    auto exec = this->get_executor();
    const auto comm = this->get_communicator();
    this->get_local_vector()->compute_dot(b->get_local_vector(), result, tmp);
    detail::all_reduce_sum(comm, result, host_reduction_buffer_);
}


template <typename ValueType>
void Vector<ValueType>::compute_conj_dot_impl(
    const Vector<ValueType>* b, matrix::MultiVector<value_type>* result,
    array<char>& tmp) const
{
    auto exec = this->get_executor();
    const auto comm = this->get_communicator();
    this->get_local_vector()->compute_conj_dot(b->get_local_vector(), result,
                                               tmp);
    detail::all_reduce_sum(comm, result, host_reduction_buffer_);
}


template <typename ValueType>
void Vector<ValueType>::compute_norm2_impl(norm_type* result,
                                           array<char>& tmp) const
{
    auto exec = this->get_executor();
    const auto comm = this->get_communicator();
    this->compute_squared_norm2_impl(result, tmp);
    exec->run(vector::make_compute_sqrt(result->get_device_view()));
}


template <typename ValueType>
void Vector<ValueType>::compute_squared_norm2_impl(norm_type* result,
                                                   array<char>& tmp) const
{
    auto exec = this->get_executor();
    const auto comm = this->get_communicator();
    exec->run(vector::make_compute_squared_norm2(
        this->get_local_vector()->get_const_device_view(),
        result->get_device_view(), tmp));
    detail::all_reduce_sum(comm, result, host_norm_buffer_);
}


template <typename ValueType>
void Vector<ValueType>::compute_norm1_impl(norm_type* result,
                                           array<char>& tmp) const
{
    auto exec = this->get_executor();
    const auto comm = this->get_communicator();
    this->get_local_vector()->compute_norm1(result, tmp);
    detail::all_reduce_sum(comm, result, host_norm_buffer_);
}


template <typename ValueType>
typename Vector<ValueType>::device_view
Vector<ValueType>::get_local_device_view_impl()
{
    return local_.get_device_view();
}


template <typename ValueType>
typename Vector<ValueType>::const_device_view
Vector<ValueType>::get_const_local_device_view_impl() const
{
    return local_.get_const_device_view();
}


template <typename ValueType>
void Vector<ValueType>::read_distributed(
    const device_matrix_data<ValueType, int64>& data,
    ptr_param<const Partition<int64, int64>> partition)
{
    this->read_distributed_impl(data, partition.get());
}


template <typename ValueType>
void Vector<ValueType>::read_distributed(
    const device_matrix_data<ValueType, int64>& data,
    ptr_param<const Partition<int32, int64>> partition)
{
    this->read_distributed_impl(data, partition.get());
}


template <typename ValueType>
void Vector<ValueType>::read_distributed(
    const device_matrix_data<ValueType, int32>& data,
    ptr_param<const Partition<int32, int32>> partition)
{
    this->read_distributed_impl(data, partition.get());
}


template <typename ValueType>
void Vector<ValueType>::read_distributed(
    const matrix_data<ValueType, int64>& data,
    ptr_param<const Partition<int64, int64>> partition)
{
    this->read_distributed(
        device_matrix_data<value_type, int64>::create_from_host(
            this->get_executor(), data),
        partition);
}


template <typename ValueType>
void Vector<ValueType>::read_distributed(
    const matrix_data<ValueType, int64>& data,
    ptr_param<const Partition<int32, int64>> partition)
{
    this->read_distributed(
        device_matrix_data<value_type, int64>::create_from_host(
            this->get_executor(), data),
        partition);
}


template <typename ValueType>
void Vector<ValueType>::read_distributed(
    const matrix_data<ValueType, int32>& data,
    ptr_param<const Partition<int32, int32>> partition)
{
    this->read_distributed(
        device_matrix_data<value_type, int32>::create_from_host(
            this->get_executor(), data),
        partition);
}


template <typename ValueType>
void Vector<ValueType>::convert_to(
    Vector<next_precision<ValueType>>* result) const
{
    GKO_ASSERT(this->get_communicator().size() ==
               result->get_communicator().size());
    result->set_size(this->get_size(), this->get_local_size());
    this->get_local_vector()->convert_to(&result->local_);
}


template <typename ValueType>
void Vector<ValueType>::move_to(Vector<next_precision<ValueType>>* result)
{
    this->convert_to(result);
}


#if GINKGO_ENABLE_HALF || GINKGO_ENABLE_BFLOAT16
template <typename ValueType>
void Vector<ValueType>::convert_to(
    Vector<next_precision<ValueType, 2>>* result) const
{
    GKO_ASSERT(this->get_communicator().size() ==
               result->get_communicator().size());
    result->set_size(this->get_size(), this->get_local_size());
    this->get_local_vector()->convert_to(&result->local_);
}


template <typename ValueType>
void Vector<ValueType>::move_to(Vector<next_precision<ValueType, 2>>* result)
{
    this->convert_to(result);
}
#endif


#if GINKGO_ENABLE_HALF && GINKGO_ENABLE_BFLOAT16
template <typename ValueType>
void Vector<ValueType>::convert_to(
    Vector<next_precision<ValueType, 3>>* result) const
{
    GKO_ASSERT(this->get_communicator().size() ==
               result->get_communicator().size());
    result->set_size(this->get_size(), this->get_local_size());
    this->get_local_vector()->convert_to(&result->local_);
}


template <typename ValueType>
void Vector<ValueType>::move_to(Vector<next_precision<ValueType, 3>>* result)
{
    this->convert_to(result);
}
#endif


template <typename ValueType>
const typename Vector<ValueType>::local_vector_type*
Vector<ValueType>::get_local_vector() const
{
    return &local_;
}


template <typename ValueType>
template <typename OtherValueType, typename>
temporary_conversion<Vector<OtherValueType>> Vector<ValueType>::as_precision()
{
    // See the implementation of MultiVector::as_precision for details
    if constexpr (is_complex<ValueType>() == is_complex<OtherValueType>()) {
        return temporary_conversion<Vector<OtherValueType>>::create(this);
    } else {
        GKO_NOT_IMPLEMENTED;
    }
}

#define GKO_DECLARE_VECTOR_AS_PRECISION(ValueType, OtherValueType) \
    auto Vector<ValueType>::as_precision()                         \
        ->temporary_conversion<Vector<OtherValueType>>
#define GKO_DECLARE_VECTOR_AS_PRECISION_same(ValueType) \
    GKO_DECLARE_VECTOR_AS_PRECISION(ValueType, ValueType)
GKO_INSTANTIATE_FOR_EACH_VALUE_CONVERSION(GKO_DECLARE_VECTOR_AS_PRECISION);
GKO_INSTANTIATE_FOR_EACH_VALUE_TYPE(GKO_DECLARE_VECTOR_AS_PRECISION_same);


template <typename ValueType>
template <typename OtherValueType, typename>
temporary_conversion<const Vector<OtherValueType>>
Vector<ValueType>::as_precision() const
{
    // See the implementation of MultiVector::as_precision for details
    if constexpr (is_complex<ValueType>() == is_complex<OtherValueType>()) {
        return temporary_conversion<const Vector<OtherValueType>>::create(this);
    } else {
        GKO_NOT_IMPLEMENTED;
    }
}

#define GKO_DECLARE_VECTOR_CONST_AS_PRECISION(ValueType, OtherValueType) \
    auto Vector<ValueType>::as_precision()                               \
        const->temporary_conversion<const Vector<OtherValueType>>
#define GKO_DECLARE_VECTOR_CONST_AS_PRECISION_same(ValueType) \
    GKO_DECLARE_VECTOR_CONST_AS_PRECISION(ValueType, ValueType)
GKO_INSTANTIATE_FOR_EACH_VALUE_CONVERSION(
    GKO_DECLARE_VECTOR_CONST_AS_PRECISION);
GKO_INSTANTIATE_FOR_EACH_VALUE_TYPE(GKO_DECLARE_VECTOR_CONST_AS_PRECISION_same);


template <typename ValueType>
void Vector<ValueType>::compute_mean(
    ptr_param<AbstractMultiVector> result) const
{
    array<char> tmp{this->get_executor()};
    this->compute_mean(result, tmp);
}


template <typename ValueType>
void Vector<ValueType>::compute_mean(ptr_param<AbstractMultiVector> result,
                                     array<char>& tmp) const
{
    using MeanVector = local_vector_type;
    const auto global_size = this->get_size()[0];
    const auto local_size = this->get_local_vector()->get_size()[0];
    GKO_ASSERT_EQUAL_COLS(result, this);
    auto exec = this->get_executor();
    const auto comm = this->get_communicator();
    auto converted_result = as<MeanVector>(result->as_precision(this));
    auto dense_res = make_temporary_clone(exec, converted_result.get());
    this->get_local_vector()->compute_mean(dense_res.get(), tmp);

    // scale by its weight ie ratio of local to global size
    auto weight = initialize<matrix::MultiVector<remove_complex<ValueType>>>(
        {static_cast<remove_complex<ValueType>>(local_size) / global_size},
        this->get_executor());
    dense_res->scale(weight.get());

    detail::all_reduce_sum(comm, dense_res.get(), host_reduction_buffer_);
}

template <typename ValueType>
typename Vector<ValueType>::value_type& Vector<ValueType>::at_local(
    size_type row, size_type col) noexcept
{
    return local_.at(row, col);
}


template <typename ValueType>
typename Vector<ValueType>::value_type Vector<ValueType>::at_local(
    size_type row, size_type col) const noexcept
{
    return local_.at(row, col);
}


template <typename ValueType>
typename Vector<ValueType>::value_type& Vector<ValueType>::at_local(
    size_type idx) noexcept
{
    return local_.at(idx);
}

template <typename ValueType>
typename Vector<ValueType>::value_type Vector<ValueType>::at_local(
    size_type idx) const noexcept
{
    return local_.at(idx);
}


template <typename ValueType>
typename Vector<ValueType>::value_type* Vector<ValueType>::get_local_values()
{
    return local_.get_values();
}


template <typename ValueType>
const typename Vector<ValueType>::value_type*
Vector<ValueType>::get_const_local_values() const
{
    return local_.get_const_values();
}


template <typename ValueType>
void Vector<ValueType>::resize(dim<2> global_size, dim<2> local_size)
{
    this->set_size(global_size, local_size);
    local_.resize(local_size);
}


template <typename ValueType>
void Vector<ValueType>::convert_to(Vector* result) const
{
    if (this != result) {
        this->local_.convert_to(&result->local_);
        result->set_size(this->get_size(), this->get_local_size());
    }
}


template <typename ValueType>
void Vector<ValueType>::move_to(Vector* result)
{
    if (this != result) {
        this->local_.move_to(&result->local_);
        result->set_size(this->get_size(), this->get_local_size());
        this->set_size({}, {});
    }
}


#define GKO_DECLARE_DISTRIBUTED_VECTOR(ValueType) class Vector<ValueType>
GKO_INSTANTIATE_FOR_EACH_VALUE_TYPE(GKO_DECLARE_DISTRIBUTED_VECTOR);


}  // namespace distributed
}  // namespace gko
