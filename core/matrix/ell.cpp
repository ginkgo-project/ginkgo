// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "ginkgo/core/matrix/ell.hpp"

#include <algorithm>
#include <type_traits>

#include <ginkgo/core/base/exception_helpers.hpp>
#include <ginkgo/core/base/executor.hpp>
#include <ginkgo/core/base/math.hpp>
#include <ginkgo/core/base/temporary_clone.hpp>
#include <ginkgo/core/base/utils.hpp>
#include <ginkgo/core/matrix/csr.hpp>
#include <ginkgo/core/matrix/dense.hpp>
#include <ginkgo/core/matrix/device_views.hpp>
#include <ginkgo/core/matrix/multivector.hpp>

#include "core/base/allocator.hpp"
#include "core/base/array_access.hpp"
#include "core/base/device_matrix_data_kernels.hpp"
#include "core/base/dispatch_helper.hpp"
#include "core/base/validation.hpp"
#include "core/components/absolute_array_kernels.hpp"
#include "core/components/fill_array_kernels.hpp"
#include "core/components/format_conversion_kernels.hpp"
#include "core/components/prefix_sum_kernels.hpp"
#include "core/matrix/ell_kernels.hpp"


namespace gko {
namespace matrix {
namespace ell {
namespace {


GKO_REGISTER_OPERATION(spmv, ell::spmv);
GKO_REGISTER_OPERATION(advanced_spmv, ell::advanced_spmv);
GKO_REGISTER_OPERATION(convert_idxs_to_ptrs, components::convert_idxs_to_ptrs);
GKO_REGISTER_OPERATION(compute_max_row_nnz, components::compute_max_row_nnz);
GKO_REGISTER_OPERATION(fill_in_matrix_data, ell::fill_in_matrix_data);
GKO_REGISTER_OPERATION(fill_in_dense, ell::fill_in_dense);
GKO_REGISTER_OPERATION(copy, ell::copy);
GKO_REGISTER_OPERATION(convert_to_csr, ell::convert_to_csr);
GKO_REGISTER_OPERATION(count_nonzeros_per_row, ell::count_nonzeros_per_row);
GKO_REGISTER_OPERATION(extract_diagonal, ell::extract_diagonal);
GKO_REGISTER_OPERATION(fill_array, components::fill_array);
GKO_REGISTER_OPERATION(prefix_sum_nonnegative,
                       components::prefix_sum_nonnegative);
GKO_REGISTER_OPERATION(inplace_absolute_array,
                       components::inplace_absolute_array);
GKO_REGISTER_OPERATION(outplace_absolute_array,
                       components::outplace_absolute_array);


}  // anonymous namespace
}  // namespace ell


template <typename IndexType>
validation::ValidationResult ell_has_unique_valid_idxs(
    const array<IndexType>& col_idxs, const dim<2>& size,
    const size_type num_stored_elements_per_row, const size_type stride)
{
    const auto host_col_idxs = col_idxs.copy_to_host();
    const auto num_rows = size[0];
    for (size_type row = 0; row < num_rows; ++row) {
        std::unordered_set<IndexType> unique_idxs;
        for (size_type j = 0; j < num_stored_elements_per_row; ++j) {
            const auto col = host_col_idxs[row + stride * j];
            if (col >= static_cast<IndexType>(size[1])) {
                return {false, "column index " + std::to_string(col) + " at " +
                                   std::to_string(j) + " in row " +
                                   std::to_string(row) + " with stride " +
                                   std::to_string(stride) +
                                   " exceeds the number of columns"};
            }
            if (col != invalid_index<IndexType>()) {
                if (!unique_idxs.insert(col).second) {
                    return {false, "duplicate column index " +
                                       std::to_string(col) + " at " +
                                       std::to_string(j) + " in row " +
                                       std::to_string(row) + " with stride " +
                                       std::to_string(stride)};
                }
            }
        }
    }
    return {true, ""};
}


template <typename ValueType, typename IndexType>
validation::ValidationResult ell_matrix_values_are_finite(
    const array<ValueType>& values, const array<IndexType>& col_idxs,
    const dim<2>& size, const size_type num_stored_elements_per_row,
    const size_type stride)
{
    const auto host_values = values.copy_to_host();
    const auto host_col_idxs = col_idxs.copy_to_host();

    for (size_type row = 0; row < size[0]; ++row) {
        for (size_type slot = 0; slot < num_stored_elements_per_row; ++slot) {
            const auto storage_idx = row + stride * slot;
            const auto col = host_col_idxs[storage_idx];
            const auto valid_col = col != invalid_index<IndexType>();
            if (valid_col && !is_finite(host_values[storage_idx])) {
                return {false, "index " + std::to_string(slot) + " in row " +
                                   std::to_string(row) + " with stride " +
                                   std::to_string(stride)};
            }
        }
    }
    return {true, ""};
}


template <typename ValueType, typename IndexType>
void Ell<ValueType, IndexType>::validate_data() const
{
    GKO_VALIDATE(
        ell_has_unique_valid_idxs(col_idxs_, this->get_size(),
                                  num_stored_elements_per_row_, stride_),
        "col_idxs must contain unique indices");
    GKO_VALIDATE(
        ell_matrix_values_are_finite(values_, col_idxs_, this->get_size(),
                                     num_stored_elements_per_row_, stride_),
        "matrix must contain only finite values");
}


template <typename ValueType, typename IndexType>
void Ell<ValueType, IndexType>::convert_to(Ell* result) const
{
    if (this != result) {
        const auto old_size = result->get_size();
        result->set_size(this->get_size());
        // NOTE: keep this consistent with resize(...)
        if (old_size != this->get_size() ||
            result->get_num_stored_elements_per_row() !=
                this->get_num_stored_elements_per_row()) {
            result->num_stored_elements_per_row_ =
                this->get_num_stored_elements_per_row();
            result->stride_ = this->get_size()[0];
            const auto alloc_size =
                result->stride_ * result->num_stored_elements_per_row_;
            result->values_.resize_and_reset(alloc_size);
            result->col_idxs_.resize_and_reset(alloc_size);
        }
        // we need to create a executor-local clone of the target data, that
        // will be copied back later. Need temporary_clone, not
        // temporary_output_clone to avoid overwriting padding
        auto exec = this->get_executor();
        auto exec_values_array = make_temporary_clone(exec, &result->values_);
        auto exec_cols_array = make_temporary_clone(exec, &result->col_idxs_);
        // create a (value, not pointer to avoid allocation overhead) view
        // matrix on the array to avoid special-casing cross-executor copies
        auto exec_result_view =
            Ell{exec,
                result->get_size(),
                make_array_view(exec, exec_values_array->get_size(),
                                exec_values_array->get_data()),
                make_array_view(exec, exec_cols_array->get_size(),
                                exec_cols_array->get_data()),
                result->get_num_stored_elements_per_row(),
                result->get_stride()};
        exec->run(ell::make_copy(this->get_const_device_view(),
                                 exec_result_view.get_device_view()));
    }
}


template <typename ValueType, typename IndexType>
void Ell<ValueType, IndexType>::move_to(Ell* result)
{
    if (this != result) {
        result->set_size(this->get_size());
        this->set_size({});
        result->values_ = std::move(this->values_);
        result->col_idxs_ = std::move(this->col_idxs_);
        result->num_stored_elements_per_row_ =
            std::exchange(this->num_stored_elements_per_row_, 0);
        result->stride_ = std::exchange(this->stride_, 0);
    }
}


template <typename ValueType, typename IndexType>
void Ell<ValueType, IndexType>::apply_impl(const AbstractMultiVector* b,
                                           AbstractMultiVector* x) const
{
    apply_mixed_precision_dispatch<ValueType>(
        [this](auto view_b, auto view_x, auto...) {
            this->get_executor()->run(
                ell::make_spmv(this->get_const_device_view(), view_b, view_x));
        },
        b, x);
}


template <typename ValueType, typename IndexType>
void Ell<ValueType, IndexType>::apply_impl(const AbstractMultiVector* alpha,
                                           const AbstractMultiVector* b,
                                           const AbstractMultiVector* beta,
                                           AbstractMultiVector* x) const
{
    apply_mixed_precision_dispatch<ValueType>(
        [this](auto dense_alpha, auto view_b, auto dense_beta, auto view_x,
               auto...) {
            this->get_executor()->run(ell::make_advanced_spmv(
                dense_alpha->get_const_device_view(),
                this->get_const_device_view(), view_b,
                dense_beta->get_const_device_view(), view_x));
        },
        alpha, b, beta, x);
}


template <typename ValueType, typename IndexType>
void Ell<ValueType, IndexType>::convert_to(
    Ell<next_precision<ValueType>, IndexType>* result) const
{
    result->values_ = this->values_;
    result->col_idxs_ = this->col_idxs_;
    result->num_stored_elements_per_row_ = this->num_stored_elements_per_row_;
    result->stride_ = this->stride_;
    result->set_size(this->get_size());
}


template <typename ValueType, typename IndexType>
void Ell<ValueType, IndexType>::move_to(
    Ell<next_precision<ValueType>, IndexType>* result)
{
    this->convert_to(result);
}


#if GINKGO_ENABLE_HALF || GINKGO_ENABLE_BFLOAT16
template <typename ValueType, typename IndexType>
void Ell<ValueType, IndexType>::convert_to(
    Ell<next_precision<ValueType, 2>, IndexType>* result) const
{
    result->values_ = this->values_;
    result->col_idxs_ = this->col_idxs_;
    result->num_stored_elements_per_row_ = this->num_stored_elements_per_row_;
    result->stride_ = this->stride_;
    result->set_size(this->get_size());
}


template <typename ValueType, typename IndexType>
void Ell<ValueType, IndexType>::move_to(
    Ell<next_precision<ValueType, 2>, IndexType>* result)
{
    this->convert_to(result);
}
#endif


#if GINKGO_ENABLE_HALF && GINKGO_ENABLE_BFLOAT16
template <typename ValueType, typename IndexType>
void Ell<ValueType, IndexType>::convert_to(
    Ell<next_precision<ValueType, 3>, IndexType>* result) const
{
    result->values_ = this->values_;
    result->col_idxs_ = this->col_idxs_;
    result->num_stored_elements_per_row_ = this->num_stored_elements_per_row_;
    result->stride_ = this->stride_;
    result->set_size(this->get_size());
}


template <typename ValueType, typename IndexType>
void Ell<ValueType, IndexType>::move_to(
    Ell<next_precision<ValueType, 3>, IndexType>* result)
{
    this->convert_to(result);
}
#endif


template <typename ValueType, typename IndexType>
void Ell<ValueType, IndexType>::convert_to(Dense<ValueType>* result) const
{
    auto exec = this->get_executor();
    auto tmp_result = make_temporary_output_clone(exec, result);
    tmp_result->resize(this->get_size());
    tmp_result->fill(zero<ValueType>());
    exec->run(ell::make_fill_in_dense(this->get_const_device_view(),
                                      tmp_result->get_device_view()));
}


template <typename ValueType, typename IndexType>
void Ell<ValueType, IndexType>::move_to(Dense<ValueType>* result)
{
    this->convert_to(result);
}


template <typename ValueType, typename IndexType>
template <typename RowPtrType>
void Ell<ValueType, IndexType>::convert_impl(
    Csr<ValueType, IndexType, RowPtrType>* result) const
{
    auto exec = this->get_executor();
    const auto num_rows = this->get_size()[0];
    {
        auto tmp = make_temporary_clone(exec, result);
        tmp->row_ptrs_.resize_and_reset(num_rows + 1);
        exec->run(ell::make_count_nonzeros_per_row(
            this->get_const_device_view(), tmp->row_ptrs_.get_data()));
        exec->run(ell::make_prefix_sum_nonnegative(tmp->row_ptrs_.get_data(),
                                                   num_rows + 1));
        const auto nnz =
            static_cast<size_type>(get_element(tmp->row_ptrs_, num_rows));
        tmp->col_idxs_.resize_and_reset(nnz);
        tmp->values_.resize_and_reset(nnz);
        tmp->set_size(this->get_size());
        exec->run(ell::make_convert_to_csr(this->get_const_device_view(),
                                           tmp->get_device_view()));
    }
    result->make_srow();
}


template <typename ValueType, typename IndexType>
void Ell<ValueType, IndexType>::convert_to(
    Csr<ValueType, IndexType>* result) const
{
    this->convert_impl(result);
}


template <typename ValueType, typename IndexType>
void Ell<ValueType, IndexType>::move_to(Csr<ValueType, IndexType>* result)
{
    this->convert_to(result);
}


template <typename ValueType, typename IndexType>
void Ell<ValueType, IndexType>::convert_to(
    Csr<ValueType, int32, int64>* result) const
{
    if constexpr (std::is_same_v<IndexType, int32>) {
        this->convert_impl(result);
    } else {
        auto tmp = Csr<ValueType, IndexType>::create(this->get_executor(),
                                                     result->get_strategy());
        this->convert_impl(tmp.get());
        tmp->convert_to(result);
    }
}


template <typename ValueType, typename IndexType>
void Ell<ValueType, IndexType>::move_to(Csr<ValueType, int32, int64>* result)
{
    this->convert_to(result);
}


template <typename ValueType, typename IndexType>
void Ell<ValueType, IndexType>::resize(dim<2> new_size, size_type max_row_nnz)
{
    if (this->get_size() != new_size ||
        this->get_num_stored_elements_per_row() != max_row_nnz) {
        this->stride_ = new_size[0];
        values_.resize_and_reset(this->stride_ * max_row_nnz);
        col_idxs_.resize_and_reset(this->stride_ * max_row_nnz);
        this->num_stored_elements_per_row_ = max_row_nnz;
        this->set_size(new_size);
    }
}


template <typename ValueType, typename IndexType>
void Ell<ValueType, IndexType>::read(const device_mat_data& data)
{
    auto exec = this->get_executor();
    array<int64> row_ptrs(exec, data.get_size()[0] + 1);
    auto local_data = make_temporary_clone(exec, &data);
    exec->run(ell::make_convert_idxs_to_ptrs(
        local_data->get_const_row_idxs(), local_data->get_num_stored_elements(),
        data.get_size()[0], row_ptrs.get_data()));
    size_type max_nnz{};
    exec->run(ell::make_compute_max_row_nnz(row_ptrs, max_nnz));
    this->resize(data.get_size(), max_nnz);
    exec->run(ell::make_fill_in_matrix_data(
        *local_data, row_ptrs.get_const_data(), this->get_device_view()));
}


template <typename ValueType, typename IndexType>
void Ell<ValueType, IndexType>::read(device_mat_data&& data)
{
    this->read(data);
    data.empty_out();
}


template <typename ValueType, typename IndexType>
void Ell<ValueType, IndexType>::read(const mat_data& data)
{
    this->read(device_mat_data::create_from_host(this->get_executor(), data));
}


template <typename ValueType, typename IndexType>
void Ell<ValueType, IndexType>::write(mat_data& data) const
{
    auto tmp = make_temporary_clone(this->get_executor()->get_host(), this);

    data = {tmp->get_size(), {}};

    for (size_type row = 0; row < tmp->get_size()[0]; ++row) {
        for (size_type i = 0; i < tmp->num_stored_elements_per_row_; ++i) {
            const auto val = tmp->val_at(row, i);
            const auto col = tmp->col_at(row, i);
            if (col != invalid_index<IndexType>()) {
                data.nonzeros.emplace_back(row, col, val);
            }
        }
    }
}


template <typename ValueType, typename IndexType>
std::unique_ptr<Diagonal<ValueType>>
Ell<ValueType, IndexType>::extract_diagonal() const
{
    auto exec = this->get_executor();

    const auto diag_size = std::min(this->get_size()[0], this->get_size()[1]);
    auto diag = Diagonal<ValueType>::create(exec, diag_size);
    exec->run(ell::make_fill_array(diag->get_values(), diag->get_size()[0],
                                   zero<ValueType>()));
    exec->run(
        ell::make_extract_diagonal(this->get_const_device_view(), diag.get()));
    return diag;
}


template <typename ValueType, typename IndexType>
void Ell<ValueType, IndexType>::compute_absolute_inplace()
{
    auto exec = this->get_executor();

    exec->run(ell::make_inplace_absolute_array(
        this->get_values(), this->get_num_stored_elements()));
}


template <typename ValueType, typename IndexType>
std::unique_ptr<typename Ell<ValueType, IndexType>::absolute_type>
Ell<ValueType, IndexType>::compute_absolute() const
{
    auto exec = this->get_executor();

    auto abs_ell = absolute_type::create(
        exec, this->get_size(), this->get_num_stored_elements_per_row(),
        this->get_stride());

    abs_ell->col_idxs_ = col_idxs_;
    exec->run(ell::make_outplace_absolute_array(this->get_const_values(),
                                                this->get_num_stored_elements(),
                                                abs_ell->get_values()));

    return abs_ell;
}


template <typename ValueType, typename IndexType>
auto Ell<ValueType, IndexType>::get_device_view() -> device_view
{
    return device_view{
        this->get_size(), this->get_num_stored_elements_per_row(),
        this->get_stride(), this->get_values(), this->get_col_idxs()};
}


template <typename ValueType, typename IndexType>
auto Ell<ValueType, IndexType>::get_const_device_view() const
    -> const_device_view
{
    return const_device_view{this->get_size(),
                             this->get_num_stored_elements_per_row(),
                             this->get_stride(), this->get_const_values(),
                             this->get_const_col_idxs()};
}


template <typename ValueType, typename IndexType>
std::unique_ptr<Ell<ValueType, IndexType>> Ell<ValueType, IndexType>::create(
    std::shared_ptr<const Executor> exec, const dim<2>& size,
    size_type num_stored_elements_per_row, size_type stride)
{
    return std::unique_ptr<Ell>{
        new Ell{exec, size, num_stored_elements_per_row, stride}};
}


template <typename ValueType, typename IndexType>
std::unique_ptr<Ell<ValueType, IndexType>> Ell<ValueType, IndexType>::create(
    std::shared_ptr<const Executor> exec, const dim<2>& size,
    array<value_type> values, array<index_type> col_idxs,
    size_type num_stored_elements_per_row, size_type stride)
{
    return std::unique_ptr<Ell>{new Ell{exec, size, std::move(values),
                                        std::move(col_idxs),
                                        num_stored_elements_per_row, stride}};
}


template <typename ValueType, typename IndexType>
std::unique_ptr<const Ell<ValueType, IndexType>>
Ell<ValueType, IndexType>::create_const(
    std::shared_ptr<const Executor> exec, const dim<2>& size,
    gko::detail::const_array_view<ValueType>&& values,
    gko::detail::const_array_view<IndexType>&& col_idxs,
    size_type num_stored_elements_per_row, size_type stride)
{
    // cast const-ness away, but return a const object afterwards,
    // so we can ensure that no modifications take place.
    return std::unique_ptr<const Ell>{
        new Ell{exec, size, gko::detail::array_const_cast(std::move(values)),
                gko::detail::array_const_cast(std::move(col_idxs)),
                num_stored_elements_per_row, stride}};
}


template <typename ValueType, typename IndexType>
Ell<ValueType, IndexType>::Ell(std::shared_ptr<const Executor> exec,
                               const dim<2>& size,
                               size_type num_stored_elements_per_row,
                               size_type stride)
    : LinOp(exec, size),
      num_stored_elements_per_row_(num_stored_elements_per_row),
      stride_(stride == 0 ? size[0] : stride),
      values_(exec, stride_ * num_stored_elements_per_row),
      col_idxs_(exec, stride_ * num_stored_elements_per_row)
{}


template <typename ValueType, typename IndexType>
Ell<ValueType, IndexType>::Ell(std::shared_ptr<const Executor> exec,
                               const dim<2>& size, array<value_type> values,
                               array<index_type> col_idxs,
                               size_type num_stored_elements_per_row,
                               size_type stride)
    : LinOp(exec, size),
      num_stored_elements_per_row_{num_stored_elements_per_row},
      stride_{stride},
      values_{exec, std::move(values)},
      col_idxs_{exec, std::move(col_idxs)}
{
    GKO_ASSERT_EQ(num_stored_elements_per_row_ * stride_, values_.get_size());
    GKO_ASSERT_EQ(num_stored_elements_per_row_ * stride_, col_idxs_.get_size());
}


#define GKO_DECLARE_ELL_MATRIX(ValueType, IndexType) \
    class Ell<ValueType, IndexType>
GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(GKO_DECLARE_ELL_MATRIX);


}  // namespace matrix
}  // namespace gko
