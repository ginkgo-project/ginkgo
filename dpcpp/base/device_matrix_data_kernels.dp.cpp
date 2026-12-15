// SPDX-FileCopyrightText: 2017 - 2025 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include <ginkgo/config.hpp>

#if GKO_SYCL_ACPP
#include <algorithm>
#include <numeric>
#include <vector>
#else
#include <oneapi/dpl/algorithm>
#endif

#include "core/base/device_matrix_data_kernels.hpp"

#include <ginkgo/core/base/exception_helpers.hpp>

#include "dpcpp/base/math.hpp"
#if !GKO_SYCL_ACPP
#include "dpcpp/base/onedpl.hpp"
#endif
#include "dpcpp/base/types.hpp"


namespace gko {
namespace kernels {
namespace dpcpp {
namespace components {


#if GKO_SYCL_ACPP
// AdaptiveCpp has no oneDPL: these assembly-time kernels run on the host.
// They are only used while building matrices, not inside solver iterations.


template <typename ValueType, typename IndexType>
void remove_zeros(std::shared_ptr<const DefaultExecutor> exec,
                  array<ValueType>& values, array<IndexType>& row_idxs,
                  array<IndexType>& col_idxs)
{
    const auto host = exec->get_host();
    const array<ValueType> h_values{host, values};
    const auto size = h_values.get_size();
    const auto vals = h_values.get_const_data();
    const auto nnz = static_cast<size_type>(std::count_if(
        vals, vals + size, [](ValueType val) { return is_nonzero(val); }));
    if (nnz < size) {
        const array<IndexType> h_rows{host, row_idxs};
        const array<IndexType> h_cols{host, col_idxs};
        array<ValueType> new_values{host, nnz};
        array<IndexType> new_row_idxs{host, nnz};
        array<IndexType> new_col_idxs{host, nnz};
        size_type out = 0;
        for (size_type i = 0; i < size; i++) {
            if (is_nonzero(vals[i])) {
                new_values.get_data()[out] = vals[i];
                new_row_idxs.get_data()[out] = h_rows.get_const_data()[i];
                new_col_idxs.get_data()[out] = h_cols.get_const_data()[i];
                out++;
            }
        }
        values = array<ValueType>{exec, new_values};
        row_idxs = array<IndexType>{exec, new_row_idxs};
        col_idxs = array<IndexType>{exec, new_col_idxs};
    }
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_DEVICE_MATRIX_DATA_REMOVE_ZEROS_KERNEL);


template <typename ValueType, typename IndexType>
void sum_duplicates(std::shared_ptr<const DefaultExecutor> exec, size_type,
                    array<ValueType>& values, array<IndexType>& row_idxs,
                    array<IndexType>& col_idxs)
{
    const auto size = values.get_size();
    if (size == 0) {
        return;
    }
    const auto host = exec->get_host();
    const array<ValueType> h_values{host, values};
    const array<IndexType> h_rows{host, row_idxs};
    const array<IndexType> h_cols{host, col_idxs};
    const auto vals = h_values.get_const_data();
    const auto rows = h_rows.get_const_data();
    const auto cols = h_cols.get_const_data();
    // input is sorted row-major, duplicates are adjacent
    size_type nnz = 1;
    for (size_type i = 1; i < size; i++) {
        if (rows[i] != rows[i - 1] || cols[i] != cols[i - 1]) {
            nnz++;
        }
    }
    if (nnz < size) {
        array<ValueType> new_values{host, nnz};
        array<IndexType> new_row_idxs{host, nnz};
        array<IndexType> new_col_idxs{host, nnz};
        size_type out = 0;
        new_values.get_data()[0] = vals[0];
        new_row_idxs.get_data()[0] = rows[0];
        new_col_idxs.get_data()[0] = cols[0];
        for (size_type i = 1; i < size; i++) {
            if (rows[i] != rows[i - 1] || cols[i] != cols[i - 1]) {
                out++;
                new_values.get_data()[out] = vals[i];
                new_row_idxs.get_data()[out] = rows[i];
                new_col_idxs.get_data()[out] = cols[i];
            } else {
                new_values.get_data()[out] += vals[i];
            }
        }
        values = array<ValueType>{exec, new_values};
        row_idxs = array<IndexType>{exec, new_row_idxs};
        col_idxs = array<IndexType>{exec, new_col_idxs};
    }
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_DEVICE_MATRIX_DATA_SUM_DUPLICATES_KERNEL);


template <typename ValueType, typename IndexType>
void sort_row_major(std::shared_ptr<const DefaultExecutor> exec,
                    size_type num_elems, IndexType* row_idxs,
                    IndexType* col_idxs, ValueType* vals)
{
    if (num_elems == 0) {
        return;
    }
    const auto host = exec->get_host();
    std::vector<IndexType> h_rows(num_elems);
    std::vector<IndexType> h_cols(num_elems);
    std::vector<ValueType> h_vals(num_elems);
    host->copy_from(exec, num_elems, row_idxs, h_rows.data());
    host->copy_from(exec, num_elems, col_idxs, h_cols.data());
    host->copy_from(exec, num_elems, vals, h_vals.data());
    std::vector<size_type> perm(num_elems);
    std::iota(perm.begin(), perm.end(), size_type{});
    std::stable_sort(perm.begin(), perm.end(), [&](auto a, auto b) {
        return std::tie(h_rows[a], h_cols[a]) < std::tie(h_rows[b], h_cols[b]);
    });
    std::vector<IndexType> s_rows(num_elems);
    std::vector<IndexType> s_cols(num_elems);
    std::vector<ValueType> s_vals(num_elems);
    for (size_type i = 0; i < num_elems; i++) {
        s_rows[i] = h_rows[perm[i]];
        s_cols[i] = h_cols[perm[i]];
        s_vals[i] = h_vals[perm[i]];
    }
    exec->copy_from(host, num_elems, s_rows.data(), row_idxs);
    exec->copy_from(host, num_elems, s_cols.data(), col_idxs);
    exec->copy_from(host, num_elems, s_vals.data(), vals);
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_DEVICE_MATRIX_DATA_SORT_ROW_MAJOR_KERNEL);


#else  // GKO_SYCL_ACPP


template <typename ValueType, typename IndexType>
void remove_zeros(std::shared_ptr<const DefaultExecutor> exec,
                  array<ValueType>& values, array<IndexType>& row_idxs,
                  array<IndexType>& col_idxs)
{
    using device_value_type = device_type<ValueType>;
    auto size = values.get_size();
    auto policy = onedpl_policy(exec);
    auto nnz =
        std::count_if(policy, as_device_type(values.get_const_data()),
                      as_device_type(values.get_const_data()) + size,
                      [](device_value_type val) { return is_nonzero(val); });
    if (nnz < size) {
        // allocate new storage
        array<ValueType> new_values{exec, static_cast<size_type>(nnz)};
        array<IndexType> new_row_idxs{exec, static_cast<size_type>(nnz)};
        array<IndexType> new_col_idxs{exec, static_cast<size_type>(nnz)};
        // copy nonzeros
        auto input_it = oneapi::dpl::make_zip_iterator(
            row_idxs.get_const_data(), col_idxs.get_const_data(),
            as_device_type(values.get_const_data()));
        auto output_it = oneapi::dpl::make_zip_iterator(
            new_row_idxs.get_data(), new_col_idxs.get_data(),
            as_device_type(new_values.get_data()));
        std::copy_if(policy, input_it, input_it + size, output_it,
                     [](auto tuple) { return is_nonzero(std::get<2>(tuple)); });
        // swap out storage
        values = std::move(new_values);
        row_idxs = std::move(new_row_idxs);
        col_idxs = std::move(new_col_idxs);
    }
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_DEVICE_MATRIX_DATA_REMOVE_ZEROS_KERNEL);


template <typename ValueType, typename IndexType>
void sum_duplicates(std::shared_ptr<const DefaultExecutor> exec, size_type,
                    array<ValueType>& values, array<IndexType>& row_idxs,
                    array<IndexType>& col_idxs)
{
    using nonzero_type = matrix_data_entry<ValueType, IndexType>;
    auto size = values.get_size();
    if (size == 0) {
        return;
    }
    auto policy = onedpl_policy(exec);
    auto in_loc_it = oneapi::dpl::make_zip_iterator(row_idxs.get_const_data(),
                                                    col_idxs.get_const_data());
    auto adj_in_loc_it =
        oneapi::dpl::make_zip_iterator(in_loc_it, in_loc_it + 1);
    auto nnz =
        1 + std::count_if(policy, adj_in_loc_it, adj_in_loc_it + (size - 1),
                          [](auto pair) {
                              return std::get<0>(pair) != std::get<1>(pair);
                          });
    if (nnz < size) {
        GKO_NOT_IMPLEMENTED;
        /* TODO uncomment once oneDPL reduce_by_segment is fixed
        // allocate new storage
        array<ValueType> new_values{exec, static_cast<size_type>(nnz)};
        array<IndexType> new_row_idxs{exec, static_cast<size_type>(nnz)};
        array<IndexType> new_col_idxs{exec, static_cast<size_type>(nnz)};
        // copy nonzeros
        auto out_loc_it = oneapi::dpl::make_zip_iterator(
            new_row_idxs.get_data(), new_col_idxs.get_data());
        oneapi::dpl::reduce_by_segment(policy, in_loc_it, in_loc_it + size,
                                       values.get_const_data(), out_loc_it,
                                       new_values.get_data());
        // swap out storage
        values = std::move(new_values);
        row_idxs = std::move(new_row_idxs);
        col_idxs = std::move(new_col_idxs);
        */
    }
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_DEVICE_MATRIX_DATA_SUM_DUPLICATES_KERNEL);


template <typename ValueType, typename IndexType>
void sort_row_major(std::shared_ptr<const DefaultExecutor> exec,
                    size_type num_elems, IndexType* row_idxs,
                    IndexType* col_idxs, ValueType* vals)
{
    auto policy = onedpl_policy(exec);
    auto input_it = oneapi::dpl::make_zip_iterator(row_idxs, col_idxs, vals);
    std::sort(policy, input_it, input_it + num_elems, [](auto a, auto b) {
        return std::tie(std::get<0>(a), std::get<1>(a)) <
               std::tie(std::get<0>(b), std::get<1>(b));
    });
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_DEVICE_MATRIX_DATA_SORT_ROW_MAJOR_KERNEL);


#endif  // GKO_SYCL_ACPP


}  // namespace components
}  // namespace dpcpp
}  // namespace kernels
}  // namespace gko
