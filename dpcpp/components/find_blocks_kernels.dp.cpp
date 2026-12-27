// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "core/components/find_blocks_kernels.hpp"

#include <sycl/sycl.hpp>

#include <ginkgo/core/base/math.hpp>

#include "dpcpp/base/config.hpp"
#include "dpcpp/base/dim3.dp.hpp"
#include "dpcpp/components/cooperative_groups.dp.hpp"
#include "dpcpp/components/thread_ids.dp.hpp"


namespace gko {
namespace kernels {
namespace dpcpp {
namespace jacobi {
namespace {


template <typename IndexType>
void compare_adjacent_rows(size_type num_rows, int32 max_block_size,
                           const IndexType* __restrict__ row_ptrs,
                           const IndexType* __restrict__ col_idx,
                           bool* __restrict__ matching_next_row,
                           sycl::nd_item<3> item_ct1)
{
    const auto warp = group::tiled_partition<config::warp_size>(
        group::this_thread_block(item_ct1));
    const auto local_tid = warp.thread_rank();
    const auto warp_id =
        thread::get_subwarp_id_flat<config::warp_size>(item_ct1);

    if (warp_id >= num_rows - 1) {
        return;
    }

    const auto curr_row_start = row_ptrs[warp_id];
    const auto next_row_start = row_ptrs[warp_id + 1];
    const auto next_row_end = row_ptrs[warp_id + 2];

    const auto nz_this_row = next_row_end - next_row_start;
    const auto nz_prev_row = next_row_start - curr_row_start;

    if (nz_this_row != nz_prev_row) {
        matching_next_row[warp_id] = false;
        return;
    }
    size_type steps = ceildiv(nz_this_row, config::warp_size);
    for (size_type i = 0; i < steps; i++) {
        auto j = local_tid + i * config::warp_size;
        auto prev_col = (curr_row_start + j < next_row_start)
                            ? col_idx[curr_row_start + j]
                            : 0;
        auto this_col = (curr_row_start + j < next_row_start)
                            ? col_idx[next_row_start + j]
                            : 0;
        if (warp.any(prev_col != this_col)) {
            matching_next_row[warp_id] = false;
            return;
        }
    }
    matching_next_row[warp_id] = true;
}

template <typename IndexType>
void compare_adjacent_rows(dim3 grid, dim3 block,
                           size_type dynamic_shared_memory, sycl::queue* queue,
                           size_type num_rows, int32 max_block_size,
                           const IndexType* row_ptrs, const IndexType* col_idx,
                           bool* matching_next_row)
{
    queue->parallel_for(sycl_nd_range(grid, block),
                        [=](sycl::nd_item<3> item_ct1)
                            [[sycl::reqd_sub_group_size(config::warp_size)]] {
                                compare_adjacent_rows(
                                    num_rows, max_block_size, row_ptrs, col_idx,
                                    matching_next_row, item_ct1);
                            });
}


template <typename IndexType>
void generate_natural_block_pointer(size_type num_rows, int32 max_block_size,
                                    const bool* __restrict__ matching_next_row,
                                    IndexType* __restrict__ block_ptrs,
                                    size_type* __restrict__ num_blocks_arr)
{
    block_ptrs[0] = 0;
    num_blocks_arr[0] = 0;
    if (num_rows == 0) {
        return;
    }
    size_type num_blocks = 1;
    int32 current_block_size = 1;
    for (size_type i = 0; i < num_rows - 1; ++i) {
        if ((matching_next_row[i]) && (current_block_size < max_block_size)) {
            ++current_block_size;
        } else {
            block_ptrs[num_blocks] =
                block_ptrs[num_blocks - 1] + current_block_size;
            ++num_blocks;
            current_block_size = 1;
        }
    }
    block_ptrs[num_blocks] = block_ptrs[num_blocks - 1] + current_block_size;
    num_blocks_arr[0] = num_blocks;
}

template <typename IndexType>
void generate_natural_block_pointer(
    dim3 grid, dim3 block, size_type dynamic_shared_memory, sycl::queue* queue,
    size_type num_rows, int32 max_block_size, const bool* matching_next_row,
    IndexType* block_ptrs, size_type* num_blocks_arr)
{
    queue->parallel_for(
        sycl_nd_range(grid, block), [=](sycl::nd_item<3> item_ct1) {
            generate_natural_block_pointer(num_rows, max_block_size,
                                           matching_next_row, block_ptrs,
                                           num_blocks_arr);
        });
}


template <typename IndexType>
void agglomerate_supervariables_kernel(int32 max_block_size,
                                       size_type num_natural_blocks,
                                       IndexType* __restrict__ block_ptrs,
                                       size_type* __restrict__ num_blocks_arr)
{
    num_blocks_arr[0] = 0;
    if (num_natural_blocks == 0) {
        return;
    }
    size_type num_blocks = 1;
    int32 current_block_size = block_ptrs[1] - block_ptrs[0];
    for (size_type i = 1; i < num_natural_blocks; ++i) {
        const int32 block_size = block_ptrs[i + 1] - block_ptrs[i];
        if (current_block_size + block_size <= max_block_size) {
            current_block_size += block_size;
        } else {
            block_ptrs[num_blocks] = block_ptrs[i];
            ++num_blocks;
            current_block_size = block_size;
        }
    }
    block_ptrs[num_blocks] = block_ptrs[num_natural_blocks];
    num_blocks_arr[0] = num_blocks;
}

template <typename IndexType>
void agglomerate_supervariables_kernel(dim3 grid, dim3 block,
                                       size_type dynamic_shared_memory,
                                       sycl::queue* queue, int32 max_block_size,
                                       size_type num_natural_blocks,
                                       IndexType* block_ptrs,
                                       size_type* num_blocks_arr)
{
    queue->parallel_for(
        sycl_nd_range(grid, block), [=](sycl::nd_item<3> item_ct1) {
            agglomerate_supervariables_kernel(
                max_block_size, num_natural_blocks, block_ptrs, num_blocks_arr);
        });
}


template <typename ValueType, typename IndexType>
size_type find_natural_blocks(
    std::shared_ptr<const DefaultExecutor> exec,
    matrix::view::csr<const ValueType, const IndexType> mtx,
    int32 max_block_size, IndexType* __restrict__ block_ptrs)
{
    array<size_type> nums(exec, 1);

    array<bool> matching_next_row(
        exec, mtx.size[0] > 0 ? mtx.size[0] - 1 : size_type{0});

    const dim3 block_size(config::warp_size, 1, 1);
    const dim3 grid_size(ceildiv(mtx.size[0] * config::warp_size, block_size.x),
                         1, 1);
    if (grid_size.x > 0) {
        compare_adjacent_rows(grid_size, block_size, 0, exec->get_queue(),
                              mtx.size[0], max_block_size, mtx.row_ptrs,
                              mtx.col_idxs, matching_next_row.get_data());
    }
    generate_natural_block_pointer(
        1, 1, 0, exec->get_queue(), mtx.size[0], max_block_size,
        matching_next_row.get_const_data(), block_ptrs, nums.get_data());
    nums.set_executor(exec->get_host());
    return nums.get_const_data()[0];
}


template <typename IndexType>
inline size_type agglomerate_supervariables(
    std::shared_ptr<const DefaultExecutor> exec, int32 max_block_size,
    size_type num_natural_blocks, IndexType* block_ptrs)
{
    array<size_type> nums(exec, 1);

    agglomerate_supervariables_kernel(1, 1, 0, exec->get_queue(),
                                      max_block_size, num_natural_blocks,
                                      block_ptrs, nums.get_data());

    nums.set_executor(exec->get_host());
    return nums.get_const_data()[0];
}


}  // namespace


template <typename ValueType, typename IndexType>
void find_blocks(
    std::shared_ptr<const DefaultExecutor> exec,
    matrix::view::csr<const ValueType, const IndexType> system_matrix,
    uint32 max_block_size, size_type& num_blocks,
    array<IndexType>& block_pointers)
{
    auto num_natural_blocks = find_natural_blocks(
        exec, system_matrix, max_block_size, block_pointers.get_data());
    num_blocks = agglomerate_supervariables(
        exec, max_block_size, num_natural_blocks, block_pointers.get_data());
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_JACOBI_FIND_BLOCKS_KERNEL);


}  // namespace jacobi
}  // namespace dpcpp
}  // namespace kernels
}  // namespace gko
