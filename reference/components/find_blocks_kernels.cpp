// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "core/components/find_blocks_kernels.hpp"

#include <algorithm>
#include <iterator>


namespace gko {
namespace kernels {
namespace reference {
namespace jacobi {
namespace {


template <typename IndexType>
inline bool has_same_nonzero_pattern(const IndexType* prev_row_ptr,
                                     const IndexType* curr_row_ptr,
                                     const IndexType* next_row_ptr)
{
    return std::distance(curr_row_ptr, next_row_ptr) ==
               std::distance(prev_row_ptr, curr_row_ptr) &&
           std::equal(curr_row_ptr, next_row_ptr, prev_row_ptr);
}


template <typename ValueType, typename IndexType>
size_type find_natural_blocks(
    matrix::view::csr<const ValueType, const IndexType> mtx,
    uint32 max_block_size, IndexType* block_ptrs)
{
    const auto rows = mtx.size[0];
    const auto row_ptrs = mtx.row_ptrs;
    const auto col_idx = mtx.col_idxs;
    block_ptrs[0] = 0;
    if (rows == 0) {
        return 0;
    }
    size_type num_blocks = 1;
    int32 current_block_size = 1;
    for (size_type i = 1; i < rows; ++i) {
        const auto prev_row_ptr = col_idx + row_ptrs[i - 1];
        const auto curr_row_ptr = col_idx + row_ptrs[i];
        const auto next_row_ptr = col_idx + row_ptrs[i + 1];
        if (current_block_size < max_block_size &&
            has_same_nonzero_pattern(prev_row_ptr, curr_row_ptr,
                                     next_row_ptr)) {
            ++current_block_size;
        } else {
            block_ptrs[num_blocks] =
                block_ptrs[num_blocks - 1] + current_block_size;
            ++num_blocks;
            current_block_size = 1;
        }
    }
    block_ptrs[num_blocks] = block_ptrs[num_blocks - 1] + current_block_size;
    return num_blocks;
}


template <typename IndexType>
inline size_type agglomerate_supervariables(uint32 max_block_size,
                                            size_type num_natural_blocks,
                                            IndexType* block_ptrs)
{
    if (num_natural_blocks == 0) {
        return 0;
    }
    size_type num_blocks = 1;
    auto current_block_size = block_ptrs[1] - block_ptrs[0];
    for (size_type i = 1; i < num_natural_blocks; ++i) {
        const auto block_size = block_ptrs[i + 1] - block_ptrs[i];
        if (current_block_size + block_size <= max_block_size) {
            current_block_size += block_size;
        } else {
            block_ptrs[num_blocks] = block_ptrs[i];
            ++num_blocks;
            current_block_size = block_size;
        }
    }
    block_ptrs[num_blocks] = block_ptrs[num_natural_blocks];
    return num_blocks;
}


}  // namespace


template <typename ValueType, typename IndexType>
void find_blocks(
    std::shared_ptr<const DefaultExecutor> exec,
    matrix::view::csr<const ValueType, const IndexType> system_matrix,
    uint32 max_block_size, size_type& num_blocks,
    array<IndexType>& block_pointers)
{
    num_blocks = find_natural_blocks(system_matrix, max_block_size,
                                     block_pointers.get_data());
    num_blocks = agglomerate_supervariables(max_block_size, num_blocks,
                                            block_pointers.get_data());
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_JACOBI_FIND_BLOCKS_KERNEL);


}  // namespace jacobi
}  // namespace reference
}  // namespace kernels
}  // namespace gko
