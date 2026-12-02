// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "ginkgo/core/base/executor.hpp"

#include <cstring>


namespace gko {


void ReferenceExecutor::raw_free(void* ptr) const noexcept
{
    return alloc_->deallocate(ptr);
}


std::shared_ptr<Executor> ReferenceExecutor::get_master() noexcept
{
    return this->shared_from_this();
}


std::shared_ptr<const Executor> ReferenceExecutor::get_master() const noexcept
{
    return this->shared_from_this();
}


void* ReferenceExecutor::raw_alloc(size_type num_bytes) const
{
    return alloc_->allocate(num_bytes);
}


void ReferenceExecutor::raw_copy_to(const ReferenceExecutor*,
                                    size_type num_bytes, const void* src_ptr,
                                    void* dest_ptr) const
{
    if (num_bytes > 0) {
        std::memcpy(dest_ptr, src_ptr, num_bytes);
    }
}


void ReferenceExecutor::raw_copy_to(const OmpExecutor*, size_type num_bytes,
                                    const void* src_ptr, void* dest_ptr) const
{
    if (num_bytes > 0) {
        std::memcpy(dest_ptr, src_ptr, num_bytes);
    }
}


void ReferenceExecutor::synchronize() const
{
    // This is a no-op, since all reference kernels are executed synchronously
}


}  // namespace gko
