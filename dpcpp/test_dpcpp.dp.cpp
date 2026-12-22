// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include <sycl/sycl.hpp>


int main()
{
    // Use the queue property `in_order` which is DPC++ only
    ::sycl::queue myQueue{::sycl::property::queue::in_order{}};
    return 0;
}
