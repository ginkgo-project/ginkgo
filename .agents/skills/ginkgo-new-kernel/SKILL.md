---
name: ginkgo-new-kernel
description: Add or change a Ginkgo kernel operation end to end. Use when adding a kernel to an existing class (matrix format, solver, preconditioner, component), changing a kernel's signature, or deciding between a unified implementation in common/unified and backend-specific ones.
---

# Adding a kernel to Ginkgo

A kernel is declared once in `core`, implemented once per backend, and called
from `core` through an operation object. The worked example is
`row_wise_absolute_sum` of `matrix::Csr` (absolute row sums into an array),
which exists in every layer; open each file below next to this text. Its
core caller is `core/distributed/preconditioner/schwarz.cpp`.

## Files for a kernel on an existing class

| Step | File (Csr example) |
|---|---|
| declare | `core/matrix/csr_kernels.hpp` |
| call from core | the core file that uses it (`core/matrix/csr.cpp` for Csr's own operations) |
| reference | `reference/matrix/csr_kernels.cpp` |
| OpenMP, CUDA, HIP, SYCL | `common/unified/matrix/csr_kernels.cpp` **or** the backend-specific files below |
| stub | `core/device_hooks/common_kernels.inc.cpp` |
| tests | `reference/test/matrix/csr_kernels.cpp`, `test/matrix/csr_kernels.cpp` |
| public API, if any | `include/ginkgo/core/matrix/csr.hpp` |

Each device backend compiles `common/unified` plus its own directory. A kernel
must be defined exactly once per backend: either in `common/unified` (then not
in `omp`, `common/cuda_hip`, `cuda`, `hip` or `dpcpp`) or in each backend
directory. Forgetting the stub breaks builds where a backend is disabled.

## 1. Declare

In `core/matrix/csr_kernels.hpp`, add a declaration macro next to its
siblings, then add it to the `GKO_DECLARE_ALL_AS_TEMPLATES` list at the end of
the header (the previous last entry gains `;` and `\`):

```cpp
#define GKO_DECLARE_CSR_ROW_WISE_ABSOLUTE_SUM(ValueType, IndexType) \
    void row_wise_absolute_sum(                                     \
        std::shared_ptr<const DefaultExecutor> exec,                \
        matrix::view::csr<const ValueType, const IndexType> orig,   \
        array<ValueType>& sum)
```

- First parameter is always `std::shared_ptr<const DefaultExecutor> exec`.
- On `develop` (2.0), kernels take views, not class pointers:
  `matrix::view::csr<...>`, `matrix::view::dense<...>`; const element types
  for inputs. Outputs are views or `array<T>&`. Copy the parameter style of
  the nearest sibling kernel.
- Name new macros `GKO_DECLARE_<CLASS>_<NAME>_KERNEL`.
- `GKO_DECLARE_FOR_ALL_EXECUTOR_NAMESPACES(csr, GKO_DECLARE_ALL_AS_TEMPLATES)`
  at the bottom declares the function in every backend namespace; a new
  kernel header needs the same structure (copy a small one).

## 2. Register and call from core

In the calling core `.cpp`, next to the other registrations in its anonymous
namespace (`namespace csr { namespace {` in `core/matrix/csr.cpp`; directly
in `namespace {` in the Schwarz file):

```cpp
GKO_REGISTER_OPERATION(row_wise_absolute_sum, csr::row_wise_absolute_sum);
```

This creates `make_row_wise_absolute_sum(...)`; run it on the object's
executor, passing views (from the Schwarz file):

```cpp
exec->run(make_row_wise_absolute_sum(
    off_diag_matrix->get_const_device_view(), l1_diag_arr));
```

In a class file the operation lives in the class namespace, so the call is
qualified: `exec->run(csr::make_<name>(...))` in `core/matrix/csr.cpp`.

Never call a kernel function directly from core, and never create LinOps or
factories inside a kernel (that is a circular dependency between libraries;
call other kernels directly instead).

## 3. Reference implementation

In `reference/matrix/csr_kernels.cpp`: a plain sequential loop, written for
clarity, not speed. It is the ground truth every backend is tested against.
Finish with the instantiation macro matching the declaration's template
parameters:

```cpp
GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_CSR_ROW_WISE_ABSOLUTE_SUM);
```

Other families: `GKO_INSTANTIATE_FOR_EACH_VALUE_TYPE`,
`GKO_INSTANTIATE_FOR_EACH_INDEX_TYPE`,
`GKO_INSTANTIATE_FOR_EACH_VALUE_AND_SCALAR_TYPE`,
`GKO_INSTANTIATE_FOR_EACH_VALUE_CONVERSION_OR_COPY`, ... (see
`include/ginkgo/core/base/types.hpp`). Use the one the sibling kernels use;
never list types by hand.

## 4a. Device implementation in `common/unified` (preferred)

Element-wise operations, per-row loops and reductions are written once in
`common/unified/<dir>/<name>_kernels.cpp` inside
`namespace GKO_DEVICE_NAMESPACE`, and compiled for OpenMP, CUDA, HIP and
SYCL:

```cpp
run_kernel(
    exec,
    [] GKO_KERNEL(auto row, auto row_ptrs, auto value_ptr, auto sum_ptr) {
        sum_ptr[row] = zero<device_type<ValueType>>();
        for (auto k = row_ptrs[row]; k < row_ptrs[row + 1]; ++k) {
            sum_ptr[row] += abs(value_ptr[k]);
        }
    },
    sum.get_size(), orig.row_ptrs, orig.values, sum.get_data());
```

- The lambda is captureless (`[] GKO_KERNEL`); everything it needs is passed
  as an argument after the size. The first lambda argument is the index
  (`row, col` with a `dim<2>` size).
- `array<T>&` arguments become device pointers and `matrix::view::dense`
  becomes an accessor (`x(row, col)`); use `device_type<T>` for value types
  inside the lambda (complex types differ on GPUs).
- Reductions: `run_kernel_reduction`, `run_kernel_row_reduction`,
  `run_kernel_col_reduction`, with an operator such as
  `GKO_KERNEL_REDUCE_SUM(ValueType)` or `GKO_KERNEL_REDUCE_MAX(ValueType)`.
  They need `#include "common/unified/base/kernel_launch_reduction.hpp"`;
  `common/unified/base/kernel_launch.hpp` alone is not enough. Example:
  `compute_max_nnz_per_row` in `common/unified/matrix/dense_kernels.cpp`.
- End with the same `GKO_INSTANTIATE_FOR_EACH_...` line as reference.

## 4b. Backend-specific implementations

When the kernel needs hand-tuned parallelism (SpMV, SpGEMM, triangular
solves, warp-level algorithms), implement it per backend instead, matching
the sibling kernels' files:

- OpenMP: `omp/matrix/csr_kernels.cpp`.
- CUDA and HIP, shared source: `common/cuda_hip/matrix/...`; CUDA- or
  HIP-only code goes in `cuda/` or `hip/`.
- SYCL: `dpcpp/matrix/csr_kernels.dp.cpp`.

If a backend cannot implement it yet, write the signature followed by
`GKO_NOT_IMPLEMENTED;` instead of a body (it throws at run time; see
`dpcpp/matrix/csr_kernels.dp.cpp`) and say so, rather than leaving the symbol
undefined.

Some large files are split into `<name>.template.cpp` (definitions) and
`<name>.instantiate.cpp` (the `GKO_INSTANTIATE_...` lines between `// begin`,
`// split` and `// end` comments), e.g.
`common/cuda_hip/matrix/csr_kernels.template.cpp` and
`common/unified/matrix/multivector_kernels.instantiate.cpp`.
`cmake/template_instantiation.cmake` compiles each split range separately.
Add the definition to the template file and the instantiation line to the
instantiate file, inside a range.

## 5. Stub

In `core/device_hooks/common_kernels.inc.cpp`, inside the class's namespace
block (e.g. `namespace csr {`), add the stub matching the instantiation
family:

```cpp
GKO_STUB_VALUE_AND_INDEX_TYPE(GKO_DECLARE_CSR_ROW_WISE_ABSOLUTE_SUM);
```

(`GKO_STUB_VALUE_TYPE`, `GKO_STUB_INDEX_TYPE`, `GKO_STUB_VALUE_AND_SCALAR_TYPE`,
... mirror the `GKO_INSTANTIATE_FOR_EACH_...` macros.) A new kernel header
also needs an `#include` at the top of this file and its own namespace block.

## 6. Tests

Use the `ginkgo-test` skill. At minimum:

- `reference/test/matrix/csr_kernels.cpp`: a typed test calling
  `gko::kernels::reference::csr::<kernel>` on a tiny matrix with hand-checked
  results, including an empty row.
- `test/matrix/csr_kernels.cpp`: run the reference and the
  `gko::kernels::GKO_DEVICE_NAMESPACE::csr::<kernel>` versions on the same
  larger random data and compare.
- A new public member function also gets a `reference/test` test through that
  function.

## 7. CMake

A kernel added to an existing file needs no CMake change. A new kernel file
goes into the source list of its module: `core/CMakeLists.txt`,
`reference/CMakeLists.txt`, `common/unified/CMakeLists.txt` (or the
`omp`, `cuda`, `hip`, `common/cuda_hip`, `dpcpp` lists), and new tests into
the test directory's `CMakeLists.txt`.

## Checklist

- [ ] Declaration macro and `GKO_DECLARE_ALL_AS_TEMPLATES` entry
- [ ] `GKO_REGISTER_OPERATION` and `exec->run(make_...)` in core
- [ ] Reference implementation and instantiation
- [ ] Exactly one implementation per device backend (unified or specific)
- [ ] Stub in `core/device_hooks/common_kernels.inc.cpp`
- [ ] Reference and device tests
- [ ] Build and test the lean configuration (`ginkgo-build`); state that
      CUDA, HIP and SYCL were not compiled if they were not
