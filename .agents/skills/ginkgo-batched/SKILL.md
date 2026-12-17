---
name: ginkgo-batched
description: Work on Ginkgo's batched subsystem (namespace gko::batch) - batch matrices, batch multi-vectors, batch solvers, preconditioners, stopping criteria and loggers. Use when adding or changing batched classes or kernels, or adding a batched solver or preconditioner.
---

# The batched subsystem

Batched classes solve many small, independent systems at once. They live in
namespace `gko::batch` and form a separate hierarchy from `LinOp`: do not mix
batched and non-batched types. Read the current headers before using an API.

## The classes

- `BatchLinOp` / `BatchLinOpFactory`
  (`include/ginkgo/core/base/batch_lin_op.hpp`): sizes are a `batch_dim`
  with `get_num_batch_items()` and `get_common_size()`.
- `batch::MultiVector<ValueType>`
  (`include/ginkgo/core/base/batch_multi_vector.hpp`): right-hand sides and
  solutions; `create_view_for_item(i)` gives a non-batched view of item `i`.
- Matrices in `gko::batch::matrix`: `Dense`, `Csr`, `Ell`, `Identity`
  (`include/ginkgo/core/matrix/batch_*.hpp`).
- Preconditioner: `gko::batch::preconditioner::Jacobi` (scalar Jacobi for
  `max_block_size` 1, block Jacobi otherwise).
- Solvers: `gko::batch::solver::Cg` and `Bicgstab`, built on
  `include/ginkgo/core/solver/batch_solver_base.hpp`; parameters
  `max_iterations`, `tolerance`, `tolerance_type` (absolute or relative, from
  `include/ginkgo/core/stop/batch_stop_enum.hpp`), `preconditioner`.
- Logger: `gko::batch::log::BatchConvergence`
  (`include/ginkgo/core/log/batch_logger.hpp`), giving per-item
  `get_num_iterations()` and `get_residual_norm()`.

## The uniform-batch constraint

All items of a batch share the same size, and sparse formats share one
sparsity pattern: `Csr` and `Ell` store the column indices (and row
pointers) once and only the values per item. Any new format or operation
must keep this: values are offset per item, the pattern is not.

## Kernels work on batch structs

Kernels do not receive class pointers. Each backend converts objects to plain
structs with `get_batch_struct` (e.g. `reference/matrix/batch_struct.hpp`,
`common/cuda_hip/matrix/batch_struct.hpp`):

- `uniform_batch` describes the whole batch, `batch_item` one item;
  definitions in `core/matrix/batch_struct.hpp` (namespaces `csr`, `dense`,
  `ell`) and `core/base/batch_struct.hpp` (`multi_vector`).
- `extract_batch_item(batch, item_id)` returns the item's view (values
  offset, pattern shared); `to_const` makes it const.

Reference and OpenMP kernels loop over the items and call a single-item
implementation (OpenMP with `#pragma omp parallel for`), e.g.
`batch_single_kernels::batch_entry_cg_impl` in
`reference/solver/batch_cg_kernels.hpp`.

## Batched solvers on GPUs

The whole iterative solve of one item runs inside a single kernel launch:

- `common/cuda_hip/solver/batch_cg_kernels.hpp`: `apply_kernel`, where each
  thread block processes one item at a time (`blockIdx.x`, striding by
  `gridDim.x`) and the iteration loop runs inside the kernel.
- Work vectors live in shared memory when they fit, otherwise in global
  memory. `storage_config` (in `core/solver/batch_cg_kernels.hpp`) records
  the split; `compute_shared_storage` computes it from the available shared
  memory, and the kernel is instantiated for each possible number of shared
  vectors.
- The launch code is in `common/cuda_hip/solver/batch_cg_launch.hpp` with
  instantiations in
  `common/cuda_hip/solver/batch_cg_launch.instantiate.cpp`. CUDA adds its own
  `cuda/solver/batch_cg_launch.cuh` and
  `cuda/solver/batch_cg_launch.instantiate.cu` (launch configuration used by
  `cuda/solver/batch_cg_kernels.cu`); `hip/solver` has only the entry point.
  SYCL has its own launch code in `dpcpp/solver/batch_cg_launch.hpp` and
  `dpcpp/solver/batch_cg_launch.instantiate.dp.cpp`. Each `.instantiate` file
  is registered with `add_instantiation_files` in `cuda/CMakeLists.txt`,
  `hip/CMakeLists.txt` or `dpcpp/CMakeLists.txt`, not as a plain source.
- Preconditioners and stopping criteria are device structs applied inside the
  solver kernel: `common/cuda_hip/preconditioner/batch_identity.hpp`,
  `common/cuda_hip/preconditioner/batch_scalar_jacobi.hpp`,
  `common/cuda_hip/preconditioner/batch_block_jacobi.hpp`, and
  `common/cuda_hip/stop/batch_criteria.hpp`; logging via
  `common/cuda_hip/log/batch_logger.hpp`. Reference has matching headers
  under `reference/preconditioner`, `reference/stop` and `reference/log`.

## Dispatch

`core/solver/batch_cg.cpp` dispatches the matrix type (`Dense`, `Csr`,
`Ell`) and the preconditioner type (`Identity`, `Jacobi`) with `run<...>`
before running the kernel. Inside the backends,
`batch_solver_dispatch` in `core/solver/batch_dispatch.hpp` dispatches on
matrix, logger, preconditioner and stopping criterion and calls the
kernel caller with the concrete types.

## Instantiation

`core/base/batch_instantiation.hpp` provides
`GKO_BATCH_INSTANTIATE_MATRIX`, `GKO_BATCH_INSTANTIATE_PRECONDITIONER` and
`GKO_INSTANTIATE_FOR_BATCH_VALUE_MATRIX_PRECONDITIONER_BASE`, which expand a
kernel over every value type, matrix type and preconditioner type. The
launch code instead uses `GKO_BATCH_INSTANTIATE` from
`core/solver/batch_dispatch.hpp`, which expands over the device-side types:
`GKO_BATCH_INSTANTIATE_MATRIX_BATCH`, `GKO_BATCH_INSTANTIATE_LOGGER`,
`GKO_BATCH_INSTANTIATE_DEVICE_PRECONDITIONER` and `GKO_BATCH_INSTANTIATE_STOP`.
A new matrix format or preconditioner must be added in both files, a new
stopping criterion in `GKO_BATCH_INSTANTIATE_STOP`, so every solver kernel is
instantiated for it.

## Adding a batched solver

Copy `Cg` (or `Bicgstab`) file by file, using
`git grep -n -i batch_cg` for the list:

1. `include/ginkgo/core/solver/batch_<name>.hpp` and
   `core/solver/batch_<name>.cpp` (the `run<...>` dispatch);
2. `core/solver/batch_<name>_kernels.hpp`: settings, `storage_config`,
   memory requirements, kernel declaration;
3. reference and OpenMP kernels (single-item implementation plus loop);
4. `common/cuda_hip/solver/batch_<name>_kernels.hpp`, the launch header and
   its `.instantiate.cpp`, the CUDA launch `.cuh` and `.instantiate.cu`, the
   `cuda/solver` and `hip/solver` entry points;
5. the SYCL kernels, launch header and `.instantiate.dp.cpp` in
   `dpcpp/solver`;
6. stubs in `core/device_hooks/common_kernels.inc.cpp`, CMake source lists,
   `add_instantiation_files` entries for the `.instantiate` files,
   `test/test_install/test_install.cpp`.

## Tests

See `ginkgo-test`. Batched tests mirror the non-batched layout
(`core/test/solver/batch_cg.cpp`, `reference/test/solver/batch_cg_kernels.cpp`,
`test/solver/batch_cg_kernels.cpp`). Generate batched systems with
`core/test/utils/batch_helpers.hpp` (`generate_random_batch_matrix`,
`generate_3pt_stencil_batch_matrix`, `generate_diag_dominant_batch_matrix`,
`generate_batch_linear_system`). Compare each item with the non-batched
result or a reference solve, and test several items with different values,
so a kernel that reuses the first item's values fails.
