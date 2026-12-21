---
name: ginkgo-distributed
description: Work on Ginkgo's MPI-distributed code - distributed matrices, vectors, partitions, communicators, distributed preconditioners and solvers. Use when adding or changing code under core/distributed or include/ginkgo/core/distributed, writing distributed kernels, or writing and running MPI tests.
---

# Distributed (MPI) code in Ginkgo

On `develop` (2.0) the distributed classes live in namespace
`gko::distributed` (the former `experimental` namespace is gone) and the MPI
wrappers in `gko::mpi` (`include/ginkgo/core/base/mpi.hpp`). Public headers
are in `include/ginkgo/core/distributed`, implementations in
`core/distributed`. Read the headers before using an API; the names below are
from the current code.

## The classes

- `gko::distributed::partition<LocalIndexType, GlobalIndexType>` (lower
  case since 2.0; defaults `int32`, `int64`): which global rows each rank
  owns, as contiguous ranges with a part id. Build it with
  `build_from_contiguous`, `build_from_mapping` or
  `build_from_global_size_uniform`; query `get_range_bounds()`,
  `get_part_ids()`, `get_part_sizes()`, `get_num_parts()`.
- `gko::distributed::Matrix<ValueType, LocalIndexType, GlobalIndexType>`:
  each rank stores its rows split into a local block
  (`get_diag_matrix()`, columns it owns) and a non-local block
  (`get_off_diag_matrix()`, columns owned by others; empty columns dropped
  and the rest renumbered).
  The `RowGatherer` (`get_row_gatherer()`) exchanges the needed entries of
  the input vector during `apply`.
- `gko::distributed::Vector<ValueType>`: the rows a rank owns, as a
  `matrix::MultiVector` from `get_local_vector()` (`get_local_values()` for
  the raw pointer). Dot products and norms reduce across all ranks.
- Both derive from `DistributedBase`; `get_communicator()` returns the
  `gko::mpi::communicator` (`rank()`, `size()`, `get()` for the `MPI_Comm`).
- Distributed preconditioner: `gko::distributed::preconditioner::Schwarz`
  (`include/ginkgo/core/distributed/preconditioner/schwarz.hpp`), the model
  for new ones. Non-distributed Krylov solvers work on distributed vectors
  unchanged.

## Assembly

Matrices and vectors are created empty and filled with `read_distributed`:

```cpp
// examples/distributed-solver/distributed-solver.cpp
auto partition = gko::share(part_type::build_from_global_size_uniform(
    exec->get_host(), comm.size(), static_cast<GlobalIndexType>(num_rows)));
...
auto A_host = gko::share(dist_mtx::create(exec->get_host(), comm));
A_host->read_distributed(A_data, partition);
auto A = gko::share(dist_mtx::create(exec, comm));
A->copy_from(A_host);
```

- The data uses global indices; rows a rank does not own are dropped, unless
  `assembly_mode::communicate` sends them to their owner (default
  `assembly_mode::local_only`).
- `read_distributed` takes `matrix_data` (host) or `device_matrix_data`
  (preferred for large inputs). Assembling on the host and copying to the
  device works everywhere; CUDA and HIP executors can read
  `device_matrix_data` directly, while several SYCL distributed kernels are
  `GKO_NOT_IMPLEMENTED`.
- A separate column partition (`read_distributed(data, row_part, col_part)`)
  supports non-square matrices.

## Implementing apply and local work

Follow `core/distributed/preconditioner/schwarz.cpp`:

```cpp
// core/distributed/preconditioner/schwarz.cpp, one-level branch (condensed)
precision_dispatch<ValueType>(
    [&](auto converted_b, auto converted_x) {
        auto dense_b = as<Vector<ValueType>>(converted_b);
        auto dense_x = as<Vector<ValueType>>(converted_x);
        ...
        this->local_solver_->apply(dense_b->get_local_vector(),
                                   detail::get_local_mutable(dense_x));
    },
    b, x);
```

- `precision_dispatch` (in `core/base/dispatch_helper.hpp`) converts the
  `AbstractMultiVector` arguments to `ValueType`; cast to `Vector<ValueType>`
  with `as`.
- `get_local` / `get_local_mutable` in `core/distributed/helpers.hpp`
  (namespace `gko::distributed::detail`) give the local `MultiVector`.
- Purely local work (a local solver on the local block) needs no
  communication; anything touching other ranks' rows goes through the
  communicator, the `RowGatherer` or the communicator classes
  (`include/ginkgo/core/distributed/collective_communicator.hpp`).

## MPI and devices

- Before MPI reads a buffer written by a device kernel, the kernel must have
  finished: record an event after the kernel and wait on it before the MPI
  call, as in `core/distributed/row_gatherer.cpp` (`make_record_event`,
  `ev->synchronize()`), instead of synchronizing the whole device.
- When MPI cannot access device memory, buffers go through the host:
  `mpi::requires_host_buffer(exec, comm)` decides; see the same file.
- Never include MPI headers in backend files (`.cu`, `.hip.cpp`,
  `.dp.cpp`) or kernel modules: distributed kernels
  (`reference/distributed`, `common/unified/distributed`, `omp/distributed`,
  `common/cuda_hip/distributed`, `dpcpp/distributed`) work on arrays and
  views; communication stays in `core/distributed`.

## Build and CMake

- Configure with `-DGINKGO_BUILD_MPI=ON` (needs MPI 3.1+).
- Sources that use MPI go in the `if(GINKGO_BUILD_MPI)` block of
  `core/CMakeLists.txt`; MPI-free parts (`partition`, index maps) and the
  distributed kernels build without MPI.
- Code shared with non-MPI builds is guarded with `#if GINKGO_BUILD_MPI`.
- Instantiate with `GKO_INSTANTIATE_FOR_EACH_VALUE_AND_LOCAL_GLOBAL_INDEX_TYPE`
  (or `GKO_INSTANTIATE_FOR_EACH_LOCAL_GLOBAL_INDEX_TYPE`); classes assert
  their types with `GKO_ASSERT_SUPPORTED_VALUE_AND_DIST_INDEX_TYPE`.

## Tests

See `ginkgo-test` for the general rules.

- `core/test/mpi`: core classes with MPI, e.g.
  `ginkgo_create_test(matrix MPI_SIZE 3 LABELS distributed)`.
- `test/mpi`: distributed behavior on every backend, registered with
  `ginkgo_create_common_and_reference_test` (see below) and using
  `CommonMpiTestFixture` from `test/utils/mpi/common_fixture.hpp` (`comm`,
  `ref`, `exec`).
- Distributed kernels are tested like other kernels in `reference/test` and
  `test/`, without MPI.
- Test with uneven partitions and ranks that own no rows.
- Run MPI tests by label, one at a time, with few OpenMP threads.

```cmake
# test/mpi/distributed/CMakeLists.txt
ginkgo_create_common_and_reference_test(matrix MPI_SIZE 3 LABELS distributed)
```

```sh
OMP_NUM_THREADS=1 ctest --test-dir build --label-regex distributed \
  --output-on-failure
```
