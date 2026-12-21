---
name: ginkgo-build
description: Configure, build and test Ginkgo for development. Use when choosing CMake options or backends, building single targets, running or selecting tests (including MPI tests), using debugging and sanitizer aids, or troubleshooting a build.
---

# Build and test Ginkgo for development

Always build out of source. Full option lists are in
[INSTALL.md](../../../INSTALL.md) ("Building" and "Backends") and test
details in [TESTING.md](../../../TESTING.md).
A full build of every backend and value type takes hours; configure only what
the change needs and build single targets.

## Lean configuration

Reference and OpenMP only, no half or bfloat16 instantiations, no examples or
benchmarks:

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug \
  -DGINKGO_BUILD_CUDA=OFF -DGINKGO_BUILD_HIP=OFF -DGINKGO_BUILD_SYCL=OFF \
  -DGINKGO_BUILD_MPI=OFF -DGINKGO_ENABLE_HALF=OFF -DGINKGO_ENABLE_BFLOAT16=OFF \
  -DGINKGO_BUILD_BENCHMARKS=OFF -DGINKGO_BUILD_EXAMPLES=OFF \
  -DGINKGO_FAST_TESTS=ON
```

Without Ninja installed, drop `-G Ninja` (CMake then uses Makefiles).

- `GINKGO_BUILD_REFERENCE` and `GINKGO_BUILD_OMP` default to `ON` (OMP when the
  compiler supports OpenMP); the other backends default to `ON` when their
  compiler or library is detected, so turn them off explicitly.
- Turn `GINKGO_ENABLE_HALF` / `GINKGO_ENABLE_BFLOAT16` back on when the change
  touches type dispatch, instantiation or precision conversion; CI builds them.
- `GINKGO_FAST_TESTS=ON` shrinks a few slow tests.
- `-DGINKGO_DEVEL_TOOLS=ON` installs the pre-commit hook and adds a `format`
  target; configuring fails if `pre-commit` is not installed.
- Changed options not taking effect: reconfigure in a fresh build directory.

## Adding a backend

Only when the machine has the toolkit (and usually the hardware):

- CUDA: `-DGINKGO_BUILD_CUDA=ON`; limit compile time with
  `-DGINKGO_CUDA_ARCHITECTURES=<arch>` (e.g. `Ampere`, `80`), or
  `CMAKE_CUDA_ARCHITECTURES`, which takes precedence. The default `Auto`
  detects the GPUs present.
- HIP: `-DGINKGO_BUILD_HIP=ON -DCMAKE_HIP_ARCHITECTURES=<gfx>` (e.g. `gfx90a`).
- SYCL: needs oneAPI with `icpx` as `CMAKE_CXX_COMPILER`;
  `-DGINKGO_BUILD_SYCL=ON`.
- MPI: `-DGINKGO_BUILD_MPI=ON` (MPI 3.1+).

Keep one build directory per configuration rather than toggling options in
place.

## Building

Build only what you need. Test targets are the test's path with `/` replaced by
`_`; libraries are built as dependencies:

```sh
cmake --build build --target core_test_matrix_csr      # core/test/matrix/csr
cmake --build build --target test_matrix_csr_kernels_omp
cmake --build build                                    # everything configured
```

The `test/` kernel tests get one target per enabled backend, with the backend
as suffix (`_omp`, `_cuda`, `_hip`, and `_dpcpp` for SYCL). Only tests
registered with `ginkgo_create_common_and_reference_test` also get a
`_reference` target. Reference kernels are tested in `reference/test`
(target `reference_test_matrix_csr_kernels` for
`reference/test/matrix/csr_kernels`).

## Running tests

```sh
ctest --test-dir build -R 'core/test/matrix/csr$' --output-on-failure
ctest --test-dir build -R 'test/matrix/csr_kernels_omp$' --output-on-failure
ctest --test-dir build -N -R '<regex>'        # list matching tests only
./build/core/test/matrix/csr --gtest_filter='*CanBeCopied*'
```

Building the `quick_test` target runs `ctest -R 'core|reference'` (the core
and reference tests); there is no CTest label for it.

Running many tests at once: OpenMP tests use several threads and GPU tests a
whole device, so use the CTest resource file (built by the
`resource_file_generator` target; ctest reads its path relative to
`--test-dir`):

```sh
./build/test/tools/resource_file_generator > build/resources.json
ctest --test-dir build -j 8 --resource-spec-file resources.json \
  --label-exclude distributed --output-on-failure
```

MPI tests carry the `distributed` label and start several processes with
`mpiexec`. Run them separately, one at a time, with few OpenMP threads:

```sh
OMP_NUM_THREADS=1 ctest --test-dir build --label-regex distributed \
  --output-on-failure
```

## Debugging aids

- gdb pretty-printers: `source dev_tools/scripts/gdb-ginkgo.py` inside gdb.
  With `GINKGO_DEVEL_TOOLS=ON` on Linux and shared libraries, the build copies
  it next to the library so gdb can auto-load it.
- `-DGINKGO_TEST_NONDEFAULT_STREAM=ON` runs CUDA and HIP tests on a
  non-default stream and fails tests that still use the default one.
- Sanitizers: `-DCMAKE_BUILD_TYPE=ASAN`, `LSAN`, `TSAN` or `UBSAN` (in a
  separate build directory, GPU backends off). For UBSAN runs use the
  suppressions in `dev_tools/ubsan/suppressions.supp`
  (`UBSAN_OPTIONS=suppressions=<path>`); for valgrind,
  `dev_tools/valgrind/suppressions.supp` (`--suppressions=<path>`).

## When to stop and ask

Report instead of working around:

- a GPU toolkit or driver is missing or mismatched (e.g. `nvidia-smi` reports a
  driver/runtime mismatch, `hipcc` is missing);
- MPI is missing but the change needs MPI tests;
- anything that requires installing system packages or toolkits.

Then build what you can, and state which backends and configurations were not
built or tested.
