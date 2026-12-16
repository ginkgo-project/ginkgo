---
name: ginkgo-test
description: Write, update or review Ginkgo tests. Use when adding tests for a new class, kernel or bug fix, deciding which test directory a test belongs in, registering a test in CMake (including MPI tests), choosing assertions, tolerances and generated or file-based test data.
---

# Writing Ginkgo tests

Tests use GoogleTest. How to build and run them is in the `ginkgo-build`
skill; the rules below come from [CONTRIBUTING.md](../../../CONTRIBUTING.md)
("Writing Tests") and the existing tests.

## Where a test goes

New code needs a test at each level it touches. The CG solver is the worked
example:

| Directory | What it proves | Example |
|---|---|---|
| `core/test` | class behavior without kernels: factories, parameters, sizes, copy/move, conversions, errors | `core/test/solver/cg.cpp` |
| `reference/test` | reference kernels and full algorithms on tiny inputs with exact, hand-checkable results | `reference/test/solver/cg_kernels.cpp` |
| `test/` | OpenMP, CUDA, HIP and SYCL kernels give the same result as reference | `test/solver/cg_kernels.cpp` |
| `test/mpi` | distributed classes, with several MPI processes | `test/mpi/distributed/matrix.cpp` |

Put the test next to its siblings: the directory mirrors the source path
(`core/solver/cg.cpp` → `core/test/solver/cg.cpp`). Kernel tests are named
`<name>_kernels.cpp`.

## Registering a test

Add one line to the `CMakeLists.txt` in the test's directory:

- `ginkgo_create_test(cg)` in `core/test` and `reference/test`: one
  executable.
- `ginkgo_create_common_test(cg_kernels)` in `test/`: one executable per
  enabled backend (`_omp`, `_cuda`, `_hip`, `_dpcpp`), compiled with the host
  compiler. `DISABLE_EXECUTORS dpcpp` skips a backend that lacks the kernel.
- `ginkgo_create_common_device_test(kernel_launch_generic)` in `test/`: the
  same variants, but the CUDA, HIP and SYCL ones are compiled with the device
  compiler (`.cu`, `.hip.cpp`, `.dp.cpp`), for tests that contain device code
  themselves. Keep the `/*@GKO_PREPROCESSOR_FILENAME_HELPER@*/` comment on
  line 5, as its siblings do; CMake replaces it with a `#line` directive.
- `ginkgo_create_common_and_reference_test(...)`: the common variants plus a
  `_reference` one. Used in `test/base`, `test/distributed`, `test/log`,
  `test/reorder` and under `test/mpi`, e.g.
  `ginkgo_create_common_and_reference_test(matrix MPI_SIZE 3 LABELS
  distributed)` in `test/mpi/distributed`, run with 3 MPI processes and
  labeled `distributed`.

The functions are in `cmake/create_test.cmake`. The target name is the test
path with `/` replaced by `_` (`core_test_solver_cg`).

## Typed tests

Cover every value type (and index type) the code is instantiated for, using
the type lists from `core/test/utils.hpp`:

```cpp
template <typename T>
class Cg : public ::testing::Test { /* using value_type = T; ... */ };

TYPED_TEST_SUITE(Cg, gko::test::ValueTypes, TypenameNameGenerator);

TYPED_TEST(Cg, SolvesStencilSystem)
{
    using value_type = typename TestFixture::value_type;
    // this->mtx, ...
}
```

Common lists: `ValueTypes`, `RealValueTypes`, `ComplexValueTypes`,
`IndexTypes`, `ValueIndexTypes` (with `PairTypenameNameGenerator`),
`LocalGlobalIndexTypes`, `ValueLocalGlobalIndexTypes`. They follow the build:
half and bfloat16 appear only when `GINKGO_ENABLE_HALF` /
`GINKGO_ENABLE_BFLOAT16` are on, so a lean build does not compile those
instantiations.

## Device tests against reference

Tests in `test/` derive from `CommonTestFixture`
(`test/utils/common_fixture.hpp`), which provides `ref` (the reference
executor), `exec` (the backend's executor), `value_type` (double, or float in
single-precision-only builds) and `index_type` (int). Generate data on `ref`,
clone it to `exec`, run both kernels, compare:

```cpp
gko::kernels::reference::cg::step_1(ref, /* host data */);
gko::kernels::GKO_DEVICE_NAMESPACE::cg::step_1(exec, /* device clones */);

GKO_ASSERT_MTX_NEAR(d_x, x, r<value_type>::value);
```

`GKO_DEVICE_NAMESPACE` resolves to the backend being compiled (`omp`, `cuda`,
`hip`, `dpcpp`). MPI tests use `CommonMpiTestFixture` from
`test/utils/mpi/common_fixture.hpp`, which adds `comm`.

## Assertions and tolerances

`core/test/utils/assertions.hpp` has the Ginkgo-aware assertions (each with an
`EXPECT` twin):

- `GKO_ASSERT_MTX_NEAR(a, b, tol)`: matrices or vectors, also against expected
  values written inline, e.g. `GKO_ASSERT_MTX_NEAR(x, l({1.0, 3.0, 2.0}), tol)`;
  reports the differing entries.
- `GKO_ASSERT_MTX_EQ_SPARSITY(a, b)`: same pattern, values ignored.
- `GKO_ASSERT_ARRAY_EQ`, `GKO_ASSERT_ARRAY_NEAR`: `gko::array` contents.
- `GKO_ASSERT_NEAR`: scalars, including complex.
- `GKO_ASSERT_DYNAMIC_TYPE(ptr, Type)`: the runtime type of a `LinOp`.

Use `r<value_type>::value` (10 × machine epsilon, from `core/test/utils.hpp`)
as the tolerance, scaled by a small factor when an algorithm accumulates error;
`r_mixed<T1, T2>()` for two precisions. Use exact comparisons only for
integers and index arrays.

## Test data

- Reference tests: build small matrices inline with `gko::initialize`
  (5×5 or smaller) so a reviewer can verify the expected values by hand.
- Device tests: use sizes well above a GPU warp or wavefront (64 on AMD),
  uneven (597×43 in the CG test) and with strides larger than the width;
  generate the data with
  `core/test/utils/matrix_generator.hpp` (`generate_random_matrix`,
  `generate_random_matrix_data`, triangular and band variants) and a seeded
  `std::default_random_engine`.
- Real-world matrices: `matrices/test` (e.g. `matrices/test/ani1.mtx`), opened
  through the `gko::matrices::location_*` paths (`location_ani1_mtx`) declared
  in the generated `#include "matrices/config.hpp"` (template:
  `matrices/config.hpp.in`).
- Keep slow cases small under `GINKGO_FAST_TESTS` (the macro is defined when
  the option is on).

## Style

- One behavior per test; name it after that behavior (`SolvesStencilSystem`,
  `ThrowsOnWrongSize`).
- Arrange, act, assert, with one blank line between the three sections.
- Test edge cases the code handles: empty matrices, zero right-hand sides,
  stopped columns, multiple right-hand sides, strided vectors.
- A bug fix comes with a test that fails without the fix.
