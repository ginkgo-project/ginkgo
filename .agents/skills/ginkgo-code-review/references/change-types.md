# What each kind of change must contain

Something missing that belongs to the change is the most common reason Ginkgo
reviewers request changes. Classify the diff (it can match several sections)
and check it against each matching section. A missing item is usually an
`important` finding; rule IDs point to the matching rule in `REVIEWING.md`.

## New algorithm or LinOp

Solver, preconditioner, factorization, multigrid component, stopping
criterion, matrix format or reordering.

- Core class in `core` and public header in `include/ginkgo/core`, structured
  like the closest existing class.
- Kernels declared in a `*_kernels.hpp` header, registered with
  `GKO_REGISTER_OPERATION`, implemented for every backend or stubbed with
  `GKO_NOT_IMPLEMENTED` [arch.missing-kernel-stub].
- Tests at every level [test.reference-and-device-coverage]: core tests
  (factory, parameters, dynamic type), reference tests, device tests against
  reference, and for solvers the generic tests in `test/solver/solver.cpp`.
- File config [api.missing-config-registration], with tests in
  `core/test/config` and parameter names matching existing keys.
- An entry in `test/test_install/test_install.cpp` for the new public type.
- Documentation: what it computes, when to use it, its drawbacks, a literature
  reference, and every factory parameter [docs.public-api-undocumented].
- A changelog entry on the wiki; first-time contributors add themselves to
  `contributors.txt`. Examples are optional.

## Bug fix

- A test that reproduces the bug and fails without the fix. A fix without a
  test needs a reason, such as hardware CI does not have.
- The same bug fixed in the other backends, sibling classes and batched
  variants, or an issue linked. Search for the copies: `dpcpp` is missed most
  often, since CUDA and HIP tests do not exercise it and some device tests
  skip it.
- Minimal: refactoring goes into a separate PR.
- If CI does not cover the affected configuration, the PR says how the fix
  was verified.
- The `is:bugfix` label; a changelog entry if users could have hit the bug.

## Interface or behavior change

- Allowed now? During a major-version cycle breaks are allowed but recorded;
  otherwise deprecate with `GKO_DEPRECATED` and keep the old interface
  working [abi.unrecorded-interface-break].
- An entry in `INTERFACE_CHANGE.2.md` with how users adapt their code, and
  the `is:interface-breaking` label.
- Changed defaults are breaks in spirit: flag silent behavior changes and ask
  for a changelog note.
- Would it break known downstream users (MFEM, OpenFOAM)?

## Kernel or backend work

- Same behavior and naming in `reference`, `omp`, `cuda`, `hip` and `dpcpp`;
  CUDA and HIP code shared in `common/cuda_hip`, single-source kernels in
  `common/unified`.
- Device tests against reference with sizes above the warp or subgroup size,
  covering the instantiated value types (half, bfloat16, complex).
- Memory allocated through the executor; workspaces reused instead of
  allocated per call.
- No polymorphic objects in kernel modules
  [arch.polymorphic-object-in-kernel-module]; synchronization reasoned out
  explicitly [correctness.data-shared-between-threads].
- Performance claims come with measurements.

## Distributed (MPI) functionality

- Existing building blocks reused instead of hand-written communication:
  `include/ginkgo/core/distributed/index_map.hpp`,
  `include/ginkgo/core/distributed/row_gatherer.hpp`.
- Names and options match the non-distributed counterparts.
- Device or host buffers, GPU-aware MPI, request lifetimes, no avoidable
  collectives [correctness.collective-skipped-on-some-ranks]
  [correctness.mpi-without-stream-sync].
- Works with more than one MPI implementation (CI covers only some).

## Build system and CI

- `GINKGO_` prefix for variables and `ginkgo_` for functions; new options
  documented in `INSTALL.md`.
- No removed CI coverage of a supported configuration, and no leftover
  debugging changes in the CI files.

## Benchmarks

- Changed benchmark output is reflected in `benchmark/test/reference`
  (regenerate with the `benchmark_test_regenerate` target), and the author
  explains every changed line.
- Options and names consistent with the library and the other benchmarks.

## Documentation and examples

- Precise wording, correct links and versions, no internal details.
- A new example has a `doc` folder like the existing ones and an entry in
  `doc/examples/examples.hpp.in`.
