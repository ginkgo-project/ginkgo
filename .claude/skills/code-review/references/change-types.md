# What each kind of change is expected to contain

Something missing that belongs to the change is the most common reason
Ginkgo reviewers request changes. Use the matching section (a PR can match
several) as a completeness check against the diff; a missing item is usually
a **required** finding unless noted otherwise. Section numbers (§) refer to
`checklist.md`.

## Contents
- New algorithm or LinOp
- Bug fix
- Interface or behavior change
- Kernel / backend work
- Distributed (MPI) functionality
- Build system & CI
- Benchmarks
- Documentation, examples & releases

---

## New algorithm or LinOp
(solver, preconditioner, factorization, multigrid, stopping criterion, matrix
format, reordering)

- **Core class** in `core/` + public header in `include/ginkgo/core/...`,
  structured like a comparable existing class.
- **Kernels** declared in the `*_kernels.hpp` header, registered with
  `GKO_REGISTER_OPERATION`, implemented for every backend or stubbed with
  `GKO_NOT_IMPLEMENTED`, built like the other files of that kind.
- **Tests at every level** (§3): core tests (factory, parameters, dynamic
  type — "The core tests seem to be missing", #1985), reference tests,
  backend tests against reference, and for solvers the generic tests in
  `test/solver/solver.cpp` including `will_not_allocate()`.
- **File config**: a `LinOpFactoryType` entry in
  `core/config/config_helper.hpp`, a registration in
  `core/config/registry.cpp`, the parse function, and tests in
  `core/test/config/<kind>.cpp`; parameter names consistent with existing
  config keys ("need to add the corresponding config setup", #1951).
- **`test/test_install/test_install.cpp`** exercises the new public type
  (#1824, #2016).
- **Documentation**: what it computes, when to use it, its drawbacks, and a
  literature reference (DOI preferred); all factory parameters documented,
  non-standard ones with a reference.
- **Changelog** entry on the wiki; new contributor → `contributors.txt`.
- Examples are optional; reviewers prefer few examples (#1769).

## Bug fix

- A test that **reproduces the original bug** and fails without the fix
  (#1877). A fix without a test needs a reason (e.g. only reproducible on
  hardware not in CI).
- **Search for the same bug elsewhere**: other backends (DPC++ is easy to
  forget, #2156), sibling classes, batch variants. Fix them too, or open and
  link an issue.
- Minimal; refactorings go in a separate PR.
- If CI doesn't cover the affected configuration, say how it was verified.
- `is:bugfix` label; changelog entry if users could have hit it.

## Interface or behavior change

- **Is it allowed now?** Read `VERSION` in the `project(Ginkgo ...)` call in
  `CMakeLists.txt`. While it is a new major version (X.0.0), interface breaks
  are allowed; deprecating instead is still preferred where it is cheap
  (#2017). Otherwise deprecate (`GKO_DEPRECATED("use X instead")`) and keep
  the old API working (#1934, #2017, #2024).
- `is:interface-breaking` label.
- An entry in `INTERFACE_CHANGE.X.md` (X: the major version) describing what
  changed and **how users must adapt their code** (#1998, #2060).
- **Default behavior changes** are breaks in spirit: flag silent changes and
  ask for changelog "behavior change" notes (#1783).
- Would it break known downstream users (MFEM, OpenFOAM, …) (#2001)?
- Prefer the most user-friendly migration path even when breaking is allowed.

## Kernel / backend work

- Consistent behavior and naming across `reference`, `omp`, `cuda`, `hip`,
  `dpcpp`; shared CUDA/HIP code in `common/cuda_hip/`, unified kernels in
  `common/unified/`.
- Backend tests against reference with sizes larger than the warp/subgroup
  size, covering half/bfloat16/complex where instantiated.
- `device_type<T>` for value types on device; memory through the executor;
  workspace reuse instead of per-call allocation.
- No implicit synchronization assumptions; atomics justified; async copies on
  the right stream.
- Kernel modules must not instantiate polymorphic Ginkgo classes (circular
  dependency check `GINKGO_CHECK_CIRCULAR_DEPS`).
- Performance-motivated changes come with measurements.

## Distributed (MPI) functionality

- Reuse existing building blocks (`RowGatherer`, `index_map`, collective
  communicators) instead of hand-rolled communication (#2047).
- Naming: `diag`/`off_diag` rather than `local`/`non_local` for matrix parts
  (#2053); option names match the non-distributed counterparts (#2162).
- Device vs host buffers, GPU-aware MPI handling, request lifetimes, no
  avoidable collectives.
- Portability across MPI implementations (an MPICH-only failure was missed
  once because CI covered only one implementation, #1875).
- New features usually come with scaling/performance plots.

## Build system & CI

All of §6 applies, plus:
- `GINKGO_` variables, `ginkgo_` functions.
- New options documented in `INSTALL.md`.

## Benchmarks

- Benchmark output changes must be reflected in `benchmark/test/reference/*`
  (regenerate with the `benchmark_test_regenerate` target), and the author
  should explain every diff in those files (#1819, #1916).
- Options and names consistent with the library and across benchmarks (e.g.
  `spgemm_mode` in the distributed and non-distributed sparse BLAS
  benchmarks, #2162).
- Whether `benchmark/` warrants less rigor is disputed among reviewers ("not
  part of our release" vs "it will become a permanent solution", #2162) —
  design concerns are usually raised but not blocking.

## Documentation, examples & releases

- Wording precise and consistent; no internal details; links and versions
  correct.
- Examples: a `doc/` folder like existing examples (tooltip, short-intro,
  results.dox, kind, intro.dox, builds-on) and an entry in
  `doc/examples/examples.hpp.in`.
- Release PRs (`[release]` prefix): changelog sections (behavior changes,
  deprecations, improvements, fixes) polished; usually approved quickly.
- Docs-only PRs can skip the full CI (`1:ST:skip-full-test`, or
  `1:ST:SKIP_ALL_CI` for cosmetic changes).
