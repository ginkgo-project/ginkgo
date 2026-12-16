---
name: ginkgo-new-algorithm
description: Add a new Ginkgo class end to end - a solver, preconditioner, matrix format, factorization or multigrid component - by copying the nearest existing class. Use when creating a new LinOp or LinOpFactory, or when changing the factory parameters or file-config support of one.
---

# Adding a solver, preconditioner, format or factorization

Copy the nearest existing class and rename it; do not start from scratch. The
worked example is the solver `Cgs`; the differences for other kinds are listed
at the end. Kernels follow the `ginkgo-new-kernel` skill and tests the
`ginkgo-test` skill.

## Files for a new solver `<Name>` modeled on `Cgs`

Find every place the model is wired in with
`git grep -n -w -e Cgs -e cgs -e cgs_kernels`, then create or edit:

| What | Files |
|---|---|
| public header | `include/ginkgo/core/solver/<name>.hpp` (from `include/ginkgo/core/solver/cgs.hpp`) |
| core implementation | `core/solver/<name>.cpp` (from `core/solver/cgs.cpp`) |
| kernel declarations | `core/solver/<name>_kernels.hpp` |
| kernels | `reference/solver/<name>_kernels.cpp`, and `common/unified/solver/<name>_kernels.cpp` or backend-specific files (where the model's kernels live) |
| kernel stubs | `core/device_hooks/common_kernels.inc.cpp` (include + namespace block) |
| CMake sources | `core/CMakeLists.txt`, `reference/CMakeLists.txt`, `common/unified/CMakeLists.txt` (and any backend lists the model's kernels are in) |
| config: read | `core/config/config_helper.hpp`, `core/config/registry.cpp`, `core/config/solver_config.cpp` |
| config: write | `core/config/write_config.cpp`, `core/config/write_helper.hpp`, `core/config/write_solver.cpp` |
| tests | `core/test/solver/<name>.cpp`, `reference/test/solver/<name>_kernels.cpp`, `test/solver/<name>_kernels.cpp`, each with its `CMakeLists.txt` line |
| config tests | `core/test/config/solver.cpp`, `core/test/config/write_config.cpp` |
| install test | `test/test_install/test_install.cpp` |

Do not create or edit an umbrella header: `ginkgo.hpp` is generated from all
headers under `include/ginkgo` by `cmake/generate_ginkgo_hpp.cmake`, so the
new header is picked up automatically.

## 1. Public header

- Class template over `ValueType` (and index types if needed), with
  `GKO_ASSERT_SUPPORTED_VALUE_TYPE;` and Doxygen (`@brief`, `@tparam`,
  `@ingroup solvers`) describing the method and citing its source.
- Factory parameters: solvers derive `struct parameters_type` from
  `enable_preconditioned_iterative_solver_factory_parameters` (copy the
  model's) and add their own with
  `GKO_FACTORY_PARAMETER_SCALAR(name, default)`,
  `GKO_FACTORY_PARAMETER_VECTOR` or `GKO_DEFERRED_FACTORY_PARAMETER`. Other
  classes use `GKO_CREATE_FACTORY_PARAMETERS(parameters, Factory) { ... };`
  (e.g. `include/ginkgo/core/preconditioner/jacobi.hpp`).
- `GKO_ENABLE_LIN_OP_FACTORY(<Name>, parameters, Factory);` and
  `GKO_ENABLE_BUILD_METHOD(Factory);`.
- `static parameters_type parse(const config::pnode&, const config::registry&,
  const config::type_descriptor& = ...)` for file configs.
- Iterative solvers: a `workspace_traits<<Name><ValueType>>` specialization with
  one `constexpr static int` slot per workspace vector, scalar and array,
  copied from the model and renamed.

## 2. Core implementation

In `core/solver/<name>.cpp`:

- `GKO_REGISTER_OPERATION` for each kernel, in `namespace <name> { namespace {`.
- `parse()`: `config::config_check_decorator` plus `common_solver_parse` and
  one `get_value` per extra parameter; every factory parameter must be
  parseable.
- `apply_impl`: `precision_dispatch<ValueType>` from
  `core/base/dispatch_helper.hpp`, as the model does, then
  `this->setup_workspace()` and the `GKO_SOLVER_VECTOR`, `GKO_SOLVER_SCALAR`,
  `GKO_SOLVER_ONE_MINUS_ONE` and `GKO_SOLVER_STOP_REDUCTION_ARRAYS` macros from
  `core/solver/solver_boilerplate.hpp`, then the iteration loop calling
  `exec->run(<name>::make_step_1(...))`.
- The `workspace_traits` member functions (names, scalars, vectors).
- Explicit instantiation at the end:
  `GKO_INSTANTIATE_FOR_EACH_VALUE_TYPE(GKO_DECLARE_<NAME>);` and the same for
  the traits.

## 3. Kernels

Follow `ginkgo-new-kernel` for each step kernel: declarations in
`core/solver/<name>_kernels.hpp`, reference, unified or backend-specific
implementations, stubs. Put them in the same modules as the model's kernels.

## 4. File-config support

Reading:

1. `LinOpFactoryType` in `core/config/config_helper.hpp`: add `<Name>` to the
   enum.
2. `core/config/registry.cpp`, `generate_config_map()`: add
   `{"solver::<Name>", parse<LinOpFactoryType::<Name>>}`.
3. `core/config/solver_config.cpp`: add the header include and
   `GKO_PARSE_VALUE_TYPE(<Name>, gko::solver::<Name>);`.

Writing (turning a factory back into a config):

4. `core/config/write_helper.hpp`: include and
   `GKO_DECLARE_WRITER_VALUE_TYPE(solver::<Name>);`.
5. `core/config/write_solver.cpp`: `GKO_WRITE_COMMON_SOLVER(<Name>);` if only
   common solver parameters exist; otherwise a writer for each extra
   parameter, mirroring `parse()`.
6. `core/config/write_config.cpp`: include and
   `try_write_value_type<solver::<Name>>(factory, result) ||`.

Tests in `core/test/config`: wire the new class in exactly where the model
appears (`git grep -n Cgs core/test/config`):

- `core/test/config/solver.cpp`: a test struct and type-list entry, setting
  each extra parameter in both the config and the expected factory;
- `core/test/config/write_config.cpp`: the write case and type-list entries.

## 5. Tests and the rest

- `core/test/solver/<name>.cpp`: factory, parameters, workspace, copy/move,
  apply sizes (no kernels).
- `reference/test/solver/<name>_kernels.cpp`: each kernel on tiny inputs, and
  whole solves on small systems with known solutions.
- `test/solver/<name>_kernels.cpp`: each kernel against reference.
- Generic solver suites: add the solver to `test/solver/solver.cpp` (and
  `test/mpi/solver/solver.cpp` if it supports distributed vectors).
- `test/test_install/test_install.cpp`: a block like the model's
  (`check_solver<Solver>(exec, A_raw, b, x);` for solvers), so the installed
  headers are known to compile.
- Optional: the solver list of `benchmark/solver/solver_common.hpp`, an
  example in `examples/`.
- Changelog: user-visible, so a wiki changelog entry (described in the PR).

## Interface changes

A new class is not a break. Changing an existing public header, factory
parameter or default is: during the 2.0 cycle, record it in
`INTERFACE_CHANGE.2.md` with migration advice; outside a major cycle,
deprecate first and keep the old interface. Any changed factory parameter
also needs its `parse()`, writer and config tests updated.

## Other kinds of classes

- Preconditioner: model on the nearest one (e.g. `Jacobi`, `Isai`, `Sor`);
  `generate()` builds it from the system matrix; config in
  `core/config/preconditioner_config.cpp` (`GKO_PARSE_VALUE_AND_INDEX_TYPE`)
  and `core/config/write_preconditioner.cpp`; tests under
  `preconditioner/`.
- Factorization: model on `Ilu`, `Ic` or `ParIlu`; config in
  `core/config/factorization_config.cpp` and
  `core/config/write_factorization.cpp`.
- Multigrid coarsening: model on `Pgm` or `Pmis`; config in
  `core/config/multigrid_config.cpp` and `core/config/write_multigrid.cpp`.
- Matrix format: model on the nearest format (e.g. `Ell`, `Sellp`); needs
  read/write of `matrix_data`, conversions to and from `Csr` and `Dense`,
  device views, kernels for apply and conversions, and no config entries.
- Distributed classes: see `ginkgo-distributed`. Batched classes: see
  `ginkgo-batched`.

## Checklist

- [ ] Header, implementation, kernels, stubs, CMake lists
- [ ] Config read and write, with tests in `core/test/config`
- [ ] Core, reference and device tests; generic solver suites
- [ ] `test/test_install/test_install.cpp`
- [ ] `INTERFACE_CHANGE.2.md` entry if an existing interface changed
- [ ] Changelog entry described in the PR
- [ ] Built and tested in the lean configuration (`ginkgo-build`); untested
      backends named
