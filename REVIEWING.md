# Reviewing Ginkgo changes

The checks a reviewer, human or agent, runs against a Ginkgo diff. This is not
a style guide: formatting is enforced by pre-commit, and naming and
documentation conventions are in [CONTRIBUTING.md](CONTRIBUTING.md). Agents
apply this file through the `ginkgo-code-review` skill.

## How to use this file

- Check the diff against every rule whose scope matches the changed files.
- Report each finding with its severity, `file:line`, the rule ID, the impact
  and a fix or a question that settles it, most severe first.
- `critical`: must be addressed before merging. `important`: must be
  addressed or answered with a reason. `suggestion`: optional.
- Do not flag code the diff does not touch, unless the diff makes it worse.
- Do not flag what pre-commit (clang-format, gersemi, typos) or the CI checks
  already enforce.
- Things outside the rules are fine to raise too, as long as they name a
  concrete consequence.

## Writing review comments

- One issue per comment, attached to the line it is about.
- State the consequence (wrong result, crash on GPU, link error without a
  backend, API break), not only the preference.
- Propose the fix, or ask the one question whose answer settles it.
- Say whether it blocks the merge or can be a follow-up; follow-ups go into an
  issue rather than growing the PR.
- Keep it short; link to the rule ID instead of restating it.

## Rule format

```markdown
## <area>.<slug> (<severity>, <scope>)

<!-- provenance (optional):
  #<introducing PR>→#<fixing PR> <short note>;
  review feedback on #<PR> <short note>;
-->

<3-8 lines: what to flag in a diff, why it slips past CI or review,
when it is acceptable, the fix>
```

- Areas, in this order: `arch`, `build`, `correctness`, `numerics`, `api`,
  `abi`, `perf`, `test`, `docs`.
- Scope: the files or kinds of diffs the rule applies to.
- Provenance is an HTML comment for maintainers, left out when a rule has no
  historical source.
- A rule whose pattern a grep could find ends with "Candidate for a
  pre-commit grep."
- New rules are added with the `ginkgo-add-review-check` skill, which
  validates them before they go in.

## Interface changes

During a major-version cycle (currently 2.0 on `develop`), API and ABI breaks
are allowed but must be recorded in `INTERFACE_CHANGE.2.md` (in general
`INTERFACE_CHANGE.<major>.md`) with migration advice where the functionality
still exists. Outside a major-version cycle, the interface must not break:
deprecate first and keep the old interface until the next major version. The
rules flag unrecorded breaks, not breaks as such.

## Rules

## arch.polymorphic-object-in-kernel-module (critical, reference/ omp/ cuda/ hip/ dpcpp/ common/)

Flag any `::create`, `build()`, `.on(exec)` or `clone()` of a LinOp, factory
or other polymorphic object inside the kernel modules. Kernel libraries must
not depend on `core`; call other kernels directly instead (e.g.
`kernels::GKO_DEVICE_NAMESPACE::csr::spmv` rather than a `Csr` object). Only
the `no-circular-deps` GitLab job (`GINKGO_CHECK_CIRCULAR_DEPS=ON`) detects
this, and it runs only in full pipelines.

## arch.missing-kernel-stub (critical, new or changed kernel declarations)

When a diff adds a `GKO_DECLARE_*` kernel macro to a `*_kernels.hpp` or
changes its template parameters, check that
`core/device_hooks/common_kernels.inc.cpp` has the matching
`GKO_STUB_...` line (and the header include for a new kernel file). Builds
with every backend enabled never compile the stubs, so the omission only
shows up as a link error in configurations without some backend.

## arch.mpi-in-backend-file (critical, .cu .cuh .hip.cpp .dp.cpp and kernel modules)

Flag `#include <mpi.h>`, `include/ginkgo/core/base/mpi.hpp` or any MPI call in
backend or kernel files. The backend libraries are not linked to MPI and the
device compilers are not given its include paths, so this breaks GPU builds
with MPI and couples the backends to MPI. Keep communication in
`core/distributed`; kernels take arrays and views. Candidate for a pre-commit
grep.

## build.incomplete-instantiation (important, new templates and kernels)

New class templates and kernels must be instantiated through the
`GKO_INSTANTIATE_FOR_EACH_*` macro matching their template parameters (and
the matching `GKO_STUB_*`), never with hand-written type lists. Half and
bfloat16 are only built in some configurations (and disabled on MSVC), so a
missing or extra instantiation shows up late as a link or compile error in one
CI job. If a type cannot be supported, exclude it with the existing macro
variants and say why.

## correctness.host-access-to-device-data (critical, core/ and include/ginkgo/)

Flag host code that reads or writes through a pointer from
`get_data()`, `get_values()` or a view of an object whose executor may be a
GPU (`array[i]`, `ptr[i]`, `*ptr`). Use `get_element` from
`core/base/array_access.hpp`, copy to `exec->get_host()` first, or run a
kernel. CPU-only builds and the reference and OpenMP tests pass because the
memory is host memory; only GPU runs crash or read garbage.

## correctness.mpi-without-stream-sync (critical, core/distributed/ and MPI code)

When device data produced by a kernel is passed to MPI (send buffers,
`all_reduce` inputs), the kernel must have finished first: record an event
and call `ev->synchronize()` as in `core/distributed/row_gatherer.cpp`, or
synchronize the executor. GPU-aware MPI reads the buffer directly, so a
missing sync is an intermittent race that CPU-only tests never see (see the
fix in `core/distributed/assembly.cpp`).

## correctness.empty-and-degenerate-input (important, new kernels, launch code and algorithms)

Check what new kernels and algorithms do with zero rows or columns,
`nnz == 0`, empty rows, a single row, and empty batches or level lists. GPU
launches with a zero-size grid fail (existing code guards them with
`if (grid_size > 0)`), offsets on null pointers are undefined, and divisions
by a size produce NaN. Tests rarely cover these sizes; ask for a test with an
empty input when the diff adds a kernel.

## numerics.complex-semantics (important, kernels and algorithms over ValueType)

In code templated on the value type, check complex handling: `abs` versus
`squared_norm`, `conj` on the first argument of dot products and in
transposes, `remove_complex<ValueType>` for norms, tolerances and other real
quantities, and comparisons only on real values. Device tests usually run
with a real `value_type`, so complex mistakes pass CI unless a typed reference
test covers complex types.

## api.internal-in-public-header (important, include/ginkgo/)

Flag helpers, traits or types added to an installed header that users are not
meant to call, unless they are in a `detail` namespace or marked
`@internal`. Everything in `include/ginkgo` is installed, included by
`ginkgo.hpp` and becomes part of the API and ABI that later changes have to
respect. Move implementation details to a `core/` header when only the
library needs them.

## api.missing-config-registration (important, new solvers, preconditioners, factorizations, multigrid)

A new `LinOpFactory` class needs file-config support: a `LinOpFactoryType`
entry in `core/config/config_helper.hpp`, a key in `generate_config_map` in
`core/config/registry.cpp`, the parse entry, the config writer entries and
tests in `core/test/config`. No test fails when it is missing, because the
config tests only cover registered types. Acceptable if the PR states why the
class is not configurable.

## abi.unrecorded-interface-break (important, include/ginkgo/)

Flag API or ABI breaks in installed headers: removed or renamed classes,
functions or parameters, changed signatures or defaults, added or reordered
data members or virtual functions in existing classes. During a major-version
cycle each break needs an entry in `INTERFACE_CHANGE.2.md` with migration
advice; outside one, a deprecation instead. The ABI workflow only reports and
never fails, so nothing else catches it. Recorded breaks are fine.

## test.reference-and-device-coverage (important, new or changed kernels)

A new or changed kernel needs a reference test on a tiny input with
hand-checkable results (`reference/test`) and a device test in `test/` that
compares the backend against reference on inputs larger than a GPU warp or
wavefront, with uneven sizes. A bug fix needs a test that fails without it.
No CI check counts tests per kernel. See the `ginkgo-test` skill.

## docs.agent-files-out-of-sync (important, diffs that rename, move or remove documented things)

When a diff renames, moves or removes files, directories, macros, CMake
options, test helpers or classes, or changes a documented workflow, check
`AGENTS.md`, `REVIEWING.md` and `.agents/skills` for descriptions that are now
wrong and ask for them to be updated (the `ginkgo-sync-agent-files` skill
lists which file describes what). The `agent-files` CI check only catches
names that no longer exist, not workflows that changed.

## docs.public-api-undocumented (suggestion, include/ginkgo/)

New public classes, functions and factory parameters need Doxygen comments
(`@brief`, `@param`, `@tparam`, `@return`), written with `@` commands; `\` is
only for LaTeX formulas (`\f$ ... \f$`). Doxygen warnings do not fail any CI
job, so gaps go unnoticed.
