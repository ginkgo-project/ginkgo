# Reviewing Ginkgo changes                         {#reviewing_ginkgo}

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
- Do not flag code the diff does not touch, unless the diff makes it worse or
  is a bug fix that leaves the same bug in another backend or sibling class.
- Do not flag what pre-commit (clang-format, gersemi) or the CI checks
  (typos, the agent-files check) already enforce.
- Things outside the rules are fine to raise too, as long as they name a
  concrete consequence.

## Writing review comments

- One issue per comment, on the line it is about; most comments here are one
  or two sentences.
- For a small local fix, attach it as a GitHub suggestion block.
- When intent is unclear, ask the question that settles it and say what you
  would do otherwise ("Can this be empty? Otherwise assert here.").
- For correctness, memory, API or performance issues, state the consequence;
  for naming and documentation a short proposal is enough.
- Point to the existing convention or sibling code instead of restating it.
- Prefix optional points with `nit:`; they do not block the merge.
- Keep unrelated changes out of the PR: agree on a separate PR or an issue.
- Use "Request changes" only for defects that must be fixed before merging;
  everything else is a comment.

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

## build.preprocessor-branch-not-built (important, diffs adding #if or #ifdef branches)

<!-- provenance:
  #1435→#1525 the pre-C++17 branch of the run dispatch used std::result_of
  where std::result_of_t was needed; no CI job compiled that branch;
  review feedback on #1827:
  https://github.com/ginkgo-project/ginkgo/pull/1827#discussion_r2048611994;
-->

When a diff adds or edits code under `#if` or `#ifdef` on the language
standard, compiler, backend or optional dependency (`__cplusplus`,
`_MSC_VER`, `__CUDACC__`, `GINKGO_BUILD_MPI`), read that branch as if it were
compiled: most CI jobs build only one side, so a typo or a wrong type there
passes CI. Check it matches the other branch (names, types, `_t` aliases) and
report a mismatch. If the branch looks correct, asking which CI job builds it
is a suggestion, not a finding.

## correctness.host-access-to-device-data (critical, host code in core/, include/ginkgo/, common/, cuda/, hip/ and dpcpp/)

<!-- provenance:
  #2178 the logger printed vector values by reading device memory on the host;
-->

Flag host code that reads or writes through a pointer from
`get_data()`, `get_values()` or a view of an object whose executor may be a
GPU (`array[i]`, `ptr[i]`, `*ptr`). In kernel files, host code is the code
around the launches, e.g. `row_ptrs[num_rows]` for the nonzero count or an
`array` built from a pointer range; `GKO_KERNEL` lambdas and `__global__` or
`__device__` functions run on the device. Use `get_element`,
`exec->copy_val_to_host` or a copy to `exec->get_host()`. Reference and OpenMP
tests pass because the memory is host memory; only GPU runs crash.

## correctness.mpi-without-stream-sync (critical, core/distributed/ and MPI code)

When device data produced by a kernel is passed to MPI (send buffers,
`all_reduce` inputs), the kernel must have finished first: record an event
and call `ev->synchronize()` as in `core/distributed/row_gatherer.cpp`, or
synchronize the executor. GPU-aware MPI reads the buffer directly, so a
missing sync is an intermittent race that CPU-only tests never see (see the
fix in `core/distributed/assembly.cpp`).

## correctness.empty-and-degenerate-input (important, new kernels, launch code and algorithms)

<!-- provenance:
  #1275→#1632 the mean divided by a local size that is zero on empty ranks;
  #2101 empty inputs to Jacobi and vendor calls;
-->

Check what new kernels and algorithms do with zero rows or columns,
`nnz == 0`, empty rows, a single row, and empty batches or level lists. GPU
launches with a zero-size grid fail (existing code guards them with
`if (grid_size > 0)`), offsets on null pointers are undefined, and divisions
by a size produce NaN. Tests rarely cover these sizes; ask for a test with an
empty input when the diff adds a kernel.

## correctness.collective-skipped-on-some-ranks (critical, core/distributed/ and MPI code)

<!-- provenance:
  #1269→#1605 communicate() returned early when the non-local part was empty;
  review feedback on #2099:
  https://github.com/ginkgo-project/ginkgo/pull/2099#discussion_r4154084354;
-->

MPI collectives (`all_to_all_v`, `i_all_to_all_v`, `all_reduce`, neighborhood
collectives) must be called on every rank of the communicator. Flag an early
`return`, `throw`, `continue` or `if` that skips one under a rank-local
condition: an empty local or non-local part, a null member, zero local rows
after repartitioning. The other ranks then hang; tests with balanced
partitions never see it. Keep the call with zero counts instead (e.g. an
empty non-local matrix rather than a null pointer).

## correctness.reinterpret-cast-of-memory (critical, all code)

<!-- provenance:
  #1438→#1578 the batched logger split a byte workspace into int and real
  arrays at an offset that misaligned the real values;
  #1903 fixed type punning through reinterpret_cast;
  review feedback on #1708:
  https://github.com/ginkgo-project/ginkgo/pull/1708#discussion_r1818603471;
-->

When a diff carves typed arrays out of a byte buffer with `reinterpret_cast`
(e.g. a workspace `array<char>`), check every sub-array starts at a multiple
of its type's alignment: `double` values placed after `n` `int`s are
misaligned for odd `n` and crash on GPUs, while x86 CPUs tolerate it. Round
offsets up or order the arrays by decreasing alignment. Reading one type's
bits as another through `reinterpret_cast` is undefined behavior; use
`std::memcpy`.

## correctness.derived-object-drops-state (important, transpose, clone, copy, move and conversion code)

<!-- provenance:
  #1088→#1641 LowerTrs/UpperTrs transpose() dropped the new algorithm parameter;
  #1088→#1812 Ir move assignment read parameters after moving them;
  #349→#2124 SparsityCsr transpose dropped the stored value;
  #2005→#2159 a copy constructor written as an assignment kept no executor;
  review feedback on #2042:
  https://github.com/ginkgo-project/ginkgo/pull/2042#discussion_r4627103319;
-->

When a diff adds a factory parameter or member, check every function that
builds an object from an existing one: `transpose()` and `conj_transpose()`
that rebuild a factory from a hand-picked list of `with_*` calls, copy and
move constructors and assignments, `clone`, conversions, permute and
submatrix methods. Each must carry the new state, and a move must not read a
member of `other` after moving it out. Tests rarely compare every parameter
of a transposed or moved object; ask for one.

## correctness.advanced-apply-overwrites-x (important, solvers and preconditioners)

<!-- provenance:
  #981 #982 #1289→#2217 Ir, Multigrid and Chebyshev prepared the initial
  guess in x before x was used for beta * x;
  review feedback on #2149:
  https://github.com/ginkgo-project/ginkgo/pull/2149#discussion_r4410997352;
-->

In an advanced apply (`apply(alpha, b, beta, x)`, computing
`alpha * op(b) + beta * x`) the input value of `x` is needed for `beta * x`.
Flag code that writes to `x` before that, e.g. `prepare_initial_guess(b, x,
guess)` or iterating in `x`; work on a clone and combine at the end. Tests
with `beta = 0` or a zero `x` pass anyway. Check every solver the code was
copied to.

## correctness.assumed-common-stride (important, unified kernels and their callers)

<!-- provenance:
  #1239→#1656 GCR initialization passed default_stride(residual) although the
  residual's stride differs from b's;
-->

`run_kernel_solver` takes one stride, and `default_stride(x)` tells it to use
that stride for `x`. Flag `default_stride` on a matrix that was not created
with exactly that stride: a workspace or output vector created separately, a
submatrix view or a user-provided input. Pass the matrix itself (with
`run_kernel`) instead. Tests usually create all vectors alike, so they pass.

## correctness.grid-dimension-limit (important, GPU launch code)

<!-- provenance:
  #833→#2074 the column reduction launched ceildiv(cols, warp_size) blocks in
  grid y without the 65535 limit;
-->

GPU grids are limited per dimension (y and z at most 65535 on CUDA and HIP).
Flag a grid dimension computed directly from a problem size, such as
`dim3(1, ceildiv(cols, warp_size))`, without clamping, and ask for a
grid-stride loop over the rest, as `max_grid_y` does in
`common/cuda_hip/base/kernel_launch_reduction.hpp`. Tests use small sizes,
so the launch only fails on large inputs.

## correctness.throwing-destructor (important, all code)

<!-- provenance:
  #1792→#2101 config_check_decorator's destructor threw during unwinding,
  which terminates;
  #1792→#2137 the same destructor leaked;
-->

Flag destructors declared `noexcept(false)` or that can throw (validation or
cleanup that throws). Throwing while another exception propagates calls
`std::terminate`, and the throw skips the rest of the cleanup. Do the check in
an explicit function instead; if a destructor must report, skip it when
`std::uncaught_exceptions() > 0`. Error-path tests rarely raise two
exceptions at once.

## correctness.data-shared-between-threads (critical, GPU kernels, unified kernels and OpenMP code)

<!-- provenance:
  #1058→#1850 lanes of the sync-free LU read values other lanes wrote with no
  warp.sync() in between;
  pre-GitHub CSR scan→#2156 and #1542→#2221 __restrict__ on buffers threads
  exchange across barriers;
  #933→#1743 plain writes racing in an OpenMP kernel;
-->

Flag data one thread writes and another reads without a barrier, (sub)warp
sync or atomic in between: lanes of a warp do not run in lockstep, so each
write-then-read through shared or global memory needs `warp.sync()` or
`__syncthreads()`, and OpenMP threads or unified-kernel work items need
atomics or a reduction. Also flag `__restrict__` on a buffer threads exchange
across a barrier: the compiler may keep stale values in registers (see the
notes in `common/cuda_hip/components/reduction.hpp`). CPU tests and small
inputs rarely show these races.

## numerics.complex-semantics (important, kernels and algorithms over ValueType)

<!-- provenance:
  #861→#1678 swapped operands of compute_conj_dot conjugated the wrong vector;
  #2034→#2096 a kernel took a real parameter as double instead of
  remove_complex<ValueType>;
-->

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

Flag API breaks in installed headers: removed or renamed classes, functions
or parameters, changed signatures, defaults or behavior, new pure virtual
functions in classes users derive from. During a major-version cycle each
needs an entry in `INTERFACE_CHANGE.2.md` with migration advice; outside
one, a deprecation, and added data members or virtual functions in existing
classes are ABI breaks too. Pure additions (a class, function or factory
parameter) need no entry, and recorded breaks are fine. The ABI workflow
only reports and never fails, so nothing else catches these.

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
