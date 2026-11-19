# Ginkgo review checklist

Detailed checks behind the review passes in `SKILL.md`, each from comments
Ginkgo reviewers actually made (PR numbers are examples). Items marked
*(single PR)* came up only once — weaker conventions, phrase them as
suggestions.

## Contents
1. Correctness & numerics
2. API & design
3. Tests
4. Documentation
5. Consistency & Ginkgo utilities
6. Portability, build & CI
7. Performance
8. Hygiene & style
9. Process

---

## 1. Correctness & numerics

- **Empty and degenerate inputs**: 0×n / n×0 operators (their data pointer can
  be `nullptr`, so a `nullptr` check is not an emptiness check, #1756), size-0
  arrays, single-row/column cases.
- **Invalid indices**: lookups returning `invalid_index<IndexType>()` must not
  be used to index memory (#1766).
- **Division by zero / breakdown**: zero diagonal entries, zero `beta`/`rho`,
  zero norms. Ask what happens; suggest a guard, backed by literature or by
  how hypre handles the case (#1824, #2035).
- **Apply semantics**: advanced apply computes `x = alpha * op(b) + beta * x`.
  Check that `x` isn't overwritten before `beta * x` is used (#2149), that
  `alpha`/`beta` aren't swapped (#2104), and that argument order didn't flip in
  a refactor (`(other, this)` vs `(this, other)`, #2005).
- **Executor checks**: `ReferenceExecutor` derives from `OmpExecutor`, so a
  `dynamic_cast` to `OmpExecutor` also matches the reference executor; and a
  missing check may trigger for CUDA/HIP/DPC++ (#1855).
- **Concurrency**: OpenMP data races, reliance on implementation details such
  as an implicit `__syncwarp` (#1850), memory visibility in unified kernels,
  correct use of atomics.
- **Lifetimes**: pointers into arrays declared in an inner scope (#2034),
  `noexcept` move constructors delegating to non-`noexcept` code (#1995),
  references to temporaries, stale cached values after modification (#2145).
- **Precision**: half and bfloat16 paths, complex values (`device_type<T>` on
  device), mixed-precision conversions; the `_BASE` instantiation macros skip
  half and bfloat16 — only for code that deliberately doesn't support them
  (#1736).
- **Distributed/MPI**: device vs host buffers (GPU-aware MPI or not), request
  lifetime for non-blocking calls, unnecessary collectives (#2104).
- **Copy-paste**: when a function was cloned from a sibling, compare them side
  by side; typos in macro names and missing commas in name lists (#1838) slip
  through.

## 2. API & design

- **Public surface**: "Do these new functions need to be public?" (#1764).
  Prefer `protected` + `friend` over widening access (#1882); private
  constructors with `create`; internal traits in `detail`.
- **Public headers** (`include/ginkgo/...`) must not include private headers;
  move implementation into `.cpp` files (#2047, #2073).
- **Parameter passing**: `ptr_param<T>` (or a bare pointer) for LinOp
  arguments, not references (#1995); pass small values by value (#1988).
- **Return types and attributes**: `const` returns to prevent accidental
  mutable access (#1846, #1951 — can be relaxed later without a break);
  `[[nodiscard]]` on results that must not be dropped (#1875); `noexcept`
  must be truthful.
- **Placement**: `core/` for backend-independent logic; `common/unified/` only
  for unified kernels — not general headers or atomics (#1743, #1820);
  `common/cuda_hip/` for code shared by CUDA and HIP. Kernel modules must not
  create instances of polymorphic Ginkgo classes (circular dependency, see
  CONTRIBUTING.md); compose in `core` instead.
- **Abstractions**: reuse existing components (in distributed code:
  `RowGatherer`, `index_map`, collective communicators) instead of new ones
  (#2047). New wrapper types must earn their place — "this type is unnecessary
  and obfuscates what is actually happening" (#1811). Extract repeated logic
  (mixins, helpers) rather than duplicating it.
- **Generality**: a feature added to one solver may belong in all comparable
  ones (CG, BiCGSTAB, …) (#2149); options should not hard-wire one use case
  (#1845).
- **Compatibility**: no interface breaks outside major releases (how to tell:
  "Interface or behavior change" in `change-types.md`); otherwise deprecate
  with `GKO_DEPRECATED` before removing (#2024); changing a default is a break
  in spirit — "changes the default behavior … perhaps in a 'silent' way"
  (#1783).
- **Expensive input validation** goes behind a `skip_*` factory flag, like
  `skip_sorting` (#1985, *single PR*).

## 3. Tests

- **Levels**:
  - `reference/test/...` — tiny, hand-verifiable data (≤ 5×5) so the result
    can be checked exactly.
  - `core/test/...` — factory, parameters, dynamic types, error checks.
  - `test/...` (shared backend tests) or backend-specific tests — compare
    against the reference executor with sizes larger than the warp/subgroup
    size.
  - `core/test/config/...` for file-config support, and
    `test/test_install/test_install.cpp` for new public types.
- **AAA layout**: Arrange, Act, Assert separated by single blank lines, no
  other blank lines, a single Act section. Reviewers block on this (#1934,
  #1999, #2016, #2092).
- **Meaningful**: the test has assertions (#1820), exercises the changed code
  path (#1836 — a `std::find` over an empty range checks nothing), fails
  without the fix (#1877), and its name describes current behavior rather than
  old behavior (#2101). Remove redundant tests.
- **Expected values**: compare with a known exact solution (e.g. build `b`
  from a chosen `x`) rather than with another solver's output (#1999).
- **Tolerances**: expressed as `r<value_type>::value` times a small factor;
  large factors get challenged ("2000 times of CG test", #1824; "danger of
  letting even bad coarsening pass", #2104); exactly `0` for kernels that only
  copy data (#1838); skip checks that are meaningless in bfloat16/half rather
  than loosening them until they pass (#1825).
- **Determinism**: no flaky random checks — fixed seeds, deterministic data.
- **Coverage of variants**: typed tests across value/index types; advanced
  apply as well as plain apply (#2149); padding/stride cases; no-throw cases.
- **Solvers must not allocate on repeated applies**: see
  `ApplyDoesntAllocateRepeatedly` and `will_not_allocate()` in
  `test/solver/solver.cpp`; disabling it needs a justification (#1908).

## 4. Documentation

- Doxygen on every new public class, function, parameter, template parameter
  and enum value; document all outputs (e.g. a returned `gko::dim<2>`, #1772)
  and thrown exceptions (`@throws`, #2116).
- Doxygen syntax: `@` for commands, `\` only for LaTeX (`\f$ … \f$`); two
  spaces (or a line break) after `@param name`; `@internal` for developer
  notes. Within an existing file, matching its established style may win
  (#2092).
- Algorithms: explain motivation and drawbacks ("why one would use PipeCG
  instead of CG", #1824) and cite the literature, preferably with a DOI
  (#2024); non-standard parameters need a reference (#2073).
- Comments explain *why*, not *what*; update docs and comments that the change
  made stale (#1842).
- `FIXME`/`TODO` comments link the tracking issue (#2115).
- New CMake options are documented in `INSTALL.md`.
- No internal infrastructure details (cluster names, internal machines) in
  public docs (#1871).
- Changelog: user-facing changes get an entry in the
  [wiki Changelog](https://github.com/ginkgo-project/ginkgo/wiki/Changelog);
  otherwise the PR carries `1:ST:no-changelog-entry`. Wording is reviewed.
  `CHANGELOG.md` is only updated at release time; don't ask for edits to it
  in regular PRs.

## 5. Consistency & Ginkgo utilities

- **Names follow existing APIs**: e.g. `multiply` as in `Csr` (#2047),
  `spgemm_mode` in the distributed and non-distributed benchmarks (#2162),
  `get_size`
  style getters (#1820), `diag`/`off_diag` for distributed matrices (#2053),
  the same kernel names in OpenMP and CUDA/HIP (#1743), config keys matching
  existing ones.
- **Naming scheme** (CONTRIBUTING.md): `snake_case` for files, functions,
  variables, namespaces and non-polymorphic classes; `CamelCase` for
  polymorphic classes and type template parameters; private members end with
  `_`; macros `CAPITAL_CASE` with `GKO_` prefix; CMake `GINKGO_`/`ginkgo_`.
- **Use Ginkgo's utilities**:
  - `gko::vector<T>` (executor-allocated, `core/base/allocator.hpp`) or
    `gko::array` instead of `std::vector`
  - `get_element` (`core/base/array_access.hpp`) instead of manual
    `copy_val_to_host`
  - allocate through the executor / `array`, never raw `cudaMalloc` etc.
  - `GKO_NOT_IMPLEMENTED` for not-yet-implemented kernels vs
    `GKO_NOT_SUPPORTED(obj)` for unsupported combinations (#1811)
  - `GKO_THROW_IF_INVALID`, `GKO_ASSERT_*` for checks;
    `GKO_ASSERT_SUPPORTED_VALUE_AND_INDEX_TYPE`
  - `irange` (`core/base/index_range.hpp`), `ceildiv`, `run_kernel` /
    `run_kernel_reduction` in unified kernels, `size_type` for sizes
  - `ginkgo_create_test` / `ginkgo_create_common_test` in CMake
- **Same file, same pattern**: new code follows the ordering and structure of
  its neighbors (e.g. `reuse_info` structs defined before the matching
  function, #1934).

## 6. Portability, build & CI

- **MSVC / clang-cl**: declarations and definitions must match exactly,
  including top-level `const` on parameters and `class` vs `struct` (#1725,
  #1802); `GKO_INDIRECT` around `__VA_ARGS__` (#1724); nested
  initializer-list issues in constructor init lists (#2016).
- **nvcc**: no extended device lambdas inside class member functions — tests
  use free functions (#1820).
- **Backend gaps**: rocSPARSE lacks some int64 routines (#2047); SYCL types
  must be device-copyable (#2096); check that a fix also applies to DPC++
  (#2156).
- **Vendor workarounds**: minimal, commented with the compiler/version and a
  link to the bug.
- **Toolchains**: keep CI coverage for the oldest supported CUDA and other
  minimum versions (#1723); bump CMake version requirements consistently when
  relying on newer features (#2043).
- **CMake style**: 4-space indentation, functions (scoped) over macros unless
  variables must propagate, `find_package` at the top level (#1727), no new
  configure-time cost without reason (#1895).
- **CI**: pin external templates/actions to a commit; remove debug or
  temporary CI changes before merge (#1843, #1906); don't drop the only job
  covering a platform (#2003); keep job counts reasonable — shared runners get
  overloaded (#1841, #1733); avoid duplicate triggers (#1954); avoid CI churn
  right before a release.
- **Warnings**: code must compile cleanly with `-Wpedantic`.
- **Runtime behavior is not a CMake option** (#1949, *single PR*).

## 7. Performance

- Consecutive kernels that could be one kernel (#1985); host round-trips and
  synchronous copies inside algorithms ("needs to be async version with
  stream", #1999); allocations inside loops (#1934) or on repeated apply
  (reuse workspaces); strided access in hot loops (#1908); O(n²) host loops.
- Performance claims need numbers — ask for a small benchmark or plots
  (#1883; distributed features usually come with GH200/Alps plots).
- Push back on premature optimization when it costs clarity. Optimization
  ideas are usually follow-ups, not blockers.

## 8. Hygiene & style

- **Leftovers**: commented-out code ("We can always refer to them in the
  commit history", #1824), debug output, unused functions/parameters/aliases/
  includes, declarations without definitions.
- **Unrelated changes**: reformatting of untouched code, edits that only change
  the license year (#1921), changes that revert other commits after a rebase
  (#1819) — ask to revert them for a clean diff.
- **Copyright/SPDX header**: generated by tooling; a new file carries only the
  current year; don't bump the year in otherwise untouched files.
- **Blank lines** (not enforced by clang-format): two blank lines between
  top-level statements and around namespace contents; one blank line between
  class members, none after an access specifier; at most one blank line
  between logical sections inside functions; AAA blank lines in tests.
- **Code style** (CONTRIBUTING.md): braces on every control-flow body; one
  variable per declaration; main header included first with `"..."`;
  `override` on overriding functions (#2035); member functions called through
  `this->`; restore `std::ostream` state if library code changes formatting
  flags.
- **Language**: US spelling (CONTRIBUTING.md; the CI spell check accepts
  British spellings), typos, clear error messages.

## 9. Process

- **Labels**: the bot adds `mod:`/`reg:`/`type:` labels to PRs opened by
  members (external PRs get none unless someone adds them); authors add
  `is:interface-breaking`, `is:bugfix`, `1:ST:no-changelog-entry` where they
  apply. A reviewer sets `1:ST:ready-to-merge` after approval; it and
  `1:ST:run-full-test` start the full CI, otherwise only a reduced job set
  runs.
- **Bot commands** (PR comments): `format!` (members only) formats the branch,
  `cscs-ci run` starts the CSCS pipeline.
- **Merging**: the author merges their own PR after rebasing; maintainers
  merge for external contributors. The merge commit message is
  `Merge (#N): <title>` followed by a `Related PR:` line.
- **Rebase**: the branch must be rebased on `develop` before merge; watch for
  rebase artifacts. After approval, authors avoid pushing anything beyond a
  plain rebase without asking for another look (#2023).
- **Commits**: clean history (squash WIP/fixup commits); commit message with
  a short summary line; `Co-authored-by:` for adopted review suggestions or
  carried-over work.
- **New contributors** add themselves to `contributors.txt` (ideally in a
  separate commit, #2074).
- **Scope**: one concern per PR; large work goes in stacked or extracted PRs
  ("Extracted from #1758"); request a split when a PR mixes concerns (#1990,
  #1992, #2137).
