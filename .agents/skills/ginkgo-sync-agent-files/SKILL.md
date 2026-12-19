---
name: ginkgo-sync-agent-files
description: Keep AGENTS.md, REVIEWING.md and the skills in .agents/skills in step with the code. Use when a change renames, moves or removes files, macros, CMake options, test helpers or classes, or changes a documented workflow, and for a full audit of the agent files after a large refactor.
---

# Keeping the agent files current

The agent files are `AGENTS.md`, `REVIEWING.md` and every `SKILL.md` under
`.agents/skills`. They describe paths, macros and workflows; when the code
changes underneath them, agents follow stale instructions. The review rule
`docs.agent-files-out-of-sync` asks for this check, and `ginkgo-code-review`
applies it.

Input: a diff, a commit range or a PR (see `ginkgo-code-review` for getting
the diff). For a full audit, treat every agent file as affected and run
steps 2 and 3 over all of them.

## 1. Mechanical: names that disappeared

1. List renamed, moved and deleted files:
   `git diff --name-status -M <base>...<head>` (lines starting with `R` or
   `D`). For a directory move, take the old directory path too.
2. List removed or renamed identifiers from the removed lines of the diff:
   macros (`#define GKO_...`), CMake options and cache variables
   (`GINKGO_...`), CMake functions (`function(ginkgo_...`), classes,
   functions and test helpers whose old name has no match afterwards.
3. Search the agent files for each old name:

   ```sh
   git grep -n --untracked -F -e <old-name> -- AGENTS.md REVIEWING.md .agents/skills
   ```

   Every hit is a line to update. Search for the old directory path as well
   as each file in it.
4. Run the checker on the changed tree; it reports backticked paths and
   `GKO_*` / `GINKGO_*` / `ginkgo_*` names that no longer exist:

   ```sh
   python3 dev_tools/scripts/check_agent_files.py
   ```

## 2. Semantic: workflows that changed

Names can stay while the procedure around them changes (a new file every
kernel must touch, a new config step, a changed default, a different test
macro). Map each changed area to the agent files that describe it, read those
sections and decide whether they still hold:

| Changed area | Agent files to read |
|---|---|
| `CMakeLists.txt`, `cmake/create_test.cmake`, CMake options | `AGENTS.md`, `ginkgo-build`, `ginkgo-test` |
| `cmake/template_instantiation.cmake` | `ginkgo-new-kernel` |
| `cmake/generate_ginkgo_hpp.cmake` | `AGENTS.md`, `ginkgo-new-algorithm` |
| `core/device_hooks` | `AGENTS.md`, `REVIEWING.md`, `ginkgo-new-kernel`, `ginkgo-new-algorithm`, `ginkgo-batched` |
| `include/ginkgo/core/base/types.hpp` (instantiation macros) | `AGENTS.md`, `REVIEWING.md`, `ginkgo-new-kernel` |
| `common/unified/base` (kernel launch) | `ginkgo-new-kernel` |
| `core/config`, `core/test/config` | `ginkgo-new-algorithm`, `REVIEWING.md` |
| `core/solver`, `include/ginkgo/core/solver` | `ginkgo-new-algorithm` |
| `core/distributed`, `include/ginkgo/core/distributed`, `include/ginkgo/core/base/mpi.hpp` | `ginkgo-distributed`, `REVIEWING.md` |
| `core/base/batch_instantiation.hpp`, `core/solver/batch_dispatch.hpp`, `common/cuda_hip/solver` | `ginkgo-batched` |
| `core/test/utils`, `test/utils`, `matrices` | `ginkgo-test` |
| `benchmark`, `BENCHMARKING.md` | `ginkgo-benchmark` |
| `dev_tools` | `ginkgo-build`, `AGENTS.md` |
| `.github/workflows`, `.gitlab-ci.yml`, `.gitlab` | `REVIEWING.md`, `ginkgo-build` |
| `.github/pull_request_template.md`, `CONTRIBUTING.md`, `TESTING.md`, `INSTALL.md`, `INTERFACE_CHANGE.2.md`, `.pre-commit-config.yaml` | `AGENTS.md`, `REVIEWING.md` |
| `examples` | `ginkgo-distributed`, `ginkgo-new-algorithm` |
| `test/test_install/test_install.cpp` | `AGENTS.md`, `ginkgo-new-algorithm`, `ginkgo-batched` |
| Top-level directory layout | `AGENTS.md`, `ginkgo-new-kernel` |

Skills are named by their directory under `.agents/skills`. The table is not
complete: also search the agent files for each changed path
(`git grep -n -F <path> -- AGENTS.md REVIEWING.md .agents/skills`). If a new
area gains agent documentation, add a row here.

For `REVIEWING.md`, also check each rule's "why it slips past CI" claim
against CI changes: a rule CI now enforces can be dropped, and a rule whose
meaning changes is re-validated with `ginkgo-add-review-check`.

## 3. Propose or make the edits

- Report each stale line as `<file>:<line>`: what is wrong now and the
  replacement text. Make the edits only when asked to.
- Keep each file's style: short imperative lines up to 80 columns, real paths
  in backticks, no restating of `CONTRIBUTING.md` or `TESTING.md`. Skills
  stay under about 300 lines; rules keep 3 to 8 lines and their IDs.
- Rerun `python3 dev_tools/scripts/check_agent_files.py` after editing.
- If nothing needs to change, say so and list the areas you read.
