---
name: code-review
description: Review a Ginkgo pull request, branch or local diff the way Ginkgo's maintainers do — correctness, required tests/config/docs, public-API design, consistency with existing Ginkgo code, portability, and the project's blocking-vs-nit conventions. Use this whenever the user asks to review, check, look over or give feedback on a PR (by number or URL), a branch, a commit range or uncommitted changes in the ginkgo repository, asks whether something is ready to merge or ready for review, or wants a self-review before opening a PR — even if they just say "take a look at PR 2150" or "what would the reviewers say about this".
---

# Ginkgo PR review

Distilled from the ~200 PRs merged into `develop` from November 2024 to
November 2026. Goal: a review Ginkgo maintainers would recognize as their
own — few false alarms, concrete fixes, a clear line between must-change and
optional.

Downstream projects (MFEM, OpenFOAM, …) build on the public API, and all
backends (`reference`, `omp`, `cuda`, `hip`, `dpcpp`) must behave
identically. So reviewers prioritize correctness, API stability, consistency
across classes and backends, and complete integration (tests, file config,
docs) over micro-optimizations.

## 1. Gather context

- **PR number/URL** (repo `ginkgo-project/ginkgo`):
  ```sh
  gh pr view N --repo ginkgo-project/ginkgo --json title,body,author,labels,isDraft,baseRefName,headRefName,headRefOid,additions,deletions,changedFiles,files,commits,reviewDecision,latestReviews,mergeStateStatus
  gh pr checks N --repo ginkgo-project/ginkgo
  gh api graphql -F owner=ginkgo-project -F repo=ginkgo -F n=N -f query='query($owner:String!,$repo:String!,$n:Int!){repository(owner:$owner,name:$repo){pullRequest(number:$n){reviewThreads(first:100){nodes{isResolved isOutdated path line originalLine comments(first:50){nodes{author{login} body}}}}}}}' --jq '.data.repository.pullRequest.reviewThreads.nodes[]'
  gh api repos/ginkgo-project/ginkgo/pulls/N/reviews --paginate --jq '.[] | {user: .user.login, state, commit_id, body}'
  gh api repos/ginkgo-project/ginkgo/issues/N/comments --paginate --jq '.[] | {user: .user.login, body}'
  ```
  Read all three comment sources — inline threads, review bodies, PR
  conversation (design discussions, changelog bot) — to avoid repeating them
  and to catch earlier requests left unaddressed: unresolved threads whose
  last comment is a reviewer's request. `isOutdated`: the code has changed
  since; `line` is then null and `originalLine` refers to the old version.
  Comments by bots (Copilot's `copilot-pull-request-reviewer`, SonarCloud,
  `ginkgo-bot`) are not maintainer requests; repeat one only after verifying
  it yourself.
  Read the diff and files through named refs instead of touching the user's
  working tree (`<remote>`: the remote pointing at `ginkgo-project/ginkgo`, see
  `git remote -v`):
  ```sh
  git fetch <remote> +pull/N/head:refs/review/pr-N develop
  git diff <remote>/develop...refs/review/pr-N
  git log --reverse -p <remote>/develop..refs/review/pr-N   # commit by commit
  git show refs/review/pr-N:<path>
  git grep -n <pattern> refs/review/pr-N -- <paths>
  ```
  Delete the ref when done: `git update-ref -d refs/review/pr-N`.
- **Branch or local changes**: fetch first, so a branch rebased onto a newer
  `develop` doesn't pull upstream commits into the diff:
  ```sh
  git fetch <remote> develop
  git diff <remote>/develop...HEAD   # committed work (or ...<branch> if not checked out)
  git diff HEAD                      # uncommitted changes, staged and unstaged
  git status --short                 # `??` = untracked: new files, read them in full
  ```
  Branch review: committed work. "My changes": the last two. Self-review
  before opening a PR: all three. `git diff` never shows untracked files —
  usually where a new class and its tests are.

Then read beyond the diff: the most valuable review comments come from
comparing with neighbors — sibling classes, the same kernel in other
backends, existing helpers, naming of similar parameters. Open those files.

**Calibrate depth to size.** Small PRs (< ~30 changed lines) are usually
approved without comments — don't manufacture findings. Large PRs (> ~600
lines) typically take several rounds; review well-structured commits one by
one, and state which parts you did not cover. For a draft PR (`isDraft`), the
author is still working: give design feedback and point out missing pieces,
but skip nits unless asked.

**Classify the change** (new algorithm, bug fix, interface change,
kernel/backend, distributed, build/CI, benchmark, docs/release) and read its
section of `references/change-types.md`, which lists what the PR must
contain. Missing pieces are the most common reason for "changes requested".

## 2. Review passes, in priority order

Earlier passes matter more. Detailed checks are in `references/checklist.md`
(section given per pass); skip sections that can't apply to the diff (e.g. §3
for a CI-only change).

1. **Correctness** (§1) — edge cases (empty / 0×n operators, invalid indices,
   zero divisors); numerical robustness (zero diagonals, breakdowns; guards
   backed by literature or by what hypre does); apply semantics (`alpha`,
   `beta`, overwriting `x`); races and synchronization, reasoned through
   precisely instead of relying on implementation details; lifetimes;
   precision (half, bfloat16, complex); executor-type checks; MPI buffer
   placement.
2. **Completeness** (`change-types.md`, checklist §4) — the tests, file-config
   registration, `test_install`, docs, changelog and interface-break notes the
   change type requires; the change applied everywhere it is needed (all
   backends, sibling classes, batch variants). For a bug fix, search for the
   same bug elsewhere.
3. **API & design** (§2) — the right abstraction, as simple and unintrusive
   as possible; minimal public surface, implementation out of public headers;
   `ptr_param`/`const`/`[[nodiscard]]`/`noexcept` conventions; code in the
   right module; reuse of existing components over new abstractions;
   long-term maintenance cost. Read it as a downstream user: does it break
   existing code, silently change default behavior, or need migration notes?
4. **Tests** (§3) — right levels, AAA layout, test what matters and assert
   it, fail without the fix, compare against a known exact solution,
   justified tolerances.
5. **Consistency** (§5) — names and parameters match existing APIs, new code
   matches its neighbors line by line, Ginkgo's utilities instead of
   hand-rolled code.
6. **Portability, build & CI** (§6) — MSVC/clang-cl quirks, oldest supported
   CUDA and other toolchains, AMD/SYCL gaps; CMake conventions; CI coverage
   and cost.
7. **Performance** (§7) — only where it is real: consecutive kernels that
   could be one, host round-trips, allocations in loops or on repeated apply.
   Ask for numbers rather than asserting; don't push premature optimization.
8. **Hygiene & style** (§8) — the PR does one thing, comments explain *why*,
   leftovers, the blank-line and naming rules clang-format doesn't enforce,
   copyright headers.

**Formatting check (branch or local changes).** CI runs the pre-commit hooks
(clang-format, gersemi for CMake, `reuse annotate` for copyright headers,
end-of-file fixer) on all files changed since `develop`; run the same check
instead of reviewing formatting by hand. The hooks rewrite files in place, so
never run them in the user's checkout — run them on a snapshot of the working
state (incl. uncommitted and untracked files) in a throwaway worktree.
`<tmp>`: scratch directory outside the repository. Without `pre-commit`, use
`pipx run pre-commit`; the first run downloads the hook environments.

```sh
cp "$(git rev-parse --git-path index)" <tmp>/index
GIT_INDEX_FILE=<tmp>/index git add -A
snap=$(git commit-tree "$(GIT_INDEX_FILE=<tmp>/index git write-tree)" -p HEAD -m "review snapshot")
git worktree add --detach <tmp>/fmt "$snap"
(cd <tmp>/fmt && pre-commit run --show-diff-on-failure --from-ref <remote>/develop --to-ref "$snap")
git worktree remove --force <tmp>/fmt
```

Report the files the hooks would change under **Process** (fix: run
`pre-commit`, or comment `format!` on the PR), not each difference as a nit;
ignore unrelated untracked files caught in the snapshot. For a PR, the
`check-format / Run pre-commit hooks` job in `gh pr checks` covers this.

**Verify before you flag.** Grep before calling something unused; search
`core/test`, `reference/test`, `test/` and the backend test folders before
calling a test missing; confirm a helper exists and fits before recommending
it. Search the code under review, not the checkout: `git grep` on
`refs/review/pr-N`, or on the branch if not checked out. When unsure, ask —
Ginkgo reviewers phrase uncertain points as questions ("Is this
necessary?", "What happens if `beta` is zero?"); a good question beats a
confident wrong claim.

## 3. Decide what blocks

In Ginkgo, "changes requested" is a soft gate ("please address before
merge"), not a rejection — often with a body like "LGTM, only two small nits
left". Calibrate the same way.

**Required (blocking)** — what Ginkgo reviewers actually block on:
- correctness bugs, or plausible ones the author must rule out
- missing tests (notably core, config and `test_install` for new types), or
  tests that don't test the change
- missing documentation of new public API; missing interface-break notes
- a change applied in one place but not in the others that need it
- scope creep: unrelated changes that belong in a separate PR
- removed CI coverage of a supported configuration; leftover debug/temporary
  CI changes
- accidental diffs (rebase artifacts reverting other work, reformatted
  untouched code)

**Suggestion** — design alternatives, generalizations, clearer structure;
the author may reasonably decline with a reason.

**Nit** — style, wording, naming polish, blank lines. Prefix with `nit:`.

**Follow-up** — worthwhile but out of scope (performance ideas, extending a
feature to other solvers, cleanups elsewhere): suggest a separate PR, an
issue, or a `FIXME`/`TODO` linking an issue. Don't defer what is part of
making the change complete — "If we say we add it later, there is a high
chance we will not add it at all."

**"Is it ready to merge?"** Branch protection on `develop` requires one
approval and an up-to-date branch; it requires no status checks and keeps
approvals after later pushes. Check:
- `mergeStateStatus`: `BEHIND` → rebase on the base branch; `DIRTY` →
  conflicts; `BLOCKED` → approval missing; `CLEAN`, or `UNSTABLE` (some checks
  failing) → GitHub would merge it.
- An approval, with nothing beyond a plain rebase pushed after it (#2023). If
  the last approval's `commit_id` differs from `headRefOid`, compare the
  approved version `<old>` with the current one; new or changed commits need
  another look:
  ```sh
  git fetch <remote> <old>
  git range-diff "$(git merge-base <remote>/<base> <old>)..<old>" <remote>/<base>..refs/review/pr-N
  ```
- The full CI passing — a convention, not enforced. It is started by the
  `1:ST:ready-to-merge` or `1:ST:run-full-test` label.
- A changelog entry or the `1:ST:no-changelog-entry` label.

Unresolved threads alone don't block but an unanswered required change does.
Failures in CI jobs unrelated to the change are sometimes overridden with a
note; changes may be held back close to a release.

## 4. Report

Unless the user asks for something else, report in the conversation using
this structure (omit empty sections):

```markdown
## Review: #<N> <title>   (or: branch <name> / local changes)

**Verdict:** Approve | Approve with suggestions | Request changes — <one line why>
**Scope:** <what the PR does, size, change type; anything not reviewed>

### Required before merge
1. `path/to/file.cpp:123` — <problem>. <Concrete fix, or the question the author must answer.>

### Suggestions
- `path:line` — <alternative and why>

### Nits
- `path:line` — nit: <...>

### Follow-ups (fine for a separate PR/issue)
- <...>

### Process
- <labels, changelog entry or `1:ST:no-changelog-entry`, `is:interface-breaking`, rebase state, files the formatter would change, contributors.txt, split suggestion> (checklist §9)
```

Write findings the way Ginkgo reviewers do: short, specific, anchored to a
line, with a concrete fix. For a direct line replacement, use a GitHub
suggestion block — the dominant review medium in this project (an empty
block deletes the lines):

````markdown
```suggestion
    auto result = gko::matrix::Dense<ValueType>::create(exec);
```
````

Group repeated occurrences ("same in `foo.cpp:40`, `bar.cpp:12`"). Acknowledge
genuinely notable work briefly; don't pad.

**Posting to GitHub** is outward-facing: only when the user asks, and after
showing them the comments. Post one review. The nested `comments` array
can't be built with `-f` flags, so write the payload to a JSON file in the
scratchpad:

```sh
gh api repos/ginkgo-project/ginkgo/pulls/N/reviews --method POST --input review.json
```

```json
{
  "commit_id": "<headRefOid>",
  "event": "REQUEST_CHANGES",
  "body": "<summary, plus findings that can't be anchored inline>",
  "comments": [
    {"path": "core/solver/cg.cpp", "line": 123, "side": "RIGHT", "body": "..."},
    {"path": "core/solver/cg.cpp", "start_line": 130, "line": 132, "side": "RIGHT", "body": "```suggestion\n...\n```"}
  ]
}
```

- `event`: `REQUEST_CHANGES` for "Request changes", `APPROVE` for both
  approve verdicts. GitHub rejects both on the user's own PR; use `COMMENT`.
- Inline comments can only target lines inside the diff hunks; one invalid
  line makes GitHub reject the whole review (HTTP 422). Put findings
  elsewhere (same bug in a sibling file, a missing test file) in `body`.
- A multi-line suggestion needs `start_line` as well as `line`.
- `commit_id` pins the comments to the reviewed head, so a push in the
  meantime can't shift them.
