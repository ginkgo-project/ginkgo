---
name: ginkgo-code-review
description: Review a Ginkgo change - local working tree, a commit range or a pull request - against the rules in REVIEWING.md. Use when asked to review a diff, branch, commit or PR of the Ginkgo repository, or to check your own changes before finishing.
---

# Reviewing a Ginkgo change

The rules are in [REVIEWING.md](../../../REVIEWING.md); this skill is the
procedure for applying them. Do not post anything to GitHub unless the user
asks.

## 1. Get the diff and its context

- Working tree: `git diff` and `git diff --staged` (plus untracked files from
  `git status`).
- Commit range: `git diff <base>...<head>` (for a branch:
  `git diff origin/develop...HEAD`).
- Pull request: `gh pr diff <n> -R ginkgo-project/ginkgo` and
  `gh pr view <n> -R ginkgo-project/ginkgo --json title,body,files,baseRefName`.
  The PR description may state intent (e.g. a deliberate interface break)
  that changes what is a finding.

A diff alone does not show what is missing. For each changed file, open the
full file and the files that must change with it: the kernel header and
`core/device_hooks/common_kernels.inc.cpp` for kernels, the config files for
new factories, the tests next to the code, `INTERFACE_CHANGE.2.md` for public
header changes. Use the repository at the PR's head (check it out read-only
or read files from it); do not review against unrelated local changes.

## 2. Check the rules

- Go through every rule in `REVIEWING.md` whose scope matches the changed
  files. Scopes are in the rule headings.
- If tests were added or changed, or a change needs tests, also apply the
  `ginkgo-test` skill.
- For public headers, apply the "Interface changes" section: a break recorded
  in `INTERFACE_CHANGE.2.md` with migration advice is not a finding.
- Beyond the rules, report other problems only when you can name a concrete
  consequence (wrong result, crash, race, build break, API break).
- Do not report formatting, spelling or anything pre-commit fixes, and do not
  report code the diff does not touch unless the diff makes it worse.

## 3. Report

One block per finding, most severe first:

```text
important: core/solver/foo.cpp:142 [numerics.complex-semantics]
The dot product uses x * y instead of conj(x) * y, so complex systems
converge to wrong results. Use conj on the first operand, as in cg.cpp.
```

- First line exactly: `<severity>: <file>:<line> [<rule-id>]`, with severity
  `critical`, `important` or `suggestion` and the rule ID from
  `REVIEWING.md`, or `[other]` for findings outside the rules.
- Then the impact and a concrete fix, or the one question whose answer
  settles it. Keep each finding to a few lines.
- If there are no findings, write `No findings.` on its own line.
- End with a `Not checked:` list: what you could not verify (backends not
  built, tests not run, files you could not read, rules you could not decide
  without running code).

## 4. When asked to also build or test

Build and run only the targets the diff touches (`ginkgo-build` skill) and add
the results; name the backends that were not built. Never install toolkits to
complete a review.
