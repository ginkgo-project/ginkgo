---
name: ginkgo-add-review-check
description: Add or change a rule in REVIEWING.md and validate it with a blind review test. Use when a bug fix, a review discussion or a recurring mistake should become a review rule, or when sharpening an existing rule.
---

# Adding a review rule to REVIEWING.md

A rule earns its place by catching a real class of defect that a reviewer
would otherwise miss. Write it from evidence, then prove it works with a
blind test.

## 1. Research

- Start from a source: a bug-fix PR and the PR that introduced the bug, a
  review thread that prevented a defect, or a documented Ginkgo convention.
- Read the diffs and representative code sites. Check that every path,
  macro, class and function the rule will name exists in the repository.
- Find out why the defect got past CI and review (which CI job would catch
  it, if any, and when it runs). A rule CI already enforces is not needed.

## 2. Write the rule

Follow "Rule format" in [REVIEWING.md](../../../REVIEWING.md):

- Heading `## <area>.<slug> (<severity>, <scope>)`; areas in the order
  listed there; insert the rule after the last rule of its area.
- Body of 3 to 8 lines, worded around the diff: "when a diff does X, flag it
  unless Y". Say why it slips past CI, give one concrete example with real
  names, name the acceptable case and the fix.
- Severity: `critical` for crashes, wrong results, races or build breaks in
  supported configurations; `important` for problems that need an answer;
  `suggestion` otherwise.
- Add the provenance HTML comment shown in the rule format only when there
  is a historical source (introducing and fixing PR, or the review thread).
  It is for maintainers and is stripped before blind tests.
- If a grep could find the pattern, end with "Candidate for a pre-commit
  grep."

Run `python3 dev_tools/scripts/check_agent_files.py`: it checks the heading
format, the area order and the body length.

## 3. Blind test (required for critical and important rules)

1. Take a diff that shows the defect: the introducing PR's diff, or a real
   code site with the convention reverted. Save it under a neutral file name
   that does not hint at the defect.
2. Prepare an isolated reviewer: a fresh agent without your conversation,
   user-level instructions, memory or the repository's agent files. Give it
   only the diff, the `ginkgo-code-review` skill, a copy of `REVIEWING.md`
   with all provenance comments removed, and a read-only copy of the source at
   the diff's base commit.
3. Use a lower-tier model, such as the current Haiku: if it can apply the
   rule, stronger models can too.
4. PASS if the review flags the defect at `important` or `critical`, at the
   right file, with the right mechanism. If not, sharpen the wording and
   retest, at most three times; then drop the rule or rethink it.
5. Baseline: run the same review once without the rule. If the reviewer
   already flags the defect without the rule, the rule is not load-bearing:
   drop it. Exception: rules that encode Ginkgo's own architecture rules or
   documented conventions stay even when the baseline catches them, because
   the checklist is also for human reviewers, but they must still PASS the
   run with the rule.

How the isolation is set up (which agent tool, flags, directories) is up to
the maintainer running the test; record it with the results.

## 4. Report

Give the final rule text, the diff used, the with-rule and without-rule
outcomes, and how many rewording rounds it took. Test results are reported in
the PR, not committed.
