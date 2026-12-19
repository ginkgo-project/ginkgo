---
name: ginkgo-address-pr-comments
description: Address review comments on a Ginkgo pull request. Use when asked to work through, fix or answer the review threads, reviews or general comments of a PR on ginkgo-project/ginkgo.
---

# Addressing review comments on a Ginkgo PR

Never push, never resolve review threads and never post replies unless the
user asks for that specific action. Your output is local commits plus a notes
file the user reviews.

## 1. Pin down the inputs

- The PR number (from the user, or `gh pr view --json number` on the current
  branch). The repository is `ginkgo-project/ginkgo` unless told otherwise.
- Which threads: by default all unresolved ones; the user may name reviewers,
  files or threads.
- The local branch must be the PR's head. Compare
  `gh pr view <n> -R ginkgo-project/ginkgo --json headRefName,headRefOid` with
  `git branch --show-current` and `git rev-parse HEAD`. If the local branch is
  behind or has diverged, stop and ask; do not pull, rebase or reset on your
  own.

## 2. Fetch everything into `.agents/scratch/`

Inline review threads (with resolution state), review summaries and general
PR comments come from three endpoints:

```sh
PR=<n>
D=.agents/scratch
mkdir -p $D
gh api graphql --paginate --slurp -F owner=ginkgo-project -F name=ginkgo \
  -F pr=$PR -f query='
query($owner: String!, $name: String!, $pr: Int!, $endCursor: String) {
  repository(owner: $owner, name: $name) {
    pullRequest(number: $pr) {
      reviewThreads(first: 50, after: $endCursor) {
        pageInfo { hasNextPage endCursor }
        nodes {
          id isResolved isOutdated path line originalLine
          comments(first: 50) { nodes { id author { login } body createdAt } }
        }
      }
    }
  }
}' > $D/pr-$PR-threads.json
gh api --paginate --slurp repos/ginkgo-project/ginkgo/pulls/$PR/reviews \
  > $D/pr-$PR-reviews.json
gh api --paginate --slurp repos/ginkgo-project/ginkgo/issues/$PR/comments \
  > $D/pr-$PR-comments.json
```

Each file is a list of pages. Threads are under
`[page].data.repository.pullRequest.reviewThreads.nodes`; skip those with
`isResolved: true` unless asked. `isOutdated` threads refer to code that has
since changed: check whether they still apply before acting.

## 3. Reconcile before changing anything

For each thread, read the whole conversation, not just the first comment:

- A later reply from the PR author or the reviewer can withdraw, narrow or
  settle the request; the latest agreement wins.
- Check the current code at `path`: it may already be fixed by a later commit.
- Review summaries (`body` in the reviews file) and general comments can
  contain requests that have no inline thread.
- Conflicting requests from two reviewers, or a request that changes the
  design or public interface beyond the PR's scope: do not pick a side; list
  it as a question for the user.

## 4. Fix narrowly

- Make the smallest change that satisfies each thread, in the style of the
  surrounding code. No drive-by refactoring.
- A requested test or a bug found in review gets a test (`ginkgo-test`
  skill).
- Commit per addressed thread, or per tightly related group, with a short
  one-line message describing the change (not "address review").

## 5. Keep the notes file

Write `.agents/scratch/pr-<n>-review-notes.md` with one entry per thread:

```markdown
## PRRT_kwDO... (reference/test/multigrid/pmis_kernels.cpp:127, reviewer)
Request: add a test with a negative diagonal.
Status: done in <commit> | already fixed in <commit> | question | declined
Notes: what was changed and why, or the open question.
```

Threads left as questions or declined need a reason the user can forward.

## 6. Verify

- Build and run the tests of every target you touched (`ginkgo-build`
  skill); say which backends you could not build.
- Run `pre-commit run --from-ref origin/develop --to-ref HEAD`.
- Report: the commits, the notes file path, open questions, and what was not
  verified.

## When asked to reply or resolve

Only after the user asks, and only for the threads they name: reply to a
thread with the GraphQL `addPullRequestReviewThreadReply` mutation
(`gh api graphql`, thread `id` from the threads file), resolve it with
`resolveReviewThread`, and post general comments with `gh pr comment`. Start
every posted reply with a line saying it is agent-written, e.g.
`(Agent-written reply, checked by <user>.)`. Never push, even if a reply
mentions a commit.
