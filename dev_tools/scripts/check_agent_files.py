#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
# SPDX-License-Identifier: BSD-3-Clause
"""Check the agent instruction files (AGENTS.md, REVIEWING.md, skills).

Catches references that went stale: missing paths, macros, CMake options,
broken links and symlinks, skills missing from the AGENTS.md index, rule IDs
that are not in REVIEWING.md, malformed skill frontmatter and malformed review
rules. A name counts as existing if it appears outside the agent files and
docs; one left only in a code comment still passes. Path checks are
case-sensitive on every filesystem.
Prints `FAIL <file>:<line>: <reason>` or `WARN ...`; exits 1 on any FAIL.
Intended exceptions go into check_agent_files.allowlist next to this script.
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys

AREAS = ["arch", "build", "correctness", "numerics", "api", "abi", "perf",
         "test", "docs"]
RULE_RE = re.compile(r"^## (" + "|".join(AREAS) +
                     r")\.[a-z0-9-]+ \((critical|important|suggestion), .+\)$")
PATH_EXTS = (".md", ".hpp", ".cpp", ".cmake", ".txt", ".py", ".sh", ".supp",
             ".in", ".cu", ".mtx", ".json")
# `-D` has no word boundary before the name: `-DGINKGO_BUILD_CUDA=OFF`.
IDENT_RE = re.compile(
    r"(?:(?<=-D)|\b)(GKO_[A-Z0-9_]+|GINKGO_[A-Z0-9_]+|ginkgo_[a-z0-9_]+)")
RULE_ID_RE = re.compile(r"\[((?:" + "|".join(AREAS) + r")\.[a-z0-9-]+)\]")
AGENT_PATHS = ["AGENTS.md", "CLAUDE.md", "REVIEWING.md", "REVIEW.md",
               ".agents", ".claude", ".github/copilot-instructions.md",
               ".github/skills"]
# Links that let Claude Code and GitHub Copilot find the agent files.
AGENT_LINKS = [".claude/skills", ".github/copilot-instructions.md",
               ".github/skills", "REVIEW.md"]


class Checker:

    def __init__(self, root, mentions, allow, forbidden):
        self.root = root
        self.mentions = mentions
        self.allow = allow
        self.forbidden = forbidden
        self.fails = 0
        self.grep_cache = {}
        self.dir_cache = {}
        self.rule_ids = self.load_rule_ids()

    def report(self, kind, rel, line, msg):
        if kind == "FAIL":
            self.fails += 1
        print(f"{kind} {rel}:{line}: {msg}")

    # --- helpers -----------------------------------------------------------

    @staticmethod
    def line_of(text, offset):
        return text.count("\n", 0, offset) + 1

    @staticmethod
    def split_fences(text):
        """Return (prose_with_fences_blanked, list of (offset, fence_text))."""
        fences = []
        out = []
        pos = 0
        for m in re.finditer(r"^```.*?^```[^\n]*$", text, re.M | re.S):
            out.append(text[pos:m.start()])
            out.append(re.sub(r"[^\n]", " ", m.group(0)))
            fences.append((m.start(), m.group(0)))
            pos = m.end()
        out.append(text[pos:])
        return "".join(out), fences

    def load_rule_ids(self):
        path = os.path.join(self.root, "REVIEWING.md")
        if not os.path.isfile(path):
            return None
        with open(path, encoding="utf-8") as f:
            return set(re.findall(r"^## ([a-z]+\.[a-z0-9-]+) \(", f.read(),
                                  re.M))

    def check_rule_ids(self, rel, text):
        if self.rule_ids is None:
            return
        for m in RULE_ID_RE.finditer(text):
            if m.group(1) not in self.rule_ids:
                self.report("FAIL", rel, self.line_of(text, m.start()),
                            f"unknown rule ID: {m.group(1)}")

    def listdir(self, path):
        if path not in self.dir_cache:
            try:
                self.dir_cache[path] = set(os.listdir(path))
            except OSError:
                self.dir_cache[path] = set()
        return self.dir_cache[path]

    def lexists_exact(self, path):
        """os.path.lexists, but case-sensitive on any filesystem."""
        rel = os.path.relpath(os.path.normpath(path), self.root)
        if rel.startswith(".."):
            return os.path.lexists(path)
        cur = self.root
        for part in rel.split(os.sep):
            if part == ".":
                continue
            if part not in self.listdir(cur):
                return False
            cur = os.path.join(cur, part)
        return True

    def exists(self, rel_dir, token):
        token = token.rstrip("/")
        if token.startswith("./"):
            token = token[2:]
        for base in (self.root, os.path.join(self.root, rel_dir)):
            for suffix in ("", ".cpp", ".hpp", ".cu"):
                if self.lexists_exact(os.path.join(base, token + suffix)):
                    return True
        return False

    def is_path_like(self, token):
        if any(c in token for c in " <>{}*$") or "..." in token:
            return False
        if token.startswith(("http", "build", "~", "-", "@")) or "://" in token:
            return False
        if "/" not in token and not token.endswith(PATH_EXTS):
            return False
        if "/" not in token and re.fullmatch(r"\.[A-Za-z.]+", token):
            return False  # a file extension such as `.hip.cpp`
        if "::" in token:
            return False
        last = token.rstrip("/").split("/")[-1]
        if "." not in last:
            # extensionless: only a repo path if its first component exists
            first = (token[2:] if token.startswith("./") else token)
            first = first.split("/")[0]
            if first not in self.listdir(self.root):
                return False
        return True

    def symbol_known(self, ident):
        if ident in self.grep_cache:
            return self.grep_cache[ident]
        args = ["git", "-C", self.root, "grep", "-q", "-F"]
        if not ident.endswith("_"):
            args.append("-w")
        # Docs and the removed-options list name symbols that no longer exist.
        args += [ident, "--", "."] + [f":!{p}" for p in AGENT_PATHS]
        args += [":!*.md", ":!*.dox", ":!cmake/removed_options.cmake",
                 ":!dev_tools/scripts/test_check_agent_files.py"]
        ok = subprocess.run(args).returncode == 0
        self.grep_cache[ident] = ok
        return ok

    # --- checks ------------------------------------------------------------

    def check_frontmatter(self, rel, text):
        parts = rel.split("/")
        if not (len(parts) == 4 and parts[0] == ".agents" and
                parts[1] == "skills" and parts[3] == "SKILL.md"):
            return
        folder = parts[2]
        m = re.match(r"^---\n(.*?)\n---\n", text, re.S)
        if not m:
            self.report("FAIL", rel, 1, "missing YAML frontmatter")
            return
        meta = {}
        for line in m.group(1).split("\n"):
            kv = re.match(r"^([A-Za-z][\w-]*):\s*(.*)$", line)
            if not kv or not kv.group(2) or kv.group(2)[0] in ">|":
                self.report("FAIL", rel, 1,
                            "frontmatter values must be single-line "
                            f"`key: value` pairs: {line!r}")
                return
            meta[kv.group(1)] = kv.group(2).strip().strip("'\"")
        name = meta.get("name")
        if name != folder or not re.fullmatch(r"[a-z0-9-]{1,64}", str(name)):
            self.report("FAIL", rel, 1,
                        f"frontmatter name {name!r} must equal folder {folder!r}")
        desc = meta.get("description")
        if not isinstance(desc, str) or not desc.strip():
            self.report("FAIL", rel, 1, "frontmatter description missing")
        elif len(desc) > 1024:
            self.report("FAIL", rel, 1, "frontmatter description > 1024 chars")

    def check_paths_and_links(self, rel, text, prose):
        rel_dir = os.path.dirname(rel)
        for m in re.finditer(r"`([^`\n]+)`", prose):
            token = re.sub(r":\d+.*$", "", m.group(1).strip())
            if token in self.allow or not self.is_path_like(token):
                continue
            if not self.exists(rel_dir, token):
                self.report("FAIL", rel, self.line_of(text, m.start()),
                            f"path does not exist: {token}")
        for m in re.finditer(r"\]\(([^)\s]+)\)", prose):
            target = m.group(1)
            if target.startswith(("http", "mailto:", "#")):
                continue
            target = target.split("#")[0]
            if target in self.allow:
                continue
            if not self.lexists_exact(
                    os.path.join(self.root, rel_dir, target)):
                self.report("FAIL", rel, self.line_of(text, m.start()),
                            f"broken link: {target}")

    def check_identifiers(self, rel, text, prose, fences):
        chunks = [(m.start(), m.group(1))
                  for m in re.finditer(r"`([^`\n]+)`", prose)]
        chunks += fences
        for off, chunk in chunks:
            for m in IDENT_RE.finditer(chunk):
                ident = m.group(1)
                if ident in self.allow:
                    continue
                if not self.symbol_known(ident):
                    self.report("FAIL", rel, self.line_of(text, off),
                                f"unknown identifier: {ident}")

    def check_forbidden(self, rel, text, prose):
        for tok in self.forbidden:
            for m in re.finditer(re.escape(tok), text):
                self.report("FAIL", rel, self.line_of(text, m.start()),
                            f"forbidden token: {tok}")
        no_spans = re.sub(r"`[^`\n]+`", lambda m: " " * len(m.group(0)), prose)
        for m in re.finditer(r"(?<![\w`/])@([A-Za-z0-9][A-Za-z0-9-]*)",
                             no_spans):
            if no_spans[m.end():m.end() + 3] == ".md":
                continue
            self.report("FAIL", rel, self.line_of(text, m.start()),
                        f"GitHub mention: @{m.group(1)}")

    def check_rules(self, rel, text):
        lines = text.split("\n")
        try:
            start = lines.index("## Rules")
        except ValueError:
            return
        no_comments = re.sub(r"<!--.*?-->",
                             lambda m: "\n" * m.group(0).count("\n"),
                             "\n".join(lines[start + 1:]), flags=re.S)
        body_lines = no_comments.split("\n")
        heads = [i for i, l in enumerate(body_lines) if l.startswith("## ")]
        last_area = -1
        for n, i in enumerate(heads):
            head = body_lines[i]
            lineno = start + 2 + i
            m = RULE_RE.match(head)
            if not m:
                self.report("FAIL", rel, lineno, f"bad rule heading: {head}")
                continue
            area = AREAS.index(m.group(1))
            if area < last_area:
                self.report("FAIL", rel, lineno,
                            f"rule out of area order: {head}")
            last_area = max(last_area, area)
            end = heads[n + 1] if n + 1 < len(heads) else len(body_lines)
            nonblank = [l for l in body_lines[i + 1:end] if l.strip()]
            if not 3 <= len(nonblank) <= 8:
                self.report("FAIL", rel, lineno,
                            f"rule body has {len(nonblank)} lines (3-8): {head}")

    def check_mentions(self, rel, text):
        for tok in self.mentions.get(rel, []):
            if tok not in text:
                self.report("FAIL", rel, 1, f"required mention missing: {tok}")

    def check_file(self, rel):
        with open(os.path.join(self.root, rel), encoding="utf-8") as f:
            text = f.read()
        prose, fences = self.split_fences(text)
        self.check_frontmatter(rel, text)
        self.check_paths_and_links(rel, text, prose)
        self.check_identifiers(rel, text, prose, fences)
        self.check_forbidden(rel, text, prose)
        self.check_rule_ids(rel, text)
        if rel == "REVIEWING.md":
            self.check_rules(rel, text)
        self.check_mentions(rel, text)
        nlines = text.count("\n")
        if rel == "AGENTS.md" and nlines > 170:
            self.report("WARN", rel, nlines, f"{nlines} lines (> 170)")
        if rel.endswith("SKILL.md") and nlines > 300:
            self.report("WARN", rel, nlines, f"{nlines} lines (> 300)")


def default_files(root):
    rels = ["AGENTS.md", "CLAUDE.md", "REVIEWING.md"]
    rels += sorted(os.path.relpath(p, root) for p in glob.glob(
        os.path.join(root, ".agents/skills/*/SKILL.md")))
    rels += sorted(os.path.relpath(p, root) for p in glob.glob(
        os.path.join(root, ".agents/skills/*/references/*.md")))
    return [r for r in rels if os.path.isfile(os.path.join(root, r))]


def main():
    # Reports quote file text; do not crash on a non-UTF-8 console.
    sys.stdout.reconfigure(errors="backslashreplace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    ap.add_argument("--mentions", help="JSON: file -> required tokens")
    ap.add_argument("--forbidden", help="file with one banned token per line")
    ap.add_argument("--allowlist")
    ap.add_argument("files", nargs="*")
    a = ap.parse_args()
    root = a.root or subprocess.run(
        ["git", "rev-parse", "--show-toplevel"], capture_output=True,
        text=True, check=True).stdout.strip()
    apath = a.allowlist or os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "check_agent_files.allowlist")
    mentions = {}
    if a.mentions:
        with open(a.mentions, encoding="utf-8") as f:
            mentions = json.load(f)

    def lines(path):
        if not path or not os.path.exists(path):
            return []
        with open(path, encoding="utf-8") as f:
            return [l.strip() for l in f
                    if l.strip() and not l.startswith("#")]

    c = Checker(root, mentions, set(lines(apath)), lines(a.forbidden))
    files = a.files or default_files(root)
    for rel in mentions:
        if not os.path.isfile(os.path.join(root, rel)):
            c.report("FAIL", rel, 0, "required file missing")
    for rel in files:
        c.check_file(rel)
    for link in AGENT_LINKS:
        path = os.path.join(root, link)
        if os.path.islink(path) and not os.path.exists(path):
            c.report("FAIL", link, 0, "symlink target does not exist")
    agents = os.path.join(root, "AGENTS.md")
    if os.path.isfile(agents):
        with open(agents, encoding="utf-8") as f:
            index = f.read()
        for skill in sorted(glob.glob(
                os.path.join(root, ".agents/skills/*/SKILL.md"))):
            name = os.path.basename(os.path.dirname(skill))
            if f"`{name}`" not in index:
                c.report("FAIL", "AGENTS.md", 0,
                         f"skill not listed in the index: {name}")
    sys.exit(1 if c.fails else 0)


if __name__ == "__main__":
    main()
