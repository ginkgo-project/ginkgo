#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
# SPDX-License-Identifier: BSD-3-Clause
"""Unit tests for check_agent_files.py."""
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest

CHECKER = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "check_agent_files.py")

GOOD_SKILL = textwrap.dedent("""\
    ---
    name: ginkgo-x
    description: Use when testing the checker.
    ---

    # X

    See `core/base/real.hpp` and `GKO_REAL_MACRO`.
    """)


class CheckerTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        subprocess.run(["git", "init", "-q", self.root], check=True)
        self.write("core/base/real.hpp", "#define GKO_REAL_MACRO 1\n")
        self.write("core/test/base/foo.cpp", "// test\n")
        self.mentions = os.path.join(self.root, "mentions.json")
        self.allow = os.path.join(self.root, "allow.txt")
        with open(self.mentions, "w") as f:
            json.dump({}, f)
        open(self.allow, "w").close()

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, rel, text):
        path = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        subprocess.run(["git", "-C", self.root, "add", rel], check=True)

    def run_checker(self, *extra, mentions=True, env=None, pyflags=()):
        args = [sys.executable, *pyflags, CHECKER, "--root", self.root,
                "--allowlist", self.allow]
        if mentions:
            args += ["--mentions", self.mentions]
        res = subprocess.run(args + list(extra), capture_output=True,
                             text=True, encoding="utf-8", errors="replace",
                             env=env)
        return res.returncode, res.stdout + res.stderr

    def skill(self, text, folder="ginkgo-x"):
        self.write(f".agents/skills/{folder}/SKILL.md", text)

    def test_good_skill_passes(self):
        self.skill(GOOD_SKILL)
        code, out = self.run_checker()
        self.assertEqual(code, 0, out)

    def test_name_mismatch_fails(self):
        self.skill(GOOD_SKILL.replace("name: ginkgo-x", "name: ginkgo-y"))
        code, out = self.run_checker()
        self.assertEqual(code, 1)
        self.assertIn("name", out)

    def test_missing_description_fails(self):
        self.skill(GOOD_SKILL.replace(
            "description: Use when testing the checker.\n", ""))
        code, out = self.run_checker()
        self.assertEqual(code, 1)
        self.assertIn("description", out)

    def test_missing_path_fails(self):
        self.skill(GOOD_SKILL + "\nAlso `core/does_not_exist.hpp`.\n")
        code, out = self.run_checker()
        self.assertEqual(code, 1)
        self.assertIn("core/does_not_exist.hpp", out)

    def test_missing_dot_directory_path_fails(self):
        self.skill(GOOD_SKILL + "\nSee `.agents/skills/no-such-skill`.\n")
        code, out = self.run_checker()
        self.assertEqual(code, 1)
        self.assertIn(".agents/skills/no-such-skill", out)

    def test_ctest_name_resolves(self):
        self.skill(GOOD_SKILL + "\nRun `core/test/base/foo`.\n")
        code, out = self.run_checker()
        self.assertEqual(code, 0, out)

    def test_placeholder_paths_are_skipped(self):
        self.skill(GOOD_SKILL +
                   "\n`core/<module>/x.hpp`, `build/foo/bar`, `a/*.cpp`\n")
        code, out = self.run_checker()
        self.assertEqual(code, 0, out)

    def test_bare_extensions_are_not_paths(self):
        self.skill(GOOD_SKILL + "\nFiles `.cu`, `.hip.cpp`, `.dp.cpp`.\n")
        code, out = self.run_checker()
        self.assertEqual(code, 0, out)

    def test_allowlisted_path_is_skipped(self):
        self.skill(GOOD_SKILL + "\nSee `REVIEWING.md`.\n")
        with open(self.allow, "w") as f:
            f.write("REVIEWING.md\n")
        code, out = self.run_checker()
        self.assertEqual(code, 0, out)

    def test_broken_relative_link_fails(self):
        self.skill(GOOD_SKILL + "\nSee [other](../ginkgo-z/SKILL.md).\n")
        code, out = self.run_checker()
        self.assertEqual(code, 1)
        self.assertIn("ginkgo-z", out)

    def test_unknown_macro_fails(self):
        self.skill(GOOD_SKILL + "\nUse `GKO_NOT_A_MACRO`.\n")
        code, out = self.run_checker()
        self.assertEqual(code, 1)
        self.assertIn("GKO_NOT_A_MACRO", out)

    def test_macro_only_in_agent_files_fails(self):
        self.write("AGENTS.md", "Use `GKO_ONLY_HERE`.\n")
        self.skill(GOOD_SKILL + "\nUse `GKO_ONLY_HERE`.\n")
        code, out = self.run_checker()
        self.assertEqual(code, 1)
        self.assertIn("GKO_ONLY_HERE", out)

    def test_macro_only_in_docs_or_removed_options_fails(self):
        self.write("CHANGELOG.md", "Removed `GKO_GONE` and GINKGO_OLD.\n")
        self.write("cmake/removed_options.cmake", "# GINKGO_OLD removed\n")
        self.write("doc/notes/old.md", "Old `GKO_NESTED_GONE`.\n")
        self.skill(GOOD_SKILL + "\nUse `GKO_GONE`, `GINKGO_OLD` and "
                   "`GKO_NESTED_GONE`.\n")
        code, out = self.run_checker()
        self.assertEqual(code, 1)
        self.assertIn("GKO_GONE", out)
        self.assertIn("GINKGO_OLD", out)
        self.assertIn("GKO_NESTED_GONE", out)

    def test_macro_only_in_dox_or_checker_tests_fails(self):
        self.write("doc/headers/old.dox", "GKO_DOX_ONLY\n")
        self.write("dev_tools/scripts/test_check_agent_files.py",
                   "GKO_FIXTURE_ONLY = 1\n")
        self.skill(GOOD_SKILL + "\nUse `GKO_DOX_ONLY` and "
                   "`GKO_FIXTURE_ONLY`.\n")
        code, out = self.run_checker()
        self.assertEqual(code, 1)
        self.assertIn("GKO_DOX_ONLY", out)
        self.assertIn("GKO_FIXTURE_ONLY", out)

    def test_non_ascii_text_under_ascii_locale(self):
        self.skill(GOOD_SKILL + "\nA \u2192 B, 3 \u00d7 3.\n")
        env = dict(os.environ, LC_ALL="C", PYTHONCOERCECLOCALE="0",
                   PYTHONUTF8="0")
        code, out = self.run_checker(env=env, pyflags=("-X", "utf8=0"))
        self.assertEqual(code, 0, out)

    def test_wrong_case_path_fails(self):
        self.skill(GOOD_SKILL + "\nSee `Core/base/real.hpp`.\n")
        code, out = self.run_checker()
        self.assertEqual(code, 1)
        self.assertIn("Core/base/real.hpp", out)

    def test_broken_symlink_fails(self):
        self.skill(GOOD_SKILL)
        os.makedirs(os.path.join(self.root, ".claude"))
        os.symlink("../.agents/nope",
                   os.path.join(self.root, ".claude/skills"))
        code, out = self.run_checker()
        self.assertEqual(code, 1)
        self.assertIn(".claude/skills", out)

    def test_broken_copilot_links_fail(self):
        self.skill(GOOD_SKILL)
        os.makedirs(os.path.join(self.root, ".github"))
        os.symlink("../.agents/nope",
                   os.path.join(self.root, ".github/skills"))
        os.symlink("NOPE.md", os.path.join(self.root, "REVIEW.md"))
        code, out = self.run_checker()
        self.assertEqual(code, 1)
        self.assertIn(".github/skills", out)
        self.assertIn("REVIEW.md", out)

    def test_skill_missing_from_agents_index_fails(self):
        self.write("AGENTS.md", "# Agents\n\nNo skills listed.\n")
        self.skill(GOOD_SKILL)
        code, out = self.run_checker()
        self.assertEqual(code, 1)
        self.assertIn("ginkgo-x", out)

    def test_skill_listed_in_agents_index_passes(self):
        self.write("AGENTS.md", "# Agents\n\n- `ginkgo-x`: testing.\n")
        self.skill(GOOD_SKILL)
        code, out = self.run_checker()
        self.assertEqual(code, 0, out)

    def test_cmake_option_after_dash_d_is_checked(self):
        self.write("CMakeLists.txt", "option(GINKGO_REAL_OPTION \"\" ON)\n")
        self.skill(GOOD_SKILL + "\nRun `cmake -DGINKGO_REAL_OPTION=ON "
                   "-DGINKGO_NOT_AN_OPTION=ON`.\n")
        code, out = self.run_checker()
        self.assertEqual(code, 1)
        self.assertIn("GINKGO_NOT_AN_OPTION", out)
        self.assertNotIn("GINKGO_REAL_OPTION", out)

    def test_forbidden_token_fails(self):
        self.skill(GOOD_SKILL + "\nRun cuda2hip on it.\n")
        forbidden = os.path.join(self.root, "forbidden.txt")
        with open(forbidden, "w") as f:
            f.write("cuda2hip\n")
        code, out = self.run_checker("--forbidden", forbidden)
        self.assertEqual(code, 1)
        self.assertIn("cuda2hip", out)

    def test_no_forbidden_or_mentions_by_default(self):
        self.skill(GOOD_SKILL + "\nRun cuda2hip on it.\n")
        with open(self.mentions, "w") as f:
            json.dump({"AGENTS.md": ["x"]}, f)
        code, out = self.run_checker(mentions=False)
        self.assertEqual(code, 0, out)

    def test_block_scalar_description_fails(self):
        self.skill(GOOD_SKILL.replace(
            "description: Use when testing the checker.",
            "description: >\n  Use when testing the checker."))
        code, out = self.run_checker()
        self.assertEqual(code, 1)
        self.assertIn("single-line", out)

    def test_github_mention_fails(self):
        self.skill(GOOD_SKILL + "\nAsk @someone about it.\n")
        code, out = self.run_checker()
        self.assertEqual(code, 1)
        self.assertIn("@someone", out)

    def test_doxygen_in_code_span_is_not_a_mention(self):
        self.skill(GOOD_SKILL + "\nUse `@param` and `@brief`.\n")
        code, out = self.run_checker()
        self.assertEqual(code, 0, out)

    def reviewing(self, rules):
        self.write("REVIEWING.md",
                   "# Reviewing\n\n## Rule format\n\nx\n\n## Rules\n\n" + rules)

    def test_rule_heading_and_order(self):
        body = "a\nb\nc\n\n"
        self.reviewing("## test.a (important, x)\n\n" + body +
                       "## arch.b (critical, y)\n\n" + body)
        code, out = self.run_checker()
        self.assertEqual(code, 1)
        self.assertIn("order", out)

    def test_rule_bad_severity_fails(self):
        self.reviewing("## arch.c (severe, z)\n\na\nb\nc\n")
        code, out = self.run_checker()
        self.assertEqual(code, 1)
        self.assertIn("arch.c", out)

    def test_unknown_rule_id_in_skill_fails(self):
        self.reviewing("## arch.real (critical, z)\n\na\nb\nc\n")
        self.write(".agents/skills/ginkgo-x/references/kinds.md",
                   "Stubs [arch.real]; gone [arch.renamed-away].\n")
        self.skill(GOOD_SKILL)
        code, out = self.run_checker()
        self.assertEqual(code, 1)
        self.assertIn("arch.renamed-away", out)
        self.assertNotIn("unknown rule ID: arch.real", out)

    def test_rule_body_length(self):
        self.reviewing("## arch.d (critical, z)\n\n" +
                       "".join(f"line {i}\n" for i in range(9)))
        code, out = self.run_checker()
        self.assertEqual(code, 1)
        self.assertIn("arch.d", out)

    def test_good_rules_pass_and_provenance_not_counted(self):
        self.reviewing("## arch.e (critical, z)\n\n"
                       "<!-- provenance:\n  #1→#2 x;\n  #3→#4 y;\n"
                       "  #5→#6 z;\n  #7→#8 w;\n  #9→#10 v;\n  #11→#12 u;\n-->\n\n"
                       "a\nb\nc\n\n## test.f (suggestion, q)\n\na\nb\nc\n")
        code, out = self.run_checker()
        self.assertEqual(code, 0, out)

    def test_required_mention_missing(self):
        self.skill(GOOD_SKILL)
        with open(self.mentions, "w") as f:
            json.dump({".agents/skills/ginkgo-x/SKILL.md":
                       ["GINKGO_FAST_TESTS"]}, f)
        code, out = self.run_checker()
        self.assertEqual(code, 1)
        self.assertIn("GINKGO_FAST_TESTS", out)

    def test_required_file_missing(self):
        with open(self.mentions, "w") as f:
            json.dump({"AGENTS.md": ["x"]}, f)
        code, out = self.run_checker()
        self.assertEqual(code, 1)
        self.assertIn("AGENTS.md", out)

    def test_long_skill_warns_only(self):
        self.skill(GOOD_SKILL + "x\n" * 320)
        code, out = self.run_checker()
        self.assertEqual(code, 0, out)
        self.assertIn("WARN", out)


if __name__ == "__main__":
    unittest.main()
