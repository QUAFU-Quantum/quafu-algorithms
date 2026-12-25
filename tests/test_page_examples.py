"""Keep offline copy checks aligned with the scripts and the published examples."""

import importlib.util
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest
from unittest.mock import patch


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
spec = importlib.util.spec_from_file_location("handoffs", EXAMPLES / "check_page_handoffs.py")
handoffs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(handoffs)


class PageExampleTests(unittest.TestCase):
    def test_all_intro_docs_and_algorithm_folders_are_checked(self):
        self.assertCountEqual(
            handoffs.INTRO_DOCS,
            ("README.md", "README_zh.md", "docs/pypi.md", "docs/getting-started.md", "docs/getting-started_en.md"),
        )
        pages = [page.parent.name for page in EXAMPLES.glob("*/page-handoff.md")]
        self.assertCountEqual(handoffs.PAGES, pages)

    def test_quickstart_never_executes_the_device_block(self):
        code = []

        def capture(script, cwd, env, label):
            code.append(script.read_text(encoding="utf-8"))
            return "[[1.0, 0.3178]]\n"

        for name in handoffs.GUIDE_NAMES:
            with self.subTest(guide=name), patch.object(handoffs, "run_example", side_effect=capture):
                code.clear()
                self.assertEqual(handoffs.check_page(EXAMPLES.parent / "docs" / name, {}), ["simulator"])
                self.assertEqual(len(code), 1)
                self.assertNotIn("Baihua", code[0])

    def test_default_script_cannot_drift_from_the_copy_block(self):
        page = EXAMPLES / "grover_adaptive/page-handoff.md"
        expected = handoffs.BLOCK.search(page.read_text(encoding="utf-8")).group(4) + "\n"
        with patch.object(handoffs, "run_example", side_effect=[expected, expected + "extra output\n"]):
            with self.assertRaisesRegex(AssertionError, "run_loading.py"):
                handoffs.check_page(page, {})

    def test_unexpected_stderr_fails_even_for_successful_commands(self):
        result = subprocess.CompletedProcess(["python"], 0, "answer\n", "unexpected warning")
        with patch.object(subprocess, "run", return_value=result):
            with self.assertRaisesRegex(RuntimeError, "unexpected warning"):
                handoffs.run_example("example.py", EXAMPLES, {}, "test")

    def test_qcbm_alternate_transcript_is_specific_to_python_39(self):
        page = EXAMPLES / "qcbm/page-handoff.md"
        markdown = page.read_text(encoding="utf-8")
        alternate = re.search(r"<!-- alternative-output: python3\.9 -->\n```text\n(.*?)```", markdown, re.S).group(1)
        with patch.object(handoffs, "run_example", return_value=alternate) as run:
            with patch.object(sys, "version_info", (3, 9)):
                self.assertEqual(handoffs.check_page(page, {}), ["simulator"])
                run.return_value = alternate + "unverified\n"
                with self.assertRaises(AssertionError):
                    handoffs.check_page(page, {})
            with patch.object(sys, "version_info", (3, 11)):
                run.return_value = alternate
                with self.assertRaises(AssertionError):
                    handoffs.check_page(page, {})

    def test_replay_mode_matches_the_amplitude_record(self):
        page = (EXAMPLES / "first-batch-baihua-public-records.md").read_text(encoding="utf-8")
        expected, = [output for mode, _, code, output in handoffs.BLOCK.findall(page)
                     if mode == "replay" and "estimate_amplitude(" in code]
        script = EXAMPLES / "amplitude_estimation/run_amplitude_estimation.py"
        env = {**os.environ, "OPENBLAS_NUM_THREADS": "1"}
        stdout = handoffs.run_example(script, EXAMPLES.parent, env, "amplitude replay", "--replay")
        self.assertEqual(stdout, expected + "\n")
