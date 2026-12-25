"""Verify copied Markdown examples and the default output of each offline script."""

import difflib
from importlib.metadata import version
from importlib.util import find_spec
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


PAGES = (
    "vqe", "qaoa", "qrng", "grover_adaptive", "quantum_kernel",
    "amplitude_estimation", "vqc", "qcbm", "deutsch",
)
GUIDE_NAMES = ("getting-started.md", "getting-started_en.md")
INTRO_DOCS = ("README.md", "README_zh.md", "docs/pypi.md") + tuple(f"docs/{name}" for name in GUIDE_NAMES)
BLOCK = re.compile(
    r"^<!-- page-check: (simulator|replay)((?: [^\s]+)*) -->[ \t]*\n(?:[ \t]*\n)*"
    r"```python\n(.*?)\n```[ \t]*\n(?:[ \t]*\n)*```text\n(.*?)\n```[ \t]*$",
    re.MULTILINE | re.DOTALL,
)


def run_example(script, cwd, env, label, *args):
    """Use a fresh interpreter with only the installed package and the script's inputs."""
    command = [sys.executable, "-I", "-B", "-X", "utf8"]
    if sys.version_info[:2] == (3, 9):
        # Qiskit 2.2 warns on direct import from __main__. Report this once in
        # main(), and keep treating all other stderr as an example failure.
        command += ["-W", "ignore:Using Qiskit with Python 3.9 is deprecated:DeprecationWarning"]
    result = subprocess.run(
        [*command, str(script), *args],
        cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8",
        timeout=180,
    )
    if result.returncode or result.stderr:
        raise RuntimeError(f"{label} failed ({result.returncode})\n{result.stderr}")
    return result.stdout


def compare_output(label, actual, expected):
    if actual != expected:
        diff = difflib.unified_diff(expected.splitlines(keepends=True), actual.splitlines(keepends=True),
                                    fromfile="page", tofile="stdout")
        raise AssertionError(f"{label}\n{''.join(diff)}")


def check_page(path, env, *, required="simulator"):
    markdown = path.read_text(encoding="utf-8")
    # Never execute the documented cloud example as part of offline verification.
    if path.name in GUIDE_NAMES:
        markdown, count = re.subn(
            r"^<!-- cloud-example -->\n```python\n.*?\n```[ \t]*$", "", markdown,
            flags=re.MULTILINE | re.DOTALL,
        )
        if count != 1:
            raise ValueError("The quickstart must identify its cloud call explicitly")
    blocks = BLOCK.findall(markdown)
    marked = len(re.findall(r"^<!-- page-check:", markdown, re.MULTILINE))
    python_fences = len(re.findall(r"^```python[ \t]*$", markdown, re.MULTILINE))
    if not blocks or not len(blocks) == marked == python_fences:
        raise ValueError(f"{path}: every Python block needs a label and expected output")
    if not any(block[0] == required for block in blocks):
        raise ValueError(f"{path}: a {required} example is required")

    handoff = path.name == "page-handoff.md"
    section = path.parent.name if handoff else path.stem
    if handoff:
        scripts = list(path.parent.glob("run_*.py"))
        if len(scripts) != 1 or len(blocks) != 1 or blocks[0][0] != "simulator":
            raise ValueError(f"{path}: expected one default script and one offline simulation")

    for number, (mode, assets, code, expected) in enumerate(blocks, 1):
        label = f"{section} / {mode} {number}"
        with TemporaryDirectory(prefix="quafu-page-") as temp:
            working = Path(temp)
            for relative in assets.split():
                asset = (path.parent / relative).resolve()
                target = working / asset.name
                if not asset.is_relative_to(path.parent) or not asset.is_file() or target.exists():
                    raise ValueError(f"{label}: invalid or duplicate asset {relative}")
                shutil.copyfile(asset, target)
            pasted = working / "copied.py"
            pasted.write_text(code + "\n", encoding="utf-8")
            copied = run_example(pasted, working, env, label)
        # The Python 3.9 numerical stack can change one QCBM sample. Accept only
        # the complete documented transcript, and still match the script exactly.
        if handoff and section == "qcbm" and sys.version_info[:2] == (3, 9):
            alternate = re.search(r"<!-- alternative-output: python3\.9 -->\n```text\n(.*?)\n```", markdown, re.S)
            if alternate and copied == alternate.group(1) + "\n":
                expected = alternate.group(1)
                label += " (Python 3.9 output)"
        compare_output(label, copied, expected + "\n")
        if handoff:
            script = scripts[0].resolve()
            stdout = run_example(script, path.resolve().parents[2], env, script.name)
            compare_output(script.name, stdout, copied)
            label += f" + {script.name}"
        print(f"PASS  {label}", flush=True)
    return [mode for mode, *_ in blocks]


def main():
    examples = Path(__file__).resolve().parent
    pyproject = (examples.parent / "pyproject.toml").read_text(encoding="utf-8")
    expected = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.MULTILINE)
    installed = version("quafu-algorithms")
    if not expected or installed != expected.group(1) or find_spec("quafu") is not None:
        raise RuntimeError("Install this checkout's algorithm package in a clean environment with no QUAFU SDK")
    print(f"Python {sys.version.split()[0]}, quafu-algorithms {installed}, QUAFU SDK absent", flush=True)
    if sys.version_info[:2] == (3, 9):
        print("Qiskit 2.2 deprecates Python 3.9. These examples use its last compatible series.", flush=True)
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1"}
    modes = [mode for case in PAGES for mode in check_page(examples / case / "page-handoff.md", env)]
    intro = [mode for document in INTRO_DOCS for mode in check_page(examples.parent / document, env)]
    history = check_page(examples / "first-batch-baihua-public-records.md", env, required="replay")
    if history != ["replay"] * 5:
        raise ValueError("Expected five offline Baihua count examples")
    print(f"{len(PAGES)} pages, {len(modes)} blocks, {len(PAGES)} scripts, "
          f"{len(intro)} getting-started examples, {len(history)} replays")


if __name__ == "__main__":
    main()
