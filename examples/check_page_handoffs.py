"""Run the offline handoff code directly from Markdown and compare its output."""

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
BLOCK = re.compile(
    r"^<!-- page-check: (simulator|replay)((?: [^\s]+)*) -->[ \t]*\n(?:[ \t]*\n)*"
    r"```python\n(.*?)\n```[ \t]*\n(?:[ \t]*\n)*```text\n(.*?)\n```[ \t]*$",
    re.MULTILINE | re.DOTALL,
)


def check_page(path, env, *, required="simulator"):
    markdown = path.read_text(encoding="utf-8")
    # Never execute the documented cloud example as part of offline verification.
    if path.name == "getting-started.md":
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

    for number, (mode, assets, code, expected) in enumerate(blocks, 1):
        section = path.parent.name if path.name == "page-handoff.md" else path.stem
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
            result = subprocess.run(
                [sys.executable, "-I", "-B", "-X", "utf8", str(pasted)],
                cwd=working, env=env, capture_output=True, text=True, encoding="utf-8",
                timeout=180,
            )
        if result.returncode or result.stderr:
            raise RuntimeError(f"{label} failed ({result.returncode})\n{result.stderr}")
        expected_lines = (expected + "\n").splitlines(keepends=True)
        if result.stdout != expected + "\n":
            diff = difflib.unified_diff(expected_lines, result.stdout.splitlines(keepends=True),
                                        fromfile="page", tofile="stdout")
            raise AssertionError(f"{label}\n{''.join(diff)}")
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
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1"}
    modes = [mode for case in PAGES for mode in check_page(examples / case / "page-handoff.md", env)]
    for document in ("README.md", "docs/getting-started.md"):
        check_page(examples.parent / document, env)
    history = check_page(examples / "first-batch-baihua-public-records.md", env, required="replay")
    if history != ["replay"] * 5:
        raise ValueError("Expected five offline Baihua count examples")
    print(f"{len(PAGES)} pages, {len(modes)} blocks, 2 getting-started examples, {len(history)} replays")


if __name__ == "__main__":
    main()
