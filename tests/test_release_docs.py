"""Keep package installation instructions and release-specific links synchronized."""

import re
from pathlib import Path
from unittest import TestCase
from urllib.parse import unquote


ROOT = Path(__file__).resolve().parents[1]
GUIDE = "docs/getting-started.md"
PYPI = "docs/pypi.md"
METADATA = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
VERSION = re.search(r'^version\s*=\s*"([^"]+)"', METADATA, re.M).group(1)
REPO = "https://github.com/QUAFU-Quantum/quafu-algorithms/"


def split_guide():
    text = (ROOT / GUIDE).read_text(encoding="utf-8")
    before, _, tail = text.partition("\n## 复现页面输出\n")
    reproduction, _, after = tail.partition("\n## ")
    return before + "\n" + after, reproduction


class ReleaseDocsTests(TestCase):
    def test_user_installs_are_unpinned(self):
        documents = {
            name: (ROOT / name).read_text(encoding="utf-8")
            for name in ("README.md", "README_zh.md", PYPI)
        }
        documents[GUIDE], _ = split_guide()
        for doc, text in documents.items():
            with self.subTest(doc=doc):
                installs = re.findall(r"^python -m pip install (.*quafu-algorithms.*)$", text, re.M)
                expected = ["quafu-algorithms", '"quafu-algorithms[quafu]"']
                if doc == GUIDE:
                    expected += ["--upgrade quafu-algorithms", '--upgrade "quafu-algorithms[quafu]"']
                    self.assertIn("quafu login --help", text)
                else:
                    self.assertNotIn("--upgrade", text)
                self.assertCountEqual(installs, expected)
                self.assertNotIn(VERSION, text)
                if doc != PYPI:
                    self.assertIn("https://pypi.org/project/quafu-algorithms/", text)
        self.check_links("\n".join(documents.values()), "main")

    def test_pypi_uses_its_own_english_description(self):
        self.assertIn(f'readme = "{PYPI}"', METADATA.split("[project]", 1)[1].split("\n[", 1)[0])
        description = (ROOT / PYPI).read_text(encoding="utf-8")
        self.assertNotRegex(description, r"[\u3400-\u9fff]|README_zh|/blob/.*/README")
        self.assertIn("quafu login", description)

    def test_reproduction_and_metadata_use_the_release_tag(self):
        _, reproduction = split_guide()
        self.assertIn(f'{REPO}archive/refs/tags/v{VERSION}.zip', reproduction)
        # The tagged source archive fixes the package version. Install from its root.
        self.assertEqual(
            re.findall(r"pip install (.+)", reproduction),
            ["--constraint tests/constraints-page-examples.txt ."],
        )
        self.assertIn("(../tests/constraints-page-examples.txt)", reproduction)
        self.assertTrue((ROOT / "tests/constraints-page-examples.txt").is_file())
        self.check_links(METADATA, "v" + VERSION)

    def test_release_notes_match_the_package_and_both_readmes(self):
        path = "docs/release-notes.md"
        notes = (ROOT / path).read_text(encoding="utf-8")
        self.assertEqual(notes.splitlines()[0], f"# QUAFU Algorithms {VERSION}")
        for readme in ("README.md", "README_zh.md"):
            with self.subTest(readme=readme):
                self.assertIn(f"]({path})", (ROOT / readme).read_text(encoding="utf-8"))

    def test_guide_covers_source_sdk_and_pip_recovery(self):
        guide, _ = split_guide()
        commands = re.findall(r"^python -m pip install (.+)$", guide, re.M)
        self.assertIn(".", commands)
        self.assertIn('".[quafu]"', commands)
        self.assertIn("--upgrade pip", commands)
        self.assertIn("--no-index --find-links . --upgrade pip", commands)
        self.assertIn("python -m pip check", guide)

    def test_translated_readmes_have_the_same_code_and_output(self):
        def blocks(name):
            text = (ROOT / name).read_text(encoding="utf-8")
            return re.findall(r"^```(\w+)\n(.*?)\n```$", text, re.M | re.S)

        english = blocks("README.md")
        self.assertIn("python", [lang for lang, _ in english])
        self.assertEqual(english, blocks("README_zh.md"))
        # PyPI shows the user example without the repository development commands.
        self.assertEqual([block for block in english if block[0] in ("python", "text")],
                         [block for block in blocks(PYPI) if block[0] in ("python", "text")])

    def check_links(self, text, expected_ref):
        links = re.findall(re.escape(REPO) + r'(?:tree|blob)/([^/)"\s]+)([^)"\s]*)', text)
        self.assertTrue(links)
        for tag, suffix in links:
            with self.subTest(link=suffix):
                self.assertEqual(tag, expected_ref)
                path, _, anchor = suffix.partition("#")
                target = ROOT / unquote(path).lstrip("/")
                self.assertTrue(target.exists())
                if anchor:
                    headings = re.findall(r"^#+ (.+)$", target.read_text(encoding="utf-8"), re.M)
                    self.assertIn(unquote(anchor), [h.lower().replace(" ", "-") for h in headings])

    def test_index_links_each_handoff(self):
        index = (ROOT / "docs/algorithms.md").read_text(encoding="utf-8")
        pages = {page.parent.name for page in (ROOT / "examples").glob("*/page-handoff.md")}
        links = re.findall(r"\.\./examples/([^/]+)/page-handoff\.md", index)
        self.assertEqual(sorted(links), sorted(pages))
        self.assertGreaterEqual(len(pages), 9)
