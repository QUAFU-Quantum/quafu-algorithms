"""Keep package installation instructions and release-specific links synchronized."""

import re
from pathlib import Path
from unittest import TestCase
from urllib.parse import unquote


ROOT = Path(__file__).resolve().parents[1]


class ReleaseDocsTests(TestCase):
    def test_installation_and_source_links_match_this_release(self):
        metadata = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        version = re.search(r'^version\s*=\s*"([^"]+)"', metadata, re.M).group(1)
        base = "https://github.com/QUAFU-Quantum/quafu-algorithms/"
        sources = [metadata]
        for doc in ("README.md", "docs/getting-started.md"):
            text = (ROOT / doc).read_text(encoding="utf-8")
            installs = re.findall(r'python -m pip install "(quafu-algorithms[^"]*)"', text)
            self.assertEqual(installs, [f"quafu-algorithms=={version}", f"quafu-algorithms[quafu]=={version}"])
            sources.append(text)
        # Check tag links against the local files before a tag exists on GitHub.
        links = re.findall(re.escape(base) + r'(?:tree|blob)/([^/)"\s]+)([^)"\s]*)', "\n".join(sources))
        self.assertTrue(links)
        for tag, suffix in links:
            with self.subTest(link=suffix):
                self.assertEqual(tag, "v" + version)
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
