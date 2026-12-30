"""The README's sentence about the evallint CI job matches .github/workflows/evallint.yml (Dec 29)."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class ReadmeLintJobTest(unittest.TestCase):
    def test_readme_describes_the_evallint_workflow(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        line = next(l for l in readme.splitlines() if l.startswith("CI also runs [evallint]"))
        workflow = (ROOT / ".github" / "workflows" / "evallint.yml").read_text(encoding="utf-8")
        self.assertIn("workflow `evallint.yml`", line)
        runs = re.findall(r"- run: (.+)", workflow)
        self.assertEqual(len(runs), 2, runs)
        # installed from a pinned commit, as the README's "evallint 0.8.8" implies
        self.assertRegex(runs[0], r"^pip install git\+https://github\.com/RemleyGHooker/evallint@[0-9a-f]{7,40}$")
        # the README says the job uses --strict; the workflow must too
        self.assertIn("with `--strict`", line)
        self.assertIn("--strict", runs[1].split())
        self.assertTrue(runs[1].startswith("evallint . "))


if __name__ == "__main__":
    unittest.main()
