"""Public-repo hygiene: no private names, personal paths or deployment details
may appear in any tracked file. The forbidden words are assembled from pieces so
this file does not match its own scan."""
import pathlib
import re
import subprocess
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCOPE = ("src/", "tests/", "bench/", "README.md", "pyproject.toml", "LICENSE")
FORBIDDEN = ["".join(p) for p in (
    ("jar", "vis"), ("kri", "shan"), ("sub", "udhi"), ("fri", "day"), ("swe", "ta"),
    ("avy", "ukt"), ("mich", "elin"), ("moms", "akhi"), ("mem", "store"),
    ("lean", ".db"), ("/Us", "ers/"), ("/ho", "me/"), ("ri", "tu\\b"),
)]
PATTERN = re.compile("|".join(FORBIDDEN), re.IGNORECASE)


def tracked() -> list[pathlib.Path]:
    """Tracked files in SCOPE (plus untracked ones about to be added)."""
    try:
        out = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", *SCOPE],
                             cwd=ROOT, capture_output=True, text=True, check=True).stdout
        names = out.split()
    except (OSError, subprocess.CalledProcessError):
        names = [str(p.relative_to(ROOT)) for s in SCOPE for p in
                 ([ROOT / s] if (ROOT / s).is_file() else (ROOT / s).rglob("*"))]
    return [ROOT / n for n in names if (ROOT / n).is_file()]


class HygieneTest(unittest.TestCase):
    def test_no_private_names_or_paths_in_tracked_files(self) -> None:
        files = tracked()
        self.assertTrue(any(f.name == "store.py" for f in files))
        hits = []
        for f in files:
            try:
                text = f.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for n, line in enumerate(text.splitlines(), 1):
                if m := PATTERN.search(line):
                    hits.append("%s:%d: %s" % (f.relative_to(ROOT), n, m.group(0)))
        self.assertEqual(hits, [])


if __name__ == "__main__":
    unittest.main()
