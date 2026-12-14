import os
import stat
import tempfile
import unittest
from pathlib import Path

from city_analyser.analysis_cache import atomic_write_bytes


class AtomicWriteTests(unittest.TestCase):
    def test_published_files_follow_the_umask_instead_of_mkstemp_0600(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "artifact.json"
            atomic_write_bytes(path, b"{}\n")
            umask = os.umask(0)
            os.umask(umask)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o666 & ~umask)
            self.assertEqual(path.read_bytes(), b"{}\n")
            self.assertEqual([item.name for item in Path(directory).iterdir()], ["artifact.json"])


if __name__ == "__main__":
    unittest.main()
