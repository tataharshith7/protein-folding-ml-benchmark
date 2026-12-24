import tarfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.benchmark_data import discover


class DiscoveryTests(unittest.TestCase):
    def test_nested_archive_and_versions(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "interim"
            robot = base / "3drobot/3DRobot_set"
            robot.mkdir(parents=True)
            archive = robot / "4HKGA.tar.bz2"
            with tarfile.open(archive, "w:bz2") as tar:
                for name in ("native.pdb", "decoy1.pdb"):
                    file = root / name
                    file.write_text(name)
                    tar.add(file, arcname="4HKGA/" + name)
            targets = base / "casp16/targets/Targets_processed"
            predictions = base / "casp16/predictions"
            targets.mkdir(parents=True)
            for v in (1, 2):
                (targets / f"T1298_v{v}.pdb").write_text(str(v))
            for name in ("T1298v1TS001_1", "T1298_v2/T1298TS001_1", "T1298TS002_1"):
                file = predictions / name
                file.parent.mkdir(parents=True, exist_ok=True)
                file.touch()
            for _ in range(2):
                issues = []
                groups = discover(root, issues)
                self.assertEqual(len(groups), 3)
                self.assertTrue(archive.exists())
                for v in (1, 2):
                    ref, paths = groups["casp16", f"T1298V{v}"]
                    self.assertEqual(ref.read_text(), str(v))
                    self.assertEqual(len(paths), 1)
                    self.assertIn(f"v{v}", str(paths[0]))
                self.assertEqual(len(issues), 1)
                self.assertIn("unversioned", issues[0][-1])
