"""Check release selection and corruption detection without ML dependencies."""

import json
from pathlib import Path
import tempfile
import unittest

from reproduction.weights import release_weights, sha256


class ReleaseWeightsTest(unittest.TestCase):
    def make_bundle(self, root):
        models = {"42": {"student": "student.pt", "real": "real.pt"}}
        files = {}
        for name in ("student.pt", "real.pt", "prior.pt"):
            (root / name).write_bytes(name.encode())
            files[name] = {"sha256": sha256(root / name)}
        (root / "manifest.json").write_text(json.dumps({
            "prior": "resnet18", "models": models, "files": files,
            "depth_prior": "prior.pt", "fusion_weight_real": .37,
        }), encoding="utf-8")

    def test_selects_both_students_and_prior(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_bundle(root)
            manifest, selected = release_weights(root, "resnet18", 42)
            self.assertEqual(manifest["fusion_weight_real"], .37)
            self.assertEqual(set(selected), {"student", "real", "depth_prior"})
            self.assertTrue(all(path.is_file() for path in selected.values()))

    def test_rejects_wrong_prior(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_bundle(root)
            with self.assertRaisesRegex(ValueError, "resnet18, not da"):
                release_weights(root, "da", 42)

    def test_rejects_damaged_download(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_bundle(root)
            (root / "real.pt").write_bytes(b"truncated download")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                release_weights(root, "resnet18", 42)


if __name__ == "__main__":
    unittest.main()
