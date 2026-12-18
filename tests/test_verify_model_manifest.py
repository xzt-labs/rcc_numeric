import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import verify_model_manifest as verifier


class VerifyModelManifestTests(unittest.TestCase):
    def test_accepts_sha256_and_git_blob_sha1(self):
        with tempfile.TemporaryDirectory() as temporary:
            model_dir = Path(temporary)
            payload = b"rcc-manifest-test\n"
            (model_dir / "fixture.bin").write_bytes(payload)
            manifest = {
                "files": [{
                    "path": "fixture.bin",
                    "size_bytes": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "git_blob_sha1": hashlib.sha1(
                        f"blob {len(payload)}".encode("ascii") + bytes([0]) + payload
                    ).hexdigest(),
                    "required": True,
                }]
            }
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                result = verifier.verify(manifest, model_dir)
            self.assertEqual(result, (1, 0))
            self.assertIn("OK       fixture.bin", output.getvalue())

    def test_rejects_sha256_mismatch(self):
        with tempfile.TemporaryDirectory() as temporary:
            model_dir = Path(temporary)
            (model_dir / "fixture.bin").write_bytes(b"actual")
            manifest = {
                "files": [{
                    "path": "fixture.bin",
                    "sha256": "0" * 64,
                    "required": True,
                }]
            }
            with contextlib.redirect_stdout(io.StringIO()):
                result = verifier.verify(manifest, model_dir)
            self.assertEqual(result, (0, 1))

    def test_rejects_missing_required_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            manifest = {
                "files": [{
                    "path": "missing.bin",
                    "sha256": "0" * 64,
                    "required": True,
                }]
            }
            with contextlib.redirect_stdout(io.StringIO()):
                result = verifier.verify(manifest, Path(temporary))
            self.assertEqual(result, (0, 1))

    def test_rejects_size_mismatch(self):
        with tempfile.TemporaryDirectory() as temporary:
            model_dir = Path(temporary)
            (model_dir / "fixture.bin").write_bytes(b"short")
            manifest = {
                "files": [{
                    "path": "fixture.bin",
                    "size_bytes": 999,
                    "sha256": hashlib.sha256(b"short").hexdigest(),
                    "required": True,
                }]
            }
            with contextlib.redirect_stdout(io.StringIO()):
                result = verifier.verify(manifest, model_dir)
            self.assertEqual(result, (0, 1))

    def test_rejects_path_outside_model_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            outside = root.parent / "outside-fixture.bin"
            outside.write_bytes(b"outside")
            try:
                manifest = {"files": [{
                    "path": "../outside-fixture.bin",
                    "sha256": hashlib.sha256(b"outside").hexdigest(),
                    "required": True,
                }]}
                with contextlib.redirect_stdout(io.StringIO()):
                    result = verifier.verify(manifest, root)
                self.assertEqual(result, (0, 1))
            finally:
                outside.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
