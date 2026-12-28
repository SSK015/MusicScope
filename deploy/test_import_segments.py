import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
spec = importlib.util.spec_from_file_location("import_segments", Path(__file__).with_name("import_segments.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
JOB = "1" * 32

class ImportTests(unittest.TestCase):
    def bundle(self, root, corrupt=False, escape=False):
        folder = root / "data" / JOB
        folder.mkdir(parents=True)
        original = json.dumps({"duration": 1.0, "tracks": []}).encode()
        (folder / "result.json").write_bytes(original)
        (root / "data" / ".musicscope-viewer.sqlite3").write_bytes(b"existing-edits")
        body = b"audio-test-data"
        manifest = {"version": 1, "generation": "f" * 64, "duration": 1.,
            "sample_rate": 44100, "tracks": {"original": {"segments": [
                {"index": 0, "start": 0., "duration": 1., "offset": 0.,
                 "buffer_duration": 1., "bytes": len(body), "sha256":
                  ("0" * 64 if corrupt else hashlib.sha256(body).hexdigest())}]}}}
        archive = root / "input.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            for name, value in {"playback.json": json.dumps(manifest).encode(),
                                "segments/original/0000.mp3": body}.items():
                item = tarfile.TarInfo(JOB + "/" + name)
                item.size = len(value)
                tar.addfile(item, io.BytesIO(value))
            if escape:
                item = tarfile.TarInfo(JOB + "/../escape")
                item.size = 1
                tar.addfile(item, io.BytesIO(b"x"))
        return archive, folder, original

    def test_install_preserves_annotations(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive, folder, original = self.bundle(root)
            report = mod.install(archive, root / "data")
            self.assertEqual(report["segment_files"], 1)
            self.assertEqual((folder / "result.json").read_bytes(), original)
            self.assertEqual((root / "data" / ".musicscope-viewer.sqlite3").read_bytes(), b"existing-edits")
            self.assertTrue((folder / "playback.json").is_file())
            with self.assertRaises(FileExistsError):
                mod.install(archive, root / "data")

    def test_hash_mismatch_never_publishes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive, folder, _ = self.bundle(root, corrupt=True)
            with self.assertRaisesRegex(ValueError, "integrity"):
                mod.install(archive, root / "data")
            self.assertFalse((folder / "playback.json").exists())
            self.assertFalse((folder / "segments").exists())

    def test_rejects_escape_path(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive, folder, _ = self.bundle(root, escape=True)
            with self.assertRaises(ValueError):
                mod.install(archive, root / "data")
            self.assertFalse((root / "data" / "escape").exists())
            self.assertFalse((folder / "segments").exists())

if __name__ == "__main__":
    unittest.main()
