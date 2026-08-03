import json
import tempfile
import unittest
from pathlib import Path

from dsc.profiling import bundled_bands, resolve_profiled_band, select_band


class ProfilingTests(unittest.TestCase):
    def test_best_contiguous_window(self):
        self.assertEqual(select_band([0.0, 1.0, 4.0, 5.0, 2.0], 2), (2, 3))

    def test_bundled_profiles(self):
        self.assertEqual(
            bundled_bands(),
            {
                "qwen3-4b": (23, 28),
                "qwen3-8b": (25, 30),
                "qwen3-14b": (30, 35),
            },
        )

    def test_explicit_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.json"
            path.write_text(json.dumps({
                "model": "example/Test-Model",
                "sens": {"Ein_kl": [0.0, 2.0, 3.0, 1.0]},
            }))
            band, source = resolve_profiled_band(
                "example/Test-Model", path, band_size=2
            )
            self.assertEqual(band, (1, 2))
            self.assertEqual(source, path)

    def test_profile_model_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.json"
            path.write_text(json.dumps({
                "model": "example/Other-Model",
                "sens": {"Ein_kl": [0.0, 1.0]},
            }))
            with self.assertRaisesRegex(ValueError, "does not match"):
                resolve_profiled_band("example/Test-Model", path, band_size=1)


if __name__ == "__main__":
    unittest.main()
