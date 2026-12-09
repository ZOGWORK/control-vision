"""Learned shot model scripts (scripts/analytics/shot_model_*.py): failure paths and candidate suppression."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analytics"))

import shot_model_data  # noqa: E402
import shot_model_train  # noqa: E402


class PseudoLabelFailures(unittest.TestCase):
    def test_empty_dets_root_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit) as cm:
                shot_model_data.pseudo_main(Path(tmp) / "out", Path(tmp) / "no-such-dets", set(), 1)
            self.assertIn("no shard", str(cm.exception.code))

    def test_stale_temp_shards_removed(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            out.mkdir()
            (out / "EV__Q1.tmp123.npz").write_bytes(b"partial")
            np.savez(out / "EV__Q2.npz", y_shot=np.array([1], np.int8))
            shot_model_data.pseudo_main(out, Path(tmp) / "dets", set(), 1)   # one shard there, so no exit
            self.assertEqual(sorted(f.name for f in out.iterdir()), ["EV__Q2.npz"])


class OverlapSuppression(unittest.TestCase):
    def test_one_shot_per_overlapping_flight(self):
        meta = [{"match": "E/Q1", "track": 1, "t": 10.0, "t_end": 11.0},
                {"match": "E/Q1", "track": 1, "t": 9.8, "t_end": 11.2},    # the same flight cut wider
                {"match": "E/Q1", "track": 1, "t": 12.0, "t_end": 13.0},   # a later flight, same track
                {"match": "E/Q1", "track": 2, "t": 10.0, "t_end": 11.0},   # another track
                {"match": "E/Q1", "track": 3, "t": 10.0, "t_end": 11.0}]   # below threshold
        ps = np.array([0.7, 0.9, 0.6, 0.8, 0.4])
        pm = np.array([0.2, 0.8, 0.9, 0.1, 0.9])
        by = shot_model_train.pick(np.arange(5), ps, pm, meta)
        self.assertEqual(sorted((s["t"], s["made"]) for s in by["E/Q1"]), [(9.8, True), (10.0, False), (12.0, True)])


if __name__ == "__main__":
    unittest.main()
