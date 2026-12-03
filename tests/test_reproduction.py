"""Packaging checks run without datasets, CUDA or third-party Python packages."""

import contextlib
import csv
import io
from pathlib import Path
import tempfile
import unittest
import zipfile

from reproduction.cli import STAGES, tables
from reproduction.downloads import extract_zip_members
from reproduction.workspace import REPO, initialize, portable, read


class ReproductionTest(unittest.TestCase):
    def test_audited_cohort_excludes_released_validation_drives(self):
        audit = read(REPO / "runs/revision_v15/kitti_mapping_audit.json")
        self.assertEqual(len(audit["new_rows"]), 400)
        self.assertFalse(any(r["validation_drive_overlap"] for r in audit["new_rows"]))
        self.assertFalse(any(r["exact_validation_overlap"] for r in audit["new_rows"]))

    def test_portable_paths_preserve_prose(self):
        value = {"path": r"data\realcar_v9\rows.json", "formula": r"C_M(z)\alpha"}
        self.assertEqual(portable(value), {
            "path": "data/realcar_v9/rows.json", "formula": r"C_M(z)\alpha"})

    def test_workspace_has_fixed_selection_without_completion_flags(self):
        with tempfile.TemporaryDirectory() as directory:
            root = initialize(Path(directory) / "new")
            captures = read(root / "runs/reproduction/realcar_selection.json")
            self.assertEqual(len(captures["frames_manifest"]), 761)
            self.assertEqual(len(read(root / "runs/kitti_confirmation_v13/protocol.json")["frame_ids"]), 400)
            self.assertEqual(len(read(root / "runs/reproduction/expected_kitti_rows.json")), 627)
            self.assertEqual(read(root / "runs/canonical_shape_v9/canonical_geometry.json")["real_cache"],
                             "data/realcar_v9")
            self.assertFalse(list(root.rglob("complete.json")))
            self.assertFalse(list(root.rglob("*.pt")))
            new_frames = read(root / "runs/revision_v15/kitti/protocol.json")["frame_ids"]
            old_frames = read(root / "runs/kitti_confirmation_v13/protocol.json")["frame_ids"]
            self.assertEqual(len(set(new_frames)), 400)
            self.assertFalse(set(new_frames) & set(old_frames))
            for commands in STAGES.values():
                for command in commands:
                    entry = command[1].replace(".", "/") + ".py" if command[0] == "-m" else command[0]
                    self.assertTrue((root / entry).is_file(), command)

    def test_selected_zip_members_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "sample.zip"
            with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as output:
                output.writestr("training/calib/000321.txt", "calibration")
                output.writestr("training/calib/unused.txt", "not selected")
            destination = root / "extracted/frame.txt"
            extract_zip_members(archive, {"training/calib/000321.txt": destination})
            self.assertEqual(destination.read_text(), "calibration")
            self.assertEqual(list(destination.parent.iterdir()), [destination])

    def test_table_replay_uses_recorded_native_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            with contextlib.redirect_stdout(io.StringIO()):
                tables(REPO, directory, revision=True)
            with (Path(directory) / "audited_kitti_tables.csv").open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 30)
            values = {(row["prior"], row["method"]): float(row["mean_m"])
                      for row in rows if row["metric"] == "shape_mae_m"}
            self.assertAlmostEqual(values["weak", "real"], .3412728520429882)
            self.assertAlmostEqual(values["da", "angle"], .40076346950017155)
            self.assertTrue(all(row["sample_sd_m"] for row in rows if row["method"] != "base"))
            with (Path(directory) / "vehicle_metrics.csv").open(newline="",encoding="utf-8") as stream:
                vehicle = list(csv.DictReader(stream))
            with (Path(directory) / "full_image_metrics.csv").open(newline="",encoding="utf-8") as stream:
                full = list(csv.DictReader(stream))
            local = next(r for r in vehicle if (r["prior"],r["method"],r["metric"])==("weak","real","rmse_m"))
            global_score = next(r for r in full if (r["prior"],r["method"],r["metric"])==("weak","real","rmse_m"))
            self.assertLess(float(local["mean"]),4.)
            self.assertGreater(float(global_score["mean"]),6.)
            self.assertEqual(local["unit"],"m")
            for row in vehicle + full:
                if row["metric"] == "delta1":
                    self.assertEqual(row["unit"],"1")
                    self.assertTrue(0 <= float(row["mean"]) <= 1)


if __name__ == "__main__":
    unittest.main()
