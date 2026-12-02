"""Corruption and provenance checks for the data pipeline."""

from __future__ import annotations

import json
import contextlib
import io
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from data_utils import RAW, load_csv, load_source, sha256, write_csv
from download_source import EXPECTED
from validate_dataset import validate
import apply_team_review


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = validate(ROOT / "data")

    def test_prepared_splits_pass(self):
        self.assertEqual([self.report["counts"][s]["rows"] for s in ("train", "val", "test")], [200, 40, 80])
        self.assertEqual(self.report["cross_split_duplicate_families"], 0)

    @unittest.skipUnless(
        all((RAW / name).is_file() for name in EXPECTED),
        "Los CSV originales se descargan aparte y no forman parte del checkout.",
    )
    def test_source_files_checked_against_publisher(self):
        self.assertTrue(self.report["source_files_checked_against_publisher"])

    def test_no_unperformed_human_reviews_claimed(self):
        review_files = [ROOT / f"data/review/reviewer_{i}.csv" for i in (1, 2)]
        actual_counts = [
            sum(row["etiqueta"] in {"A", "B", "C", "D"} and bool(row["revisor"].strip() and row["fecha"].strip())
                for row in load_csv(path))
            for path in review_files
        ]
        self.assertEqual(self.report["team_reviews_completed"], actual_counts)
        if actual_counts != [120, 120]:
            self.assertFalse(self.report["team_review_complete"])

    def test_text_corruption_is_detected_by_manifest(self):
        with tempfile.TemporaryDirectory(prefix="pe2_corruption_") as folder:
            data = Path(folder) / "data"
            shutil.copytree(ROOT / "data", data, ignore=shutil.ignore_patterns("raw"))
            with (data / "test.csv").open("a", encoding="utf-8") as stream:
                stream.write("corrupted\n")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                validate(data)

    def test_unknown_gold_rejected_even_if_hash_updated(self):
        with tempfile.TemporaryDirectory(prefix="pe2_label_") as folder:
            data = Path(folder) / "data"
            shutil.copytree(ROOT / "data", data, ignore=shutil.ignore_patterns("raw"))
            rows = load_csv(data / "val.csv")
            rows[0]["etiqueta_humana"] = "UNKNOWN"
            write_csv(data / "val.csv", rows, list(rows[0]))
            manifest = json.loads((data / "dataset_manifest.json").read_text(encoding="utf-8"))
            manifest["files"]["val.csv"] = {"sha256": sha256(data / "val.csv"), "bytes": (data / "val.csv").stat().st_size}
            (data / "dataset_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid human reference"):
                validate(data)

    def test_incomplete_review_cannot_freeze_or_modify_labels(self):
        with tempfile.TemporaryDirectory(prefix="pe2_review_pending_") as folder:
            root = Path(folder)
            data = root / "data"
            shutil.copytree(ROOT / "data", data, ignore=shutil.ignore_patterns("raw"))
            before = {name: sha256(data / name) for name in ("val.csv", "test.csv", "dataset_manifest.json")}
            with patch("apply_team_review.ROOT", root), self.assertRaisesRegex(ValueError, "Missing human annotation"):
                apply_team_review.main()
            self.assertEqual(before, {name: sha256(data / name) for name in before})

    def test_completed_review_freezes_a_temporary_fixture(self):
        # Explicit fictional test reviewers, isolated from all delivered review files.
        with tempfile.TemporaryDirectory(prefix="pe2_review_fixture_") as folder:
            root = Path(folder)
            data = root / "data"
            shutil.copytree(ROOT / "data", data, ignore=shutil.ignore_patterns("raw"))
            gold = {r["id"]: r["etiqueta_humana"] for split in ("val", "test") for r in load_csv(data / f"{split}.csv")}
            for number in (1, 2):
                path = data / f"review/reviewer_{number}.csv"
                rows = load_csv(path)
                for row in rows:
                    row.update(etiqueta=gold[row["id"]], revisor=f"Fictional test reviewer {number}", fecha="2026-11-18")
                write_csv(path, rows, list(rows[0]))
            path = data / "review/adjudication.csv"
            rows = load_csv(path)
            for row in rows:
                row.update(etiqueta_final=gold[row["id"]], responsable="Fictional test adjudicator", fecha="2026-11-18", motivo="Test fixture agreement")
            write_csv(path, rows, list(rows[0]))
            with patch("apply_team_review.ROOT", root), contextlib.redirect_stdout(io.StringIO()):
                apply_team_review.main()
            report = validate(data, require_team_review=True)
            self.assertTrue(report["team_review_complete"])
            self.assertEqual(report["adjudication"]["test"]["match_evaluation_reference"], 80)
            self.assertEqual(report["adjudication"]["val"]["match_evaluation_reference"], 40)


class SourceJoinTests(unittest.TestCase):
    def fixture(self, folder: Path):
        write_csv(folder / "X_train.csv", [{"id": "1", "text": "first incident"}, {"id": "2", "text": "second incident"}], ["id", "text"])
        write_csv(folder / "y_train.csv", [{"id": "2", "category_truth": "Software"}, {"id": "1", "category_truth": "Fileservice"}], ["id", "category_truth"])
        write_csv(folder / "X_test.csv", [{"id": "3", "text": "third incident"}], ["id", "text"])
        write_csv(folder / "y_test.csv", [{"id": "3", "category_truth": "O365"}], ["id", "category_truth"])

    def test_labels_join_by_id_not_csv_row_position(self):
        with tempfile.TemporaryDirectory(prefix="pe2_join_") as folder:
            self.fixture(Path(folder))
            with patch("data_utils.RAW", Path(folder)):
                rows = {r["source_id"]: r for r in load_source()}
            self.assertEqual(rows["1"]["source_label"], "Fileservice")
            self.assertEqual(rows["2"]["source_label"], "Software")

    def test_missing_source_label_stops_pipeline(self):
        with tempfile.TemporaryDirectory(prefix="pe2_missing_") as folder:
            path = Path(folder)
            self.fixture(path)
            write_csv(path / "y_train.csv", [{"id": "1", "category_truth": "Software"}], ["id", "category_truth"])
            with patch("data_utils.RAW", path), self.assertRaisesRegex(ValueError, "X/y ID mismatch"):
                load_source()

    def test_duplicate_source_id_stops_pipeline(self):
        with tempfile.TemporaryDirectory(prefix="pe2_duplicate_") as folder:
            path = Path(folder)
            self.fixture(path)
            write_csv(path / "X_train.csv", [{"id": "1", "text": "a"}, {"id": "1", "text": "b"}], ["id", "text"])
            with patch("data_utils.RAW", path), self.assertRaisesRegex(ValueError, "Duplicate source ID"):
                load_source()


if __name__ == "__main__":
    unittest.main()
