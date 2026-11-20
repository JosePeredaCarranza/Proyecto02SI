"""Verify teacher math and the handoff against the checked-in outputs."""

import json
import math
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from scripts.data_utils import load_csv, sha256, write_csv
from src.teacher import (
    CONFIG,
    DATA,
    LABELS,
    OUTPUT,
    load_training_targets,
    read_frozen_run,
    read_frozen_split,
    read_split,
    softmax,
    teacher_vectors,
    tickets_from,
    verify_run,
)
from src.teacher_audit import audit_validation


class TeacherMathTests(unittest.TestCase):
    def test_softmax_is_stable_and_temperature_changes_the_margin(self):
        scores = [10003.0, 10002.0, 10001.0, 10000.0]
        sharp = softmax(scores, 1)
        soft = softmax(scores, 2)
        self.assertTrue(math.isclose(math.fsum(soft), 1))
        self.assertLess(soft[0] - soft[1], sharp[0] - sharp[1])
        self.assertGreater(soft[0], soft[1])
        with self.assertRaises(ValueError):
            softmax(scores, 0)
        with self.assertRaises(ValueError):
            softmax([float("nan"), 1, 2, 3], 2)

    def test_valid_sum_does_not_excuse_incorrect_targets(self):
        row = {
            "id": "fixture",
            "etiqueta_profesor": "A",
            "logits_profesor": json.dumps([4, 3, 2, 1]),
            "probabilidades_profesor": json.dumps([0.25] * 4),
        }
        with self.assertRaisesRegex(ValueError, "inconsistentes"):
            teacher_vectors(row, 2)


class TeacherHandoffTests(unittest.TestCase):
    def test_handoff_and_audit_work_without_test_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder)
            for file in ("dataset_manifest.json", "train.csv", "val.csv"):
                shutil.copyfile(DATA / file, data / file)
            run = verify_run(data)
            train = load_training_targets(data)
            audit, details = audit_validation(data)
            self.assertEqual(run["counts"], {"train": 200, "val": 40})
            self.assertEqual(run["context_verified_rows"], 240)
            self.assertEqual(set(run["label_token_ids"]), set(LABELS))
            self.assertEqual(len({row["id"] for row in train}), 200)
            self.assertEqual(audit["valid_train_and_validation_vectors"], 240)
            self.assertEqual(len(details), 40)
            self.assertEqual(sum(map(sum, audit["confusion_matrix"])), 40)
            if audit["reference_status"] == "provisional_source_labels":
                with self.assertRaisesRegex(ValueError, "doble revisión humana"):
                    audit_validation(data, require_team_review=True)

    def test_handoff_rejects_a_changed_validation_text(self):
        rows, _ = read_split(DATA, "val")
        tickets = tickets_from(rows)
        tickets[0] = replace(tickets[0], text=tickets[0].text + " cambiado.")
        run = read_frozen_run(OUTPUT, CONFIG)
        with self.assertRaisesRegex(ValueError, "Cambiaron"):
            read_frozen_split(OUTPUT, "val", tickets, run)

    def test_adjudication_can_update_labels_without_rescoring(self):
        # The simulated adjudication stays in a temporary fixture.
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder)
            shutil.copyfile(DATA / "train.csv", data / "train.csv")
            rows = load_csv(DATA / "val.csv")
            original = rows[0]["etiqueta_humana"]
            new_label = LABELS[(LABELS.index(original) + 1) % len(LABELS)]
            rows[0]["etiqueta_humana"] = new_label
            for row in rows:
                row["estado_revision"] = "doble_revision_equipo_completa"
            val = data / "val.csv"
            write_csv(val, rows, list(rows[0]))
            manifest = json.loads((DATA / "dataset_manifest.json").read_text(encoding="utf-8"))
            manifest["team_review_complete"] = True
            manifest["status"] = "frozen_after_team_review"
            manifest["files"]["val.csv"] = {"sha256": sha256(val), "bytes": val.stat().st_size}
            (data / "dataset_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            audit, details = audit_validation(data, require_team_review=True)
            self.assertEqual(audit["reference_status"], "team_adjudicated")
            self.assertEqual(audit["reference_sha256"], sha256(val))
            self.assertEqual(details[0]["etiqueta_referencia"], new_label)
