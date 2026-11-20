import csv
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from src.common import config
from src.data_contracts import TEACHER_FIELDS, load_teacher, load_tickets, read_csv, write_csv
from src.training import prepare_inputs, validate_config
from src.training_metrics import validation_metrics

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures"


def fixture_inputs(root=FIXTURES, *, fixture=True, manifest_path=None):
    return prepare_inputs(root / "train.csv", root / "val.csv", root / "teacher_outputs.csv",
                          root / "categories.json", config(ROOT / "configs/training-smoke.yaml"),
                          fixture=fixture, manifest_path=manifest_path)


class TrainingContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="pe2_jose_contract_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "fixtures"
        shutil.copytree(FIXTURES, self.root)

    def change_csv(self, name, mutate):
        path = self.root / name
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            fields, rows = reader.fieldnames, list(reader)
        mutate(rows)
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def test_ten_training_fixtures_and_four_validation_cases(self):
        inputs = fixture_inputs(self.root)
        self.assertEqual((len(inputs.train), len(inputs.val), len(inputs.teacher)), (10, 4, 10))
        self.assertTrue(inputs.fixture)
        self.assertFalse((self.root / "test.csv").exists())

    def test_teacher_join_is_by_id_not_row_order(self):
        before = fixture_inputs(self.root).teacher
        self.change_csv("teacher_outputs.csv", lambda rows: rows.reverse())
        self.assertEqual(before, fixture_inputs(self.root).teacher)

    def test_minimum_twelve_column_teacher_contract_is_supported(self):
        rows = read_csv(self.root / "teacher_outputs.csv", TEACHER_FIELDS)
        path = self.root / "minimal.csv"
        fields = TEACHER_FIELDS[:12]
        write_csv(path, [{k: r[k] for k in fields} for r in rows], fields)
        loaded = load_teacher(path, load_tickets(self.root / "train.csv"), require_provenance=False)
        self.assertEqual(len(loaded), 10)

    def test_missing_teacher_output_is_rejected(self):
        self.change_csv("teacher_outputs.csv", lambda rows: rows.pop())
        with self.assertRaisesRegex(ValueError, "Faltan salidas"):
            fixture_inputs(self.root)

    def test_changed_training_text_invalidates_teacher_hash(self):
        self.change_csv("train.csv", lambda rows: rows[0].update(texto="Texto distinto que invalida su score previo."))
        with self.assertRaisesRegex(ValueError, "texto modificado"):
            fixture_inputs(self.root)

    def test_invalid_probabilities_and_mixed_models_are_rejected(self):
        for field, value, message in (("prob_A", "nan", "probabilidades inválidas"),
                                      ("model_id", "fixture/otro", "No mezclar")):
            with self.subTest(field=field):
                shutil.copyfile(FIXTURES / "teacher_outputs.csv", self.root / "teacher_outputs.csv")
                self.change_csv("teacher_outputs.csv", lambda rows: rows[0].update({field: value}))
                with self.assertRaisesRegex(ValueError, message):
                    fixture_inputs(self.root)

    def test_test_split_cannot_be_used_as_validation(self):
        self.change_csv("val.csv", lambda rows: rows[0].update(split="test"))
        with self.assertRaisesRegex(ValueError, "split incorrecto"):
            fixture_inputs(self.root)

    def test_fixtures_cannot_be_presented_as_real_experiment(self):
        with self.assertRaisesRegex(ValueError, "ficticios requieren"):
            fixture_inputs(self.root, fixture=False)

    def test_real_inputs_require_completed_human_review(self):
        # Copia ficticia aislada que simula el estado pendiente del manifest de Miguel.
        for name in ("train.csv", "val.csv"):
            self.change_csv(name, lambda rows: [r.update(origen="real_adaptado_es") for r in rows])
        self.change_csv("teacher_outputs.csv", lambda rows: [r.update(model_id="Qwen/placeholder-for-contract-test") for r in rows])
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps({"team_review_complete": False, "status": "prepared_for_team_review"}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "pendiente de revisión humana"):
            fixture_inputs(self.root, fixture=False, manifest_path=manifest)

    def test_nonfinite_and_invalid_configuration_is_rejected(self):
        base = config(ROOT / "configs/training-smoke.yaml")
        for field, value in (("temperature", float("nan")), ("learning_rate", -1),
                             ("batch_size", 0), ("epochs", True), ("seed", 2**32), ("selection_metric", "test_f1")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_config({**base, field: value})


class ValidationMetricsTests(unittest.TestCase):
    def test_known_confusion_has_expected_macro_f1(self):
        metrics = validation_metrics(list("ABCD"), list("AACC"))
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertAlmostEqual(metrics["f1_macro"], 1/3)

    def test_absent_classes_are_included_in_four_class_macro(self):
        self.assertEqual(validation_metrics(["A"], ["A"])["f1_macro"], 0.25)

    def test_empty_or_unknown_labels_are_rejected(self):
        for gold, pred in (([], []), (["A"], []), (["X"], ["A"])):
            with self.subTest(gold=gold), self.assertRaises(ValueError):
                validation_metrics(gold, pred)


if __name__ == "__main__":
    unittest.main()
