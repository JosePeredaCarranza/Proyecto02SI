import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from src.common import save_json, sha256
from src.data_contracts import LABELS, Ticket, input_hash, softmax, write_csv
from src.teacher_targets import VECTOR_FIELDS, load_student_targets, uses_vector_format


class FrozenTeacherTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="pe2_teacher_contract_")
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.csv = root / "teacher_outputs.csv"
        self.manifest = root / "inference_manifest.json"
        self.tickets = [Ticket("fixture-1", " Texto ficticio A. ", "train", "fixture"),
                        Ticket("fixture-2", "Texto ficticio B.", "train", "fixture")]
        self.scores = [[3.0, 1.0, 0.0, -1.0], [-2.0, 2.0, 0.0, 1.0]]

    def write_package(self, *, vector_temp=2, recorded_temp=2, split="train", label_order=LABELS):
        rows = []
        for index, ticket in enumerate(self.tickets):
            scores = self.scores[index]
            rows.append({"id": ticket.id, "split": split, "text_sha256": input_hash(ticket),
                         "etiqueta_profesor": LABELS[index], "logits_profesor": json.dumps(scores),
                         "probabilidades_profesor": json.dumps(softmax(scores, vector_temp))})
        # El CSV de salida puede venir reordenado. La vinculación siempre es por ID.
        write_csv(self.csv, reversed(rows), VECTOR_FIELDS)
        ids = [(t.id, input_hash(t), t.split) for t in self.tickets]
        save_json(self.manifest, {
            "status": "frozen", "label_order": list(label_order), "raw_source": "FIXTURE",
            "score_type": "raw_next_token_logits", "temperature": recorded_temp,
            "teacher_model": "fixture/renzo-format", "prompt_version": "fixture-v1",
            "inputs": {"train": {"rows": len(ids),
                                 "text_fingerprint_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest()}},
            "files": {self.csv.name: {"sha256": sha256(self.csv)}}})

    def load(self, tickets=None):
        return load_student_targets(self.csv, tickets or self.tickets, vector_format=uses_vector_format(self.csv))

    def test_loads_raw_logits_by_id_and_retains_t2_metadata(self):
        self.write_package()
        targets, manifest_hash = self.load()
        for ticket, scores in zip(self.tickets, self.scores):
            target = targets[ticket.id]
            self.assertEqual(target["scores"], scores)
            self.assertEqual(target["prob_temperature"], 2)
            self.assertEqual(target["probs"], softmax(scores, 2))
            self.assertNotEqual(target["probs"], softmax(scores, 1))
        self.assertEqual(manifest_hash, sha256(self.manifest))

    def test_wrong_temperature_rejected_even_with_matching_hash(self):
        self.write_package(vector_temp=1, recorded_temp=2)
        with self.assertRaisesRegex(ValueError, "probabilidades inconsistentes"):
            self.load()

    def test_changed_text_rejected(self):
        self.write_package()
        changed = [Ticket("fixture-1", "Texto ficticio A.", "train", "fixture"), self.tickets[1]]
        with self.assertRaisesRegex(ValueError, "IDs, textos u orden"):
            self.load(changed)

    def test_tampered_csv_rejected_before_using_targets(self):
        self.write_package()
        with self.csv.open("ab") as stream:
            stream.write(b"\n")
        with self.assertRaisesRegex(ValueError, "no coincide con el hash"):
            self.load()

    def test_validation_targets_cannot_enter_train(self):
        self.write_package(split="val")
        with self.assertRaisesRegex(ValueError, "fuera de train"):
            self.load()

    def test_label_order_is_checked_even_when_numbers_are_valid(self):
        self.write_package(label_order=("B", "A", "C", "D"))
        with self.assertRaisesRegex(ValueError, "orden A/B/C/D"):
            self.load()
