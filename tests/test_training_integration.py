from copy import deepcopy
from dataclasses import replace
import importlib.util
from pathlib import Path
import tempfile
import unittest

import torch

from src.common import read_json
from src.compare_runs import compare_records
from src.fixture_student import load_fixture_bundle, load_fixture_checkpoint
from src.student import state_hash
from src.training import run_training
from tests.test_training_contracts import fixture_inputs


class TrainingIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="pe2_jose_cpu_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.inputs = fixture_inputs()

    def train(self, mode, name=None, *, inputs=None, factory=load_fixture_bundle):
        return run_training(inputs or self.inputs, mode, self.root / (name or mode), bundle_factory=factory)

    def test_both_losses_train_from_same_initial_weights_and_budget(self):
        hard, kd = self.train("hard"), self.train("kd")
        report = compare_records(hard, kd)
        self.assertTrue(report["comparable"])
        self.assertEqual(report["purpose"], "SMOKE_FIXTURE")
        self.assertEqual(report["optimizer_steps_each"], 6)
        for record in (hard, kd):
            self.assertNotEqual(record["initial_state_sha256"], record["final_state_sha256"])
            self.assertFalse(record["test_used"])
            model, tokenizer = load_fixture_checkpoint(self.root / record["mode"])
            self.assertEqual(state_hash(model), record["checkpoint_state_sha256"])
            with torch.inference_mode():
                logits = model(**tokenizer(["Texto nuevo exclusivamente ficticio"], padding=True,
                               truncation=True, max_length=32, return_tensors="pt")).logits
            self.assertEqual(tuple(logits.shape), (1, 4))
            self.assertTrue(torch.isfinite(logits).all())
            history = read_json(self.root / record["mode"] / "history.json")
            self.assertEqual(len(history), 2)
            self.assertEqual(history[0]["val"]["count"], 4)

    def test_checkpoint_reload_preserves_selected_logits_exactly(self):
        bundles = []
        def factory(*args):
            bundle = load_fixture_bundle(*args)
            bundles.append(bundle)
            return bundle
        inputs = replace(self.inputs, cfg={**self.inputs.cfg, "epochs": 1})
        self.train("kd", inputs=inputs, factory=factory)
        original = bundles[0]
        restored, tokenizer = load_fixture_checkpoint(self.root / "kd")
        batch = tokenizer([r.texto for r in inputs.val], padding=True, truncation=True,
                          max_length=32, return_tensors="pt")
        with torch.inference_mode():
            expected = original.model(**batch).logits
            actual = restored(**batch).logits
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_same_seed_repeats_exact_cpu_run(self):
        first = self.train("kd", "first")
        second = self.train("kd", "second")
        for key in ("initial_state_sha256", "final_state_sha256", "checkpoint_state_sha256", "selected_epoch"):
            self.assertEqual(first[key], second[key])
        self.assertEqual(read_json(self.root / "first/history.json"), read_json(self.root / "second/history.json"))

    def test_kd_alpha_one_matches_hard_training(self):
        inputs = replace(self.inputs, cfg={**self.inputs.cfg, "alpha": 1.0})
        hard = self.train("hard", inputs=inputs)
        kd = self.train("kd", inputs=inputs)
        self.assertEqual(hard["final_state_sha256"], kd["final_state_sha256"])

    def test_existing_output_is_never_overwritten(self):
        output = self.root / "occupied"
        output.mkdir()
        sentinel = output / "preserve.txt"
        sentinel.write_text("TRABAJO EXISTENTE", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "salida ya contiene"):
            self.train("hard", "occupied")
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "TRABAJO EXISTENTE")

    def test_numerical_failure_is_recorded_as_failed(self):
        def bad_factory(*args):
            bundle = load_fixture_bundle(*args)
            with torch.no_grad():
                bundle.model.classifier.weight.fill_(float("nan"))
            return bundle
        with self.assertRaises(ValueError):
            self.train("kd", factory=bad_factory)
        record = read_json(self.root / "kd/training_config.json")
        self.assertEqual(record["status"], "failed")
        self.assertFalse((self.root / "kd/fixture_model.pt").exists())

    def test_compare_rejects_changed_data_initialization_or_budget(self):
        hard, kd = self.train("hard"), self.train("kd")
        for key in ("initial_state_sha256", "input_sha256", "optimizer_steps"):
            changed = deepcopy(kd)
            changed[key] = "diferente"
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "no controlada"):
                compare_records(hard, changed)
        changed = deepcopy(kd)
        changed["config"]["seed"] += 1
        with self.assertRaisesRegex(ValueError, "no controlada"):
            compare_records(hard, changed)

    def test_real_runs_require_immutable_base_revision(self):
        inputs = replace(self.inputs, fixture=False, validation_reviewed=True, cfg={**self.inputs.cfg,
                         "model_id": "distilbert/distilbert-base-multilingual-cased", "revision": "main"})
        with self.assertRaisesRegex(ValueError, "commit inmutable"):
            run_training(inputs, "hard", self.root / "real")
        self.assertFalse((self.root / "real").exists())

    def test_provisional_inputs_cannot_select_a_checkpoint(self):
        inputs = replace(self.inputs, fixture=False, validation_reviewed=False)
        with self.assertRaisesRegex(ValueError, "validación humana adjudicada"):
            run_training(inputs, "kd", self.root / "provisional")
        self.assertFalse((self.root / "provisional").exists())

    def test_fixed_epochs_saves_final_model_without_evaluating_validation(self):
        from unittest.mock import patch

        with patch("src.training.validation_metrics", side_effect=AssertionError("Validación consultada")):
            record = run_training(self.inputs, "kd", self.root / "fixed", bundle_factory=load_fixture_bundle,
                                  fixed_epochs=True)
        history = read_json(self.root / "fixed/history.json")
        self.assertTrue(all("val" not in epoch for epoch in history))
        self.assertFalse(record["val_used"])
        self.assertEqual(record["selected_epoch"], self.inputs.cfg["epochs"])
        self.assertEqual(record["checkpoint_state_sha256"], record["final_state_sha256"])


@unittest.skipUnless(importlib.util.find_spec("transformers"), "transformers no está instalado; no se descargan dependencias/modelos")
class HuggingFaceOfflineTests(unittest.TestCase):
    def test_tiny_local_distilbert_uses_real_adapter_without_network(self):
        from transformers import AutoTokenizer, BertTokenizerFast, DistilBertConfig, DistilBertForSequenceClassification
        with tempfile.TemporaryDirectory(prefix="pe2_hf_offline_") as folder:
            root = Path(folder)
            base = root / "base"
            base.mkdir()
            vocab = base / "vocab.txt"
            vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\ncuenta\ncarpeta\ncorreo\nsoftware\n", encoding="utf-8")
            tokenizer = BertTokenizerFast(vocab_file=str(vocab), do_lower_case=True)
            tokenizer.save_pretrained(base)
            model = DistilBertForSequenceClassification(DistilBertConfig(
                vocab_size=len(tokenizer), dim=16, hidden_dim=32, n_layers=1, n_heads=2, num_labels=4,
                id2label={i: x for i, x in enumerate("ABCD")}, label2id={x: i for i, x in enumerate("ABCD")}))
            model.save_pretrained(base)
            inputs = fixture_inputs()
            inputs = replace(inputs, cfg={**inputs.cfg, "model_id": str(base), "epochs": 1})
            hard = run_training(inputs, "hard", root / "hard")
            kd = run_training(inputs, "kd", root / "kd")
            self.assertTrue(compare_records(hard, kd)["comparable"])
            checkpoint = root / "kd"
            loaded = DistilBertForSequenceClassification.from_pretrained(checkpoint, local_files_only=True)
            self.assertEqual(state_hash(loaded), kd["checkpoint_state_sha256"])
            reloaded_tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
            batch = reloaded_tokenizer("Ticket ficticio de correo", return_tensors="pt")
            self.assertNotIn("token_type_ids", batch)
            with torch.inference_mode():
                logits = loaded(**batch).logits
            self.assertEqual(tuple(logits.shape), (1, 4))
            self.assertTrue(torch.isfinite(logits).all())


if __name__ == "__main__":
    unittest.main()
