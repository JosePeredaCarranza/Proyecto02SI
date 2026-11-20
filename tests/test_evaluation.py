"""Pruebas unitarias para el bloque de evaluación, benchmark y demo"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
HAS_EVAL_DEPS = all(
    importlib.util.find_spec(pkg) is not None
    for pkg in ("torch", "transformers", "sklearn", "matplotlib", "psutil")
)


@unittest.skipUnless(HAS_EVAL_DEPS, "Faltan dependencias de evaluación/benchmark (instalar requirements.txt).")
class EvaluationAndBenchmarkTests(unittest.TestCase):
    def test_compute_metrics_known_case(self):
        from src.evaluate import compute_metrics

        gold = ["A", "B", "C", "D"]
        preds = ["A", "B", "D", "D"]
        metrics = compute_metrics(gold, preds)
        self.assertEqual(metrics["count"], 4)
        self.assertEqual(metrics["correct"], 3)
        self.assertAlmostEqual(metrics["accuracy"], 0.75)
        self.assertEqual(len(metrics["confusion_matrix"]), 4)
        self.assertEqual(sum(sum(row) for row in metrics["confusion_matrix"]), 4)
        self.assertAlmostEqual(metrics["per_class"]["A"]["f1"], 1.0)
        self.assertAlmostEqual(metrics["per_class"]["C"]["f1"], 0.0)

    def test_tfidf_baseline_outputs_valid_probabilities(self):
        from src.data_contracts import Ticket
        from src.evaluate import train_and_predict_tfidf

        train_targets = [
            {"id": "T1", "texto": "restablecer contraseña de cuenta AD", "label": 0},
            {"id": "T2", "texto": "acceso a carpeta compartida unidad J", "label": 1},
            {"id": "T3", "texto": "error en buzón de correo Outlook", "label": 2},
            {"id": "T4", "texto": "instalar software Citrix en equipo", "label": 3},
            {"id": "T5", "texto": "desbloquear cuenta de dominio", "label": 0},
            {"id": "T6", "texto": "permiso lectura carpeta servidor", "label": 1},
            {"id": "T7", "texto": "calendario de Microsoft 365 Outlook", "label": 2},
            {"id": "T8", "texto": "actualizar aplicación de negocio", "label": 3},
        ]
        eval_tickets = [
            Ticket("E1", "contraseña de dominio bloqueada", "val", "fixture", "A"),
            Ticket("E2", "carpeta compartida unidad J", "val", "fixture", "B"),
        ]
        preds, probs = train_and_predict_tfidf(train_targets, eval_tickets)
        self.assertEqual(len(preds), 2)
        for pred, vec in zip(preds, probs):
            self.assertIn(pred, ("A", "B", "C", "D"))
            self.assertEqual(len(vec), 4)
            self.assertAlmostEqual(sum(vec), 1.0, places=5)

    def test_test_split_is_blocked_without_explicit_flag(self):
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-m", "src.evaluate", "--split", "test"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("--allow-test", proc.stderr + proc.stdout)

    def test_latency_stats_and_teacher_trace_parsing(self):
        from src.benchmark import benchmark_teacher_from_trace, latency_stats

        stats = latency_stats([10.0, 20.0, 30.0, 40.0])
        self.assertEqual(stats["measured_inferences"], 4)
        self.assertAlmostEqual(stats["p50_ms"], 25.0)
        self.assertGreater(stats["throughput_tps"], 0)

        teacher = benchmark_teacher_from_trace(ROOT / "results/teacher", "val")
        self.assertIsNotNone(teacher)
        self.assertEqual(teacher["experimento"], "E1")
        self.assertGreater(teacher["p50_ms"], 0)
        self.assertGreater(teacher["peso_pesos_mb"], 0)


if __name__ == "__main__":
    unittest.main()