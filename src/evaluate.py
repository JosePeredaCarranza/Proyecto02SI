"""Evaluación de E0 (TF-IDF), E1 (Qwen), E2 (DistilBERT duro) y E3 (DistilBERT KD).
   Por seguridad, se usa --split val por defecto y exige
--allow-test explícito para leer data/test.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .common import LOG, environment, read_json, run, save_json, sha256
from .data_contracts import LABELS, load_tickets
from .teacher import load_training_targets

ROOT = Path(__file__).resolve().parents[1]


def resolve_checkpoint(explicit: Path | None, name: str) -> Path:
    if explicit is not None:
        if not explicit.is_dir():
            raise ValueError(f"No existe la carpeta del modelo: {explicit}")
        return explicit
    for candidate in (ROOT / "models" / name, ROOT / "models" / "student_provisional" / name):
        if (candidate / "config.json").is_file():
            return candidate
    raise ValueError(
        f"No se encontró {name} en models/ ni en models/student_provisional/. "
        "Pasa la ruta con --hard / --kd o entrena primero."
    )


def load_categories(data_dir: Path) -> dict:
    return read_json(data_dir / "categories.json")


def reference_status(data_dir: Path, split: str = "val") -> str:
    manifest = read_json(data_dir / "dataset_manifest.json")
    if manifest.get("team_review_complete") and manifest.get("status") == "frozen_after_team_review":
        return "team_adjudicated"
    if split == "test" and manifest.get("source_doi") == "10.5281/zenodo.7648117":
        return "zenodo_original_manual_labels"
    return "provisional_source_labels"


def train_and_predict_tfidf(
    train_targets: list[dict],
    eval_tickets: list,
    save_path: Path | None = None,
) -> tuple[list[str], list[list[float]]]:
    x_train = [row["texto"] for row in train_targets]
    y_train = [LABELS[row["label"]] for row in train_targets]

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    pipeline.fit(x_train, y_train)

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, save_path)

    x_eval = [t.texto for t in eval_tickets]
    raw_probs = pipeline.predict_proba(x_eval)
    class_order = list(pipeline.classes_)
    probs = []
    preds = []
    for row in raw_probs:
        ordered = [float(row[class_order.index(lbl)]) if lbl in class_order else 0.0 for lbl in LABELS]
        probs.append(ordered)
        preds.append(LABELS[int(np.argmax(ordered))])
    return preds, probs


def predict_student(
    checkpoint_dir: Path,
    eval_tickets: list,
    *,
    max_length: int = 128,
    batch_size: int = 8,
    num_threads: int = 4,
) -> tuple[list[str], list[list[float]]]:
    torch.set_num_threads(num_threads)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir, local_files_only=True)
    model.eval()

    preds, probs = [], []
    texts = [t.texto for t in eval_tickets]
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded.pop("token_type_ids", None)
            logits = model(**encoded).logits
            batch_probs = torch.softmax(logits, dim=-1).cpu().tolist()
            for p in batch_probs:
                probs.append([float(x) for x in p])
                preds.append(LABELS[int(np.argmax(p))])
    return preds, probs


def load_teacher_predictions(pred_csv: Path, eval_tickets: list) -> tuple[list[str], list[list[float]]] | None:
    if not pred_csv.is_file():
        return None
    with pred_csv.open(encoding="utf-8-sig", newline="") as stream:
        rows = {row["id"]: row for row in csv.DictReader(stream)}
    preds, probs = [], []
    for ticket in eval_tickets:
        if ticket.id not in rows:
            raise ValueError(f"Falta predicción del profesor para {ticket.id} en {pred_csv}")
        row = rows[ticket.id]
        preds.append(row["etiqueta_profesor"])
        probs.append([float(x) for x in json.loads(row["probabilidades_profesor"])])
    return preds, probs


def compute_metrics(gold: list[str], preds: list[str]) -> dict:
    acc = float(accuracy_score(gold, preds))
    f1_macro = float(f1_score(gold, preds, labels=list(LABELS), average="macro", zero_division=0))
    precision, recall, f1_vals, support = precision_recall_fscore_support(
        gold, preds, labels=list(LABELS), zero_division=0
    )
    cm = confusion_matrix(gold, preds, labels=list(LABELS)).tolist()
    per_class = {
        label: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1_vals[i]),
            "support": int(support[i]),
        }
        for i, label in enumerate(LABELS)
    }
    correct = sum(g == p for g, p in zip(gold, preds))
    return {
        "count": len(gold),
        "correct": int(correct),
        "accuracy": acc,
        "f1_macro": f1_macro,
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def save_confusion_matrix_plot(cm: list[list[int]], title: str, out_path: Path) -> None:
    arr = np.array(cm)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(arr, cmap="Blues")
    ax.set_xticks(range(len(LABELS)))
    ax.set_yticks(range(len(LABELS)))
    ax.set_xticklabels(LABELS)
    ax.set_yticklabels(LABELS)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Referencia humana")
    ax.set_title(title)

    threshold = arr.max() / 2.0 if arr.size else 0
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            color = "white" if arr[i, j] > threshold else "black"
            ax.text(j, i, str(arr[i, j]), ha="center", va="center", color=color, fontsize=11, fontweight="bold")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_comparison_chart(summary_rows: list[dict], split: str, out_path: Path) -> None:
    valid = [r for r in summary_rows if r["status"] == "evaluated"]
    names = [r["modelo"] for r in valid]
    accs = [r["accuracy"] * 100 for r in valid]
    f1s = [r["f1_macro"] * 100 for r in valid]

    x = np.arange(len(names))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    bars1 = ax.bar(x - width / 2, accs, width, label="Accuracy (%)", color="#2563eb")
    bars2 = ax.bar(x + width / 2, f1s, width, label="F1 Macro (%)", color="#10b981")

    ax.set_ylabel("Porcentaje (%)")
    ax.set_ylim(0, 105)
    ax.set_title(f"Comparación de modelos en split='{split}' (n={valid[0]['n']})")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=12, ha="right")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_csv_file(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=("val", "test"), default="val", help="Split a evaluar (por defecto val).")
    p.add_argument("--allow-test", action="store_true", help="Obligatorio para habilitar lectura de data/test.csv.")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data")
    p.add_argument("--teacher-dir", type=Path, default=ROOT / "results/teacher")
    p.add_argument("--teacher-test-preds", type=Path, help="CSV de predicciones de Qwen sobre test (opcional).")
    p.add_argument("--hard", type=Path, help="Carpeta checkpoint Estudiante A (duro).")
    p.add_argument("--kd", type=Path, help="Carpeta checkpoint Estudiante B (KD).")
    p.add_argument("--save-baseline", type=Path, default=ROOT / "models/tfidf_baseline.joblib")
    p.add_argument("--output-dir", type=Path, help="Carpeta de salida (por defecto results/eval_<split>).")
    args = p.parse_args()

    if args.split == "test" and not args.allow_test:
        raise ValueError(
            "Evaluación en test bloqueada por seguridad. Usa --split val para pruebas o añade --allow-test al cierre."
        )

    out_dir = args.output_dir or (ROOT / "results" / f"eval_{args.split}")
    cm_dir = out_dir / "confusion_matrices"
    hard_dir = resolve_checkpoint(args.hard, "student_hard")
    kd_dir = resolve_checkpoint(args.kd, "student_kd")

    ref_status = reference_status(args.data_dir, args.split)
    categories = load_categories(args.data_dir)
    eval_csv = args.data_dir / f"{args.split}.csv"
    eval_tickets = load_tickets(eval_csv, args.split)
    gold = [t.etiqueta_humana for t in eval_tickets]
    train_targets = load_training_targets(args.data_dir, args.teacher_dir)

    LOG.info("Evaluando en split=%s (%d tickets, referencia=%s)", args.split, len(eval_tickets), ref_status)

    # E0: TF-IDF + Regresión Logística
    preds_e0, probs_e0 = train_and_predict_tfidf(train_targets, eval_tickets, save_path=args.save_baseline)

    # E1: Profesor Qwen (si existen predicciones congeladas para este split)
    teacher_csv = args.teacher_test_preds if args.split == "test" else (args.teacher_dir / "validation_outputs.csv")
    e1_result = load_teacher_predictions(teacher_csv, eval_tickets) if teacher_csv else None

    # E2 y E3: Estudiantes DistilBERT
    preds_e2, probs_e2 = predict_student(hard_dir, eval_tickets)
    preds_e3, probs_e3 = predict_student(kd_dir, eval_tickets)

    model_specs = [
        ("E0", "TF-IDF + LR", (preds_e0, probs_e0)),
        ("E1", "Profesor Qwen 3B", e1_result),
        ("E2", "Estudiante A - duro", (preds_e2, probs_e2)),
        ("E3", "Estudiante B - KD", (preds_e3, probs_e3)),
    ]

    summary_rows = []
    detailed_models = {}

    for exp_id, label_name, result in model_specs:
        if result is None:
            summary_rows.append({
                "experimento": exp_id,
                "modelo": label_name,
                "split": args.split,
                "referencia": ref_status,
                "status": "pending_predictions",
                "n": len(eval_tickets),
                "aciertos": "",
                "accuracy": "",
                "f1_macro": "",
                "f1_A": "",
                "f1_B": "",
                "f1_C": "",
                "f1_D": "",
            })
            detailed_models[exp_id] = {"modelo": label_name, "status": "pending_predictions"}
            LOG.warning("%s (%s): sin archivo de predicciones para split=%s.", exp_id, label_name, args.split)
            continue

        preds, _ = result
        m = compute_metrics(gold, preds)
        detailed_models[exp_id] = {"modelo": label_name, "status": "evaluated", **m}
        summary_rows.append({
            "experimento": exp_id,
            "modelo": label_name,
            "split": args.split,
            "referencia": ref_status,
            "status": "evaluated",
            "n": m["count"],
            "aciertos": m["correct"],
            "accuracy": round(m["accuracy"], 6),
            "f1_macro": round(m["f1_macro"], 6),
            "f1_A": round(m["per_class"]["A"]["f1"], 6),
            "f1_B": round(m["per_class"]["B"]["f1"], 6),
            "f1_C": round(m["per_class"]["C"]["f1"], 6),
            "f1_D": round(m["per_class"]["D"]["f1"], 6),
        })
        save_confusion_matrix_plot(
            m["confusion_matrix"],
            f"{exp_id}: {label_name} ({args.split}, Acc={m['accuracy']:.1%}, F1={m['f1_macro']:.3f})",
            cm_dir / f"cm_{exp_id.lower()}.png",
        )
        LOG.info("%s %-20s | Aciertos: %2d/%d | Acc: %.1f%% | F1 macro: %.3f",
                 exp_id, label_name, m["correct"], m["count"], m["accuracy"] * 100, m["f1_macro"])

    # Guardar tabla principal de métricas y gráfica comparativa
    csv_fields = ["experimento", "modelo", "split", "referencia", "status", "n",
                  "aciertos", "accuracy", "f1_macro", "f1_A", "f1_B", "f1_C", "f1_D"]
    write_csv_file(out_dir / "metrics.csv", summary_rows, csv_fields)
    save_comparison_chart(summary_rows, args.split, out_dir / "model_comparison.png")

    # Guardar predicciones por ticket y discrepancias entre Estudiante A y Estudiante B
    pred_rows = []
    discrepancy_rows = []
    for idx, ticket in enumerate(eval_tickets):
        p_e1 = e1_result[0][idx] if e1_result is not None else ""
        row = {
            "id": ticket.id,
            "texto": ticket.texto,
            "etiqueta_humana": ticket.etiqueta_humana,
            "pred_e0_tfidf": preds_e0[idx],
            "pred_e1_qwen": p_e1,
            "pred_e2_hard": preds_e2[idx],
            "conf_e2_hard": round(max(probs_e2[idx]), 4),
            "pred_e3_kd": preds_e3[idx],
            "conf_e3_kd": round(max(probs_e3[idx]), 4),
            "discrepan_hard_kd": int(preds_e2[idx] != preds_e3[idx]),
            "probs_e2_hard": json.dumps([round(x, 4) for x in probs_e2[idx]]),
            "probs_e3_kd": json.dumps([round(x, 4) for x in probs_e3[idx]]),
        }
        pred_rows.append(row)
        if preds_e2[idx] != preds_e3[idx]:
            discrepancy_rows.append(row)

    pred_fields = list(pred_rows[0].keys())
    write_csv_file(out_dir / "predictions_by_ticket.csv", pred_rows, pred_fields)
    write_csv_file(out_dir / "discrepancies_hard_vs_kd.csv", discrepancy_rows, pred_fields)

    summary_json = {
        "split": args.split,
        "reference_status": ref_status,
        "eval_csv_sha256": sha256(eval_csv),
        "checkpoints": {"hard": str(hard_dir), "kd": str(kd_dir), "baseline_tfidf": str(args.save_baseline)},
        "categories": categories,
        "environment": environment(),
        "models": detailed_models,
        "hard_vs_kd_discrepancies_count": len(discrepancy_rows),
        "hard_vs_kd_discrepancy_ids": [r["id"] for r in discrepancy_rows],
    }
    save_json(out_dir / "eval_summary.json", summary_json, overwrite=True)
    LOG.info("Listo. Resultados guardados en: %s (discrepancias A vs B: %d)", out_dir, len(discrepancy_rows))


if __name__ == "__main__":
    run(main)
