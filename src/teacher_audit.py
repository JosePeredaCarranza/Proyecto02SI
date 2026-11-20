"""Compare frozen teacher predictions with the current validation reference."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

from src.teacher import (
    CONFIG,
    DATA,
    LABELS,
    OUTPUT,
    SPLIT_FILES,
    load_training_targets,
    read_frozen_run,
    read_frozen_split,
    read_split,
    save_csv,
    save_json,
    teacher_vectors,
    tickets_from,
)

LOW_MARGIN = 0.10
STRONG_PREDICTION = 0.70
FIELDS = ("id", "reference_status", "etiqueta_referencia", "etiqueta_profesor",
          "segunda_opcion", "p_primera", "p_segunda", "margen",
          "desacuerdo", "margen_bajo", "desacuerdo_p_alta")


def audit_validation(data: Path = DATA, output: Path = OUTPUT, config: Path = CONFIG,
                     *, require_team_review: bool = False) -> tuple[dict, list[dict]]:
    rows, dataset = read_split(data, "val")
    adjudicated = dataset["team_review_complete"] and dataset["status"] == "frozen_after_team_review"
    if require_team_review and not adjudicated:
        raise ValueError("La evaluación oficial requiere la doble revisión humana y su adjudicación.")
    status = "team_adjudicated" if adjudicated else "provisional_source_labels"
    run = read_frozen_run(output, config)
    predictions = read_frozen_split(output, "val", tickets_from(rows), run)
    train = load_training_targets(data, output, config)
    train_counts = Counter(LABELS[row["label"]] for row in train)
    train_top_probabilities = [max(row["teacher_probabilities"]) for row in train]

    details = []
    confusion = Counter()
    for row in rows:
        actual = row["etiqueta_humana"]
        if actual not in LABELS:
            raise ValueError(f"{row['id']}: etiqueta humana de validación inválida.")
        if adjudicated and row["estado_revision"] != "doble_revision_equipo_completa":
            raise ValueError(f"{row['id']}: falta confirmar su revisión humana.")
        prediction = predictions[row["id"]]
        predicted = prediction["etiqueta_profesor"]
        logits, probabilities = teacher_vectors(prediction, run["temperature"])
        first, second, *_ = sorted(range(len(LABELS)), key=lambda index: -logits[index])
        p_first, p_second = probabilities[first], probabilities[second]
        margin = p_first - p_second
        confusion[actual, predicted] += 1
        details.append({
            "id": row["id"],
            "reference_status": status,
            "etiqueta_referencia": actual,
            "etiqueta_profesor": predicted,
            "segunda_opcion": LABELS[second],
            "p_primera": round(p_first, 8),
            "p_segunda": round(p_second, 8),
            "margen": round(margin, 8),
            "desacuerdo": int(actual != predicted),
            "margen_bajo": int(margin <= LOW_MARGIN),
            "desacuerdo_p_alta": int(actual != predicted and p_first >= STRONG_PREDICTION),
        })

    per_class = {}
    for code in LABELS:
        tp = confusion[code, code]
        support = sum(confusion[code, predicted] for predicted in LABELS)
        predicted_count = sum(confusion[actual, code] for actual in LABELS)
        per_class[code] = {
            "support": support,
            "predicted": predicted_count,
            "prediction_minus_support": predicted_count - support,
            "precision": tp / predicted_count if predicted_count else 0.0,
            "recall": tp / support if support else 0.0,
            "f1": 2 * tp / (support + predicted_count) if support + predicted_count else 0.0,
        }
    correct = sum(confusion[code, code] for code in LABELS)
    report = {
        "reference_status": status,
        "reference_sha256": dataset["files"]["val.csv"]["sha256"],
        "predictions_sha256": run["files"][SPLIT_FILES["val"]]["sha256"],
        "label_order": list(LABELS),
        "temperature": run["temperature"],
        "rows": len(rows),
        "correct": correct,
        "accuracy": correct / len(rows),
        "macro_f1": sum(entry["f1"] for entry in per_class.values()) / len(LABELS),
        "confusion_matrix": [[confusion[actual, pred] for pred in LABELS] for actual in LABELS],
        "per_class": per_class,
        "train_teacher_label_counts": {code: train_counts[code] for code in LABELS},
        "train_top_probability": {
            "median": median(train_top_probabilities),
            "threshold": 0.90,
            "at_or_above_threshold": sum(prob >= 0.90 for prob in train_top_probabilities),
        },
        "valid_train_and_validation_vectors": sum(train_counts.values()) + len(details),
        "inference_failures_logged": run["failures_logged"],
        "low_margin_threshold": LOW_MARGIN,
        "low_margin_ids": [row["id"] for row in details if row["margen_bajo"]],
        "strong_prediction_threshold": STRONG_PREDICTION,
        "strong_disagreement_ids": [row["id"] for row in details if row["desacuerdo_p_alta"]],
    }
    return report, details


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--require-team-review", action="store_true")
    args = parser.parse_args()
    try:
        report, details = audit_validation(
            args.data, args.output, args.config, require_team_review=args.require_team_review,
        )
        save_csv(args.output / "validation_audit.csv", details, FIELDS)
        save_json(args.output / "validation_metrics.json", report)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error de auditoría: {exc}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
