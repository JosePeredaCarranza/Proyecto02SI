"""Diagnóstico reproducible: evolución de Accuracy y F1 macro por época (0..3) en val.csv.

No modifica checkpoints congelados ni toca test.csv. Solo genera:
- results/student/epoch_progression.json
- results/student/epoch_progression.png
"""
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from .common import config, read_json, save_json
from .data_contracts import LABELS, LABEL_TO_ID
from .losses import kd_loss
from .student import load_transformer, seed_everything, state_hash
from .teacher_audit import audit_validation
from .training import prepare_inputs
from .training_metrics import validation_metrics


def evaluate_val(model, tokenizer, val_rows, cfg, device):
    model.eval()
    predicted = []
    with torch.inference_mode():
        for start in range(0, len(val_rows), cfg["batch_size"]):
            batch = val_rows[start:start + cfg["batch_size"]]
            encoded = tokenizer(
                [r.texto for r in batch],
                padding=True,
                truncation=True,
                max_length=cfg["max_length"],
                return_tensors="pt",
            )
            encoded = {k: v.to(device) for k, v in encoded.items()}
            predicted.extend(LABELS[i] for i in model(**encoded).logits.argmax(-1).cpu().tolist())
    gold = [r.etiqueta_humana for r in val_rows]
    metrics = dict(validation_metrics(gold, predicted))
    metrics["correct"] = sum(g == p for g, p in zip(gold, predicted))
    metrics["count"] = len(gold)
    return metrics


def trace_student(inputs, mode: str) -> dict:
    cfg = inputs.cfg
    device = torch.device(cfg["device"])
    seed_everything(cfg["seed"], cfg["num_threads"])
    bundle = load_transformer(cfg, inputs.categories, allow_download=True)
    model, tokenizer = bundle.model, bundle.tokenizer
    initial_hash = state_hash(model)
    model.to(device)

    def encode(rows):
        encoded = tokenizer(
            [r.texto for r in rows],
            padding=True,
            truncation=True,
            max_length=cfg["max_length"],
            return_tensors="pt",
        )
        return {k: v.to(device) for k, v in encoded.items()}

    def collate(rows):
        labels = torch.tensor(
            [LABEL_TO_ID[inputs.teacher[r.id]["etiqueta_profesor"]] for r in rows],
            dtype=torch.long,
            device=device,
        )
        scores = torch.tensor(
            [inputs.teacher[r.id]["scores"] for r in rows],
            dtype=torch.float32,
            device=device,
        )
        return encode(rows), labels, scores

    records = []
    m0 = evaluate_val(model, tokenizer, inputs.val, cfg, device)
    records.append({"epoch": 0, "train_loss": None, "val": m0})
    print(f"[{mode}] época 0 (inicio) -> acc={m0['accuracy']:.3f} ({m0['correct']}/{m0['count']}), f1_macro={m0['f1_macro']:.4f}")

    loader = DataLoader(
        inputs.train,
        batch_size=cfg["batch_size"],
        shuffle=True,
        collate_fn=collate,
        generator=torch.Generator().manual_seed(cfg["seed"]),
        num_workers=0,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
    )

    for epoch in range(1, cfg["epochs"] + 1):
        started = perf_counter()
        model.train()
        total_loss = 0.0
        for batch, labels, scores in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(**batch).logits
            loss = (
                torch.nn.functional.cross_entropy(logits, labels)
                if mode == "hard"
                else kd_loss(logits, labels, scores, temperature=cfg["temperature"], alpha=cfg["alpha"])
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total_loss += loss.item() * len(labels)

        avg_loss = total_loss / len(inputs.train)
        m = evaluate_val(model, tokenizer, inputs.val, cfg, device)
        records.append({"epoch": epoch, "train_loss": avg_loss, "val": m})
        print(
            f"[{mode}] época {epoch}/{cfg['epochs']} ({perf_counter() - started:.1f}s) -> "
            f"loss={avg_loss:.4f}, acc={m['accuracy']:.3f} ({m['correct']}/{m['count']}), f1_macro={m['f1_macro']:.4f}"
        )

    return {
        "mode": mode,
        "initial_state_sha256": initial_hash,
        "final_state_sha256": state_hash(model),
        "epochs": records,
    }


def save_chart(data: dict, out_path: Path) -> None:
    epochs = [row["epoch"] for row in data["models"]["hard"]["epochs"]]
    hard_acc = [row["val"]["accuracy"] * 100 for row in data["models"]["hard"]["epochs"]]
    kd_acc = [row["val"]["accuracy"] * 100 for row in data["models"]["kd"]["epochs"]]
    hard_f1 = [row["val"]["f1_macro"] for row in data["models"]["hard"]["epochs"]]
    kd_f1 = [row["val"]["f1_macro"] for row in data["models"]["kd"]["epochs"]]

    qwen_acc = data["teacher_val"]["accuracy"] * 100
    qwen_f1 = data["teacher_val"]["f1_macro"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=160)

    # Panel 1: Accuracy (%)
    ax = axes[0]
    ax.plot(epochs, hard_acc, marker="o", linewidth=2.4, markersize=7, color="#1f77b4", label="Estudiante A (duro · CE)")
    ax.plot(epochs, kd_acc, marker="s", linewidth=2.4, markersize=7, color="#d95f02", label="Estudiante B (destilado · KD)")
    ax.axhline(qwen_acc, linestyle="--", linewidth=1.6, color="#2ca02c", label=f"Profesor Qwen 3B ({qwen_acc:.1f}%)")
    for x, yh, yk in zip(epochs, hard_acc, kd_acc):
        if abs(yh - yk) < 1.0:
            ax.annotate(f"{yh:.1f}%", (x, yh), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8.5, color="#333333")
        else:
            dy_h = 8 if yh >= yk else -14
            dy_k = -14 if yh >= yk else 8
            ax.annotate(f"{yh:.1f}%", (x, yh), textcoords="offset points", xytext=(0, dy_h), ha="center", fontsize=8.5, color="#1f77b4", fontweight="bold")
            ax.annotate(f"{yk:.1f}%", (x, yk), textcoords="offset points", xytext=(0, dy_k), ha="center", fontsize=8.5, color="#d95f02", fontweight="bold")
    ax.set_title("Exactitud (Accuracy) en validación por época", fontsize=11, fontweight="bold")
    ax.set_xlabel("Época de entrenamiento (0 = antes de entrenar)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(epochs)
    ax.set_xticklabels(["0\n(Inicio)", "1", "2", "3"])
    ax.set_ylim(10, 90)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)

    # Panel 2: F1 macro
    ax = axes[1]
    ax.plot(epochs, hard_f1, marker="o", linewidth=2.4, markersize=7, color="#1f77b4", label="Estudiante A (duro · CE)")
    ax.plot(epochs, kd_f1, marker="s", linewidth=2.4, markersize=7, color="#d95f02", label="Estudiante B (destilado · KD)")
    ax.axhline(qwen_f1, linestyle="--", linewidth=1.6, color="#2ca02c", label=f"Profesor Qwen 3B ({qwen_f1:.3f})")
    for x, yh, yk in zip(epochs, hard_f1, kd_f1):
        if abs(yh - yk) < 0.01:
            ax.annotate(f"{yh:.3f}", (x, yh), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8.5, color="#333333")
        else:
            dy_h = 8 if yh >= yk else -14
            dy_k = -14 if yh >= yk else 8
            ax.annotate(f"{yh:.3f}", (x, yh), textcoords="offset points", xytext=(0, dy_h), ha="center", fontsize=8.5, color="#1f77b4", fontweight="bold")
            ax.annotate(f"{yk:.3f}", (x, yk), textcoords="offset points", xytext=(0, dy_k), ha="center", fontsize=8.5, color="#d95f02", fontweight="bold")
    ax.set_title("F1 macro en validación por época", fontsize=11, fontweight="bold")
    ax.set_xlabel("Época de entrenamiento (0 = antes de entrenar)")
    ax.set_ylabel("F1 macro")
    ax.set_xticks(epochs)
    ax.set_xticklabels(["0\n(Inicio)", "1", "2", "3"])
    ax.set_ylim(0.0, 0.90)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)

    fig.suptitle(
        "Evolución de los estudiantes DistilBERT en validación (n = 40 tickets · semilla 42 · solo seguimiento)",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    cfg = config("configs/training.yaml")
    inputs = prepare_inputs(
        Path("data/train.csv"),
        Path("data/val.csv"),
        Path("results/teacher/teacher_outputs.csv"),
        Path("data/categories.json"),
        cfg,
        fixture=False,
        manifest_path=Path("data/dataset_manifest.json"),
        fixed_epochs=True,
    )

    hard_trace = trace_student(inputs, "hard")
    kd_trace = trace_student(inputs, "kd")

    teacher_val, _ = audit_validation()
    official_val = read_json(Path("results/student/validation.json"))
    official_hard = official_val["models"]["hard"]
    official_kd = official_val["models"]["kd"]

    ep3_hard = hard_trace["epochs"][-1]["val"]
    ep3_kd = kd_trace["epochs"][-1]["val"]

    payload = {
        "split": "val",
        "purpose": "DIAGNOSTIC_EPOCH_PROGRESSION_ONLY",
        "val_used_for_selection": False,
        "test_used": False,
        "seed": cfg["seed"],
        "teacher_val": {
            "accuracy": teacher_val["accuracy"],
            "f1_macro": teacher_val["macro_f1"],
            "correct": teacher_val["correct"],
            "count": teacher_val["rows"],
        },
        "models": {
            "hard": hard_trace,
            "kd": kd_trace,
        },
        "official_epoch3_check": {
            "hard_acc_match": abs(ep3_hard["accuracy"] - official_hard["accuracy"]) < 1e-9,
            "kd_acc_match": abs(ep3_kd["accuracy"] - official_kd["accuracy"]) < 1e-9,
            "official_hard_acc": official_hard["accuracy"],
            "reproduced_hard_acc": ep3_hard["accuracy"],
            "official_kd_acc": official_kd["accuracy"],
            "reproduced_kd_acc": ep3_kd["accuracy"],
        },
    }

    out_json = Path("results/student/epoch_progression.json")
    out_png = Path("results/student/epoch_progression.png")
    save_json(out_json, payload, overwrite=True)
    save_chart(payload, out_png)

    print("\n=== VERIFICACIÓN CONTRA CHECKPOINTS OFICIALES (ÉPOCA 3) ===")
    print(payload["official_epoch3_check"])
    print(f"Generados: {out_json} y {out_png}")


if __name__ == "__main__":
    main()
