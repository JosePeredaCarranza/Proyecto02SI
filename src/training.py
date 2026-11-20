"""E2 y E3 comparten entradas, inicialización, lotes y presupuesto de optimización."""
from dataclasses import dataclass
import math
from pathlib import Path
import re
from time import perf_counter

from .common import (LOG, config, environment, exclusive_directory, parser,
                     read_json, run, save_json, sha256)
from .data_contracts import LABELS, LABEL_TO_ID, audit_splits, load_tickets
from .losses import kd_loss
from .student import load_transformer, seed_everything, state_hash
from .teacher_targets import load_student_targets, uses_vector_format
from .training_metrics import validation_metrics


@dataclass
class TrainingInputs:
    train: list
    val: list
    teacher: dict
    categories: dict
    cfg: dict
    input_sha256: dict
    fixture: bool
    validation_reviewed: bool = False


def validate_config(cfg):
    required = ("model_id", "revision", "device", "seed", "max_length", "batch_size",
                "epochs", "learning_rate", "weight_decay", "temperature", "alpha", "selection_metric")
    missing = set(required) - set(cfg)
    if missing:
        raise ValueError(f"Faltan parámetros de entrenamiento: {sorted(missing)}")
    cfg = dict(cfg)
    cfg.setdefault("num_threads", 4)
    for key in ("seed", "max_length", "batch_size", "epochs", "num_threads"):
        if type(cfg[key]) is not int or cfg[key] < (0 if key == "seed" else 1):
            raise ValueError(f"{key} debe ser entero {'no negativo' if key == 'seed' else 'positivo'}.")
    if cfg["seed"] >= 2**32:
        raise ValueError("seed debe estar en 0..2**32-1 para NumPy.")
    for key in ("learning_rate", "weight_decay", "temperature", "alpha"):
        if not isinstance(cfg[key], (int, float)) or isinstance(cfg[key], bool) or not math.isfinite(cfg[key]):
            raise ValueError(f"{key} debe ser un número finito.")
    if cfg["learning_rate"] <= 0 or cfg["weight_decay"] < 0 or cfg["temperature"] <= 0 or not 0 <= cfg["alpha"] <= 1:
        raise ValueError("learning_rate/T > 0, weight_decay >= 0 y alpha en [0,1].")
    if cfg["selection_metric"] != "f1_macro":
        raise ValueError("La selección de época implementada es f1_macro en val.")
    if any(not isinstance(cfg[key], str) or not cfg[key].strip() for key in ("model_id", "revision", "device")):
        raise ValueError("model_id, revision y device deben ser cadenas no vacías.")
    return cfg


def prepare_inputs(train_path, val_path, teacher_path, categories_path, cfg,
                   *, fixture=False, manifest_path=None, teacher_manifest_path=None,
                   dry_run=False, fixed_epochs=False):
    cfg = validate_config(cfg)
    vector_format = uses_vector_format(teacher_path)
    train_rows = load_tickets(train_path, "train", preserve_text=vector_format)
    val_rows = load_tickets(val_path, "val")
    audit_splits({"train": train_rows, "val": val_rows})
    categories = read_json(categories_path)
    if not isinstance(categories, dict) or set(categories) != set(LABELS) or any(not isinstance(categories[x], dict) or
            not isinstance(categories[x].get("name_es"), str) or not categories[x]["name_es"].strip() for x in LABELS):
        raise ValueError("categories.json requiere A/B/C/D y name_es no vacío en cada clase.")
    teacher, teacher_manifest_hash = load_student_targets(
        teacher_path, train_rows, vector_format=vector_format, manifest_path=teacher_manifest_path)
    input_hashes = {name: sha256(path) for name, path in
                    (("train", train_path), ("val", val_path), ("teacher", teacher_path), ("categories", categories_path))}
    all_rows = train_rows + val_rows
    validation_reviewed = False
    if teacher_manifest_hash is not None:
        input_hashes["teacher_manifest"] = teacher_manifest_hash
    if fixture:
        if any(not row.origen.startswith("fixture") for row in all_rows):
            raise ValueError("--fixture solo admite textos cuyo origen comienza por fixture.")
        if any(not row["model_id"].startswith("fixture") for row in teacher.values()):
            raise ValueError("Los scores del smoke deben identificar un profesor fixture.")
    else:
        if any(row.origen.startswith("fixture") for row in all_rows) or any(
                row["model_id"].startswith("fixture") for row in teacher.values()):
            raise ValueError("Datos/scores ficticios requieren --fixture y nunca son experimento real.")
        if not manifest_path:
            raise ValueError("Falta --manifest con los archivos de Miguel.")
        manifest = read_json(manifest_path)
        validation_reviewed = (manifest.get("team_review_complete") is True
                               and manifest.get("status") == "frozen_after_team_review")
        if not (dry_run or fixed_epochs or validation_reviewed):
            raise ValueError("Dataset pendiente de revisión humana. Use --fixed-epochs para entrenar sin seleccionar por validación.")
        for name in ("train", "val", "categories"):
            extension = "json" if name == "categories" else "csv"
            filename = f"{name}.{extension}"
            if manifest.get("files", {}).get(filename, {}).get("sha256") != input_hashes[name]:
                raise ValueError(f"{filename} no coincide con el manifest de datos.")
        if len(train_rows) != 200 or len(val_rows) != 40:
            raise ValueError("El protocolo del equipo espera 200 train y 40 val.")
        input_hashes["manifest"] = sha256(manifest_path)
    return TrainingInputs(train_rows, val_rows, teacher, categories, cfg, input_hashes, fixture, validation_reviewed)


def run_training(inputs, mode, output_path, *, allow_download=False, bundle_factory=None, fixed_epochs=False):
    """Mismo bucle con un StudentBundle HF o una dependencia fixture para pruebas."""
    if mode not in ("hard", "kd"):
        raise ValueError("mode debe ser hard o kd.")
    if not (inputs.fixture or inputs.validation_reviewed or fixed_epochs):
        raise ValueError("La selección de época requiere la validación humana adjudicada.")
    cfg = inputs.cfg
    factory = bundle_factory or load_transformer
    if bundle_factory is not None and not inputs.fixture:
        raise ValueError("Las dependencias fixture no se admiten en entrenamientos reales.")
    if not inputs.fixture and not Path(cfg["model_id"]).is_dir() and not re.fullmatch(r"[0-9a-fA-F]{40}", cfg["revision"]):
        raise ValueError("Fije revision al commit inmutable de 40 caracteres del MISMO modelo base para E2/E3.")
    path = Path(output_path)
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError(f"La salida ya contiene archivos; use una ruta nueva: {path}")
    import torch
    from torch.utils.data import DataLoader
    device = torch.device(cfg["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA solicitada pero no disponible en este PyTorch.")
    seed_everything(cfg["seed"], cfg["num_threads"])
    bundle = factory(cfg, inputs.categories, allow_download)
    if bundle.backend == "tiny-fixture" and not inputs.fixture:
        raise ValueError("El modelo diminuto solo puede utilizarse como fixture.")
    model, tokenizer = bundle.model, bundle.tokenizer
    initial_hash = state_hash(model)
    model.to(device)
    output = exclusive_directory(path)
    teacher_row = next(iter(inputs.teacher.values()))
    purpose = "SMOKE_FIXTURE" if inputs.fixture else (
        "PROVISIONAL_TRAINING" if not inputs.validation_reviewed else "EXPERIMENT")
    record = {"mode": mode, "purpose": purpose,
              "backend": bundle.backend, "config": cfg, "identity": bundle.identity,
              "environment": environment(), "device": str(device),
              "cuda_device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
              "dtype": str(next(model.parameters()).dtype), "initial_state_sha256": initial_hash,
              "input_sha256": inputs.input_sha256, "label_to_id": LABEL_TO_ID, "categories": inputs.categories,
              "teacher": {"model_id": teacher_row["model_id"], "prompt_version": teacher_row["prompt_version"],
                          "run_hash": teacher_row.get("run_hash"), "score_method": teacher_row.get("score_method"),
                          "stored_prob_temperature": float(teacher_row.get("prob_temperature") or 1)},
              "train_count": len(inputs.train), "val_count": len(inputs.val),
              "optimizer": "AdamW", "gradient_clip_norm": 1.0,
              "selection": ("ultima_epoca_prefijada" if fixed_epochs else
                            "mayor F1 macro en val; empate conserva primera época"),
              "val_used": not fixed_epochs, "test_used": False, "status": "running", "optimizer_steps": 0}
    save_json(output / "training_config.json", record)
    LOG.info("%s %s: %s, %d parámetros, %d épocas", purpose, mode, device,
             sum(parameter.numel() for parameter in model.parameters()), cfg["epochs"])

    def encode(rows):
        encoded = tokenizer([r.texto for r in rows], padding=True, truncation=True,
                            max_length=cfg["max_length"], return_tensors="pt")
        return {key: value.to(device) for key, value in encoded.items()}

    def collate(rows):
        labels = torch.tensor([LABEL_TO_ID[inputs.teacher[r.id]["etiqueta_profesor"]] for r in rows],
                              dtype=torch.long, device=device)
        scores = torch.tensor([inputs.teacher[r.id]["scores"] for r in rows], dtype=torch.float32, device=device)
        return encode(rows), labels, scores

    history, best = [], -1.0
    try:
        loader = DataLoader(inputs.train, batch_size=cfg["batch_size"], shuffle=True, collate_fn=collate,
                            generator=torch.Generator().manual_seed(cfg["seed"]), num_workers=0)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
        for epoch in range(1, cfg["epochs"] + 1):
            started = perf_counter()
            model.train()
            total = 0.0
            max_grad_norm = 0.0
            for step, (batch, labels, scores) in enumerate(loader, start=1):
                optimizer.zero_grad(set_to_none=True)
                logits = model(**batch).logits
                loss = (torch.nn.functional.cross_entropy(logits, labels) if mode == "hard" else
                        kd_loss(logits, labels, scores, temperature=cfg["temperature"], alpha=cfg["alpha"]))
                if not torch.isfinite(loss):
                    raise ValueError("Pérdida no finita; corrida abortada.")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                max_grad_norm = max(max_grad_norm, float(norm))
                optimizer.step()
                record["optimizer_steps"] += 1
                total += loss.item() * len(labels)
                if not inputs.fixture and step % 5 == 0:
                    LOG.info("%s época %d/%d, paso %d/%d", mode, epoch, cfg["epochs"], step, len(loader))
            entry = {"epoch": epoch, "train_loss": total / len(inputs.train),
                     "max_grad_norm_before_clip": max_grad_norm}
            if fixed_epochs:
                save_checkpoint = epoch == cfg["epochs"]
            else:
                model.eval()
                predicted = []
                with torch.inference_mode():
                    for start in range(0, len(inputs.val), cfg["batch_size"]):
                        batch = inputs.val[start:start + cfg["batch_size"]]
                        predicted.extend(LABELS[i] for i in model(**encode(batch)).logits.argmax(-1).cpu().tolist())
                metrics = validation_metrics([r.etiqueta_humana for r in inputs.val], predicted)
                entry["val"] = metrics
                save_checkpoint = metrics["f1_macro"] > best
                if save_checkpoint:
                    best = metrics["f1_macro"]
            if save_checkpoint:
                bundle.save(output)
                record.update(selected_epoch=epoch, checkpoint_state_sha256=state_hash(model))
            history.append(entry)
            save_json(output / "history.json", history, overwrite=True)
            if fixed_epochs:
                LOG.info("%s %s época=%d loss=%.6f duración=%.1fs", purpose, mode, epoch,
                         entry["train_loss"], perf_counter() - started)
            else:
                LOG.info("%s %s época=%d loss=%.6f val_F1=%.4f", purpose, mode, epoch,
                         entry["train_loss"], metrics["f1_macro"])
        record.update(status="completed", final_state_sha256=state_hash(model))
        if not fixed_epochs:
            record["best_val_f1_macro"] = best
        save_json(output / "training_config.json", record, overwrite=True)
        return record
    except Exception as exc:
        record.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        save_json(output / "training_config.json", record, overwrite=True)
        raise


def train(mode):
    p = parser(f"Estudiante {mode}: train docente + val humana; nunca abre test.")
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--train", type=Path)
    p.add_argument("--val", type=Path)
    p.add_argument("--teacher", type=Path, help="CSV de train de Renzo o formato tabular anterior.")
    p.add_argument("--teacher-manifest", type=Path, help="Por defecto, inference_manifest.json junto al CSV de Renzo.")
    p.add_argument("--categories", type=Path)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--config", default="configs/training.yaml")
    p.add_argument("--output", type=Path)
    p.add_argument("--fixture", action="store_true", help="Entradas ficticias; salida marcada SMOKE_FIXTURE.")
    p.add_argument("--allow-download", action="store_true", help="Habilita descarga HF; desactivada por defecto.")
    p.add_argument("--fixed-epochs", action="store_true", help="Guarda la última época sin puntuar validación.")
    p.add_argument("--dry-run", action="store_true", help="Valida sin importar torch/transformers ni escribir.")
    args = p.parse_args()
    canonical_teacher = Path("results/teacher/teacher_outputs.csv")
    teacher = args.teacher or (canonical_teacher if not args.fixture and canonical_teacher.is_file()
                               else args.data_dir / "teacher_outputs.csv")
    inputs = prepare_inputs(args.train or args.data_dir / "train.csv", args.val or args.data_dir / "val.csv",
                            teacher, args.categories or args.data_dir / "categories.json", config(args.config),
                            fixture=args.fixture, manifest_path=args.manifest or args.data_dir / "dataset_manifest.json",
                            teacher_manifest_path=args.teacher_manifest, dry_run=args.dry_run,
                            fixed_epochs=args.fixed_epochs)
    review = "fixture" if inputs.fixture else ("adjudicada" if inputs.validation_reviewed else "provisional")
    LOG.info("Contratos correctos: %d train + %d val; referencia=%s", len(inputs.train), len(inputs.val), review)
    if not args.dry_run:
        parent = "results/smoke" if args.fixture else (
            "models/student_provisional" if not inputs.validation_reviewed else "models")
        output = args.output or Path(parent) / f"student_{mode}"
        run_training(inputs, mode, output, allow_download=args.allow_download, fixed_epochs=args.fixed_epochs)


def entry(mode):
    run(lambda: train(mode))
