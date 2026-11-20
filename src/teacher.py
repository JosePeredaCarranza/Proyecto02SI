"""Extract and freeze Qwen's next-token logits for train and validation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sqlite3
from collections import Counter
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

from scripts.data_utils import ROOT, load_csv, sha256, write_csv

LABELS = ("A", "B", "C", "D")
SIZES = {"train": 200, "val": 40}
SPLIT_FILES = {"train": "teacher_outputs.csv", "val": "validation_outputs.csv"}
FIELDS = ("id", "split", "text_sha256", "etiqueta_profesor",
          "logits_profesor", "probabilidades_profesor")
TRACE_FIELDS = ("id", "split", "prompt_tokens", "reused_prefix_tokens", "elapsed_ms")
FAILURE_FIELDS = ("timestamp_utc", "phase", "id", "split", "error", "message")
DATA = ROOT / "data"
CONFIG = ROOT / "configs/teacher.json"
OUTPUT = ROOT / "results/teacher"
RUN_MANIFEST = "inference_manifest.json"


@dataclass(frozen=True)
class Ticket:
    id: str
    text: str
    split: str

    @property
    def text_sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def atomic_file(path: Path):
    """Keep any existing artifact intact if writing its replacement fails."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_json(path: Path, value: dict, *, indent: int | None = 2) -> None:
    payload = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=indent)
    with atomic_file(path) as temporary:
        temporary.write_text(payload + "\n", encoding="utf-8", newline="\n")


def save_csv(path: Path, rows: list[dict], fields: tuple[str, ...]) -> None:
    with atomic_file(path) as temporary:
        write_csv(temporary, rows, fields)


def read_split(data: Path, split: str) -> tuple[list[dict], dict]:
    expected = SIZES[split]
    manifest = read_json(data / "dataset_manifest.json")
    name = f"{split}.csv"
    if not manifest["input_texts_and_splits_frozen"] or sha256(data / name) != manifest["files"][name]["sha256"]:
        raise ValueError(f"La versión de {name} no coincide con el manifiesto de datos.")
    rows = load_csv(data / name)
    if len(rows) != expected or len({row["id"] for row in rows}) != expected:
        raise ValueError(f"{name} debe contener {expected} IDs distintos.")
    if any(row["split"] != split or not row["id"].strip() or not row["texto"].strip() for row in rows):
        raise ValueError(f"{name} contiene un ID, texto o split inválido.")
    return rows, manifest


def tickets_from(rows: list[dict]) -> list[Ticket]:
    return [Ticket(row["id"], row["texto"], row["split"]) for row in rows]


def input_fingerprint(tickets: list[Ticket]) -> str:
    values = [(ticket.id, ticket.text_sha256, ticket.split) for ticket in tickets]
    return hashlib.sha256(json.dumps(values).encode("utf-8")).hexdigest()


def vector(values: list) -> list[float]:
    if (not isinstance(values, list) or len(values) != len(LABELS)
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in values)):
        raise ValueError("Se requieren cuatro valores numéricos finitos en el orden A, B, C, D.")
    return values


def softmax(scores: list[float], temperature: float) -> list[float]:
    vector(scores)
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("La temperatura debe ser finita y mayor que cero.")
    maximum = max(scores)
    weights = [math.exp((score - maximum) / temperature) for score in scores]
    total = math.fsum(weights)
    return [weight / total for weight in weights]


def winning_label(scores: list[float]) -> str:
    return LABELS[scores.index(max(scores))]


def teacher_vectors(row: dict, temperature: float) -> tuple[list[float], list[float]]:
    logits = vector(json.loads(row["logits_profesor"]))
    probabilities = vector(json.loads(row["probabilidades_profesor"]))
    if any(p < 0 or p > 1 for p in probabilities) or not math.isclose(
        math.fsum(probabilities), 1.0, rel_tol=0, abs_tol=1e-9
    ):
        raise ValueError(f"{row['id']}: distribución inválida.")
    if row["etiqueta_profesor"] != winning_label(logits) or any(
        not math.isclose(actual, expected, rel_tol=0, abs_tol=1e-9)
        for actual, expected in zip(probabilities, softmax(logits, temperature))
    ):
        raise ValueError(f"{row['id']}: etiqueta o probabilidades inconsistentes con los logits.")
    return logits, probabilities


class QwenScorer:
    """Score the four permitted continuations in the exact Qwen chat context."""

    def __init__(self, model_path: Path, settings: dict):
        from llama_cpp import Llama, llama_get_logits_ith

        if settings["label_order"] != list(LABELS):
            raise ValueError("El orden de puntuación debe ser A, B, C, D.")
        self.system = "<|im_start|>system\n" + "\n".join(settings["system_prompt"]) + "<|im_end|>\n"
        self.last_logits = llama_get_logits_ith
        self.model = Llama(model_path=str(model_path), **settings["engine"])
        try:
            self.prefix = self.tokenize(self.system)
            self.model.eval(self.prefix)
        except BaseException:
            self.model.close()
            raise

    def tokenize(self, text: str) -> list[int]:
        return self.model.tokenize(text.encode("utf-8"), add_bos=False, special=True)

    def encode_ticket(self, text: str) -> tuple[list[int], tuple[int, ...]]:
        ticket = json.dumps(text, ensure_ascii=False).replace("<", r"\u003c")
        prompt = self.system + f"<|im_start|>user\nTicket de soporte\n{ticket}<|im_end|>\n<|im_start|>assistant\n"
        tokens = self.tokenize(prompt)
        if len(tokens) + 1 > self.model.n_ctx() or tokens[:len(self.prefix)] != self.prefix:
            raise ValueError("El contexto es demasiado largo o no conserva el prefijo fijo.")
        candidates = [self.tokenize(prompt + label) for label in LABELS]
        token_ids = tuple(candidate[-1] for candidate in candidates)
        if len(set(token_ids)) != len(LABELS) or any(
            candidate[:-1] != tokens or self.model.detokenize([token_id]) != label.encode("ascii")
            for candidate, token_id, label in zip(candidates, token_ids, LABELS)
        ):
            raise ValueError("Las cuatro continuaciones no son tokens únicos en este contexto.")
        return tokens, token_ids

    def score(self, text: str) -> tuple[list[float], tuple[int, ...], int]:
        tokens, token_ids = self.encode_ticket(text)
        # eval() descarta la cola de la caché KV a partir de n_tokens.
        # Así cada ticket comparte solo el mensaje de sistema.
        self.model.n_tokens = len(self.prefix)
        self.model.eval(tokens[len(self.prefix):])
        logits = self.last_logits(self.model.ctx, -1)
        if not logits:
            raise RuntimeError("llama.cpp no devolvió logits para el último token.")
        return vector([float(logits[token_id]) for token_id in token_ids]), token_ids, len(tokens)

    def close(self) -> None:
        self.model.close()


def read_frozen_run(output: Path, config: Path) -> dict:
    run = read_json(output / RUN_MANIFEST)
    if run["status"] != "frozen" or run["config_sha256"] != sha256(config):
        raise ValueError("La corrida no está congelada para esta configuración.")
    return run


def read_frozen_split(output: Path, split: str, tickets: list[Ticket], run: dict) -> dict[str, dict]:
    path = output / SPLIT_FILES[split]
    if sha256(path) != run["files"][path.name]["sha256"]:
        raise ValueError(f"El archivo {path.name} no coincide con la corrida congelada.")
    if input_fingerprint(tickets) != run["inputs"][split]["text_fingerprint_sha256"]:
        raise ValueError(f"Cambiaron los IDs, textos u orden de {split}. Se requiere una nueva corrida.")
    rows = load_csv(path)
    by_id = {row["id"]: row for row in rows}
    if len(rows) != len(by_id) or set(by_id) != {ticket.id for ticket in tickets}:
        raise ValueError(f"Las salidas de {split} no cubren los IDs de entrada exactamente una vez.")
    for ticket in tickets:
        row = by_id[ticket.id]
        if row["split"] != split or row["text_sha256"] != ticket.text_sha256:
            raise ValueError(f"{ticket.id}: split o hash de texto incorrecto.")
        teacher_vectors(row, run["temperature"])
    return by_id


def verify_run(data: Path = DATA, output: Path = OUTPUT, config: Path = CONFIG) -> dict:
    run = read_frozen_run(output, config)
    for split in SIZES:
        rows, _ = read_split(data, split)
        read_frozen_split(output, split, tickets_from(rows), run)
    for name in ("inference_trace.csv", "teacher_failures.csv"):
        if sha256(output / name) != run["files"][name]["sha256"]:
            raise ValueError(f"El archivo {name} no coincide con la corrida congelada.")
    return run


def load_training_targets(data: Path = DATA, output: Path = OUTPUT, config: Path = CONFIG) -> list[dict]:
    """Load only train, with numeric labels and both teacher vectors in ABCD order."""
    run = read_frozen_run(output, config)
    rows, _ = read_split(data, "train")
    tickets = tickets_from(rows)
    predictions = read_frozen_split(output, "train", tickets, run)
    return [
        {
            "id": ticket.id,
            "texto": ticket.text,
            "label": LABELS.index(predictions[ticket.id]["etiqueta_profesor"]),
            "teacher_logits": json.loads(predictions[ticket.id]["logits_profesor"]),
            "teacher_probabilities": json.loads(predictions[ticket.id]["probabilidades_profesor"]),
        }
        for ticket in tickets
    ]


def log_failure(checkpoint: dict, checkpoint_path: Path, output: Path,
                phase: str, exc: Exception, ticket: Ticket | None = None) -> None:
    checkpoint["failures"].append({
        "timestamp_utc": now_utc(),
        "phase": phase,
        "id": ticket.id if ticket else "",
        "split": ticket.split if ticket else "",
        "error": type(exc).__name__,
        "message": str(exc),
    })
    save_json(checkpoint_path, checkpoint, indent=None)
    save_csv(output / "teacher_failures.csv", checkpoint["failures"], FAILURE_FIELDS)


def score_run(model_path: Path, data: Path, output: Path, config: Path) -> dict:
    settings = read_json(config)
    engine_versions = {name: version(name) for name in ("llama-cpp-python", "numpy")}
    if engine_versions["llama-cpp-python"] != settings["llama_cpp_python"]:
        raise ValueError("Instala la versión de llama-cpp-python fijada en la configuración.")
    softmax([0.0] * len(LABELS), settings["temperature"])
    tickets = []
    input_files = {}
    for split in SIZES:
        rows, dataset = read_split(data, split)
        split_tickets = tickets_from(rows)
        tickets.extend(split_tickets)
        input_files[split] = {
            "rows": len(split_tickets),
            "csv_sha256_at_start": dataset["files"][f"{split}.csv"]["sha256"],
            "text_fingerprint_sha256": input_fingerprint(split_tickets),
        }
    if len({ticket.id for ticket in tickets}) != len(tickets):
        raise ValueError("Hay IDs compartidos entre entrenamiento y validación.")

    metadata = {
        "config_sha256": sha256(config),
        "prompt_version": settings["prompt_version"],
        "teacher_model": settings["model"],
        "gguf_revision": settings["gguf_revision"],
        "gguf_sha256": settings["gguf_sha256"],
        "quantization": settings["quantization"],
        "label_order": list(LABELS),
        "temperature": settings["temperature"],
        "score_type": "raw_next_token_logits",
        "inputs": input_files,
        "dataset_version_at_start": dataset["dataset_version"],
        "environment": {
            "python": platform.python_version(),
            "os": platform.platform(),
            "processor": platform.processor(),
            **engine_versions,
        },
    }
    checkpoint_path = output / ".teacher-work/checkpoint.json"
    if checkpoint_path.exists():
        checkpoint = read_json(checkpoint_path)
        if checkpoint["metadata"] != metadata:
            raise ValueError("La caché pertenece a otra configuración, entradas o entorno. Usa otra carpeta.")
    else:
        checkpoint = {"metadata": metadata, "started_at_utc": now_utc(), "rows": {}, "failures": []}

    try:
        digest = hashlib.sha256()
        with model_path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != settings["gguf_sha256"]:
            raise ValueError("El SHA-256 del GGUF no coincide con el checkpoint oficial fijado.")
        start = perf_counter()
        scorer = QwenScorer(model_path, settings)
        checkpoint.setdefault("setup_seconds", round(perf_counter() - start, 3))
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        log_failure(checkpoint, checkpoint_path, output, "setup", exc)
        raise

    cached = checkpoint["rows"]
    try:
        for ticket in tickets:
            if ticket.id in cached:
                continue
            try:
                start = perf_counter()
                scores, token_ids, length = scorer.score(ticket.text)
                token_map = dict(zip(LABELS, token_ids))
                if checkpoint.setdefault("token_ids", token_map) != token_map:
                    raise ValueError("Los IDs de etiqueta cambian entre contextos.")
                cached[ticket.id] = {
                    "id": ticket.id,
                    "split": ticket.split,
                    "text_sha256": ticket.text_sha256,
                    "etiqueta_profesor": winning_label(scores),
                    "logits_profesor": json.dumps(scores, allow_nan=False),
                    "probabilidades_profesor": json.dumps(softmax(scores, settings["temperature"]), allow_nan=False),
                    "prompt_tokens": length,
                    "reused_prefix_tokens": len(scorer.prefix),
                    "elapsed_ms": round(1000 * (perf_counter() - start), 3),
                }
                save_json(checkpoint_path, checkpoint, indent=None)
                print(f"{len(cached)}/{len(tickets)} {ticket.split} {ticket.id}", flush=True)
            except (RuntimeError, ValueError) as exc:
                log_failure(checkpoint, checkpoint_path, output, "score", exc, ticket)
    finally:
        scorer.close()

    if set(cached) != {ticket.id for ticket in tickets}:
        raise RuntimeError("Hay IDs sin puntuación. Revisa teacher_failures.csv y reanuda la misma corrida.")

    predictions = [cached[ticket.id] for ticket in tickets]
    for ticket, row in zip(tickets, predictions):
        if (row["id"], row["text_sha256"], row["split"]) != (ticket.id, ticket.text_sha256, ticket.split):
            raise ValueError(f"{ticket.id}: la caché no corresponde a la entrada.")
        teacher_vectors(row, settings["temperature"])
    for split, name in SPLIT_FILES.items():
        rows = [{field: row[field] for field in FIELDS} for row in predictions if row["split"] == split]
        save_csv(output / name, rows, FIELDS)
    trace = [{field: row[field] for field in TRACE_FIELDS} for row in predictions]
    save_csv(output / "inference_trace.csv", trace, TRACE_FIELDS)
    failures = checkpoint["failures"]
    save_csv(output / "teacher_failures.csv", failures, FAILURE_FIELDS)
    names = (*SPLIT_FILES.values(), "inference_trace.csv", "teacher_failures.csv")
    run = {
        **metadata,
        "status": "frozen",
        "started_at_utc": checkpoint["started_at_utc"],
        "frozen_at_utc": now_utc(),
        "context_verified_rows": len(predictions),
        "label_token_ids": checkpoint["token_ids"],
        "counts": dict(Counter(row["split"] for row in predictions)),
        "failures_logged": len(failures),
        "setup_seconds": checkpoint["setup_seconds"],
        "scoring_seconds": round(sum(row["elapsed_ms"] for row in predictions) / 1000, 3),
        "files": {name: {"sha256": sha256(output / name), "bytes": (output / name).stat().st_size} for name in names},
    }
    save_json(output / RUN_MANIFEST, run)
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("score", "verify"))
    parser.add_argument("--model", type=Path, help="Ruta local al checkpoint oficial GGUF.")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    if args.action == "score" and args.model is None:
        parser.error("score requiere --model")
    try:
        if args.action == "score":
            work = args.output / ".teacher-work"
            work.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(work / "lock.sqlite3", timeout=0)) as lock:
                lock.execute("BEGIN EXCLUSIVE")
                if not (args.output / RUN_MANIFEST).exists():
                    score_run(args.model, args.data, args.output, args.config)
        run = verify_run(args.data, args.output, args.config)
    except (ImportError, OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
        parser.exit(1, f"Error del profesor: {exc}\n")
    print(json.dumps({"status": run["status"], "counts": run["counts"], "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
