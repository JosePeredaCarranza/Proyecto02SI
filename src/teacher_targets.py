"""Leer el formato publicado por Renzo y conservar el contrato de los fixtures."""
import csv
import hashlib
import json
import math
from pathlib import Path

from .common import read_json, sha256
from .data_contracts import LABELS, input_hash, load_teacher, read_csv, softmax

VECTOR_FIELDS = ("id", "split", "text_sha256", "etiqueta_profesor", "logits_profesor",
                 "probabilidades_profesor")


def uses_vector_format(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        columns = next(csv.reader(stream), ())
    return "logits_profesor" in columns or "probabilidades_profesor" in columns


def _vector(value, ticket_id, field):
    parsed = json.loads(value)
    if (not isinstance(parsed, list) or len(parsed) != len(LABELS)
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in parsed)):
        raise ValueError(f"{ticket_id}: {field} debe contener cuatro números finitos.")
    return parsed


def load_student_targets(path, tickets, *, vector_format, manifest_path=None):
    """Devuelve logits crudos para KD y metadatos de la distribución archivada."""
    if not vector_format:
        if manifest_path is not None:
            raise ValueError("--teacher-manifest requiere el CSV de vectores de Renzo.")
        return load_teacher(path, tickets, require_provenance=False), None

    manifest_path = Path(manifest_path) if manifest_path else Path(path).with_name("inference_manifest.json")
    run = read_json(manifest_path)
    if (run.get("status") != "frozen" or run.get("label_order") != list(LABELS)
            or run.get("score_type") != "raw_next_token_logits"):
        raise ValueError("Se requiere una corrida congelada con logits crudos en orden A/B/C/D.")
    temperature = run.get("temperature")
    if (type(temperature) not in (int, float) or not math.isfinite(temperature) or temperature <= 0):
        raise ValueError("Temperatura archivada en el manifiesto docente inválida.")
    if any(not isinstance(run.get(key), str) or not run[key].strip()
           for key in ("teacher_model", "prompt_version")):
        raise ValueError("El manifiesto docente debe identificar modelo y prompt.")
    output = run.get("files", {}).get("teacher_outputs.csv", {})
    if sha256(path) != output.get("sha256"):
        raise ValueError("El CSV de entrenamiento no coincide con el hash de la corrida docente.")
    hashes = {ticket.id: input_hash(ticket) for ticket in tickets}
    # Serialización de Renzo: lista en el orden del CSV con id, hash y split.
    source = [(ticket.id, hashes[ticket.id], ticket.split) for ticket in tickets]
    fingerprint = hashlib.sha256(json.dumps(source).encode("utf-8")).hexdigest()
    train_info = run.get("inputs", {}).get("train", {})
    if len(tickets) != train_info.get("rows") or fingerprint != train_info.get("text_fingerprint_sha256"):
        raise ValueError("Los IDs, textos u orden de train cambiaron desde la corrida docente.")

    run_hash = sha256(manifest_path)
    seen = {}
    for row in read_csv(path, VECTOR_FIELDS):
        key = row["id"]
        if key in seen or key not in hashes or row["split"] != "train":
            raise ValueError(f"Profesor: ID duplicado, ajeno o fuera de train: {key}")
        if row["text_sha256"] != hashes[key]:
            raise ValueError(f"{key}: hash de texto distinto al de la salida docente.")
        scores = _vector(row["logits_profesor"], key, "logits_profesor")
        probs = _vector(row["probabilidades_profesor"], key, "probabilidades_profesor")
        if (any(p < 0 or p > 1 for p in probs) or abs(math.fsum(probs) - 1) > 1e-9
                or any(abs(p - q) > 1e-9 for p, q in zip(probs, softmax(scores, temperature)))):
            raise ValueError(f"{key}: probabilidades inconsistentes con logits y T={temperature}.")
        if row["etiqueta_profesor"] != LABELS[scores.index(max(scores))]:
            raise ValueError(f"{key}: la etiqueta docente no coincide con el argmax.")
        seen[key] = {"etiqueta_profesor": row["etiqueta_profesor"], "scores": scores, "probs": probs,
                     "model_id": run["teacher_model"], "prompt_version": run["prompt_version"],
                     "run_hash": run_hash, "score_method": run["score_type"], "prob_temperature": temperature}
    missing = hashes.keys() - seen.keys()
    if missing:
        raise ValueError(f"Faltan salidas docentes: {sorted(missing)}")
    return seen, run_hash
