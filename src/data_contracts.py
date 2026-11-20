"""Contrato CSV, trazabilidad y controles baratos previos a cualquier modelo."""
import csv
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

from .common import LOG, parser, run, save_json, sha256

LABELS = ("A", "B", "C", "D")
LABEL_TO_ID = {label: i for i, label in enumerate(LABELS)}
NAMES = {"A": "Acceso y credenciales", "B": "Redes y conectividad",
         "C": "Software y aplicaciones", "D": "Hardware y periféricos"}
TICKET_FIELDS = ("id", "texto", "split", "origen", "etiqueta_humana")
TEACHER_FIELDS = ("id", "etiqueta_profesor", *(f"score_{x}" for x in LABELS),
                  *(f"prob_{x}" for x in LABELS), "model_id", "prompt_version",
                  "input_sha256", "run_hash", "score_method", "prob_temperature")


@dataclass(frozen=True)
class Ticket:
    id: str
    texto: str
    split: str
    origen: str
    etiqueta_humana: str = ""


def read_csv(path, required):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(required).issubset(reader.fieldnames or ()):
            raise ValueError(f"{path}: faltan columnas {sorted(set(required) - set(reader.fieldnames or ())) }")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path}: sin registros; PENDIENTE, no es un dataset válido.")
    if any(None in row or any(v is None for v in row.values()) for row in rows):
        raise ValueError(f"{path}: número de columnas inconsistente.")
    return rows


def write_csv(path, rows, fields, *, append=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = not append or not path.exists() or path.stat().st_size == 0
    with path.open("a" if append else "x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if header:
            writer.writeheader()
        writer.writerows(rows)


def load_tickets(path, expected_split=None, *, preserve_text=False):
    rows = read_csv(path, TICKET_FIELDS)
    result, ids = [], set()
    for row in rows:
        fields = {key: row[key].strip() for key in TICKET_FIELDS}
        if preserve_text:
            fields["texto"] = row["texto"]
        t = Ticket(**fields)
        if not t.id or not t.texto.strip() or not t.origen:
            raise ValueError(f"{path}: id/texto/origen vacío.")
        if t.id in ids:
            raise ValueError(f"ID duplicado: {t.id}")
        ids.add(t.id)
        if t.split not in ("train", "val", "test") or (expected_split and t.split != expected_split):
            raise ValueError(f"{t.id}: split incorrecto: {t.split}")
        if t.etiqueta_humana not in LABELS + ("",) or (t.split != "train" and not t.etiqueta_humana):
            raise ValueError(f"{t.id}: gold inválido o ausente para val/test.")
        result.append(t)
    return result


def softmax(scores, temperature=1.0):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("La temperatura debe ser finita y positiva.")
    if len(scores) != 4 or not all(math.isfinite(x) for x in scores):
        raise ValueError("Se requieren cuatro scores finitos.")
    # Restar antes de dividir evita overflow para temperaturas pequeñas.
    m = max(scores)
    values = [math.exp((x - m) / temperature) for x in scores]
    return [x / sum(values) for x in values]


def input_hash(ticket):
    import hashlib
    return hashlib.sha256(ticket.texto.encode("utf-8")).hexdigest()


def load_teacher(path, tickets, *, require_provenance=True):
    rows = read_csv(path, TEACHER_FIELDS if require_provenance else TEACHER_FIELDS[:12])
    lookup = {t.id: t for t in tickets}
    seen, signatures = {}, set()
    for row in rows:
        key = row["id"]
        if key in seen or key not in lookup:
            raise ValueError(f"Profesor: ID duplicado o ajeno al split: {key}")
        scores = [float(row[f"score_{x}"]) for x in LABELS]
        probs = [float(row[f"prob_{x}"]) for x in LABELS]
        expected = softmax(scores)
        if any(not math.isfinite(p) or p < 0 or p > 1 for p in probs):
            raise ValueError(f"{key}: probabilidades inválidas.")
        if abs(sum(probs) - 1) > 1e-5 or any(abs(p - q) > 1e-5 for p, q in zip(probs, expected)):
            raise ValueError(f"{key}: probabilidades deben ser softmax(scores/1).")
        if row["etiqueta_profesor"] != LABELS[max(range(4), key=lambda i: scores[i])]:
            raise ValueError(f"{key}: etiqueta no coincide con argmax (empates: A/B/C/D).")
        if not row["model_id"] or not row["prompt_version"]:
            raise ValueError(f"{key}: faltan modelo/prompt.")
        if require_provenance or row.get("input_sha256"):
            if row["input_sha256"] != input_hash(lookup[key]):
                raise ValueError(f"{key}: texto modificado desde el etiquetado.")
        if require_provenance:
            if float(row["prob_temperature"]) != 1 or not row["score_method"] or not row["run_hash"]:
                raise ValueError(f"{key}: procedencia/temperatura incompleta.")
        elif row.get("prob_temperature") and float(row["prob_temperature"]) != 1:
            raise ValueError(f"{key}: prob_temperature debe ser 1.")
        signatures.add((row["model_id"], row["prompt_version"], row.get("run_hash", ""), row.get("score_method", "")))
        seen[key] = {**row, "scores": scores, "probs": probs}
    if set(seen) != set(lookup):
        raise ValueError(f"Faltan salidas docentes para {sorted(set(lookup) - set(seen))}")
    if len(signatures) > 1:
        raise ValueError("No mezclar modelos/prompts/corridas docentes en el mismo archivo.")
    return seen


def normalized(text):
    text = unicodedata.normalize("NFKD", text.casefold())
    return " ".join(re.findall(r"\w+", "".join(c for c in text if not unicodedata.combining(c))))


def audit_splits(splits, *, near_threshold=0.9):
    if not 0 < near_threshold <= 1:
        raise ValueError("near_threshold debe estar en (0,1].")
    all_rows = [r for rows in splits.values() for r in rows]
    if len({r.id for r in all_rows}) != len(all_rows):
        raise ValueError("IDs repetidos entre splits.")
    exact, near = [], []
    for i, a in enumerate(all_rows):
        for b in all_rows[i+1:]:
            na, nb = normalized(a.texto), normalized(b.texto)
            if na == nb:
                exact.append((a.id, b.id))
            elif a.split != b.split and SequenceMatcher(None, na, nb).ratio() >= near_threshold:
                near.append((a.id, b.id))
    if exact or near:
        raise ValueError(f"Revisar duplicados exactos={exact}; similares entre splits={near}. "
                         "La similitud léxica no detecta todas las paráfrasis: falta auditoría humana.")
    return {name: {"count": len(rows), "gold_counts": dict(Counter(r.etiqueta_humana or "SIN_GOLD" for r in rows))}
            for name, rows in splits.items()}


def main():
    p = parser("Validar CSV, scores y fugas; no abre modelos.")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--teacher")
    p.add_argument("--fixture", action="store_true", help="Acepta tamaños reducidos; nunca sirve como congelamiento real.")
    p.add_argument("--manifest-out")
    p.add_argument("--near-threshold", type=float, default=0.9)
    args = p.parse_args()
    root = Path(args.data_dir)
    splits = {s: load_tickets(root / f"{s}.csv", s) for s in ("train", "val", "test")}
    report = audit_splits(splits, near_threshold=args.near_threshold)
    if not args.fixture:
        for s, count in (("train", 200), ("val", 40), ("test", 80)):
            if len(splits[s]) != count:
                raise ValueError(f"{s}: se esperan {count} registros según plan del equipo.")
            if s != "train" and Counter(t.etiqueta_humana for t in splits[s]) != {x: count//4 for x in LABELS}:
                raise ValueError(f"{s}: balance humano incorrecto.")
    if args.teacher:
        load_teacher(args.teacher, splits["train"])
    if args.manifest_out:
        save_json(args.manifest_out, {"status": "FIXTURE" if args.fixture else "VALIDATED_PENDING_HUMAN_REVIEW",
                  "seed": 42, "splits": report,
                  "sha256": {f"{s}.csv": sha256(root / f"{s}.csv") for s in splits},
                  "provenance_review": "PENDIENTE", "human_double_review": "PENDIENTE",
                  "semantic_paraphrase_audit": "PENDIENTE"})
    LOG.info("Contratos válidos (%s): %s", "FIXTURE" if args.fixture else "requiere revisión humana", report)


if __name__ == "__main__":
    run(main)
