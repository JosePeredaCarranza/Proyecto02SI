"""Build the project's real-ticket dataset and provenance records."""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from difflib import SequenceMatcher

from data_utils import ROOT, RAW, load_source, normalize, sha256, write_csv
from download_source import EXPECTED

SEED = 20261118
SIZES = {"train": 50, "val": 10, "test": 20}  # per class, a team design decision
FIELDS = ["id", "texto", "split", "etiqueta_humana", "etiqueta_profesor",
          "logits_profesor", "probabilidades_profesor", "origen", "source_id",
          "grupo_duplicados", "estado_revision"]
DOI = "10.5281/zenodo.7648117"


def semantic_family(row: dict) -> str:
    """Conservative explicit families, additional to lexical similarity."""
    text = normalize(row["texto"])
    if len(text) > 90:
        return ""
    code = row["code"]
    if code == "A" and re.search(r"bloquead|bloqueo|desbloquear", text):
        return "A_bloqueo_cuenta_breve"
    if code == "A" and re.search(r"eliminar usuario", text):
        return "A_eliminar_usuario_breve"
    if code == "C" and "skype" in text:
        if re.search(r"iniciar sesion|inicia sesion|ingreso skipe", text):
            return "C_skype_inicio_sesion_breve"
        if re.search(r"no funciona|mal funcionamiento|no se conecta|sin conexion", text):
            return "C_skype_fallo_generico_breve"
    if code == "B" and "acceso a" in text and re.search(r"carpeta|directorio", text):
        if not re.search(r"\bj\b|\br\b|\bz\b|\bn\b|tesoreria|marketing|comex|publica", text):
            return "B_acceso_carpeta_generico_breve"
    return ""


def duplicate_reason(left: dict, right: dict) -> tuple[str, float]:
    family = semantic_family(left)
    if family and family == semantic_family(right):
        return family, 1.0
    for field in ("source_norm", "es_norm"):
        a, b = left[field], right[field]
        if min(len(a), len(b)) / max(len(a), len(b), 1) < 0.85:
            continue
        similarity = SequenceMatcher(None, a, b, autojunk=False).ratio()
        if similarity >= 0.88:
            return f"sequence_{field}_0.88", similarity
    return "", 0.0


def group_rows(rows: list[dict]) -> tuple[list[list[dict]], list[dict]]:
    parents = list(range(len(rows)))

    def find(i: int) -> int:
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    edges = []
    for i, left in enumerate(rows):
        for j in range(i + 1, len(rows)):
            reason, score = duplicate_reason(left, rows[j])
            if reason:
                parents[find(j)] = find(i)
                edges.append({"id_1": left["id"], "id_2": rows[j]["id"], "rule": reason,
                              "score": f"{score:.6f}"})
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[find(i)].append(row)
    for group in groups.values():
        key = "|".join(sorted(row["id"] for row in group))
        group_id = "G-" + hashlib.sha256(key.encode()).hexdigest()[:12]
        for row in group:
            row["group"] = group_id
    return list(groups.values()), edges


def assign_splits(groups: list[list[dict]]) -> dict[str, str]:
    for attempt in range(1000):
        rng = random.Random(SEED + attempt)
        shuffled = list(groups)
        rng.shuffle(shuffled)
        shuffled.sort(key=len, reverse=True)
        remaining = {split: {code: size for code in "ABCD"} for split, size in SIZES.items()}
        assignments = {}
        for group in shuffled:
            counts = Counter(row["code"] for row in group)
            possible = [s for s in SIZES if all(remaining[s][c] >= n for c, n in counts.items())]
            if not possible:
                break
            weights = [sum(remaining[s][c] for c in counts) for s in possible]
            split = rng.choices(possible, weights=weights, k=1)[0]
            for code, count in counts.items():
                remaining[split][code] -= count
            for row in group:
                assignments[row["id"]] = split
        if len(assignments) == 320 and not any(v for values in remaining.values() for v in values.values()):
            return assignments
    raise ValueError("Could not meet split quotas without splitting duplicate families")


def main() -> None:
    for name, md5 in EXPECTED.items():
        if hashlib.md5((RAW / name).read_bytes()).hexdigest() != md5:
            raise ValueError(f"Unverified source: {name}")
    data = ROOT / "data"
    existing_manifest = data / "dataset_manifest.json"
    if existing_manifest.exists():
        previous = json.loads(existing_manifest.read_text(encoding="utf-8"))
        if previous.get("team_review_complete"):
            raise ValueError("Dataset already reviewed and frozen; create a new version instead of overwriting it")
    categories = json.loads((data / "categories.json").read_text(encoding="utf-8"))
    translations = json.loads((data / "translations_es.json").read_text(encoding="utf-8"))
    exclusions = json.loads((data / "curation_exclusions.json").read_text(encoding="utf-8"))
    source = load_source()
    source_by_id = {row["source_id"]: row for row in source}
    if set(translations) - set(source_by_id):
        raise ValueError("Translation refers to an unknown source ID")
    labels_by_norm = defaultdict(set)
    for row in source:
        labels_by_norm[row["normalized_text"]].add(row["source_label"])
    selected, decisions = [], []
    used_source, used_es = set(), set()
    for code, category in categories.items():
        accepted = []
        pool = [row for row in source if row["source_label"] == category["source_label"]]
        pool.sort(key=lambda row: (len(row["clean_text"]), int(row["source_id"])))
        for row in pool:
            sid = row["source_id"]
            text_es = translations.get(sid, "").strip()
            source_norm, es_norm = row["normalized_text"], normalize(text_es)
            reason = ""
            if sid in exclusions:
                reason = "curation: " + exclusions[sid]
            elif not 16 <= len(row["clean_text"]) <= 500:
                reason = "source_length_outside_16_500"
            elif "\ufffd" in row["clean_text"]:
                reason = "damaged_encoding"
            elif len(labels_by_norm[source_norm]) > 1:
                reason = "source_label_conflict"
            elif not text_es:
                reason = "not_in_translated_candidate_bank"
            elif source_norm in used_source:
                reason = "duplicate_source_normalization"
            elif es_norm in used_es:
                reason = "duplicate_spanish_normalization"
            elif len(accepted) >= 80:
                reason = "beyond_class_quota"
            if not reason:
                accepted.append({**row, "id": f"ZEN-{sid}", "code": code, "texto": text_es,
                                 "source_norm": source_norm, "es_norm": es_norm})
                used_source.add(source_norm)
                used_es.add(es_norm)
                reason = "selected"
            decisions.append({"source_id": sid, "source_category": category["source_label"], "decision": reason})
        if len(accepted) != 80:
            raise ValueError(f"{code}: {len(accepted)}/80 genuine unique translated records; add verified candidates")
        selected.extend(accepted)
    groups, edges = group_rows(selected)
    assignments = assign_splits(groups)
    exported, provenance = [], []
    for row in sorted(selected, key=lambda row: int(row["source_id"])):
        sid = row["source_id"]
        split = assignments[row["id"]]
        exported.append({"id": row["id"], "texto": row["texto"], "split": split,
                         "etiqueta_humana": row["code"] if split != "train" else "",
                         "etiqueta_profesor": "", "logits_profesor": "", "probabilidades_profesor": "",
                         "origen": "real_adaptado_es", "source_id": sid, "grupo_duplicados": row["group"],
                         "estado_revision": "pendiente_revision_equipo"})
        provenance.append({"id": row["id"], "source_id": sid, "source_doi": DOI,
                           "source_record_url": "https://zenodo.org/records/7648117",
                           "source_file_x": f"X_{row['source_split']}.csv",
                           "source_file_y": f"y_{row['source_split']}.csv",
                           "source_split": row["source_split"], "source_category": row["source_label"],
                           "mapped_class": row["code"],
                           "source_text_sha256": hashlib.sha256(row["source_text"].encode()).hexdigest(),
                           "spanish_text_sha256": hashlib.sha256(row["texto"].encode()).hexdigest(),
                           "transformation": "notification_cleanup; AI_translation_or_normalization; residual_identifier_masking",
                           "human_label_origin": "source: three IT support professionals (2020)",
                           "team_translation_review": "pending"})
    for split in SIZES:
        write_csv(data / f"{split}.csv", [r for r in exported if r["split"] == split], FIELDS)
    write_csv(data / "provenance.csv", provenance, list(provenance[0]))
    write_csv(data / "selection_decisions.csv", decisions, ["source_id", "source_category", "decision"])
    write_csv(data / "near_duplicate_edges.csv", edges, ["id_1", "id_2", "rule", "score"])
    review_fields = ["id", "split", "texto", "etiqueta", "revisor", "fecha", "observaciones"]
    review = [{"id": row["id"], "split": row["split"], "texto": row["texto"], "etiqueta": "",
               "revisor": "", "fecha": "", "observaciones": ""} for row in exported if row["split"] != "train"]
    for reviewer in (1, 2):
        target = data / f"review/reviewer_{reviewer}.csv"
        if not target.exists():
            write_csv(target, review, review_fields)
    adjudication = [{"id": row["id"], "etiqueta_final": "", "responsable": "", "fecha": "", "motivo": ""} for row in review]
    adjudication_path = data / "review/adjudication.csv"
    if not adjudication_path.exists():
        write_csv(adjudication_path, adjudication, list(adjudication[0]))
    policy = {"candidate_bank": "translations_es.json; source IDs only; no generated incidents",
              "selection": "shortest eligible verified source texts, numeric source ID as tie breaker, 80/class",
              "source_length_chars": [16, 500], "source_human_labels_used_for_sampling": True,
              "source_original_splits_preserved": False,
              "project_split": "grouped resampling of this source; not the publisher's benchmark",
              "similarity_threshold": 0.88, "similarity_length_ratio_min": 0.85,
              "extra_semantic_families": "semantic_family() in scripts/build_dataset.py",
              "seed": SEED, "not_population_representative": True}
    (data / "selection_policy.json").write_text(json.dumps(policy, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    tracked = ["train.csv", "val.csv", "test.csv", "provenance.csv", "categories.json", "translations_es.json",
               "curation_exclusions.json", "selection_policy.json", "selection_decisions.csv", "near_duplicate_edges.csv",
               "source_receipt.json", "source_audit.json"]
    manifest = {
        "dataset_version": "1.0.0-prepared", "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
        "responsible": "Equipo", "status": "prepared_for_team_review",
        "input_texts_and_splits_frozen": True, "team_review_complete": False,
        "source_doi": DOI, "source_license": "CC-BY-4.0", "source_total_rows": len(source),
        "seed": SEED, "counts": {split: dict(sorted(Counter(r['code'] for r in selected if assignments[r['id']] == split).items())) for split in SIZES},
        "unique_source_ids": len(selected), "duplicate_groups": len(groups),
        "largest_duplicate_group": max(map(len, groups)), "near_duplicate_edges": len(edges),
        "human_labels": "original human source labels transferred to Spanish; team confirmation pending",
        "teacher_outputs": "not generated; pending teacher-labeling stage",
        "files": {name: {"sha256": sha256(data / name), "bytes": (data / name).stat().st_size} for name in tracked},
    }
    (data / "dataset_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: manifest[k] for k in ("status", "counts", "duplicate_groups", "largest_duplicate_group", "near_duplicate_edges")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
