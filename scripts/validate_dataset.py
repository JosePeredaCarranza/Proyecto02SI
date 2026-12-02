"""Audit genuine provenance, counts, text leakage, hashes and human-review status."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from build_dataset import FIELDS, SIZES, duplicate_reason
from data_utils import ROOT, RAW, load_csv, load_source, normalize, sha256
from download_source import EXPECTED


def validate(data: Path, require_team_review: bool = False) -> dict:
    def require(condition: bool, message: str) -> None:
        if not condition:
            raise ValueError(message)

    manifest = json.loads((data / "dataset_manifest.json").read_text(encoding="utf-8"))
    for name, info in manifest["files"].items():
        require(sha256(data / name) == info["sha256"], f"SHA-256 mismatch: {name}")
        require((data / name).stat().st_size == info["bytes"], f"Size mismatch: {name}")
    categories = json.loads((data / "categories.json").read_text(encoding="utf-8"))
    provenance_rows = load_csv(data / "provenance.csv")
    provenance = {row["id"]: row for row in provenance_rows}
    require(len(provenance) == 320 == len(provenance_rows), "Provenance ID count is not 320 unique records")
    rows = []
    counts = {}
    for split, per_class in SIZES.items():
        current = load_csv(data / f"{split}.csv")
        require(len(current) == per_class * 4, f"Wrong row count in {split}")
        require(all(list(row) == FIELDS for row in current), f"Unexpected schema in {split}")
        require(all(row["split"] == split for row in current), f"Incorrect split field in {split}")
        source_classes = Counter(provenance[row["id"]]["mapped_class"] for row in current)
        require(source_classes == Counter({code: per_class for code in categories}), f"Source sampling balance differs in {split}")
        counts[split] = {"rows": len(current), "source_classes": dict(sorted(source_classes.items()))}
        rows.extend(current)
    require(len({row["id"] for row in rows}) == 320, "Duplicate project IDs")
    require(len({row["source_id"] for row in rows}) == 320, "Duplicate source IDs")
    require(set(provenance) == {row["id"] for row in rows}, "Provenance/data ID mismatch")
    require(all(row["texto"].strip() for row in rows), "Empty text")
    require(len({normalize(row["texto"]) for row in rows}) == 320, "Duplicate normalized Spanish texts")
    require(all(row["origen"] == "real_adaptado_es" for row in rows), "Unknown origin")
    source_verified = False
    source_by_id = {}
    if all((RAW / name).exists() for name in EXPECTED):
        for name, checksum in EXPECTED.items():
            require(hashlib.md5((RAW / name).read_bytes()).hexdigest() == checksum, f"Source changed: {name}")
        source_by_id = {row["source_id"]: row for row in load_source()}
        source_verified = True
    enriched = []
    source_norms = set()
    gold_counts = defaultdict(Counter)
    groups_to_split = defaultdict(set)
    for row in rows:
        prov = provenance[row["id"]]
        require(row["id"] == f"ZEN-{row['source_id']}" == f"ZEN-{prov['source_id']}", "Source ID mismatch")
        code = prov["mapped_class"]
        require(code in categories and categories[code]["source_label"] == prov["source_category"], "Unknown class mapping")
        require(prov["source_doi"] == "10.5281/zenodo.7648117", "Unexpected DOI")
        require(hashlib.sha256(row["texto"].encode()).hexdigest() == prov["spanish_text_sha256"], f"Translation changed: {row['id']}")
        require(not any(row[k] for k in ("etiqueta_profesor", "logits_profesor", "probabilidades_profesor")), "Teacher outputs belong to the teacher-labeling stage")
        if row["split"] == "train":
            require(row["etiqueta_humana"] == "", "Training source gold leaked into training input")
        else:
            require(row["etiqueta_humana"] in categories, f"Invalid human reference: {row['id']}")
            if not manifest["team_review_complete"]:
                require(row["etiqueta_humana"] == code, f"Source human label changed without team review: {row['id']}")
            gold_counts[row["split"]][row["etiqueta_humana"]] += 1
        require(not re.search(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", row["texto"]), f"Unmasked email in {row['id']}")
        require(not re.search(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", row["texto"]), f"Unmasked IPv4 in {row['id']}")
        groups_to_split[row["grupo_duplicados"]].add(row["split"])
        source_norm = ""
        if source_verified:
            original = source_by_id[row["source_id"]]
            require(hashlib.sha256(original["source_text"].encode()).hexdigest() == prov["source_text_sha256"], "Source text checksum differs")
            require(original["source_label"] == prov["source_category"] and original["source_split"] == prov["source_split"], "Source label/split was not preserved in provenance")
            source_norm = original["normalized_text"]
            require(source_norm not in source_norms, "Duplicate source normalization")
            source_norms.add(source_norm)
        enriched.append({**row, "code": code, "es_norm": normalize(row["texto"]), "source_norm": source_norm})
    require(all(len(splits) == 1 for splits in groups_to_split.values()), "Duplicate family crosses splits")
    pairs = 0
    for i, left in enumerate(enriched):
        for right in enriched[i + 1:]:
            if not source_verified:
                # Original text comparisons require the verified download.
                left["source_norm"], right["source_norm"] = left["es_norm"], right["es_norm"]
            reason, _ = duplicate_reason(left, right)
            if reason:
                pairs += 1
                require(left["split"] == right["split"], f"Near-duplicate leakage: {left['id']} / {right['id']}")
                require(left["grupo_duplicados"] == right["grupo_duplicados"], "Unrecorded duplicate family")
    annotation_ids = {row["id"] for row in rows if row["split"] != "train"}
    by_id = {row["id"]: row for row in rows}
    completed_reviews = []
    first_review = {}
    for reviewer in (1, 2):
        annotations = load_csv(data / f"review/reviewer_{reviewer}.csv")
        require(len(annotations) == 120 and {row["id"] for row in annotations} == annotation_ids, "Review template ID mismatch")
        require(all(row["texto"] == by_id[row["id"]]["texto"] and row["split"] == by_id[row["id"]]["split"] for row in annotations), "Review refers to different texts or splits")
        completed_reviews.append(sum(row["etiqueta"] in categories and bool(row["revisor"].strip()) and bool(row["fecha"].strip()) for row in annotations))
        if reviewer == 1:
            first_review = {row["id"]: row["etiqueta"] for row in annotations}

    decisions = load_csv(data / "review/adjudication.csv")
    require(len(decisions) == len(annotation_ids) and {row["id"] for row in decisions} == annotation_ids, "Adjudication ID mismatch")
    adjudication = {split: dict.fromkeys(("decisions", "match_evaluation_reference", "first_review_agrees",
                                         "first_review_disagrees", "first_review_blank"), 0)
                    for split in ("val", "test")}
    for row in decisions:
        label = row["etiqueta_final"]
        if not label:
            continue
        ticket_id = row["id"]
        require(label in categories and row["responsable"].strip() and row["motivo"].strip(), f"Incomplete final decision: {ticket_id}")
        require(bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", row["fecha"])), f"Invalid decision date: {ticket_id}")
        date.fromisoformat(row["fecha"])
        ticket = by_id[ticket_id]
        counts_for_split = adjudication[ticket["split"]]
        counts_for_split["decisions"] += 1
        counts_for_split["match_evaluation_reference"] += label == ticket["etiqueta_humana"]
        first_label = first_review[ticket_id]
        if not first_label:
            counts_for_split["first_review_blank"] += 1
        elif first_label == label:
            counts_for_split["first_review_agrees"] += 1
        else:
            counts_for_split["first_review_disagrees"] += 1

    if require_team_review:
        require(manifest["team_review_complete"], "Team review pending: complete the two independent annotation files and adjudication; do not invent reviewers")
        require(completed_reviews == [120, 120], "Incomplete independent team reviews")
        require(manifest["status"] == "frozen_after_team_review", "Final freeze missing")
        require(sum(item["match_evaluation_reference"] for item in adjudication.values()) == len(annotation_ids), "Final decisions must match the applied evaluation labels")
    report = {
        "automatic_checks": "PASS", "source_files_checked_against_publisher": source_verified,
        "counts": counts, "source_ids_unique": 320, "normalized_spanish_texts_unique": 320,
        "duplicate_ids": 0, "normalized_text_duplicates": 0, "cross_split_duplicate_families": 0,
        "near_duplicate_pairs_checked": pairs, "gold_labels_by_split": {k: dict(sorted(v.items())) for k, v in gold_counts.items()},
        "known_email_or_ipv4_patterns": 0,
        "adjudication": adjudication,
        "team_reviews_completed": completed_reviews, "team_review_complete": manifest["team_review_complete"],
        "status": manifest["status"],
        "limits": "Heuristic leakage and PII checks are not proof of semantic uniqueness, complete anonymization or translation accuracy.",
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--require-team-review", action="store_true")
    args = parser.parse_args()
    report = validate(args.data, args.require_team_review)
    (args.data / "quality_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
