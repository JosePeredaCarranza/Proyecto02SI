"""Measure primary-source availability before deciding task categories."""

from collections import Counter, defaultdict
import json

from data_utils import ROOT, load_source


def main() -> None:
    rows = load_source()
    unique = defaultdict(set)
    raw_unique = set()
    normalized_labels = defaultdict(set)
    for row in rows:
        unique[row["source_label"]].add(row["normalized_text"])
        raw_unique.add(row["source_text"])
        normalized_labels[row["normalized_text"]].add(row["source_label"])
    report = {
        "rows": len(rows),
        "source_ids_unique": len({row["source_id"] for row in rows}),
        "verbatim_unique": len(raw_unique),
        "normalized_unique": len(normalized_labels),
        "rows_by_source_category": dict(sorted(Counter(row["source_label"] for row in rows).items())),
        "normalized_unique_by_source_category": {k: len(v) for k, v in sorted(unique.items())},
        "normalizations_with_conflicting_source_labels": sum(len(v) > 1 for v in normalized_labels.values()),
        "interpretation": "Automatic source audit; no language or class labels inferred by a model.",
    }
    path = ROOT / "data/source_audit.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
