"""Freeze labels after two completed human reviews; never fill in a reviewer name."""

from __future__ import annotations

from datetime import date, datetime, timezone
import json

from data_utils import ROOT, load_csv, sha256, write_csv
from validate_dataset import validate


def main() -> None:
    data = ROOT / "data"
    validate(data)
    manifest_path = data / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["team_review_complete"]:
        raise ValueError("Already frozen after team review")
    reviews = [{r["id"]: r for r in load_csv(data / f"review/reviewer_{i}.csv")} for i in (1, 2)]
    decisions_list = load_csv(data / "review/adjudication.csv")
    decisions = {r["id"]: r for r in decisions_list}
    if len(decisions_list) != 120 or len(decisions) != 120 or set(decisions) != set(reviews[0]):
        raise ValueError("Need one final decision for every validation/test ID")
    for key, decision in decisions.items():
        left, right = reviews[0][key], reviews[1][key]
        for review in (left, right):
            if review["etiqueta"] not in "ABCD" or len(review["etiqueta"]) != 1 or not review["revisor"].strip():
                raise ValueError(f"Missing human annotation: {key}")
            date.fromisoformat(review["fecha"])
        if left["revisor"].strip().casefold() == right["revisor"].strip().casefold():
            raise ValueError(f"Independent reviewers required: {key}")
        if decision["etiqueta_final"] not in ("A", "B", "C", "D") or not decision["responsable"].strip() or not decision["motivo"].strip():
            raise ValueError(f"Final decision and explanation required: {key}")
        date.fromisoformat(decision["fecha"])
    # All checks above must succeed before touching any labels.
    for split in ("val", "test"):
        path = data / f"{split}.csv"
        rows = load_csv(path)
        for row in rows:
            row["etiqueta_humana"] = decisions[row["id"]]["etiqueta_final"]
            row["estado_revision"] = "doble_revision_equipo_completa"
        write_csv(path, rows, list(rows[0]))
    provenance_path = data / "provenance.csv"
    provenance = load_csv(provenance_path)
    for row in provenance:
        if row["id"] in decisions:
            row["team_translation_review"] = "completed"
    write_csv(provenance_path, provenance, list(provenance[0]))
    for relative in ("val.csv", "test.csv", "provenance.csv", "review/reviewer_1.csv", "review/reviewer_2.csv", "review/adjudication.csv"):
        path = data / relative
        manifest["files"][relative] = {"sha256": sha256(path), "bytes": path.stat().st_size}
    manifest.update({"dataset_version": "1.0.0", "team_review_complete": True,
                     "status": "frozen_after_team_review", "review_completed_at_utc": datetime.now(timezone.utc).isoformat(),
                     "human_labels": "team double review and adjudication; historical source labels preserved in provenance.csv"})
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    report = validate(data, require_team_review=True)
    (data / "quality_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
