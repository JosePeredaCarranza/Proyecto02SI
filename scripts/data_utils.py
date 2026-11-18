"""Shared, dependency-free data loading and duplicate normalization."""

from __future__ import annotations

import csv
import hashlib
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/zenodo_7648117"
NOTICE = re.compile(
    r"^\s*(?:\[(?:TICKET ID|PASSWORD)\]\s*-\s*)?"
    r"(?:A Support Ticket was forwarded to (?:your role|you)|"
    r"New Support Ticket received|This Support Ticket was reopened|"
    r"New information received on closed ticket)\s*-\s*",
    re.IGNORECASE,
)


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def clean_notice(text: str) -> str:
    """Remove notification boilerplate, never rewrite the incident itself."""
    text = unicodedata.normalize("NFKC", text).strip()
    while NOTICE.match(text):
        text = NOTICE.sub("", text, count=1).strip()
    return re.sub(r"\s+", " ", text).strip(" -")


def normalize(text: str) -> str:
    text = clean_notice(text).casefold()
    text = re.sub(r"\[[^\]]+\]", " placeholder ", text)
    text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    text = re.sub(r"\b\d+\b", " number ", text)
    return re.sub(r"[^\w]+", " ", text).strip()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_source() -> list[dict[str, str]]:
    result = []
    seen_ids = set()
    for split in ("train", "test"):
        texts = load_csv(RAW / f"X_{split}.csv")
        labels = load_csv(RAW / f"y_{split}.csv")
        xids = [row["id"] for row in texts]
        yids = [row["id"] for row in labels]
        if len(set(xids)) != len(xids) or len(set(yids)) != len(yids):
            raise ValueError(f"Duplicate source ID in {split}")
        if set(xids) != set(yids):
            raise ValueError(f"X/y ID mismatch in {split}")
        mapping = {row["id"]: row["category_truth"] for row in labels}
        for row in texts:
            if row["id"] in seen_ids:
                raise ValueError(f"Source ID overlaps train/test: {row['id']}")
            seen_ids.add(row["id"])
            result.append({
                "source_id": row["id"],
                "source_split": split,
                "source_label": mapping[row["id"]],
                "source_text": row["text"],
                "clean_text": clean_notice(row["text"]),
                "normalized_text": normalize(row["text"]),
            })
    return result
