"""Download the pinned primary source and verify publisher checksums (stdlib only)."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import URLError

ROOT = Path(__file__).resolve().parents[1]
RECORD_ID = "7648117"
API_URL = f"https://zenodo.org/api/records/{RECORD_ID}"
EXPECTED = {
    "X_train.csv": "0a79f0c2f95fcdb407f24b2c0ad7f7d1",
    "X_test.csv": "02328c4e09a78a41acb22ce17e6e0312",
    "y_train.csv": "90876921486a26a67bc1976da87305d9",
    "y_test.csv": "2f054c0e3d8cbbbd76adf30d13a7710a",
}


def get(url: str) -> bytes:
    request = Request(url, headers={"User-Agent": "PE2-UNMSM-data-audit/1.0"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=45) as response:
                return response.read()
        except (http.client.IncompleteRead, URLError, TimeoutError):
            if attempt == 2:
                raise
    raise RuntimeError("Download failed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data/raw/zenodo_7648117")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    metadata_bytes = get(API_URL)
    record = json.loads(metadata_bytes)
    if record["metadata"]["doi"] != f"10.5281/zenodo.{RECORD_ID}":
        raise ValueError("Unexpected source DOI")
    if record["metadata"]["license"]["id"] != "cc-by-4.0":
        raise ValueError("Unexpected source license")
    files = {item["key"]: item for item in record["files"]}
    receipt = {
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "api_url": API_URL,
        "record_id": RECORD_ID,
        "doi": record["metadata"]["doi"],
        "license": record["metadata"]["license"]["id"],
        "files": [],
    }
    for name, md5 in EXPECTED.items():
        item = files[name]
        if item["checksum"] != f"md5:{md5}":
            raise ValueError(f"Publisher checksum changed: {name}")
        target = args.output / name
        content = target.read_bytes() if target.exists() else get(item["links"]["self"])
        if hashlib.md5(content).hexdigest() != md5:
            raise ValueError(f"Checksum mismatch: {name}")
        if len(content) != item["size"]:
            raise ValueError(f"File size mismatch: {name}")
        if not target.exists():
            target.write_bytes(content)
        receipt["files"].append({
            "name": name,
            "url": item["links"]["self"],
            "bytes": len(content),
            "md5": md5,
            "sha256": hashlib.sha256(content).hexdigest(),
        })
        print(f"Verified {name}: {len(content)} bytes")
    (args.output / "record_metadata.json").write_bytes(metadata_bytes)
    receipt_path = args.output.parent.parent / "source_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"Receipt: {receipt_path}")


if __name__ == "__main__":
    main()
