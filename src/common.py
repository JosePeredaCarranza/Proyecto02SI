"""Utilidades compartidas. No cargan modelos ni consultan la red al importar."""
import argparse
import hashlib
import importlib.metadata
import json
import logging
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

LOG = logging.getLogger("pe2")


def parser(description):
    return argparse.ArgumentParser(description=description)


def run(main):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        main()
    except (ValueError, OSError, ImportError, RuntimeError) as exc:
        LOG.error("%s", exc)
        raise SystemExit(2) from None


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, value, *, overwrite=False):
    # Un error de serialización no debe truncar un registro existente.
    payload = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w" if overwrite else "x", encoding="utf-8") as stream:
        stream.write(payload)


def config(path):
    import yaml
    result = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError("La configuración debe ser un objeto YAML.")
    return result


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def artifact_hash(path):
    path = Path(path)
    if path.is_file():
        return sha256(path)
    files = sorted(p for p in path.rglob("*") if p.is_file())
    if not files:
        raise ValueError(f"Artefacto vacío o ausente: {path}")
    return fingerprint({p.relative_to(path).as_posix(): sha256(p) for p in files})


def environment():
    packages = {}
    for name in ("torch", "numpy", "scikit-learn", "transformers", "gradio", "PyYAML"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"utc": datetime.now(timezone.utc).isoformat(), "python": sys.version,
            "platform": platform.platform(), "packages": packages}


def exclusive_directory(path):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise ValueError(f"La salida ya contiene archivos; use una ruta nueva: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def require_closure(rows, closure, *, artifact=None, dataset=None):
    """Barrera operativa de test; no reemplaza permisos de acceso al gold humano."""
    if not any(row.split == "test" for row in rows):
        return
    if not closure:
        raise ValueError("Test reservado: primero cierre modelos/config con python -m src.freeze.")
    record = read_json(closure)
    if record.get("status") != "closed":
        raise ValueError("El cierre no está en estado closed.")
    for path, digest in record["artifacts"].items():
        if artifact_hash(path) != digest:
            raise ValueError(f"Artefacto modificado después del cierre: {path}")
    if artifact and str(Path(artifact).resolve()) not in record["artifacts"]:
        raise ValueError("El modelo/config utilizado no pertenece al cierre.")
    if dataset and record.get("test_sha256") != sha256(dataset):
        raise ValueError("El test no coincide con el test congelado en el cierre.")
