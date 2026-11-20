"""Carga de DistilBERT y utilidades comunes al entrenamiento y los smoke tests."""
from dataclasses import dataclass
import hashlib
import random
from pathlib import Path

from .common import artifact_hash, fingerprint
from .data_contracts import LABELS, LABEL_TO_ID


@dataclass
class StudentBundle:
    model: object
    tokenizer: object
    backend: str
    identity: dict

    def save(self, output):
        self.model.save_pretrained(output)
        self.tokenizer.save_pretrained(output)


def seed_everything(seed, num_threads):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(num_threads)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False


def state_hash(model):
    """Huella de pesos incluyendo claves, dtype y shape; independiente de torch.save."""
    import torch
    digest = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(f"{key}|{tensor.dtype}|{tuple(tensor.shape)}".encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def load_transformer(cfg, categories, allow_download=False):
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise ImportError("Falta transformers. Instale requirements-student.txt; el smoke CPU no lo necesita.") from exc
    kwargs = {"local_files_only": not allow_download}
    is_local = Path(cfg["model_id"]).is_dir()
    if not is_local:
        kwargs["revision"] = cfg["revision"]
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], **kwargs)
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["model_id"], num_labels=4, id2label=dict(enumerate(LABELS)),
        label2id=LABEL_TO_ID, **kwargs)
    if model.config.model_type == "distilbert" and "token_type_ids" in tokenizer.model_input_names:
        # Un tokenizador compatible con BERT puede añadir segmentos que DistilBERT no recibe.
        names = [name for name in tokenizer.model_input_names if name != "token_type_ids"]
        tokenizer.model_input_names = names
        tokenizer.init_kwargs["model_input_names"] = names  # Conservar al exportar y recargar.
    tokenizer_identity = fingerprint({"vocab": fingerprint(tokenizer.get_vocab()),
        "special": tokenizer.special_tokens_map,
        "model_input_names": tokenizer.model_input_names,
        "backend": tokenizer.backend_tokenizer.to_str() if tokenizer.is_fast else None})
    resolved = getattr(model.config, "_commit_hash", None)
    if not is_local and resolved != cfg["revision"]:
        raise ValueError("La revisión cargada no coincide con el commit solicitado.")
    return StudentBundle(model, tokenizer, "transformers", {
        "model_id": cfg["model_id"], "resolved_revision": resolved,
        "local_base_sha256": artifact_hash(cfg["model_id"]) if is_local else None,
        "tokenizer_sha256": tokenizer_identity, "categories": categories})
