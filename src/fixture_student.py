"""Modelo diminuto EXCLUSIVO del smoke técnico; no es DistilBERT ni resultado KD."""
import hashlib
from pathlib import Path
import re
from types import SimpleNamespace

import torch
from torch import nn

from .common import fingerprint, read_json, save_json
from .student import StudentBundle


class FixtureTokenizer:
    """Hash estable de palabras para probar padding, truncamiento y carga local."""
    descriptor = {"kind": "tiny-fixture", "vocab_size": 257, "hash": "sha256-token-mod256-plus1-v1"}

    def __call__(self, texts, *, padding, truncation, max_length, return_tensors):
        if not padding or not truncation or return_tensors != "pt":
            raise ValueError("El tokenizer fixture espera padding/truncation y tensores pt.")
        rows = []
        for text in texts:
            tokens = re.findall(r"\w+", text.casefold())[:max_length]
            rows.append([int(hashlib.sha256(t.encode()).hexdigest()[:8], 16) % 256 + 1 for t in tokens] or [1])
        width = max(map(len, rows))
        return {"input_ids": torch.tensor([r + [0] * (width-len(r)) for r in rows]),
                "attention_mask": torch.tensor([[1] * len(r) + [0] * (width-len(r)) for r in rows])}

    def save_pretrained(self, output):
        save_json(Path(output) / "fixture_tokenizer.json", self.descriptor, overwrite=True)


class FixtureModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(257, 16, padding_idx=0)
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(16, 4)

    def forward(self, input_ids, attention_mask):
        embeddings = self.embedding(input_ids)
        mask = attention_mask.unsqueeze(-1)
        pooled = (embeddings * mask).sum(1) / mask.sum(1).clamp_min(1)
        return SimpleNamespace(logits=self.classifier(self.dropout(pooled)))

    def save_pretrained(self, output):
        save_json(Path(output) / "fixture_model.json", {"kind": "tiny-fixture", "hidden_size": 16,
                  "num_labels": 4, "warning": "FICTICIO: smoke técnico, no modelo del experimento"}, overwrite=True)
        torch.save(self.state_dict(), Path(output) / "fixture_model.pt")


def load_fixture_bundle(cfg, categories, allow_download=False):
    if cfg["model_id"] != "fixture/tiny-student" or allow_download:
        raise ValueError("El smoke requiere model_id fixture/tiny-student y no admite descargas.")
    return StudentBundle(FixtureModel(), FixtureTokenizer(), "tiny-fixture", {
        "model_id": cfg["model_id"], "resolved_revision": "fixture-v1",
        "tokenizer_sha256": fingerprint(FixtureTokenizer.descriptor), "categories": categories})


def load_fixture_checkpoint(path):
    path = Path(path)
    if read_json(path / "fixture_model.json").get("kind") != "tiny-fixture":
        raise ValueError("El checkpoint no es un fixture diminuto.")
    if read_json(path / "fixture_tokenizer.json") != FixtureTokenizer.descriptor:
        raise ValueError("Tokenizer fixture desconocido.")
    model = FixtureModel()
    model.load_state_dict(torch.load(path / "fixture_model.pt", map_location="cpu", weights_only=True))
    model.eval()
    return model, FixtureTokenizer()
