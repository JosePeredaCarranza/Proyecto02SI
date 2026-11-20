"""Benchmark técnico de latencia, throughput, tamaño en disco y RAM.
Mide E0 (TF-IDF + LR), E2 (DistilBERT duro) y E3 (DistilBERT KD) localmente con batch_size=1, e integra la referencia
documentada de E1 (Profesor Qwen 3B) desde las trazas congeladas.
"""

from __future__ import annotations

import argparse
import csv
import gc
import os
import platform
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .common import LOG, environment, read_json, run, save_json
from .data_contracts import load_tickets
from .evaluate import resolve_checkpoint, write_csv_file

ROOT = Path(__file__).resolve().parents[1]
QWEN_GGUF_BYTES = 2_438_740_384  # Documentado en docs/profesor.md (Q5_K_M)
QWEN_PEAK_RSS_MB = 2.25 * 1024   # 2,25 GiB documentados en docs/profesor.md


def dir_size_mb(path: Path) -> float:
    if path.is_file():
        return path.stat().st_size / (1024 * 1024)
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return total / (1024 * 1024)


def weights_size_mb(path: Path) -> float:
    if path.is_file():
        return path.stat().st_size / (1024 * 1024)
    safetensors = path / "model.safetensors"
    if safetensors.is_file():
        return safetensors.stat().st_size / (1024 * 1024)
    return dir_size_mb(path)


def current_rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def latency_stats(latencies_ms: list[float]) -> dict:
    arr = np.array(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "measured_inferences": int(len(arr)),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "mean_ms": round(mean_ms, 3),
        "throughput_tps": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
    }


def benchmark_tfidf(model_path: Path, texts: list[str], warmup: int, repeats: int) -> dict:
    if not model_path.is_file():
        raise ValueError(f"No se encontró el baseline TF-IDF en {model_path}. Ejecuta src.evaluate primero.")
    gc.collect()
    rss_before = current_rss_mb()
    pipeline = joblib.load(model_path)
    rss_after = current_rss_mb()

    for text in texts[:warmup]:
        pipeline.predict_proba([text])

    latencies = []
    for _ in range(repeats):
        for text in texts:
            t0 = perf_counter()
            pipeline.predict_proba([text])
            latencies.append((perf_counter() - t0) * 1000.0)

    stats = latency_stats(latencies)
    del pipeline
    gc.collect()

    return {
        "experimento": "E0",
        "modelo": "TF-IDF + LR",
        "origen_medicion": "local_live",
        "dispositivo": "cpu",
        "precision": "float64",
        "batch_size": 1,
        "parametros": "",
        "peso_disco_mb": round(dir_size_mb(model_path), 3),
        "peso_pesos_mb": round(weights_size_mb(model_path), 3),
        "ram_modelo_mb": round(max(0.0, rss_after - rss_before), 2),
        "ram_proceso_mb": round(rss_after, 2),
        **stats,
        "nota_comparacion": "Medido localmente en CPU (vectorización TF-IDF + inferencia sklearn).",
    }


def benchmark_student(
    exp_id: str,
    label_name: str,
    checkpoint_dir: Path,
    texts: list[str],
    *,
    max_length: int,
    warmup: int,
    repeats: int,
    num_threads: int,
) -> dict:
    torch.set_num_threads(num_threads)
    gc.collect()
    rss_before = current_rss_mb()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir, local_files_only=True)
    model.eval()
    rss_after = current_rss_mb()

    num_params = sum(p.numel() for p in model.parameters())
    param_mem_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 * 1024)
    dtype_str = str(next(model.parameters()).dtype).replace("torch.", "")

    token_lengths = [
        len(tokenizer(t, truncation=True, max_length=max_length)["input_ids"]) for t in texts
    ]

    with torch.inference_mode():
        for text in texts[:warmup]:
            enc = tokenizer([text], padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            enc.pop("token_type_ids", None)
            _ = torch.softmax(model(**enc).logits, dim=-1)

        latencies = []
        for _ in range(repeats):
            for text in texts:
                t0 = perf_counter()
                enc = tokenizer([text], padding=True, truncation=True, max_length=max_length, return_tensors="pt")
                enc.pop("token_type_ids", None)
                _ = torch.softmax(model(**enc).logits, dim=-1)
                latencies.append((perf_counter() - t0) * 1000.0)

    stats = latency_stats(latencies)
    del model, tokenizer
    gc.collect()

    return {
        "experimento": exp_id,
        "modelo": label_name,
        "origen_medicion": "local_live",
        "dispositivo": "cpu",
        "precision": dtype_str,
        "batch_size": 1,
        "parametros": int(num_params),
        "peso_disco_mb": round(dir_size_mb(checkpoint_dir), 2),
        "peso_pesos_mb": round(weights_size_mb(checkpoint_dir), 2),
        "ram_modelo_mb": round(param_mem_mb, 2),
        "ram_proceso_mb": round(rss_after, 2),
        "avg_tokens": round(float(np.mean(token_lengths)), 2),
        **stats,
        "nota_comparacion": f"Medido localmente en CPU ({num_threads} hilos, batch=1, tokenización + forward + softmax).",
    }


def benchmark_teacher_from_trace(teacher_dir: Path, split: str) -> dict | None:
    trace_path = teacher_dir / "inference_trace.csv"
    manifest_path = teacher_dir / "inference_manifest.json"
    if not trace_path.is_file() or not manifest_path.is_file():
        return None
    manifest = read_json(manifest_path)
    with trace_path.open(encoding="utf-8-sig", newline="") as stream:
        all_rows = list(csv.DictReader(stream))
    rows = [r for r in all_rows if r["split"] == split]
    scope_note = f"split={split}"
    if not rows:
        rows = all_rows
        scope_note = "train+val congelado (240 tickets)"
    latencies = [float(r["elapsed_ms"]) for r in rows]
    avg_tokens = float(np.mean([int(r["prompt_tokens"]) for r in rows]))
    stats = latency_stats(latencies)
    cpu_desc = manifest.get("environment", {}).get("processor", "CPU Renzo")
    return {
        "experimento": "E1",
        "modelo": "Profesor Qwen 3B",
        "origen_medicion": f"traza_congelada_renzo ({scope_note})",
        "dispositivo": "cpu (llama.cpp 6 hilos)",
        "precision": manifest.get("quantization", "Q5_K_M"),
        "batch_size": 1,
        "parametros": 3_090_000_000,
        "peso_disco_mb": round(QWEN_GGUF_BYTES / (1024 * 1024), 2),
        "peso_pesos_mb": round(QWEN_GGUF_BYTES / (1024 * 1024), 2),
        "ram_modelo_mb": round(QWEN_PEAK_RSS_MB, 2),
        "ram_proceso_mb": round(QWEN_PEAK_RSS_MB, 2),
        "avg_tokens": round(avg_tokens, 2),
        **stats,
        "nota_comparacion": f"Traza registrada en corrida de Renzo ({cpu_desc}); incluye caché KV de prefijo.",
    }


def save_efficiency_chart(rows: list[dict], out_path: Path) -> None:
    names = [r["modelo"] for r in rows]
    p50s = [r["p50_ms"] for r in rows]
    sizes = [r["peso_pesos_mb"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4))
    colors = ["#64748b", "#f59e0b", "#2563eb", "#10b981"][: len(rows)]

    bars1 = ax1.bar(names, p50s, color=colors)
    ax1.set_title("Latencia mediana p50 (ms/ticket, menor es mejor)")
    ax1.set_ylabel("Milisegundos (escala log)")
    ax1.set_yscale("log")
    ax1.tick_params(axis="x", rotation=15)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars1, p50s):
        ax1.annotate(f"{val:.1f} ms", xy=(bar.get_x() + bar.get_width() / 2, val),
                     xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=9)

    bars2 = ax2.bar(names, sizes, color=colors)
    ax2.set_title("Tamaño de pesos en disco (MB, menor es mejor)")
    ax2.set_ylabel("Megabytes (MB)")
    ax2.tick_params(axis="x", rotation=15)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars2, sizes):
        ax2.annotate(f"{val:.1f} MB", xy=(bar.get_x() + bar.get_width() / 2, val),
                     xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def merge_main_table(eval_metrics_csv: Path, bench_rows: list[dict], out_csv: Path) -> list[dict] | None:
    if not eval_metrics_csv.is_file():
        return None
    with eval_metrics_csv.open(encoding="utf-8-sig", newline="") as stream:
        eval_by_id = {row["experimento"]: row for row in csv.DictReader(stream)}
    bench_by_id = {row["experimento"]: row for row in bench_rows}

    merged = []
    for exp_id in ("E1", "E0", "E2", "E3"):
        ev = eval_by_id.get(exp_id, {})
        bm = bench_by_id.get(exp_id, {})
        merged.append({
            "experimento": exp_id,
            "modelo": bm.get("modelo") or ev.get("modelo", ""),
            "split": ev.get("split", ""),
            "accuracy": ev.get("accuracy", ""),
            "f1_macro": ev.get("f1_macro", ""),
            "p50_ms": bm.get("p50_ms", ""),
            "p95_ms": bm.get("p95_ms", ""),
            "throughput_tps": bm.get("throughput_tps", ""),
            "tamano_pesos_mb": bm.get("peso_pesos_mb", ""),
            "ram_modelo_mb": bm.get("ram_modelo_mb", ""),
            "origen_benchmark": bm.get("origen_medicion", ""),
        })
    write_csv_file(out_csv, merged, list(merged[0].keys()))
    return merged


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--allow-test", action="store_true")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data")
    p.add_argument("--teacher-dir", type=Path, default=ROOT / "results/teacher")
    p.add_argument("--baseline", type=Path, default=ROOT / "models/tfidf_baseline.joblib")
    p.add_argument("--hard", type=Path)
    p.add_argument("--kd", type=Path)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--num-threads", type=int, default=4)
    p.add_argument("--output-dir", type=Path)
    args = p.parse_args()

    if args.split == "test" and not args.allow_test:
        raise ValueError("Benchmark en test bloqueado por seguridad. Usa --split val o añade --allow-test.")

    out_dir = args.output_dir or (ROOT / "results" / f"benchmark_{args.split}")
    hard_dir = resolve_checkpoint(args.hard, "student_hard")
    kd_dir = resolve_checkpoint(args.kd, "student_kd")

    tickets = load_tickets(args.data_dir / f"{args.split}.csv", args.split)
    texts = [t.texto for t in tickets]
    avg_chars = round(float(np.mean([len(t) for t in texts])), 2)
    avg_words = round(float(np.mean([len(t.split()) for t in texts])), 2)

    LOG.info("Iniciando benchmark en split=%s (%d tickets, warmup=%d, repeats=%d, batch=1)",
             args.split, len(texts), args.warmup, args.repeats)

    rows = []
    rows.append(benchmark_tfidf(args.baseline, texts, args.warmup, args.repeats))
    e1 = benchmark_teacher_from_trace(args.teacher_dir, args.split)
    if e1 is not None:
        rows.append(e1)
    rows.append(benchmark_student(
        "E2", "Estudiante A - duro", hard_dir, texts,
        max_length=args.max_length, warmup=args.warmup, repeats=args.repeats, num_threads=args.num_threads,
    ))
    rows.append(benchmark_student(
        "E3", "Estudiante B - KD", kd_dir, texts,
        max_length=args.max_length, warmup=args.warmup, repeats=args.repeats, num_threads=args.num_threads,
    ))

    for r in rows:
        LOG.info("%s %-20s | p50: %7.2f ms | p95: %7.2f ms | %6.1f t/s | Pesos: %7.2f MB",
                 r["experimento"], r["modelo"], r["p50_ms"], r["p95_ms"], r["throughput_tps"], r["peso_pesos_mb"])

    csv_fields = [
        "experimento", "modelo", "origen_medicion", "dispositivo", "precision", "batch_size",
        "parametros", "peso_disco_mb", "peso_pesos_mb", "ram_modelo_mb", "ram_proceso_mb",
        "measured_inferences", "p50_ms", "p95_ms", "mean_ms", "throughput_tps", "nota_comparacion",
    ]
    csv_rows = [{k: r.get(k, "") for k in csv_fields} for r in rows]
    write_csv_file(out_dir / "benchmark.csv", csv_rows, csv_fields)
    save_efficiency_chart(rows, out_dir / "efficiency_comparison.png")

    eval_metrics_csv = ROOT / "results" / f"eval_{args.split}" / "metrics.csv"
    merged = merge_main_table(eval_metrics_csv, rows, out_dir / "main_table.csv")

    report = {
        "split": args.split,
        "ticket_count": len(texts),
        "avg_text_chars": avg_chars,
        "avg_text_words": avg_words,
        "protocol": {
            "batch_size": 1,
            "warmup_inferences": args.warmup,
            "repeats": args.repeats,
            "max_length": args.max_length,
            "num_threads": args.num_threads,
            "latency_definition": "Tiempo de pared (perf_counter) de preprocesamiento/tokenización + inferencia + softmax por ticket.",
        },
        "hardware_local": {
            "processor": platform.processor(),
            "cpu_count_logical": os.cpu_count(),
            "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        },
        "environment": environment(),
        "models": rows,
        "main_table_merged": merged is not None,
    }
    save_json(out_dir / "benchmark.json", report, overwrite=True)
    LOG.info("Benchmark guardado en: %s", out_dir)


if __name__ == "__main__":
    run(main)