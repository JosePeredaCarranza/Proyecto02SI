"""Prototipo local offline para clasificar tickets técnicos (Estudiante A vs. Estudiante B).
Ejecutar desde la raíz del repositorio:
    .\\.venv\\Scripts\\python -m streamlit run src/app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

LABELS = ("A", "B", "C", "D")

PRESET_CASES = [
    (
        "1. Caso evidente (Acceso / A)",
        "No puedo iniciar sesión, mi cuenta de dominio está bloqueada y necesito restablecer mi contraseña.",
        "Ticket claro de identidad y cuentas de dominio (Clase A).",
    ),
    (
        "2. Caso ambiguo (VPN + Contraseña)",
        "Cambio de contraseña a través de VPN",
        "Caso frontera real (ZEN-7500): mezcla contraseña y VPN; la guía prioriza la operación principal (A).",
    ),
    (
        "3. Caso real de discrepancia / error",
        "Reconfigurar [LOCATION] en un teléfono nuevo",
        "Caso real de validación (ZEN-727, referencia D): en la corrida provisional Estudiante A y B discrepan.",
    ),
]


def resolve_checkpoint(name: str) -> Path | None:
    for candidate in (ROOT / "models" / name, ROOT / "models" / "student_provisional" / name):
        if (candidate / "config.json").is_file():
            return candidate
    return None


@st.cache_resource(show_spinner="Cargando categorías y modelos locales desde disco...")
def load_resources():
    categories_path = ROOT / "data" / "categories.json"
    if not categories_path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo de categorías: {categories_path}")
    categories = json.loads(categories_path.read_text(encoding="utf-8"))

    hard_dir = resolve_checkpoint("student_hard")
    kd_dir = resolve_checkpoint("student_kd")
    if hard_dir is None or kd_dir is None:
        raise FileNotFoundError(
            "No se encontraron los checkpoints locales (student_hard y student_kd) en "
            "'models/' ni en 'models/student_provisional/'. Entrena o copia los modelos primero."
        )

    torch.set_num_threads(4)
    models = {}
    for key, path in (("hard", hard_dir), ("kd", kd_dir)):
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True)
        model.eval()
        models[key] = {"tokenizer": tokenizer, "model": model, "path": path}

    return categories, models


def predict_one(bundle: dict, text: str, max_length: int = 128) -> dict:
    tokenizer = bundle["tokenizer"]
    model = bundle["model"]
    t0 = perf_counter()
    with torch.inference_mode():
        encoded = tokenizer(
            [text],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded.pop("token_type_ids", None)
        logits = model(**encoded).logits
        probs = torch.softmax(logits, dim=-1)[0].cpu().tolist()
    elapsed_ms = (perf_counter() - t0) * 1000.0
    best_idx = int(np.argmax(probs))
    return {
        "label": LABELS[best_idx],
        "confidence": float(probs[best_idx]),
        "probs": [float(p) for p in probs],
        "elapsed_ms": elapsed_ms,
    }


def build_probabilities_chart(probs_hard: list[float], probs_kd: list[float], categories: dict):
    x = np.arange(len(LABELS))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.2, 4.0))

    bars_a = ax.bar(x - width / 2, [p * 100 for p in probs_hard], width, label="Estudiante A (duro - CE)", color="#2563eb")
    bars_b = ax.bar(x + width / 2, [p * 100 for p in probs_kd], width, label="Estudiante B (destilado - KD)", color="#10b981")

    ax.set_ylabel("Probabilidad estimada (%)")
    ax.set_ylim(0, 110)
    ax.set_title("Distribución de probabilidades por categoría (A vs. B)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n{categories[c]['name_es'].split(' ')[0]}" for c in LABELS])
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bars in (bars_a, bars_b):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    fig.tight_layout()
    return fig


def main() -> None:
    st.set_page_config(
        page_title="PE2 — Destilación de Conocimiento (Tickets TI)",
        page_icon="🎫",
        layout="wide",
    )

    st.title("Clasificador de Tickets de Soporte TI — Destilación de Conocimiento")
    st.caption("UNMSM · FISI · Sistemas Inteligentes · Grupo 2 · Demo local offline (sin conexión al modelo profesor)")

    try:
        categories, models = load_resources()
    except Exception as exc:
        st.error(f"Error al cargar recursos locales: {exc}")
        st.stop()

    with st.sidebar:
        st.subheader("Categorías del proyecto")
        for code in LABELS:
            st.markdown(f"**{code}** · {categories[code]['name_es']}")
        st.divider()
        st.subheader("Checkpoints cargados (offline)")
        st.caption(f"**Estudiante A (duro):** `{models['hard']['path'].relative_to(ROOT)}`")
        st.caption(f"**Estudiante B (KD):** `{models['kd']['path'].relative_to(ROOT)}`")
        st.caption("**Dispositivo:** CPU local (PyTorch float32)")

    if "ticket_text" not in st.session_state:
        st.session_state["ticket_text"] = ""
    if "preset_note" not in st.session_state:
        st.session_state["preset_note"] = ""

    st.subheader("Ejemplos precargados y entrada libre")
    cols_btn = st.columns(4)
    for idx, (btn_label, sample_text, note) in enumerate(PRESET_CASES):
        if cols_btn[idx].button(btn_label, use_container_width=True):
            st.session_state["ticket_text"] = sample_text
            st.session_state["preset_note"] = note
    if cols_btn[3].button("4. Entrada libre (limpiar)", use_container_width=True):
        st.session_state["ticket_text"] = ""
        st.session_state["preset_note"] = "Escribe cualquier incidencia técnica en español para probar generalización."

    if st.session_state["preset_note"]:
        st.info(st.session_state["preset_note"])

    text = st.text_area(
        "Texto del ticket en español:",
        key="ticket_text",
        height=110,
        placeholder="Ejemplo: No puedo abrir Outlook ni revisar el correo del equipo desde esta mañana...",
    )

    classify_clicked = st.button("Clasificar", type="primary")

    if classify_clicked:
        cleaned = text.strip()
        if not cleaned:
            st.warning("Ingresa el texto de un ticket antes de presionar «Clasificar».")
        else:
            res_hard = predict_one(models["hard"], cleaned)
            res_kd = predict_one(models["kd"], cleaned)

            same_pred = res_hard["label"] == res_kd["label"]
            if same_pred:
                st.success(
                    f"Coincidencia entre modelos: ambos predicen **{res_hard['label']} — {categories[res_hard['label']]['name_es']}**."
                )
            else:
                st.warning(
                    f"Diferencia en la predicción: Estudiante A predice **{res_hard['label']}** "
                    f"({categories[res_hard['label']]['name_es']}) mientras Estudiante B (KD) predice "
                    f"**{res_kd['label']}** ({categories[res_kd['label']]['name_es']})."
                )

            col_a, col_b = st.columns(2)
            with col_a:
                lbl = res_hard["label"]
                st.markdown("### Estudiante A — Etiquetas duras (CE)")
                st.metric("Categoría predicha", f"{lbl} · {categories[lbl]['name_es']}")
                m1, m2 = st.columns(2)
                m1.metric("Confianza estimada", f"{res_hard['confidence'] * 100:.1f}%")
                m2.metric("Tiempo de inferencia", f"{res_hard['elapsed_ms']:.1f} ms")

            with col_b:
                lbl = res_kd["label"]
                st.markdown("### Estudiante B — Destilación suave (KD)")
                st.metric("Categoría predicha", f"{lbl} · {categories[lbl]['name_es']}")
                m1, m2 = st.columns(2)
                m1.metric("Confianza estimada", f"{res_kd['confidence'] * 100:.1f}%")
                m2.metric("Tiempo de inferencia", f"{res_kd['elapsed_ms']:.1f} ms")

            st.subheader("Evidencia: distribución de las 4 probabilidades")
            fig = build_probabilities_chart(res_hard["probs"], res_kd["probs"], categories)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            st.table(
                [
                    {
                        "Código": code,
                        "Servicio": categories[code]["name_es"],
                        "Estudiante A (duro)": f"{res_hard['probs'][i] * 100:.2f}%",
                        "Estudiante B (KD)": f"{res_kd['probs'][i] * 100:.2f}%",
                        "Diferencia (KD - A)": f"{(res_kd['probs'][i] - res_hard['probs'][i]) * 100:+.2f} pp",
                    }
                    for i, code in enumerate(LABELS)
                ]
            )

    st.divider()
    st.caption(
        "⚠️ **Las probabilidades no garantizan certeza; el sistema es un prototipo académico.** "
        "Los resultados dependen del dominio del dataset (4 servicios de TI) y de las etiquetas de entrenamiento."
    )


if __name__ == "__main__":
    main()