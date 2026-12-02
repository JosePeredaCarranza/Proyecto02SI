# Guion de exposición y demo

| Bloque | Responsable | Tiempo |
| --- | --- | ---: |
| Datos, cuatro servicios y particiones | Miguel Sánchez | 4 min |
| Qwen y logits A/B/C/D | Renzo Ccente | 4 min |
| DistilBERT duro y destilado | José Pereda | 4 min |
| Resultados de prueba y benchmark | Arnol Condori | 4 min |
| Demo | Arnol y equipo | 5 min |
| Preguntas y reserva | Equipo | 9 min |

## Resultados para mostrar

Usa la [prueba final de 80 tickets](../results/eval_test/metrics.csv) y el [benchmark](../results/benchmark_test/main_table.csv). Qwen alcanzó la mayor calidad. TF-IDF obtuvo la menor latencia y superó en accuracy a ambos estudiantes. KD acertó tres tickets menos que el estudiante duro. El [notebook](../notebooks/solPE2_miguel-sanchez_renzo-ccente_jose-pereda_arnol-condori.ipynb) muestra la incertidumbre de esa diferencia.

## Demo local

Arranca Streamlit desde la raíz y comprueba que carguen los dos modelos.

```powershell
.\.venv\Scripts\python -m streamlit run src/app.py
```

1. Escribe «Acceso a unidad virtual J:». En prueba, ambos estudiantes acertaron B, archivos compartidos.
2. Escribe «Mensaje al querer abrir outlook». En prueba, el estudiante duro predijo C y el destilado predijo D. La referencia es C.

Prueba ambos casos con Wi-Fi desconectado antes de exponer. Si falla la demo, muestra la [comparación publicada](../results/eval_test/model_comparison.png) y las [predicciones por ticket](../results/eval_test/predictions_by_ticket.csv).
