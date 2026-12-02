# Destilación de conocimiento para clasificación de tickets

Comparamos dos DistilBERT entrenados con etiquetas de Qwen. Uno aprende la clase elegida por el profesor y el otro incorpora la distribución de las cuatro clases mediante destilación. La prueba final incluye también Qwen y TF-IDF con regresión logística.

## Estado actual

El conjunto reúne 320 tickets adaptados al español: 200 para entrenamiento, 40 para validación y 80 para prueba. El informe comprueba las etiquetas del profesor y reconstruye las métricas de prueba desde las predicciones archivadas. La adjudicación conserva las etiquetas manuales de origen usadas en esa corrida. [Notebook ejecutado](notebooks/solPE2_miguel-sanchez_renzo-ccente_jose-pereda_arnol-condori.ipynb) · [Métricas de prueba](results/eval_test/metrics.csv) · [Benchmark](results/benchmark_test/main_table.csv) · [Referencia de evaluación](data/review/README.md)

## Ejecutar la demo en Windows

Descarga ambos modelos de la [release](https://github.com/JosePeredaCarranza/Proyecto02SI/releases/tag/pe2-students-v1) y descomprime sus carpetas como `models/student_hard/` y `models/student_kd/`.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m streamlit run src/app.py
```

Abre `http://localhost:8501`. La demo usa ambos estudiantes desde disco y funciona sin conexión.

## Repetir la evaluación de prueba

```powershell
.\.venv\Scripts\python -X utf8 -m src.evaluate --split test --allow-test --teacher-test-preds results/teacher_test/test_outputs.csv --output-dir tmp/eval_test_replica --save-baseline tmp/eval_test_replica/tfidf.joblib
```

[Datos](data/README.md) · [Profesor Qwen](docs/profesor.md) · [Entrenamiento de estudiantes](docs/JOSE_ENTRENAMIENTO.md) · [Guion de exposición](scripts/demo.md)
