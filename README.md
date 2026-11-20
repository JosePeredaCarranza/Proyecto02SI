# Destilación de conocimiento para clasificación de tickets

**Built with Qwen**

Proyecto del curso Sistemas Inteligentes. El objetivo es transferir el
comportamiento de un modelo profesor a un estudiante compacto y comparar el
aprendizaje con etiquetas duras frente a la destilación con información suave.

## Estado actual

El conjunto de datos contiene 320 tickets reales adaptados al español:
200 para entrenamiento, 40 para validación y 80 para prueba. Los controles
automáticos están aprobados y el equipo todavía debe cerrar la doble revisión
humana. El profesor Qwen dejó 200 etiquetas y vectores congelados y José completó
tres épocas de entrenamiento en CPU para ambos estudiantes. El notebook registra
la comparación antes y después del entrenamiento en los mismos 40 tickets de
validación, con las etiquetas del corpus de origen como referencia provisional.

En el bloque de evaluación, benchmark y producto integrado (Arnol Condori), ya
se incorporaron el baseline clásico (`E0: TF-IDF + Regresión Logística`), la
evaluación comparativa (`src/evaluate.py`), el perfilado de latencia, memoria y
tamaño (`src/benchmark.py`), la demo local offline en Streamlit (`src/app.py`)
y el guion de exposición con contingencia (`scripts/demo.md`). La lectura de
`data/test.csv` permanece bloqueada por defecto hasta cerrar la doble revisión
humana y completar las predicciones docentes sobre prueba.

## Instalación y ejecución (Windows / CPU)

Requisitos: Python 3.10+ (verificado en Python 3.14.6 con PyTorch CPU).

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

### Verificar pruebas automáticas

```powershell
.\.venv\Scripts\python -X utf8 -m unittest discover -s tests -v
```

### Ejecutar evaluación y benchmark (sin reentrenar)

Requiere tener los checkpoints locales en `models/` o
`models/student_provisional/` (reproducibles siguiendo `docs/JOSE_ENTRENAMIENTO.md`).

```powershell
# Corrida reproducible en validación provisional (por defecto)
.\.venv\Scripts\python -X utf8 -m src.evaluate --split val
.\.venv\Scripts\python -X utf8 -m src.benchmark --split val

# Corrida oficial sobre prueba ciega (solo tras cerrar la revisión humana)
.\.venv\Scripts\python -X utf8 -m src.evaluate --split test --allow-test --teacher-test-preds <ruta_qwen_test.csv>
.\.venv\Scripts\python -X utf8 -m src.benchmark --split test --allow-test
```

### Ejecutar la demo local offline

Funciona sin conexión externa al modelo profesor cargando los checkpoints desde disco:

```powershell
.\.venv\Scripts\python -m streamlit run src/app.py
```

## Hardware, versiones y limitaciones

- **Entorno verificado (E0, E2, E3):** Windows 11, CPU local (`batch=1`,
  `float32`), Python 3.14.6, `torch==2.11.0`, `transformers==4.57.6`,
  `scikit-learn==1.9.1`, `streamlit==1.67.0`.
- **Profesor (E1):** Qwen2.5-3B-Instruct GGUF `Q5_K_M` con
  `llama-cpp-python==0.3.19` sobre CPU (traza congelada registrada por Renzo en
  `results/teacher/inference_trace.csv`).
- **Limitaciones:** Las métricas actuales corresponden a validación provisional
  (`n=40`) con una sola semilla (`42`) y 200 ejemplos de entrenamiento. Las
  probabilidades de la demo no garantizan certeza; es un prototipo académico
  limitado a las 4 categorías definidas en `data/categories.json`.

## Documentación

- [Datos y reproducción](data/README.md)
- [Guía de anotación](data/labeling_guide.md)
- [Fuente, licencia y atribución](data/ATTRIBUTION.md)
- [Método del profesor, reproducción y entrega a José](docs/profesor.md)
- [Entrenamiento de José y resultados de validación](docs/JOSE_ENTRENAMIENTO.md)
- [Guion de exposición, demo y contingencia](scripts/demo.md)
- [Notebook del equipo](notebooks/solPE2_miguel-sanchez_renzo-ccente_jose-pereda_arnol-condori.ipynb)
