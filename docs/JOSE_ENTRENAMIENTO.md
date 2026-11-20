# Bloque de José Pereda: entrenamiento y destilación

El entrenamiento duro y KD ya leen los scores reales de Renzo. La versión
`24589ac` del repositorio aporta 200 vectores de entrenamiento y 40 tickets de
validación provisional. La selección de época por F1 espera la adjudicación
del equipo.

## Qué se implementó

Los dos comandos utilizan `src/training.py`: la misma inicialización, tokenizer,
preprocesamiento, orden de lotes, optimizador AdamW, clipping de gradiente y número
de épocas. El estudiante duro utiliza CE y el estudiante KD añade KL. Cuando la
validación está adjudicada, la selección por F1 macro guarda la primera época
que alcanza el máximo. Con `--fixed-epochs`, ambos guardan la última época fijada
en el YAML y solo registran pérdidas de entrenamiento.

La configuración compartida está en `configs/training.yaml`. Se registran semilla,
versiones, dispositivo, precisión, categorías, hashes de entradas/tokenizer/pesos,
modelo inicial, hiperparámetros, época seleccionada y pasos de optimización.
Los fallos numéricos dejan `status=failed`. Una salida existente no se sobreescribe.

## Pérdida y scores

```text
p_doc_T = softmax(scores_docentes / T)
log_p_est_T = log_softmax(logits_estudiante / T)
L = alpha * CE(etiqueta_dominante, logits_estudiante)
    + (1-alpha) * T² * KL(p_doc_T || p_est_T)
```

La implementación usa `kl_div(log_p_est_T, log_p_doc_T, log_target=True,
reduction="batchmean")`. El profesor se desconecta del grafo. Se valida shape
`[batch,4]`, labels enteros 0..3, T positivo, alpha en [0,1], valores y gradientes
finitos. FP16/BF16 se promueven a FP32 dentro de KD.

Renzo archiva `probabilidades_profesor` a T=2. El lector recalcula ese vector
para comprobarlo y pasa `logits_profesor` crudos al entrenamiento. La pérdida
aplica la T de `training.yaml` al profesor y al estudiante una sola vez. La
distribución archivada expresa la preferencia entre cuatro opciones.

Referencias: [trabajo de Hinton, Vinyals y Dean](https://arxiv.org/abs/1503.02531),
[KLDivLoss de PyTorch](https://docs.pytorch.org/docs/stable/generated/torch.nn.KLDivLoss.html),
[modelo base propuesto](https://huggingface.co/distilbert/distilbert-base-multilingual-cased).

## Contratos de integración

Miguel entrega `data/train.csv` y `data/val.csv` con `id`, `texto`, `split`,
`origen` y `etiqueta_humana`. Se aceptan columnas adicionales. Train usa la
etiqueta del profesor. Validación usa la referencia humana adjudicada para la
selección de época. Prueba queda reservada para la evaluación final.

Las categorías se leen de `data/categories.json`: claves A/B/C/D con `name_es`.
El mapeo numérico es A=0, B=1, C=2 y D=3. La corrida de Renzo utiliza identidad
de dominio, archivos compartidos, Microsoft 365 y software general.

La ruta habitual es `results/teacher/teacher_outputs.csv`, con
`inference_manifest.json` en la misma carpeta. El archivo de Renzo usa este esquema:

```text
id,split,text_sha256,etiqueta_profesor,logits_profesor,probabilidades_profesor
```

El lector verifica el hash del CSV, la huella de IDs y textos de train, un
registro por ID, el orden A/B/C/D y la coherencia de los vectores con la T
archivada. El manifiesto identifica modelo, revisión y prompt. Los fixtures
anteriores conservan su formato tabular con `score_A..score_D` y `prob_A..prob_D`
a T=1. Las dos entradas llegan al mismo bucle con etiqueta y logits crudos.

Para elegir la época por F1, `dataset_manifest.json` debe declarar
`team_review_complete=true` y `status=frozen_after_team_review`. Los hashes de
train, val y categories deben coincidir. Se esperan 200 train y 40 val según el
diseño del equipo. `--dry-run` comprueba los insumos aunque la referencia siga
provisional. Si el equipo cambia
solo etiquetas de validación, los logits de train siguen siendo reutilizables.
Si cambia un texto o un ID de train, el lector exige una corrida docente para
esa versión.

## Comandos que funcionan sin Transformers ni red

```powershell
python -X utf8 -m unittest -v tests.test_kd_loss tests.test_teacher_targets tests.test_training_contracts tests.test_training_integration
python -X utf8 -m src.train_hard --data-dir tests/fixtures --config configs/training-smoke.yaml --fixture --dry-run
python -X utf8 -m src.train_kd --data-dir tests/fixtures --config configs/training-smoke.yaml --fixture --dry-run
python -X utf8 -m src.smoke_training --output results/smoke/student-check
python -X utf8 -m src.compare_runs --hard results/smoke/student-check/hard --kd results/smoke/student-check/kd
```

`--dry-run` verifica los contratos antes de cargar el modelo. El smoke usa un
embedding diminuto, pooling y clasificador lineal. Identifica sus salidas con
`purpose=SMOKE_FIXTURE`.

Se prueba la fórmula contra un cálculo escalar independiente, alpha=1 contra CE,
normalización por lote, gradientes, estabilidad, contratos por ID, repetibilidad,
ausencia de sobreescritura y equivalencia exacta tras guardar/cargar. Hay una prueba
opcional con un DistilBERT diminuto creado desde configuración local con pesos
aleatorios. Esa prueba ejecuta ambos entrenamientos y recarga modelo y
tokenizador. `--dry-run` también se comprobó con los 200 logits y los 40 tickets
de validación de `24589ac`.

Los scores manuales del fixture están en `tests/fixtures/teacher_scores.json`.
Para regenerar su CSV en una copia donde todavía no exista la salida:

```powershell
python -X utf8 -m scripts.make_training_fixture --fixtures tests/fixtures
```

El generador no reemplaza un CSV existente.

## Instalación y ejecución experimental

`requirements-student.txt` recoge las versiones principales del entorno CPU
usado en esta revisión, con Python 3.14.6 y Transformers 4.57.6. La instalación
local de PyTorch usa CPU.

Desde la raíz del repositorio integrado:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-student.txt
.\.venv\Scripts\python -X utf8 -m unittest -v tests.test_kd_loss tests.test_teacher_targets tests.test_training_contracts tests.test_training_integration
.\.venv\Scripts\python -X utf8 -m src.train_hard --dry-run
.\.venv\Scripts\python -X utf8 -m src.train_kd --dry-run
```

`training.yaml` fija la revisión `45c032ab32cc946ad88a166f7cb282f58c753c2e` de
DistilBERT multilingüe. También se puede usar una carpeta local con el mismo
checkpoint base en las dos corridas. [Revisión en Hugging Face](https://huggingface.co/distilbert/distilbert-base-multilingual-cased/tree/45c032ab32cc946ad88a166f7cb282f58c753c2e).

Con la validación humana adjudicada y la revisión base en caché, ejecutar con
el Python del entorno que tenga las dependencias instaladas:

```powershell
.\.venv\Scripts\python -X utf8 -m src.train_hard --output models/student_hard
.\.venv\Scripts\python -X utf8 -m src.train_kd --output models/student_kd
.\.venv\Scripts\python -X utf8 -m src.compare_runs --hard models/student_hard --kd models/student_kd
```

La carga es exclusivamente local por defecto. `--allow-download` habilita
explícitamente la descarga de pesos si ya se comprobó cómputo y almacenamiento.
La inferencia del profesor ya está registrada en el CSV de Renzo.

Mientras la referencia esté pendiente, `--fixed-epochs` ejecuta las épocas fijadas
con los mismos recursos en ambas condiciones. Registra `PROVISIONAL_TRAINING` y
`val_used=false`. Los checkpoints van por defecto en `models/student_provisional/`.
La comparación de F1 queda para cuando esté disponible la referencia adjudicada.

```powershell
python -X utf8 -m src.train_hard --fixed-epochs
python -X utf8 -m src.train_kd --fixed-epochs
python -X utf8 -m src.compare_runs --hard models/student_provisional/student_hard --kd models/student_provisional/student_kd
```

## Entrega a Renzo para revisión y a Arnol para integración

- Revisar fórmula, procedencia de scores, T y alpha con Renzo.
- Comprobar que ambas corridas tienen la misma huella inicial y entradas.
- Entregar `models/student_hard/` y `models/student_kd/` completos con modelo,
  tokenizer, `training_config.json` e `history.json`. La carga por
  `from_pretrained(ruta, local_files_only=True)` se verificó con el DistilBERT
  diminuto.
- Afinar T/alpha y seleccionar época solamente con val humana; registrar cada corrida.
- Entregar todos los resultados del experimento, incluso si KD pierde.

## Corrida registrada

Se entrenaron ambos estudiantes sobre los 200 logits docentes con `--fixed-epochs`.
Cada uno completó tres épocas y 75 pasos en CPU. La huella de inicialización fue
idéntica y se verificó la recarga de los dos checkpoints.

En los 40 tickets de validación con las etiquetas del corpus de origen, el
estado inicial acertó 10, el estudiante duro 29 y el estudiante KD 28. El notebook
conserva la comparación de accuracy y F1 macro, así como la distinción entre
validación y prueba.

[Evidencia inicial](../results/student/validation_before_training.json) ·
[Validación](../results/student/validation.json) ·
[Predicciones por ID](../results/student/validation_predictions.csv) ·
[Verificación de checkpoints](../results/student/verification.json).

Los pesos `model.safetensors` de los dos estudiantes se conservan para entrega
por separado. Cada archivo de pesos ocupa aproximadamente 541 MB.
