# Modelo profesor y entrega a entrenamiento

**Renzo Ccente · 20 de noviembre de 2026**

**Built with Qwen**

## Insumos y estado de revisión

La corrida usa los textos y las particiones fijados por Miguel Sánchez. Conserva
la taxonomía operativa de `data/categories.json` y `data/labeling_guide.md`.

| Código | Servicio |
| --- | --- |
| A | Identidad y cuentas de dominio |
| B | Archivos y carpetas compartidas |
| C | Correo y colaboración Microsoft 365 |
| D | Software y aplicaciones generales |

Se procesaron los 200 textos de entrenamiento y los 40 de validación con una
configuración fijada antes de comparar las salidas con las etiquetas de
validación. Esta ejecución provisional extrae puntuaciones sobre insumos
fijados mientras el equipo cierra la revisión humana. La referencia actual de
validación proviene de los anotadores del corpus original y fue transferida a
los textos adaptados. La primera hoja tiene 107 de 120 etiquetas entre
validación y prueba. La segunda hoja y la adjudicación están pendientes. El
profesor solo recibe el texto del ticket y la instrucción fija. `test.csv` se
reserva para la evaluación final a cargo de Arnol.

## Método

1. `configs/teacher.json` fija la versión del prompt, las cuatro definiciones y
   los criterios para solicitudes ambiguas. El ticket se incluye como cadena
   JSON en el turno de usuario. Los signos `<` del ticket se escapan para
   mantener separados sus caracteres y los delimitadores de rol de Qwen.
2. Tras el prefijo `<|im_start|>assistant\n`, se tokeniza el contexto completo
   con cada letra añadida. El script verifica que cada continuación agregue
   exactamente un token y que la decodificación de ese token sea la letra
   esperada. Los IDs observados para A, B, C y D fueron 32, 33, 34 y 35.
3. Una pasada causal por ticket devuelve los logits de siguiente token en
   escala cruda. Se toman únicamente los cuatro logits de los candidatos.
   La predicción dura es el `argmax`. Un empate exacto se resuelve siguiendo
   el orden A, B, C, D.
4. El objetivo suave se calcula como
   $p_i(T)=\exp((z_i-\max(z))/T)/\sum_j\exp((z_j-\max(z))/T)$ con
   $T=2$. Restar el máximo estabiliza el cálculo. Las cuatro probabilidades
   suman 1 dentro de una tolerancia absoluta de `1e-9`. La distribución
   expresa la preferencia del profesor entre las cuatro opciones y requiere
   una evaluación de calibración por separado si se quiere interpretar como
   probabilidad de acierto.
5. La caché KV conserva solo los tokens del mensaje de sistema. Antes de
   puntuar otro ticket se descarta la cola del contexto anterior. La caché
   persistente guarda cada salida exitosa con su ID y hash de texto y permite
   reanudar los IDs pendientes. Al completarse la corrida, el manifiesto fija
   los hashes de ambas tablas y de los registros de ejecución.

El piloto técnico usó cuatro tickets sintéticos evidentes, uno por clase, y
obtuvo las cuatro letras previstas. Para el primer piloto, los cuatro logits
coincidieron al puntuarlo de nuevo después de otros tickets y al evaluar su
contexto completo en una sola pasada. La diferencia absoluta máxima observada
en ambos controles fue 0. Este control verifica la implementación de la caché en
el piloto. La evaluación de calidad usa los 40 tickets reales de validación.

## Factibilidad y reproducción

Se ejecutó el Qwen2.5-3B-Instruct oficial, de 3,09 mil millones de parámetros,
en GGUF Q5_K_M con `llama-cpp-python` 0.3.19. El equipo de ejecución tiene
Windows 11, un Intel Core i5-11400H y aproximadamente 15,7 GiB de RAM física.
Se usaron seis hilos y CPU, con `n_gpu_layers=0`. El archivo de pesos ocupa
2 438 740 384 bytes. El proceso tuvo un pico observado de memoria residente
de 2,25 GiB y demoró 303,02 s de extremo a extremo. Ese tiempo incluye
verificación del archivo, carga, puntuación y escritura. Los contextos de los
240 tickets estuvieron entre 325 y 432 tokens, dentro del límite de 1 024. El
manifiesto guarda la revisión y SHA-256 del checkpoint, las versiones y los
tiempos de la corrida. Qwen publica esta variante bajo Qwen Research License
para investigación o evaluación no comercial.
[Ficha del GGUF oficial](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF)
· [Licencia de la revisión usada](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/raw/7dabda4d13d513e3e842b20f0d435c732f172cbe/LICENSE).

Si otra máquina necesita una alternativa, el equipo puede probar en una corrida
independiente Qwen 3B con Q4_K_M o el Qwen2.5-1.5B-Instruct previsto en la
contingencia del plan. Cada cambio de checkpoint, cuantización o motor requiere
su propia configuración y salida completa para comparar resultados.

Desde la raíz del repositorio con Python 3.12, se puede verificar y volver a
auditar el paquete con la biblioteca estándar y los CSV entregados.

```powershell
python -m src.teacher verify
python -m src.teacher_audit
python -m unittest discover -s tests -p test_teacher.py -v
```

Para repetir la inferencia, instalar las dependencias en un entorno de trabajo y
descargar el archivo publicado por Qwen. Pasar otra carpeta de salida permite
mantener separada la corrida reproducida de la entrega congelada.

```powershell
python -m pip install -r requirements-teacher.txt
New-Item -ItemType Directory -Force tmp | Out-Null
$profesor = Get-Content configs/teacher.json -Raw -Encoding utf8 | ConvertFrom-Json
$pesos = Join-Path tmp $profesor.gguf_file
$url = "https://huggingface.co/$($profesor.gguf_repo)/resolve/$($profesor.gguf_revision)/$($profesor.gguf_file)"
curl.exe --fail --location --output $pesos $url
python -m src.teacher score --model $pesos --output tmp/teacher-replica
python -m src.teacher_audit --output tmp/teacher-replica
```

Una llamada repetida a `score` con una carpeta ya congelada verifica el paquete
existente. Antes del cierre, con la misma carpeta se pueden reintentar los IDs
que quedaron pendientes. El CSV de fallos conserva los intentos fallidos
registrados, si los hubo.

## Auditoría provisional del profesor

Se verificaron los 240 vectores y sus etiquetas `argmax`, sin fallos de
inferencia registrados. En validación, Qwen coincidió con 30 de las 40 etiquetas
históricas. La **exactitud fue 75 %** y el **F1 macro fue 0,751**. Las filas de la
matriz representan la referencia y las columnas la predicción.

| Referencia | A | B | C | D | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 6 | 0 | 3 | 1 | 0,667 |
| B | 1 | 7 | 0 | 2 | 0,824 |
| C | 0 | 0 | 8 | 2 | 0,762 |
| D | 1 | 0 | 0 | 9 | 0,750 |

El profesor eligió D en 14 tickets de validación, frente a 10 referencias D, y
en 66 de los 200 tickets de entrenamiento. A obtuvo la menor exhaustividad
(6 de 10). Tres A históricos se predijeron como C y sus textos mencionan un
buzón o grupo de distribución. Seis desacuerdos tuvieron una primera opción
con probabilidad de al menos 0,70 a T=2.

| Caso | Referencia → Qwen | Observación |
| --- | --- | --- |
| ZEN-6341 | A → C | Un grupo de distribución, con contexto limitado, obtuvo C = 0,461 y D = 0,375. La diferencia de 0,086 fue la única de hasta 0,10 en validación. |
| ZEN-1266 | C → D | La solicitud de instalación de Visio obtuvo D = 0,961. Según la guía, Visio se atiende como C incluso para una instalación. |
| ZEN-1254 | B → D | El ticket menciona la unidad J y Citrix. La guía da prioridad al recurso de archivos si el problema principal es la unidad. Qwen eligió D = 0,984. |

El margen pequeño sirve como señal para revisar un caso. La auditoría lee las
predicciones congeladas, con lo que cada desacuerdo permanece trazable por ID.
En entrenamiento, la probabilidad de la primera opción tuvo mediana de 0,972
y fue de al menos 0,90 en 135 de 200 tickets. La concentración a T=2 es una
limitación que José puede tener en cuenta al comparar el efecto de los
objetivos suaves.
[Métricas calculadas](../results/teacher/validation_metrics.json)
· [Auditoría por ID](../results/teacher/validation_audit.csv).

## Archivos que recibe José

| Archivo | Uso |
| --- | --- |
| [`teacher_outputs.csv`](../results/teacher/teacher_outputs.csv) | 200 IDs de `train`, etiqueta dura, cuatro logits y cuatro probabilidades a $T=2$. |
| [`validation_outputs.csv`](../results/teacher/validation_outputs.csv) | 40 predicciones docentes congeladas para auditoría. |
| [`inference_manifest.json`](../results/teacher/inference_manifest.json) | Configuración, versiones, tokenización, huellas de entrada y hashes de salida. |
| [`inference_trace.csv`](../results/teacher/inference_trace.csv) y [`teacher_failures.csv`](../results/teacher/teacher_failures.csv) | Trazas por ID e historial de fallos. |
| [`validation_metrics.json`](../results/teacher/validation_metrics.json) y [`validation_audit.csv`](../results/teacher/validation_audit.csv) | Métricas y desacuerdos por ID contra la referencia disponible. |

`src.teacher.load_training_targets()` une `data/train.csv` y las salidas
docentes por ID, comprueba hashes y devuelve `texto`, `label`,
`teacher_logits` y `teacher_probabilities` para cada entrada. `label` sigue
la asignación `A=0, B=1, C=2, D=3`. Los dos vectores se devuelven como listas
numéricas en el mismo orden.

```python
from src.teacher import load_training_targets

train = load_training_targets()
assert len(train) == 200
```

- **Estudiante A** usa `label` en cross-entropy.
- **Estudiante B** usa la misma etiqueta en cross-entropy y ajusta sus
  probabilidades suavizadas con $T^2\,\mathrm{KL}(p_{doc,T}\,\|\,p_{est,T})$.
  Con $T=2$ puede leer `teacher_probabilities` directamente. Para ensayar
  otro $T$, se recalculan desde `teacher_logits` y se usa la misma
  temperatura en el estudiante. El punto de partida del plan usa $\alpha=0,5$
  como peso de CE.
- Para aislar el efecto de la destilación, ambos experimentos comparten
  checkpoint inicial, datos, tokenizador, semilla y presupuesto. El checkpoint
  propuesto en el plan es `distilbert/distilbert-base-multilingual-cased`. El
  equipo podrá seleccionar hiperparámetros y reportar métricas oficiales después
  de cerrar la referencia humana de validación.

Una vez adjudicadas y aplicadas las etiquetas humanas, ejecutar
`python -m src.teacher_audit --require-team-review`. La auditoría reutiliza
las predicciones por ID si los textos de validación son los mismos. Si una
corrección cambia el texto, el hash exige una corrida íntegra de esa versión.

## Trabajo transversal

| Revisión | Estado y comprobaciones |
| --- | --- |
| Miguel → Renzo | Pendiente de revisión humana del bloque. Verificar correspondencia prompt/guía, lectura por ID, 200 vectores de train y alcances de la referencia provisional. Registrar nombre, fecha, hallazgo y corrección acordada en el PR. |
| Renzo → José | Pendiente de la implementación de José. Revisar forma `[batch, 4]`, orden A/B/C/D, CE sobre etiquetas docentes, KL en dirección profesor → estudiante, misma T, factor $T^2$ y gradientes finitos. |

El registro de inferencia incluye el prompt exacto de Qwen, el modelo, la fecha,
las salidas y su verificación automática. El 20/11/2026, Codex (GPT-6) se usó
para implementar el bloque solicitado de Renzo a partir del plan y del paquete
de Miguel y preparar la entrega para José. Se aprovecharon el código, las
pruebas y los borradores de documentación. La comprobación técnica se hizo con
la corrida local de Qwen, los IDs, los hashes y la auditoría reproducible. La
revisión cruzada humana se registra cuando ocurra.

En el [notebook del equipo](../notebooks/solPE2_miguel-sanchez_renzo-ccente_jose-pereda_arnol-condori.ipynb)
quedó el método y la lectura de resultados guardados. El plan solicita verificar
los nombres y completar los códigos universitarios en la portada antes de la
entrega final.

## Guion de cuatro minutos

| Tiempo | Qué explicar |
| --- | --- |
| 0:00–0:45 | Cada ticket se enruta a uno de cuatro servicios. Se eligió Qwen 3B cuantizado y se ejecutó localmente con los textos preparados por Miguel. |
| 0:45–1:45 | Mostrar el prompt y la verificación de tokens. Los cuatro números vienen de la misma pasada causal y el mayor determina la etiqueta dura. |
| 1:45–2:35 | Explicar softmax con $T=2$, el orden del vector y lo que recibe cada estudiante. El CE aprende la letra, mientras que KL añade la distribución sobre las otras opciones. |
| 2:35–3:35 | Mostrar la matriz de validación, explicar un desacuerdo y aclarar el origen provisional de la referencia. F1 macro promedia por igual el F1 de las cuatro clases, que combina precisión y exhaustividad. |
| 3:35–4:00 | Mostrar las 200 salidas y su manifiesto. La comparación A/B medirá si el conocimiento suave aporta una mejora cuando ambos estudiantes se evalúen sobre la misma prueba humana. |

## Referencias

- Hinton, Vinyals y Dean (2015), *Distilling the Knowledge in a Neural Network*. [arXiv](https://arxiv.org/abs/1503.02531).
- Qwen Team, ficha y plantilla de conversación de Qwen2.5-3B-Instruct. [Ficha GGUF](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF) · [tokenizador](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/tokenizer_config.json).
- API de logits del motor fijado para la corrida. [llama-cpp-python v0.3.19](https://github.com/abetlen/llama-cpp-python/tree/v0.3.19).
- Fórmula de F1 y promedio macro. [Referencia de scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html).
