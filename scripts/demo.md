# Guion de exposición, demo en vivo y contingencia (PE2 — Grupo 2)

**Responsable de operación e integración:** Arnol Condori
**Horario asignado:** Semana 15 · 17:10–17:40 (30 minutos totales)

---

## 1. Distribución del tiempo (30 minutos)

| Bloque | Responsable | Tiempo | Contenido principal |
| --- | --- | ---: | --- |
| 1. Datos y gold humano | Miguel Sánchez | 4 min | Problema, 4 servicios reales de Zenodo, particiones 200/40/80 sin fugas y doble revisión humana. |
| 2. Modelo profesor | Renzo Ccente | 4 min | Qwen2.5-3B-Instruct (Q5_K_M), prompt fijo, verificación de tokens A/B/C/D y vector suave ($T=2$). |
| 3. Entrenamiento A/B | José Pereda | 4 min | DistilBERT multilingüe, control experimental (misma semilla/pesos iniciales), pérdida $CE$ vs. $CE + T^2 KL$. |
| 4. Evaluación y cierre | Arnol Condori | 4 min | Tabla comparativa (E0–E3), F1 macro, latencia p50/p95, tamaño en disco, discrepancias y conclusiones condicionadas. |
| 5. Demo en vivo | Arnol opera / todos explican | 5 min | 4 casos secuenciales en `src/app.py` (offline); cada integrante explica 1 caso o decisión técnica. |
| 6. Preguntas + reserva | Todo el equipo | 9 min | 7 min de Q&A técnico + 2 min de margen de contingencia. |

---

## 2. Guion de 4 minutos — Arnol Condori

- **0:00–1:00 · Diseño de evaluación y baseline (E0):** Explicar que se compararon 4 enfoques sobre exactamente el mismo conjunto: un baseline ligero (`TF-IDF + Regresión Logística`) para comprobar si realmente hacía falta un transformer, el profesor `Qwen 3B`, el Estudiante A (etiquetas duras) y el Estudiante B (destilación KD).
- **1:00–2:15 · Calidad vs. eficiencia (tabla principal):**
  - *Nota de estado:* Las cifras siguientes corresponden a la corrida provisional en validación (`val`, n=40). Actualizar esta sección tras cerrar la doble revisión humana y ejecutar `--split test --allow-test` sobre los 80 tickets ciegos.
  - En validación provisional: `TF-IDF + LR` logró **65,0 %** accuracy (F1 macro **0,646**), `Qwen 3B` **75,0 %** (F1 **0,751**), `Estudiante A (duro)` **72,5 %** (F1 **0,723**) y `Estudiante B (KD)` **70,0 %** (F1 **0,696**).
  - En eficiencia (CPU, `batch=1`): ambos DistilBERT responden en **~20 ms** de latencia mediana (`p50`) frente a **1066 ms** de Qwen 3B (**~53× más rápido**) y ocupan **516 MB** frente a **2326 MB** (**4,5× más liviano**).
- **2:15–3:15 · Análisis de errores y discrepancias:** Mostrar las 4 matrices de confusión y comentar casos concretos donde Estudiante A y Estudiante B discrepan (por ejemplo `ZEN-727`, donde A se equivoca y B acierta). Explicar honestamente por qué KD no superó al entrenamiento duro en esta corrida: muestra pequeña (200 tickets), solo 3 épocas y probabilidades muy concentradas del profesor a $T=2$ (mediana 0,972 en train).
- **3:15–4:00 · Conclusiones condicionadas:** Un estudiante compacto reproduce casi toda la capacidad del profesor con una fracción mínima de latencia y memoria, y el protocolo controlado permite reportar la evidencia real sin maquillar resultados.

---

## 3. Secuencia exacta de la demo en vivo (5 minutos)

### Comando de arranque (100 % offline, desde la raíz del repositorio)

```powershell
.\.venv\Scripts\python -m streamlit run src/app.py
```

Abrir en el navegador `http://localhost:8501`. Verificar en la barra lateral que ambos checkpoints locales (`student_hard` y `student_kd`) están cargados en CPU sin conexión al modelo profesor.

### Los 4 casos en orden

1. **Caso 1 — Evidente (Acceso / A · explica Miguel):**
   Pulsar `1. Caso evidente (Acceso / A)` y luego `Clasificar`.
   *Qué mostrar:* Ambos estudiantes aciertan en **A · Identidad y cuentas de dominio** (~66–70 % de confianza) y responden en decenas de milisegundos.
2. **Caso 2 — Ambiguo (VPN + Contraseña · explica Renzo):**
   Pulsar `2. Caso ambiguo (VPN + Contraseña)` (`Cambio de contraseña a través de VPN`, caso real `ZEN-7500`) y `Clasificar`.
   *Qué mostrar:* Ambos priorizan **A**, pero la confianza baja (~59–62 %) y las otras 3 barras suben (~11–14 %), reflejando la ambigüedad del ticket en ~21–24 ms.
3. **Caso 3 — Error / Discrepancia real (explica José):**
   Pulsar `3. Caso real de discrepancia / error` (`Reconfigurar [LOCATION] en un teléfono nuevo`, caso real `ZEN-727`, referencia D) y `Clasificar`.
   *Qué mostrar:* Aparece el aviso de discrepancia: Estudiante A predice **A** (41,4 %, error) y Estudiante B (KD) predice **D** (40,6 %, acierto), evidenciando incertidumbre ante poco contexto.
4. **Caso 4 — Entrada libre (explica Arnol):**
   Pulsar `4. Entrada libre (limpiar)`, escribir un ticket nuevo en español (por ejemplo: *"No tengo acceso a la carpeta compartida de RRHH en la unidad J"*) y pulsar `Clasificar`.
   *Qué mostrar:* Predicción correcta en **B · Archivos y carpetas compartidas** (~83–87 % en ~27–33 ms), lectura del aviso académico al pie (*«Las probabilidades no garantizan certeza; el sistema es un prototipo académico»*) y mención de límites fuera de las 4 categorías.

---

## 4. Plan de contingencia offline

1. **Verificación previa (15 min antes de exponer):** Abrir `http://localhost:8501`, ejecutar una vez el Caso 1 para precalentar los modelos en memoria y comprobar que el proyecto funciona con Wi-Fi desconectado.
2. **Si falla Streamlit o la laptop del expositor:**
   - Plan B1: Ejecutar la demo desde la segunda laptop del equipo (con el mismo `.venv` y carpeta `models/`).
   - Plan B2: Mostrar las capturas de pantalla verificadas de los 4 casos guardadas localmente en `slides/contingencia/` junto con las tablas y gráficas reales en `results/eval_val/` y `results/benchmark_val/` (o `eval_test/` / `benchmark_test/` tras el cierre), **declarando explícitamente al profesor** que se está usando el respaldo pregrabado.

---

## 5. Preguntas duras de defensa (Q&A)

| Pregunta probable | Respuesta técnica defendible |
| --- | --- |
| **¿Por qué no usar solo Qwen?** | Qwen 3B cuantizado pesa 2,33 GB y tarda ~1066 ms por ticket en CPU; DistilBERT pesa 516 MB (4,5× menos) y responde en ~20 ms (~53× más rápido) conservando casi toda la precisión. |
| **¿Por qué no basta el fine-tuning tradicional?** | El fine-tuning con etiquetas duras es nuestro control (Estudiante A). La destilación (Estudiante B) añade el vector suave de 4 probabilidades del profesor para evaluar si esa señal extra mejora F1 o calibración. |
| **¿Cómo prueban que no hubo fuga de datos?** | Partición agrupada previa (200/40/80) con control de familias de duplicados y similitud (`validate_dataset.py`), hashes SHA-256 en `dataset_manifest.json` y candado en `src/evaluate.py` que bloquea `test.csv` sin `--allow-test`. |
| **¿Qué significa la temperatura $T$?** | Divide los logits antes del softmax ($\mathrm{softmax}(z/T)$). Al subir $T$ (usamos $T=2$), la distribución se suaviza y revela las preferencias secundarias del profesor; en la pérdida KD se multiplica por $T^2$ para preservar la escala de los gradientes. |
| **¿Y si KD no supera al estudiante duro?** | El experimento sigue siendo válido: reportamos la evidencia sin alterar el test y analizamos las causas (200 ejemplos, 3 épocas y alta concentración de las probabilidades del profesor con mediana 0,972 a $T=2$). |
| **¿Por qué no usar RAG o LoRA?** | Responden a otros objetivos: RAG inyecta documentos externos al contexto y LoRA adapta un modelo grande con menos parámetros entrenables, pero ambos mantienen el costo de inferencia del LLM grande; aquí buscamos transferir el conocimiento a un modelo compacto. |
