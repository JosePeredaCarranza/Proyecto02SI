# Revisión humana pendiente

La primera revisión está en curso. La segunda hoja y la adjudicación están
pendientes. La anotación histórica del corpus es humana. Estas hojas corresponden
a una nueva revisión del equipo sobre las adaptaciones españolas.

1. Dos integrantes del equipo leen `../labeling_guide.md` y anotan por separado
   `reviewer_1.csv` y `reviewer_2.csv`. Cada hoja contiene los mismos 120 casos
   de validación/prueba y oculta la etiqueta histórica para evitar anclaje.
   Mantener la revisión independiente de las predicciones y auditorías docentes
   guardadas en `results/teacher/`.
2. Consultar el texto original en los archivos descargados usando `source_id` si
   la adaptación es dudosa. Para validación de traducción, registrar en
   `observaciones` qué se contrastó. Si una traducción cambia el sentido, corregirla
   antes de aceptar esta versión y reconstruir el paquete; no aprobarla por inercia.
3. Completar `etiqueta` con A, B, C o D, `revisor` con el nombre real, `fecha`
   con AAAA-MM-DD y `observaciones` cuando falte contexto o exista ambigüedad.
   Un caso que necesite discusión se deja sin etiqueta hasta resolverlo.
4. Después de las revisiones independientes, completar `adjudication.csv` para
   los 120 IDs. Usar `etiqueta_final`, `responsable`, `fecha` y `motivo` incluso
   cuando haya acuerdo. En desacuerdos, explicar la decisión sin consultar modelos.
   Comparar también con la etiqueta histórica en `../provenance.csv`.
5. Ejecutar `scripts/apply_team_review.py` desde la raíz. Verifica nombres distintos,
   etiquetas completas, fechas y decisiones antes de actualizar las referencias y
   el manifest. La herramienta registra los datos proporcionados; no demuestra
   por sí sola que una persona haya efectuado la revisión.
6. El equipo realiza la revisión cruzada de datos y registra sus hallazgos en las
   observaciones, junto con el nombre y la fecha de revisión.

Una corrección humana puede cambiar el balance de etiquetas finales respecto del
balance de muestreo por categoría histórica. Debe reportarse tal cual. La
adjudicación se cierra antes de la auditoría docente oficial y de la selección
de hiperparámetros o evaluación de los estudiantes. Durante el cierre humano,
las puntuaciones docentes corresponden a una extracción provisional sobre los
textos fijados de entrenamiento y validación. La prueba queda reservada para
la evaluación final y su referencia se decide con la guía de anotación.
