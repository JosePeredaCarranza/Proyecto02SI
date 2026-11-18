# Revisión humana pendiente

Los CSV de este directorio están sin completar. La anotación histórica del corpus
es humana; estas hojas corresponden a una nueva revisión del equipo sobre las
adaptaciones españolas. Los formularios están pendientes de revisión.

1. Dos integrantes del equipo leen `../labeling_guide.md` y anotan por separado
   `reviewer_1.csv` y `reviewer_2.csv`. Cada hoja contiene los mismos 120 casos
   de validación/prueba y oculta la etiqueta histórica para evitar anclaje.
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
balance de muestreo por categoría histórica. Debe reportarse tal cual. La prueba
se cierra antes del etiquetado docente y de cualquier evaluación de los estudiantes;
no se modifica para mejorar resultados de modelos.
