# Hojas de revisión

[reviewer_1.csv](reviewer_1.csv) y [reviewer_2.csv](reviewer_2.csv) registran anotaciones por separado. [adjudication.csv](adjudication.csv) guarda la decisión final de cada uno de los 120 tickets de validación y prueba.

- Cada revisor usa la [guía](../labeling_guide.md), reserva la etiqueta cuando falta contexto y firma únicamente los casos que revisó. Para contrastar una traducción, consulta el original por `source_id`.
- La decisión final registra etiqueta, responsable, fecha y motivo. Consulta la [categoría histórica](../provenance.csv) al resolver los desacuerdos.

Para aplicar un conjunto completo de decisiones, ejecuta estos comandos desde la raíz. El primero actualiza las etiquetas y el manifiesto para esa versión.

```powershell
python -X utf8 scripts/apply_team_review.py
python -X utf8 scripts/validate_dataset.py --require-team-review
```
