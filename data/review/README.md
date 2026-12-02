# Referencia de evaluación y adjudicación

[reviewer_1.csv](reviewer_1.csv) reúne las observaciones de la primera revisión, incluidas las propuestas asistidas identificadas en la hoja. En [reviewer_2.csv](reviewer_2.csv), José Pereda registró la categoría histórica de cada ticket tal como figura en [provenance.csv](../provenance.csv).

[adjudication.csv](adjudication.csv) documenta las 120 decisiones de conservar la referencia usada en la evaluación. Hubo 101 coincidencias con la primera hoja, 6 desacuerdos y 13 casos sin clase en esa hoja. Cada decisión coincide por ID con la clase de [val.csv](../val.csv) o [test.csv](../test.csv). Las métricas se calcularon con las etiquetas manuales del corpus original, trasladadas a los textos adaptados al español.

`python -X utf8 scripts/validate_dataset.py` comprueba los IDs y resume la concordancia por partición. El indicador `team_review_complete` se reserva para dos anotaciones independientes completas y aplicadas a los CSV. En esta versión el equipo conservó las etiquetas históricas y documentó esa decisión después de la corrida de prueba. El [manifiesto de evaluación](../../results/eval_test/run_provenance.json) identifica el CSV exacto usado en la corrida.
