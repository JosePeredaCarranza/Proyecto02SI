# Hojas de revisión

[reviewer_1.csv](reviewer_1.csv) contiene la primera anotación. En [reviewer_2.csv](reviewer_2.csv), `revisor` identifica a quien registra la categoría de referencia consignada en [provenance.csv](../provenance.csv).

[adjudication.csv](adjudication.csv) documenta el cierre de los 120 tickets con la referencia de la evaluación publicada. Hubo 101 coincidencias con la primera anotación, 6 desacuerdos y 13 casos sin clase en esa hoja. La decisión de cada caso coincide con la clase almacenada en [val.csv](../val.csv) o [test.csv](../test.csv).

El entrenamiento toma los textos de [train.csv](../train.csv) y los objetivos de [Qwen](../../results/teacher/teacher_outputs.csv). La validación y la prueba leen `etiqueta_humana` de sus particiones. Los resultados guardados corresponden a esa referencia.
