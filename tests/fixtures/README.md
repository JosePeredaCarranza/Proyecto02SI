# Fixtures FICTICIOS del bloque de José

10 textos de entrenamiento y 4 de validación escritos para probar la tubería.
No son el dataset de Miguel, etiquetas humanas ni salidas reales de Qwen.
No hay archivo test: el entrenamiento solo debe abrir train y val.

`teacher_outputs.csv` contiene scores manuales de prueba y softmax a T=1;
`model_id=fixture/manual-scores`, `score_method=fixture_manual_scores`.
Los valores simulan el contrato; no describen calibración ni desempeño docente.

Las categorías reproducen provisionalmente `data/categories.json` de la entrega
de Miguel revisada en GitHub (commit 083af9a955bcf3c747962fe789c184ed637f5636).
El experimento real debe usar el archivo que confirme el equipo.

`training-smoke.yaml` utiliza un embedding de 16 dimensiones con pooling y capa
lineal. No es DistilBERT ni cuenta como modelo destilado del PE2. Los checkpoints
y métricas generados bajo `results/smoke/` sirven exclusivamente como evidencia
de funcionamiento del código.
