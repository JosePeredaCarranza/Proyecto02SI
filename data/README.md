# Datos del PE2

| Archivo | Tickets | Uso |
| --- | ---: | --- |
| [train.csv](train.csv) | 200 | Ajuste de los estudiantes con las etiquetas de Qwen |
| [val.csv](val.csv) | 40 | Validación |
| [test.csv](test.csv) | 80 | Evaluación final |

El reparto por categoría original es de 50 tickets para entrenamiento, 10 para validación y 20 para prueba. Los tickets similares detectados se agruparon en la misma partición.

- [Categorías y criterios](labeling_guide.md) y [mapeo A/B/C/D](categories.json).
- [Atribución y cambios](ATTRIBUTION.md) y [procedencia por ticket](provenance.csv).
- [Manifiesto con hashes](dataset_manifest.json) y [controles de calidad](quality_report.json).
- Las [salidas docentes](../results/teacher/teacher_outputs.csv) se guardan aparte y se vinculan por ID y hash de texto.

## Reproducir los datos

Desde la raíz de una copia de trabajo, ejecuta lo siguiente. La descarga requiere Internet.

```powershell
python -X utf8 scripts/download_source.py
python -X utf8 scripts/audit_source.py
python -X utf8 scripts/build_dataset.py
python -X utf8 scripts/validate_dataset.py
```

Los originales se guardan en `data/raw/zenodo_7648117/`. La selección usa la semilla 20261118. Compara los hashes de los CSV reconstruidos con el manifiesto.
