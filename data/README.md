# Datos del PE2

Estado: **datos y particiones preparados; revisión del equipo pendiente**.

Se prepararon 320 tickets de origen real, adaptados al español, con 200 registros
de entrenamiento, 40 de validación y 80 de prueba. Cada clase aporta 50/10/20.
La adaptación al español fue asistida por IA y está pendiente de revisión humana.
El etiquetado docente corresponde a la siguiente etapa del proyecto.

## Fuente primaria y categorías

Fuente: Leonardo Santiago Benitez Pereira, *Classification of IT Support Tickets*,
Zenodo, versión v2, DOI [10.5281/zenodo.7648117](https://doi.org/10.5281/zenodo.7648117).
Licencia: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
El registro primario documenta tickets de una empresa y clasificación por tres
profesionales. Se verificaron los cuatro archivos X/y contra el MD5 del editor;
también se registró SHA-256. No se descargaron ni ejecutaron sus modelos o pickles.

| Código | Categoría del proyecto | Etiqueta humana original |
|---|---|---|
| A | Identidad y cuentas de dominio | Active Directory |
| B | Archivos y carpetas compartidas | Fileservice |
| C | Correo y colaboración Microsoft 365 | O365 |
| D | Software y aplicaciones generales | Software |

**Cambio explícito respecto del plan previo:** estas cuatro clases sustituyen
acceso/redes/software/hardware. Se priorizó el uso de datos reales
verificables; se conservaron cuatro etiquetas humanas del corpus en lugar de
atribuir categorías nuevas a tickets con IA. La guía del profesor permite escoger
la tarea y no impone esas cuatro categorías particulares ni español como idioma.
Los tamaños 200/40/80 pertenecen al diseño del equipo, no a una exigencia exacta del profesor.

## Archivos

- `train.csv`: 200 entradas para el etiquetado docente. Etiquetas docentes y humanas vacías.
- `val.csv`, `test.csv`: 40 y 80 entradas. `etiqueta_humana` procede de la fuente,
  transferida al texto adaptado, y requiere confirmación del equipo antes del cierre.
- `labeling_guide.md`: tarea, inclusiones, exclusiones, casos reales frontera y anotación.
- `provenance.csv`: vínculo por ID con el archivo X/y original, etiqueta original y hashes.
- `source_receipt.json`: URLs, tamaños, licencia y checksums de la descarga.
- `source_audit.json`: recuentos del corpus completo y duplicados originales.
- `selection_decisions.csv`: decisiones y exclusiones por ID de las cuatro categorías.
- `translations_es.json`: banco de adaptaciones por ID; incluye candidatos de reserva.
- `curation_exclusions.json`: exclusiones editoriales explícitas por falta de contexto.
- `selection_policy.json`: política de selección y agrupación.
- `near_duplicate_edges.csv`: pares detectados y regla de agrupación.
- `dataset_manifest.json`: particiones, estado de revisión y hashes del paquete.
- `quality_report.json`: resultado de los controles automáticos.
- `review/`: dos hojas independientes de anotación y una de adjudicación, pendientes de completar.
- `ATTRIBUTION.md`: autoría, licencia, cambios y limitaciones de uso.

La etiqueta fuente de entrenamiento solo aparece en la procedencia, para auditoría.
No debe proporcionarse al profesor dentro del prompt ni usarse como sustituto de
sus salidas. Para desarrollar prompts, usar entrenamiento o validación; reservar
prueba hasta haber cerrado el sistema.

## Reproducción en Windows

Python 3.10 o superior; todos los scripts usan exclusivamente la biblioteca estándar.
La descarga necesita Internet, el resto funciona localmente. Ejecutar desde la raíz:

```powershell
py -X utf8 scripts/download_source.py
py -X utf8 scripts/audit_source.py
py -X utf8 scripts/build_dataset.py
py -X utf8 scripts/validate_dataset.py
py -X utf8 -m unittest discover -s tests -v
```

Los cuatro CSV originales se guardan en `data/raw/zenodo_7648117/`, ignorado por Git.
El muestreo es determinista y agrupado, con semilla 20261118. Los CSV resultantes
deben conservar sus hashes al repetir la construcción; las marcas de tiempo del
manifest cambian. No se sobrescriben las hojas de revisión si ya existen.

## Cierre humano

Seguir `review/README.md`. Después de completar las dos revisiones y resolver
todos los casos, ejecutar:

```powershell
py -X utf8 scripts/apply_team_review.py
py -X utf8 scripts/validate_dataset.py --require-team-review
```

Actualmente el segundo comando indica que la revisión está pendiente. Tras el
cierre se impide reconstruir encima del dataset aprobado. Los cambios requieren
una nueva versión.

Las salidas de Qwen se guardan por separado en `results/teacher/` y se enlazan
por ID y hash de texto. Los campos docentes vacíos y los controles de este
directorio corresponden al paquete base de datos. La referencia para validar y
probar los modelos quedará fijada al aplicar la doble revisión humana.
[Método, resultados docentes y contrato de entrenamiento](../docs/profesor.md).
