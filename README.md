# Destilación de conocimiento para clasificación de tickets

**Built with Qwen**

Proyecto del curso Sistemas Inteligentes. El objetivo es transferir el
comportamiento de un modelo profesor a un estudiante compacto y comparar el
aprendizaje con etiquetas duras frente a la destilación con información suave.

## Estado actual

El conjunto de datos contiene 320 tickets reales adaptados al español:
200 para entrenamiento, 40 para validación y 80 para prueba. Los controles
automáticos están aprobados y el equipo todavía debe cerrar la doble revisión
humana. El profesor Qwen dejó 200 etiquetas y vectores congelados para que José
prepare los dos entrenamientos. La auditoría de los 40 casos de validación usa
las etiquetas humanas de origen como referencia provisional.

## Documentación

- [Datos y reproducción](data/README.md)
- [Guía de anotación](data/labeling_guide.md)
- [Fuente, licencia y atribución](data/ATTRIBUTION.md)
- [Método del profesor, reproducción y entrega a José](docs/profesor.md)
- [Notebook del equipo](notebooks/solPE2_miguel-sanchez_renzo-ccente_jose-pereda_arnol-condori.ipynb)
