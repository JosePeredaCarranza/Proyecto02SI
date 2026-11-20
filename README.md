# Destilación de conocimiento para clasificación de tickets

**Built with Qwen**

Proyecto del curso Sistemas Inteligentes. El objetivo es transferir el
comportamiento de un modelo profesor a un estudiante compacto y comparar el
aprendizaje con etiquetas duras frente a la destilación con información suave.

## Estado actual

El conjunto de datos contiene 320 tickets reales adaptados al español:
200 para entrenamiento, 40 para validación y 80 para prueba. Los controles
automáticos están aprobados y el equipo todavía debe cerrar la doble revisión
humana. El profesor Qwen dejó 200 etiquetas y vectores congelados y José completó
tres épocas de entrenamiento en CPU para ambos estudiantes. El notebook registra
la comparación antes y después del entrenamiento en los mismos 40 tickets de
validación, con las etiquetas del corpus de origen como referencia provisional.

## Documentación

- [Datos y reproducción](data/README.md)
- [Guía de anotación](data/labeling_guide.md)
- [Fuente, licencia y atribución](data/ATTRIBUTION.md)
- [Método del profesor, reproducción y entrega a José](docs/profesor.md)
- [Entrenamiento de José y resultados de validación](docs/JOSE_ENTRENAMIENTO.md)
- [Notebook del equipo](notebooks/solPE2_miguel-sanchez_renzo-ccente_jose-pereda_arnol-condori.ipynb)
