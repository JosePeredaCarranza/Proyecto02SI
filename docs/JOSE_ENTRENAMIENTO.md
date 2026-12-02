# Entrenamiento de los estudiantes

**José Pereda.** Los dos DistilBERT multilingües partieron de los mismos pesos y se entrenaron en CPU con los mismos 200 tickets, semilla 42 y tres épocas. Cada corrida completó 75 pasos y guardó la última época fijada. [Configuración](../configs/training.yaml) · [Verificación de checkpoints](../results/student/verification.json)

## Qué aprende cada estudiante

- **Etiquetas duras.** Entropía cruzada (CE) con la clase de mayor logit de Qwen.
- **Destilación (KD).** CE con esa clase y divergencia KL desde la distribución del profesor hacia la del estudiante. Se usa la misma temperatura para ambos.

```text
L = α · CE + (1 − α) · T² · KL(p_profesor,T || p_estudiante,T)
T = 2, α = 0,5
```

El entrenamiento toma los logits crudos en orden A/B/C/D de las [salidas docentes](../results/teacher/teacher_outputs.csv). Aplica la temperatura una vez por distribución y verifica los hashes de entrada.

## Repetir

```powershell
python -m pip install -r requirements-student.txt
python -X utf8 -m src.train_hard --fixed-epochs --output tmp/replica-hard
python -X utf8 -m src.train_kd --fixed-epochs --output tmp/replica-kd
python -X utf8 -m src.compare_runs --hard tmp/replica-hard --kd tmp/replica-kd
```

Usa directorios de salida nuevos. Si falta el modelo base en caché, añade `--allow-download` a cada entrenamiento. Usa `--dry-run` para validar los insumos sin cargar modelos.

[Modelos publicados](https://github.com/JosePeredaCarranza/Proyecto02SI/releases/tag/pe2-students-v1) · [Comparación final](../results/eval_test/metrics.csv) · [Referencia de destilación](https://arxiv.org/abs/1503.02531)
