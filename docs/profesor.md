# Modelo profesor

**Renzo Ccente.** Qwen2.5-3B-Instruct en GGUF Q5_K_M se ejecutó en CPU. La [configuración](../configs/teacher.json) fija el prompt, la revisión, el SHA-256 de los pesos y seis hilos.

## Cómo se obtienen las etiquetas

1. Qwen recibe el texto del ticket con las cuatro definiciones de servicio. Se comprueba que cada continuación A/B/C/D añada un solo token.
2. Se extraen los cuatro logits del siguiente token. La letra de mayor logit es la etiqueta dura. El softmax de esos logits con `T=2` da las preferencias relativas entre las cuatro clases.
3. El manifiesto enlaza cada salida con los IDs y los hashes de entrada. Se reutiliza en memoria el prefijo común del prompt.

Los estudiantes reciben las **200 salidas de entrenamiento**. Las 40 salidas de validación sirven para la auditoría del profesor. La prueba final usa el mismo modelo y prompt sobre 80 tickets.

- [Etiquetas de entrenamiento](../results/teacher/teacher_outputs.csv) · [Manifiesto de entrenamiento y validación](../results/teacher/inference_manifest.json)
- [Predicciones de prueba](../results/teacher_test/test_outputs.csv) · [Manifiesto de prueba](../results/teacher_test/inference_manifest.json)

## Verificar o repetir entrenamiento y validación

```powershell
python -m src.teacher verify
python -m src.teacher_audit
```

Para generar de nuevo los logits, instala `requirements-teacher.txt` en un entorno separado de Python 3.12 o 3.13 y guarda el GGUF fijado en `tmp/`.

```powershell
python -m src.teacher score --model tmp/qwen2.5-3b-instruct-q5_k_m.gguf --output tmp/teacher-replica
```

El 20/11/2026 se usó Codex (GPT-6) para implementar este bloque y preparar pruebas y borradores de documentación. La corrida local, los IDs y los hashes respaldan la verificación.

[Qwen 3B GGUF](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF) · [llama-cpp-python 0.3.19](https://github.com/abetlen/llama-cpp-python/tree/v0.3.19)
