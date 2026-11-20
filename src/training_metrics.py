"""Métricas internas para seleccionar época exclusivamente con validación.

La evaluación final y sus figuras pertenecen al bloque de Arnol.
"""
from .data_contracts import LABELS


def validation_metrics(gold, predicted):
    if not gold or len(gold) != len(predicted):
        raise ValueError("Gold/predicciones deben tener igual longitud no vacía.")
    if any(x not in LABELS for x in (*gold, *predicted)):
        raise ValueError("Etiqueta desconocida en validación.")
    f1 = {}
    for label in LABELS:
        tp = sum(a == label and b == label for a, b in zip(gold, predicted))
        fp = sum(a != label and b == label for a, b in zip(gold, predicted))
        fn = sum(a == label and b != label for a, b in zip(gold, predicted))
        denominator = 2 * tp + fp + fn
        f1[label] = 2 * tp / denominator if denominator else 0.0
    return {"accuracy": sum(a == b for a, b in zip(gold, predicted)) / len(gold),
            "f1_macro": sum(f1.values()) / 4, "f1_per_class": f1,
            "count": len(gold), "absent_class_policy": "F1=0; macro sobre A/B/C/D"}
