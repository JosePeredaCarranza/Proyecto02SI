"""CE + T² KL(profesor || estudiante) desde cuatro scores crudos."""
import math


def kd_loss(student_logits, hard_labels, teacher_scores, *, temperature=2.0, alpha=0.5):
    import torch
    import torch.nn.functional as F
    if not math.isfinite(temperature) or temperature <= 0 or not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("T debe ser finita y >0; alpha debe estar en [0,1].")
    if student_logits.ndim != 2 or student_logits.shape[1] != 4 or student_logits.shape[0] == 0:
        raise ValueError("logits deben tener shape [batch>0,4].")
    if teacher_scores.shape != student_logits.shape or hard_labels.shape != student_logits.shape[:1]:
        raise ValueError("Shapes incompatibles para scores/labels.")
    if not student_logits.is_floating_point() or not teacher_scores.is_floating_point():
        raise ValueError("Logits y scores deben ser flotantes.")
    if teacher_scores.device != student_logits.device or hard_labels.device != student_logits.device:
        raise ValueError("Logits, scores y labels deben estar en el mismo dispositivo.")
    if hard_labels.dtype != torch.long or (hard_labels < 0).any() or (hard_labels > 3).any():
        raise ValueError("Labels deben ser long en 0..3.")
    if not torch.isfinite(student_logits).all() or not torch.isfinite(teacher_scores).all():
        raise ValueError("Logits/scores no finitos.")
    # Desconectar profesor: solo el estudiante recibe gradientes.
    # Promover FP16/BF16 a FP32 y conservar FP64 para verificaciones numéricas.
    student = student_logits if student_logits.dtype == torch.float64 else student_logits.float()
    teacher = teacher_scores.detach().to(dtype=student.dtype)
    teacher_log_probs = F.log_softmax(teacher / temperature, dim=-1)
    student_log_probs = F.log_softmax(student / temperature, dim=-1)
    ce = F.cross_entropy(student, hard_labels)
    kl = F.kl_div(student_log_probs, teacher_log_probs, reduction="batchmean", log_target=True)
    return alpha * ce + (1 - alpha) * temperature**2 * kl
