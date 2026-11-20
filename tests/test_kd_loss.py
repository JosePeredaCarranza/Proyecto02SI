import math
import unittest

import torch
import torch.nn.functional as F

from src.losses import kd_loss


class KDLossTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.student = torch.tensor([[1.2, -0.3, 0.8, -1.1], [-0.5, 1.6, 0.2, 0.4]], dtype=torch.float64)
        self.teacher = torch.tensor([[0.1, 1.3, -0.6, 0.7], [2.0, 0.1, 0.6, -0.9]], dtype=torch.float64)
        self.labels = torch.tensor([1, 0])

    def test_against_independent_scalar_formula(self):
        temperature, alpha = 2.0, 0.35
        def log_probs(values, t):
            scaled = [v/t for v in values]
            m = max(scaled)
            log_z = m + math.log(sum(math.exp(v-m) for v in scaled))
            return [v-log_z for v in scaled]
        expected = 0.0
        for s, t, label in zip(self.student.tolist(), self.teacher.tolist(), self.labels.tolist()):
            ls, lt = log_probs(s, temperature), log_probs(t, temperature)
            ce = -log_probs(s, 1)[label]
            kl = sum(math.exp(p) * (p-q) for p, q in zip(lt, ls))
            expected += alpha*ce + (1-alpha)*temperature**2*kl
        actual = kd_loss(self.student, self.labels, self.teacher, temperature=temperature, alpha=alpha)
        self.assertAlmostEqual(actual.item(), expected/2, places=12)

    def test_alpha_one_is_cross_entropy(self):
        torch.testing.assert_close(kd_loss(self.student, self.labels, self.teacher, alpha=1),
                                   F.cross_entropy(self.student, self.labels), rtol=0, atol=0)

    def test_equal_distributions_have_zero_kl(self):
        self.assertAlmostEqual(kd_loss(self.student, self.labels, self.student, alpha=0).item(), 0, places=12)

    def test_uniform_teacher_and_student_have_zero_kl(self):
        zeros = torch.zeros_like(self.student)
        self.assertAlmostEqual(kd_loss(zeros, self.labels, zeros, alpha=0).item(), 0, places=12)

    def test_repeating_batch_does_not_scale_loss(self):
        one = kd_loss(self.student, self.labels, self.teacher)
        two = kd_loss(self.student.repeat(2, 1), self.labels.repeat(2), self.teacher.repeat(2, 1))
        torch.testing.assert_close(one, two)

    def test_only_student_receives_finite_gradients(self):
        student = self.student.clone().requires_grad_()
        teacher = self.teacher.clone().requires_grad_()
        kd_loss(student, self.labels, teacher).backward()
        self.assertTrue(torch.isfinite(student.grad).all())
        self.assertGreater(student.grad.abs().sum().item(), 0)
        self.assertIsNone(teacher.grad)

    def test_extreme_scores_are_stable(self):
        student = torch.tensor([[10000., -10000., 0., 1.]], requires_grad=True)
        teacher = torch.tensor([[-10000., 10000., 0., 1.]])
        for t in (1, 2, 4):
            loss = kd_loss(student, torch.tensor([1]), teacher, temperature=t)
            self.assertTrue(torch.isfinite(loss))
            gradient, = torch.autograd.grad(loss, student)
            self.assertTrue(torch.isfinite(gradient).all())

    def test_half_precision_is_promoted(self):
        loss = kd_loss(self.student.half(), self.labels, self.teacher.half())
        self.assertEqual(loss.dtype, torch.float32)
        self.assertTrue(torch.isfinite(loss))

    def test_invalid_inputs_are_rejected(self):
        for kwargs in ({"temperature": 0}, {"temperature": float("nan")}, {"alpha": -0.1}, {"alpha": float("inf")}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                kd_loss(self.student, self.labels, self.teacher, **kwargs)
        for s, labels, t in (
            (self.student[:, :3], self.labels, self.teacher),
            (self.student[:0], self.labels[:0], self.teacher[:0]),
            (self.student, self.labels.float(), self.teacher),
            (self.student, torch.tensor([4, 0]), self.teacher),
            (self.student, self.labels, torch.full_like(self.teacher, float("nan"))),
        ):
            with self.subTest(shape=s.shape, labels=labels), self.assertRaises(ValueError):
                kd_loss(s, labels, t)


if __name__ == "__main__":
    unittest.main()
