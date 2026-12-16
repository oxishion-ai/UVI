import math
import unittest

from shion_gpu.numerics import SMOKE_STEPS, UpdateGate


class NumericalGateTests(unittest.TestCase):
    def test_exact_five_verified_steps_and_resume(self):
        gate = UpdateGate()
        for step in range(1, SMOKE_STEPS + 1):
            gate.loss(0.1)
            gate.loss(0.4)
            gate.before([1e-4, 2e-4], 0.3)
            row = gate.after(skipped=False, delta=0.01)
            self.assertEqual(row, {"step": step, "loss_min": 0.1, "loss_max": 0.4,
                                   "learning_rate": 1e-4, "grad_norm": 0.3,
                                   "adapter_max_delta": 0.01})
            if step < SMOKE_STEPS:
                with self.assertRaises(RuntimeError):
                    gate.require(step)
        gate.require(5)
        gate.start(25)
        gate.loss(0.2)
        gate.before([1e-5], 0.5)
        self.assertEqual(gate.after(skipped=False, delta=0.01)["step"], 26)
        gate.require(26)

    def test_fail_closed_before_optimizer(self):
        for loss in (math.nan, math.inf, -math.inf):
            with self.subTest(loss=loss), self.assertRaisesRegex(RuntimeError, "perte brute"):
                UpdateGate().loss(loss)
        for rates, norm in (([0.0], 1), ([0.1, math.nan], 1), ([0.1], math.inf),
                            ([0.1], math.nan), ([0.1], 0), ([], 1)):
            with self.subTest(rates=rates, norm=norm):
                gate = UpdateGate()
                gate.loss(0.1)
                with self.assertRaises(RuntimeError):
                    gate.before(rates, norm)
                self.assertEqual(gate.steps, 0)
        with self.assertRaises(RuntimeError):
            UpdateGate().before([0.1], 1)

    def test_no_change_nan_and_skips_do_not_count(self):
        for skipped, delta in ((True, 1), (False, 0), (False, math.nan), (False, math.inf)):
            with self.subTest(skipped=skipped, delta=delta):
                gate = UpdateGate()
                gate.loss(0.1)
                gate.before([0.1], 1)
                with self.assertRaises(RuntimeError):
                    gate.after(skipped=skipped, delta=delta)
                self.assertEqual(gate.steps, 0)
                with self.assertRaises(RuntimeError):
                    gate.require(0)
