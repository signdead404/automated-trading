import unittest

import numpy as np
from sklearn.linear_model import LogisticRegression

from walk_forward import calibration_input
from walk_forward_calibration_exploration import constrained_sigmoid


class ConstrainedSigmoidTests(unittest.TestCase):
    def test_feasible_slope_reuses_the_current_sigmoid_exactly(self):
        raw = np.array([.1, .2, .4, .6, .8, .9])
        actual = np.array([0, 0, 0, 1, 1, 1])
        calibrator = LogisticRegression().fit(calibration_input(raw), actual)
        probabilities, slope, intercept = constrained_sigmoid(calibrator, actual, raw)
        self.assertGreater(slope, 0)
        self.assertEqual(intercept, calibrator.intercept_[0])
        np.testing.assert_array_equal(probabilities, calibrator.predict_proba(calibration_input(raw))[:, 1])

    def test_infeasible_slope_uses_zero_and_calibration_prevalence(self):
        raw = np.array([.1, .2, .4, .6, .8, .9])
        actual = np.array([1, 1, 0, 0, 0, 0])
        calibrator = LogisticRegression().fit(calibration_input(raw), actual)
        self.assertLess(calibrator.coef_[0, 0], 0)
        probabilities, slope, intercept = constrained_sigmoid(calibrator, actual, raw)
        self.assertEqual(slope, 0)
        self.assertAlmostEqual(intercept, np.log(.5))
        np.testing.assert_allclose(probabilities, actual.mean())
