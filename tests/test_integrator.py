"""
Test of the output times and of the warning for unresolved oscillations ("integrator").

Run (from the project folder):
    python3 -m unittest discover tests
"""
import contextlib
import io
import os
import sys
import unittest
import warnings

import numpy as np

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)
from boundary import FluidBoundary
from integrator import Integrator, output_times, warn_if_undersampled
from parameters import Parameters


class OutputTimesTest(unittest.TestCase):

    def test_grid(self):
        for args, expected in [
            ((0, 1, 0.25), [0, 0.25, 0.5, 0.75, 1]),
            ((4, 5, 0.5), [4, 4.5, 5]),
            ((0, 1, 0.3), [0, 0.3, 0.6, 0.9, 1]),       # shorter last interval
            ((0, 5.5, 2), [0, 2, 4, 5.5]),              # integer settings
            ((0, 1.1, 0.1), np.linspace(0, 1.1, 12)),   # 1.1 / 0.1 > 11 in floating point
            ((0, 1, 7), [0, 1]),
            ((0, 1, np.inf), [0, 1]),
            ]:
            with self.subTest(args=args):
                times = output_times(*args)
                np.testing.assert_allclose(times, expected, rtol=1e-14)
                self.assertEqual((times[0], times[-1]), args[:2])

    def test_invalid_settings(self):
        for args in [(0, 0, 0.1), (1, 0, 0.1), (0, 1, 0), (0, 1, -1), (0, 1, np.nan)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                output_times(*args)

    def test_unknown_setting(self):
        params = Parameters()
        params.time['fps'] = 5
        with self.assertRaisesRegex(TypeError, 'fps'):
            Integrator(params).integrate()

    def test_times_label_the_saved_states(self):
        # The fluid is known analytically: its saved values must belong to the times in "t".
        params = Parameters()
        params.fluid['boundary'] = 'wave'
        params.numerics['r_steps'] = 4
        params.time.update(t_max=0.1, dt_save=0.03)
        with contextlib.redirect_stdout(io.StringIO()):
            ds = Integrator(params).integrate()
        np.testing.assert_allclose(ds.t, [0, 0.03, 0.06, 0.09, 0.1])
        np.testing.assert_allclose(ds.T_fluid, params.BC['T_0'] + params.fluid['T_amp'] * np.sin(2 * np.pi * ds.t), rtol=1e-9)


class ResolutionWarningTest(unittest.TestCase):

    def warns(self, frequency, dt_save):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            warn_if_undersampled(frequency, dt_save)
        return len(caught) == 1

    def test_threshold(self):
        for frequency in (0.3, 1, 3, 7):
            self.assertFalse(self.warns(frequency, 1 / (20 * frequency)))
            self.assertTrue(self.warns(frequency, 1 / (19.9 * frequency)))
        self.assertFalse(self.warns(0, 100))

    def test_frequency_of_the_boundary(self):
        def frequency(boundary, isothermal=False, **fluid):
            params = Parameters()
            params.isothermal = isothermal
            params.fluid.update(boundary=boundary, x_freq=1, T_freq=3, **fluid)
            return FluidBoundary(params).frequency

        for boundary in ('wave', 'square wave'):
            self.assertEqual(frequency(boundary), 3)
            self.assertEqual(frequency(boundary, isothermal=True), 1)
            self.assertEqual(frequency(boundary, T_amp=0), 1)
        for boundary in ('steady', 'smooth step', 'steps'):
            self.assertEqual(frequency(boundary), 0)


if __name__ == '__main__':
    unittest.main()
