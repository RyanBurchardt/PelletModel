"""
Regression test of the pellet model ("golden master").

For a set of model configurations, the DAE residuals (ODE and algebraic equations) are evaluated at the
initial state and at randomly perturbed states, and a short integration is carried out. The results are
compared with reference values stored in "regression_reference.npz".

Run the test (from the project folder):
    python3 -m unittest discover tests

After a deliberate change of the model equations, record new reference values:
    python3 tests/test_regression.py --record
"""
import contextlib
import io
import itertools
import os
import sys
import unittest

import casadi as casADi
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)
from parameters import Parameters
from pellet import PelletModel

REFERENCE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'regression_reference.npz')

R_STEPS = 6

# (isothermal, diff_model, boundary, shape factor n, number of components)
CASES = (
    [(iso, model, boundary, 2, 5)
     for iso, model in itertools.product([False, True], ['DGM', 'BFM', 'WB'])
     for boundary in ['steady', 'wave', 'smooth step', 'square wave', 'steps']]
    + [(iso, model, boundary, n, nr_comp)
       for iso, model, boundary in [(False, 'DGM', 'wave'), (True, 'WB', 'steps'), (False, 'BFM', 'square wave')]
       for n, nr_comp in [(0, 5), (0, 4), (1, 5), (1, 4), (2, 4)]]
    )

# Short integrations, which also check the consistency of the initial values.
INTEGRATION_CASES = [case for case in CASES if case[2] in ('steady', 'wave') and case[3:] == (2, 5)]


def case_key(case):
    return '|'.join(map(str, case))


def build_params(isothermal, diff_model, boundary, n, nr_comp):
    params = Parameters()
    params.isothermal = isothermal
    params.diff_model = diff_model
    params.fluid['boundary'] = boundary
    params.particle['n'] = n
    params.numerics['r_steps'] = R_STEPS
    if nr_comp == 4:
        params.components = ['A', 'B', 'C', 'D']
        params.BC['x_0_i'] = [0.25, 0.6, 0.1]
    return params


def assemble(params):
    with contextlib.redirect_stdout(io.StringIO()):
        return PelletModel(params).assemble()


def residuals(case):
    """ODE and algebraic residuals at the initial state and at perturbed states, for several times."""
    DAE, x0, z0 = assemble(build_params(*case))
    f = casADi.Function('f', [DAE['x'], DAE['z'], DAE['t']], [DAE['ode'], DAE['alg']])
    x0, z0 = np.array(x0).ravel(), np.array(z0).ravel()
    rng = np.random.default_rng(0)

    results = []
    for t in [0.0, 0.13, 1.7]:
        for scale in [0.0, 1e-3]:
            ode, alg = f(x0 * (1 + scale * rng.standard_normal(x0.size)),
                         z0 * (1 + scale * rng.standard_normal(z0.size)), t)
            results += [np.array(ode).ravel(), np.array(alg).ravel()]

    return np.concatenate(results)


def integrate(case):
    """States after a short integration."""
    params = build_params(*case)
    DAE, x0, z0 = assemble(params)
    options = dict(params.numerics['options'], abstol=1e-10, reltol=1e-10)
    res = casADi.integrator('I', params.numerics['solver'], DAE, 0, 0.2, options)(x0=x0, z0=z0)
    return np.concatenate([np.array(res['xf']).ravel(), np.array(res['zf']).ravel()])


def compute_all():
    results = {case_key(case): residuals(case) for case in CASES}
    results.update({case_key(case) + '|integration': integrate(case) for case in INTEGRATION_CASES})
    return results


class RegressionTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.reference = np.load(REFERENCE_FILE)

    def test_residuals(self):
        # Residuals depend on the floating point evaluation only: agreement up to rounding errors.
        for case in CASES:
            with self.subTest(case=case_key(case)):
                np.testing.assert_allclose(residuals(case), self.reference[case_key(case)], rtol=1e-10, atol=1e-12)

    def test_integration(self):
        # Integration results depend on the adaptive step size control: agreement within the solver tolerance.
        for case in INTEGRATION_CASES:
            key = case_key(case) + '|integration'
            with self.subTest(case=key):
                np.testing.assert_allclose(integrate(case), self.reference[key], rtol=1e-7, atol=1e-8)


if __name__ == '__main__':
    if '--record' in sys.argv:
        np.savez(REFERENCE_FILE, **compute_all())
        print('Reference values written to', REFERENCE_FILE)
    else:
        unittest.main()
