"""
Test of the sorting of the integration results into an xarray Dataset ("results.to_dataset").

The sorted values are compared with the documented order of the DAE variables (readme, "Reading the
results"), which is reconstructed here independently by index arithmetic.

Run (from the project folder):
    python3 -m unittest discover tests
"""
import contextlib
import io
import json
import os
import sys
import unittest

import numpy as np

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)
from parameters import Parameters
from integrator import Integrator

R_STEPS = 4


def run(isothermal, diff_model, nr_comp=5):
    params = Parameters()
    params.isothermal = isothermal
    params.diff_model = diff_model
    params.fluid['boundary'] = 'wave'
    params.numerics['r_steps'] = R_STEPS
    params.fluid.update(x_freq=0.25, T_freq=0.25)
    params.time.update(t_max=0.4, dt_save=0.2)
    if nr_comp == 4:
        params.components = ['A', 'B', 'C', 'D']
        params.BC['x_0_i'] = [0.25, 0.6, 0.1]
    integrator = Integrator(params)
    with contextlib.redirect_stdout(io.StringIO()):
        ds = integrator.integrate()
    return params, integrator, ds


def documented_order(params, isothermal, c_t_is_state, xf, zf):
    """Node values (T, c_t or None, x_i) per time from the flat vectors, in the order given in the readme."""
    N = R_STEPS
    nc = len(params.components)
    fields = (['T'] if not isothermal else []) + (['c_t'] if c_t_is_state else []) + [f'x_{i}' for i in range(nc - 1)]
    nf = len(fields)
    xf, zf = np.array(xf), np.array(zf)

    values = {}
    for k, name in enumerate(fields):
        cells = xf[k * N:(k + 1) * N, :]
        surface = zf[N + k, :]
        fluid = zf[N + nf + 1 + k, :]
        values[name] = np.vstack([cells, surface, fluid]).T        # t x nodes
    values[f'x_{nc - 1}'] = np.vstack([zf[:N, :], zf[N + nf], zf[N + 2 * nf + 1]]).T

    x_i = np.stack([values[f'x_{i}'] for i in range(nc)], axis=1)  # t x comp x nodes
    return values.get('T'), values.get('c_t'), x_i


class ResultsTest(unittest.TestCase):

    def check_case(self, isothermal, diff_model, nr_comp=5):
        params, integrator, ds = run(isothermal, diff_model, nr_comp)
        model = integrator.model
        nt = len(ds.t)

        # Dimensions and coordinates.
        self.assertEqual(dict(ds.sizes), {'t': nt, 'xi': R_STEPS + 1, 'component': nr_comp})
        np.testing.assert_allclose(ds.t, np.linspace(0, 0.4, 3))
        self.assertEqual(list(ds.component.values), params.components)
        self.assertEqual(ds.xi.values[-1], 1.0)
        self.assertEqual(list(ds.location.values), ['cell'] * R_STEPS + ['surface'])

        # Agreement with the documented order of the flat result vectors.
        T, c_t, x_i = documented_order(params, isothermal, model.c_t_is_state, integrator.raw['xf'], integrator.raw['zf'])
        T_all = np.column_stack([ds.T, ds.T_fluid])
        c_t_all = np.column_stack([ds.c_t, ds.c_t_fluid])
        x_all = np.concatenate([ds.x, ds.x_fluid.values[:, :, None]], axis=2)

        np.testing.assert_array_equal(x_all, x_i)
        if isothermal:
            np.testing.assert_array_equal(T_all, params.BC['T_0'])
        else:
            np.testing.assert_array_equal(T_all, T)
        if model.c_t_is_state:
            np.testing.assert_array_equal(c_t_all, c_t)
        else:
            # 'WB': c_t * M_fl is constant at constant pressure.
            M = np.array([model.mixture.M_fl(x_all[k, :, j]) for k in range(nt) for j in range(R_STEPS + 2)], dtype=float)
            ref = model.ideal_gas_c_t(params.BC['T_0']) * float(model.mixture.M_fl(model.x_0_full()))
            np.testing.assert_allclose(c_t_all.ravel() * M.ravel(), ref, rtol=1e-12)

        # Physical consistency: closure of the molar fractions, initial state.
        np.testing.assert_allclose(ds.x.sum('component'), 1, rtol=1e-10)
        np.testing.assert_allclose(ds.x_fluid.isel(t=0), model.x_0_full(), rtol=1e-10, atol=1e-14)

    def test_non_isothermal_DGM(self):
        self.check_case(False, 'DGM')

    def test_isothermal_BFM(self):
        self.check_case(True, 'BFM')

    def test_non_isothermal_WB(self):
        self.check_case(False, 'WB')

    def test_isothermal_WB_four_components(self):
        self.check_case(True, 'WB', nr_comp=4)

    def test_settings_attribute(self):
        from results import settings
        params, _, ds = run(False, 'DGM')
        self.assertEqual(settings(ds)['components'], params.components)

    def test_numpy_settings(self):
        params = Parameters()
        params.numerics['r_steps'] = np.int64(R_STEPS)
        params.particle['r_max'] = np.float32(1e-3)
        params.BC['x_0_i'] = np.array(params.BC['x_0_i'])
        params.isothermal = np.bool_(True)

        stored = json.loads(json.dumps(params.settings()))
        self.assertEqual(stored['numerics']['r_steps'], R_STEPS)
        self.assertEqual(stored['particle']['r_max'], float(np.float32(1e-3)))
        self.assertEqual(stored['BC']['x_0_i'], Parameters().BC['x_0_i'])
        self.assertIs(stored['isothermal'], True)


if __name__ == '__main__':
    unittest.main()
