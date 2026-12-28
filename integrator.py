import warnings
import casadi as casADi
import numpy as np
from pellet import PelletModel
from results import to_dataset

# With fewer saved results per period, an oscillation of the fluid is not resolved.
MIN_SAVES_PER_PERIOD = 20


class Integrator:
    def __init__(self, params):
        # Settings of the simulation (see "Parameters").
        self.params = params
        # Model and raw casADi results of the last integration.
        self.model = None
        self.raw = None

    def integrate(self):
        """
        Integrates a pellet with the current settings.

        Returns:
            xr.Dataset: results sorted by time, radius and component (see "results.to_dataset");
                        the raw casADi results are kept in self.raw.
        """
        times = output_times(**self.params.time)
        # Set up the model for the current settings and generate its DAE system (see "PelletModel").
        self.model = PelletModel(self.params)
        warn_if_undersampled(self.model.fluid.frequency, self.params.time['dt_save'])
        DAE, x0, z0 = self.model.assemble()
        # Generate integrator object based on generated DAE system, output times, and integrator options.
        integrator = casADi.integrator('I', self.params.numerics['solver'], DAE, times[0], times, self.params.numerics['options'])
        # Call integrator objects to return results of the integration.
        self.raw = integrator(x0=x0, z0=z0)

        return to_dataset(self.model, times, self.raw['xf'], self.raw['zf'])


def output_times(t_0, t_max, dt_save):
    """
    Times at which results are saved: every dt_save from t_0 on, and t_max. The last interval is shorter
    if dt_save does not divide the simulated time; [s]
    """
    if not (t_max > t_0 and dt_save > 0):
        raise ValueError(f"Need t_max > t_0 and dt_save > 0, got t_0 = {t_0}, t_max = {t_max}, dt_save = {dt_save}.")

    dt = min(dt_save, t_max - t_0)
    # Rounded, since e.g. 1.1 / 0.1 = 11.000000000000002 would otherwise yield 12 intervals.
    intervals = int(np.ceil(round((t_max - t_0) / dt, 9)))
    times = t_0 + dt * np.arange(intervals + 1, dtype=float)
    times[-1] = t_max

    return times


def warn_if_undersampled(frequency, dt_save):
    """Warns if results are saved too rarely to resolve an oscillation of the given frequency [1/s] (0: none)."""
    if frequency == 0:
        return

    saves = round(1 / (frequency * dt_save), 9)
    if saves < MIN_SAVES_PER_PERIOD:
        warnings.warn(
            f"Only {saves:.3g} saved results per period of the fluid boundary condition ({frequency:g} 1/s), "
            f"the oscillation may look distorted or constant. Choose time['dt_save'] <= "
            f"1 / ({MIN_SAVES_PER_PERIOD} * {frequency:g}) = {1 / (MIN_SAVES_PER_PERIOD * frequency):.3g} s.",
            stacklevel=3,
            )
