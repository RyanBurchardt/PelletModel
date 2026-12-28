"""
State of the fluid around the pellet over time. The type of the boundary condition is chosen with
"Parameters.fluid['boundary']": 'steady', 'wave', 'smooth step', 'square wave' or 'steps'.
"""
import casadi as casADi
import numpy as np
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Signal:
    """Deviation of a fluid property from its base value over time."""
    deviation: Callable    # Function of the time t [s].
    frequency: float = 0   # Periods per second, 0 if the signal does not oscillate; [1/s]


STEADY = Signal(lambda t: 0)


def make_signal(boundary, amp, freq, steps, steepness):
    """
    The signal of the given boundary type.

    Args:
        boundary (str): type of the boundary condition
        amp (float): amplitude for 'wave', 'smooth step', 'square wave'
        freq (float): frequency for 'wave', 'square wave' [1/s]; switching time for 'smooth step' [s]
        steps (list): tuples (amplitude, starting time [s]) for 'steps'
        steepness (float): steepness of the tanh approximation of steps
    """
    def heaviside(t):
        return 0.5 * (1 + casADi.tanh(steepness * t))

    def sine(t):
        return casADi.sin(2 * casADi.pi * freq * t)

    def series_of_steps(t):
        deviation = 0
        for step_amp, t_step in steps:
            H = heaviside(t - t_step)
            deviation = (1 - H) * deviation + H * step_amp
        return deviation

    match boundary:
        case 'steady':
            return STEADY
        case 'wave':
            return Signal(lambda t: amp * sine(t), frequency=freq if amp else 0)
        case 'square wave':
            # Steep square wave, approximated by the tanh of a sine.
            return Signal(lambda t: amp * casADi.tanh(steepness * sine(t)), frequency=freq if amp else 0)
        case 'smooth step':
            return Signal(lambda t: amp * heaviside(t - freq))
        case 'steps':
            return Signal(series_of_steps)
        case _:
            raise ValueError(f"Unknown fluid boundary '{boundary}'; choose from 'steady', 'wave', 'smooth step', 'square wave', 'steps'.")


class FluidBoundary:
    """
    Temperature and composition of the fluid. The first two components listed in 'components' oscillate
    reciprocally, the temperature only if the model is not isothermal.
    """

    def __init__(self, params):
        self.T_0 = params.BC['T_0']
        self.x_0 = params.BC['x_0_i']

        def signal(quantity):
            settings = [params.fluid[f'{quantity}_{name}'] for name in ('amp', 'freq', 'steps')]
            return make_signal(params.fluid['boundary'], *settings, params.numerics['Heavyside-K'])

        self.x_signal = signal('x')
        self.T_signal = STEADY if params.isothermal else signal('T')


    @property
    def frequency(self):
        """Highest frequency of the fluid properties, 0 if none of them oscillates; [1/s]"""
        return max(self.x_signal.frequency, self.T_signal.frequency)


    def state(self, t):
        """
        Fluid temperature and molar fractions x_0 ... x_{n-2} at time t.

        Returns:
            (casADi.SX(), casADi.SX(NrComp - 1 x 1)): fluid temperature [K], fluid molar fractions [-]
        """
        direction = np.zeros(len(self.x_0))
        direction[[0, 1]] = [1, -1]

        return self.T_0 + self.T_signal.deviation(t), casADi.DM(self.x_0) + self.x_signal.deviation(t) * direction
