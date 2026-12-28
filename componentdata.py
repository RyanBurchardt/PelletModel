"""
Physical data of all available chemical components.

ALL VALUES ARE FICTITIOUS. A, B, C, D and E are dummy components, their data are invented round numbers that only
have a plausible order of magnitude. They are not derived from data of real substances. The original thesis model
used data of real gases from the following sources, none of which are contained here:
    - viscosity, thermal conductivity: Kleiber & Joh, VDI-Waermeatlas, 11th edition (2013), chapter D3
    - heat capacity, enthalpy of formation: Chase (1998), NIST-JANAF tables, via NIST Chemistry WebBook
    - diffusion volumes: Fuller et al. (1966)

To make a new component available, add an entry to COMPONENTS. Which components are simulated,
and in which order, is chosen in "Parameters.components".
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Component:
    M: float               # Molar mass; [kg/mol]
    fuller_volume: float   # Diffusion volume for the correlation of Fuller et al. (1966); [cm^3]
    eta_coeff: tuple       # Dynamic viscosity A + B*T + C*T^2 + D*T^3 + E*T^4; [Pa*s]
    lambda_coeff: tuple    # Thermal conductivity A + B*T + C*T^2 + D*T^3 + E*T^4; [W/(m*K)]
    shomate_coeff: tuple   # Coefficients A, B, C, D, E, F, H of the Shomate equation for cp and enthalpy, see "linear_cp"; [-]


def linear_cp(A, B, H_f):
    """
    Shomate coefficients for the linear heat capacity cp = A + B * t with t = T / 1000. The coefficient F is
    chosen such that the enthalpy at 298.15 K equals the enthalpy of formation.

    Args:
        A, B (float): coefficients of cp [J/(mol*K)]
        H_f (float): enthalpy of formation at 298.15 K [kJ/mol]
    """
    t_ref = 0.29815
    F = H_f - A * t_ref - B * t_ref ** 2 / 2
    return (A, B, 0, 0, 0, F, H_f)


# The values are consistent with the dummy reaction A + 2 B <-> C + D (see "reactions"): it conserves mass, and
# the heat capacities of both sides are equal, so that its reaction enthalpy is -100 kJ/mol at all temperatures.
COMPONENTS = {
    'A': Component(
        M=30e-3,
        fuller_volume=30,
        eta_coeff=(2e-6, 4.5e-8, 0, 0, 0),
        lambda_coeff=(1e-3, 7e-5, 0, 0, 0),
        shomate_coeff=linear_cp(40, 10, H_f=-200),
        ),
    'B': Component(
        M=5e-3,
        fuller_volume=8,
        eta_coeff=(3e-6, 2e-8, 0, 0, 0),
        lambda_coeff=(2e-2, 3e-4, 0, 0, 0),
        shomate_coeff=linear_cp(28, 4, H_f=0),
        ),
    'C': Component(
        M=22e-3,
        fuller_volume=20,
        eta_coeff=(1e-6, 3.5e-8, 0, 0, 0),
        lambda_coeff=(2e-3, 1e-4, 0, 0, 0),
        shomate_coeff=linear_cp(50, 8, H_f=-160),
        ),
    'D': Component(
        M=18e-3,
        fuller_volume=15,
        eta_coeff=(1e-6, 3e-8, 0, 0, 0),
        lambda_coeff=(3e-3, 8e-5, 0, 0, 0),
        shomate_coeff=linear_cp(46, 10, H_f=-140),
        ),
    'E': Component(
        M=25e-3,
        fuller_volume=18,
        eta_coeff=(3e-6, 5e-8, 0, 0, 0),
        lambda_coeff=(4e-3, 6e-5, 0, 0, 0),
        shomate_coeff=linear_cp(29, 5, H_f=0),
        ),
    }
