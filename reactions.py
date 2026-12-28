"""
Available reactions: rate laws and their constants.

THE REACTION IS FICTITIOUS: rate law and constants are invented and describe no real reaction or catalyst. The
original thesis model used the kinetics of the CO2 methanation by Koschany et al. (2016),
https://doi.org/10.1016/j.apcatb.2015.07.026, which are not contained here.

To add a reaction, write its rate law as a function rate(T, p, parameters) and define a "Reaction" with it.
The reactions that are simulated are chosen in "Parameters.reactions".
"""
import casadi as casADi
from scipy.constants import R
from kinetics import Reaction


def van_t_hoff(A_ref, E, T, T_ref):
    """Arrhenius / van't Hoff temperature dependence relative to a reference temperature: A_ref * exp(E / R * (1 / T_ref - 1 / T))."""
    return A_ref * casADi.exp(E / R * (1 / T_ref - 1 / T))


def dummy_rate(T, p, k):
    """
    Generic LHHW rate of the reversible reaction A + 2 B <-> C + D: kinetic term * driving force / adsorption term,
    r = k * (p_A * p_B - p_C * p_D / (p_B * K_eq)) / (1 + K_A * p_A + K_B * p_B + K_D * p_D)^2.

    Args:
        T (casADi.SX()): temperature [K]
        p (dict): partial pressures by component [bar]
        k (dict): constants, see DUMMY_REACTION

    Returns:
        casADi.SX(): reaction rate, i.e. rate of formation of C [mol/(kg_cat*s)]
    """
    # Partial pressures bounded from below for numerical stability.
    tol = 1e-10
    p_A, p_B, p_C, p_D = [casADi.if_else(p[name] < tol, tol, p[name]) for name in ('A', 'B', 'C', 'D')]

    rate_const = van_t_hoff(k['k_ref'], k['E_A'], T, k['T_ref'])
    K_A = van_t_hoff(k['K_A_ref'], k['deltaH_A'], T, k['T_ref'])
    K_B = van_t_hoff(k['K_B_ref'], k['deltaH_B'], T, k['T_ref'])
    K_D = van_t_hoff(k['K_D_ref'], k['deltaH_D'], T, k['T_ref'])
    K_eq = van_t_hoff(k['K_eq_ref'], k['deltaH_R'], T, k['T_ref'])

    driving_force = p_A * p_B - p_C * p_D / (p_B * K_eq)
    adsorption = 1 + K_A * p_A + K_B * p_B + K_D * p_D

    return rate_const * driving_force / adsorption ** 2


# Dummy reaction, A + 2 B <-> C + D. All constants are fictitious.
DUMMY_REACTION = Reaction(
    name='Dummy reaction A + 2 B <-> C + D (fictitious)',
    stoichiometry={'A': -1, 'B': -2, 'C': 1, 'D': 1},
    rate=dummy_rate,
    parameters={
        'T_ref': 550,        # [K]
        'k_ref': 0.02,       # [mol/(bar^2*s*kg)]
        'E_A': 80e3,         # [J/mol]
        'K_A_ref': 0.3,      # [1/bar]
        'deltaH_A': -20e3,   # [J/mol]
        'K_B_ref': 0.1,      # [1/bar]
        'deltaH_B': -10e3,   # [J/mol]
        'K_D_ref': 0.5,      # [1/bar]
        'deltaH_D': -30e3,   # [J/mol]
        'K_eq_ref': 1000,    # [1/bar]
        'deltaH_R': -100e3,  # Reaction enthalpy, has to match the enthalpies in "componentdata"; [J/mol]
        },
    )
