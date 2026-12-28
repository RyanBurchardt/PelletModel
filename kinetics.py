import casadi as casADi
import numpy as np
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Reaction:
    """
    A reaction, see "reactions" for the available ones.

    rate(T, p, parameters) returns the reaction rate [mol/(kg_cat*s)] for the temperature T [K] and the
    dictionary p of partial pressures [bar] by component name.
    """
    name: str
    stoichiometry: dict    # Stoichiometric coefficients by component name; [-]
    rate: Callable
    parameters: dict       # Constants of the rate law.


class Kinetics:
    """Source terms of all reactions in a mixture. Components that take part in no reaction are inert."""

    def __init__(self, mixture, reactions):
        self.mixture = mixture
        self.reactions = list(reactions)

        # Stoichiometric matrix; row = component, column = reaction.
        self.nu = np.zeros((mixture.nr_comp, len(self.reactions)))
        for j, reaction in enumerate(self.reactions):
            for name, coeff in reaction.stoichiometry.items():
                if name not in mixture.components:
                    raise ValueError(f"Reaction '{reaction.name}' needs component '{name}', which is not in 'components'.")
                self.nu[mixture.index(name), j] = coeff


    def source_terms(self, T, c_t, x_i):
        """
        Molar source terms of all components and heat production of all reactions at one node.

        Returns:
            (casADi.SX(NrComp), casADi.SX()): formation rates [mol/(kg_cat*s)], sum_i H_f_i * r_i [J/(kg_cat*s)]
        """
        p_bar = self.mixture.p_i(T, c_t, x_i) * 1e-5
        p = {name: p_bar[self.mixture.index(name)] for name in self.mixture.components}
        r_j = casADi.vertcat(*[reaction.rate(T, p, reaction.parameters) for reaction in self.reactions])

        # Reaction enthalpies sum_i nu_ij * H_f_i; [J/mol]
        delta_H_R = casADi.mtimes(self.nu.T, self.mixture.H_f_i(T))

        return casADi.mtimes(self.nu, r_j), casADi.dot(delta_H_R, r_j)
