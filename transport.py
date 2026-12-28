"""
Molar transport inside the porous particle. The diffusion model is chosen with "Parameters.diff_model":
'WB' (Wilke-Bosanquet, Fickian), 'DGM' (dusty gas model) or 'BFM' (binary friction model).
"""
import casadi as casADi
import numpy as np
from scipy.constants import R
from spatialdiscretization import node_function


class PoreStructure:
    """Pore structure of the particle: Knudsen diffusion and viscous permeability."""

    def __init__(self, particle, mixture):
        self.M_i = mixture.M_i
        self.d_pore = particle['d_pore']
        # Ratio of effective (porous) to free transport coefficients; [-]
        self.factor = particle['epsilon'] / particle['tau_sq']
        # Permeability; [m^2]
        self.B_0 = self.factor * (self.d_pore ** 2 / 32)


    def D_kn_i(self, T):
        """Knudsen diffusion coefficients; [m^2/s]"""
        return (self.d_pore / 3) * np.sqrt(8 * R / (np.pi * self.M_i)) * casADi.sqrt(T)


    def D_kn_eff_i(self, T):
        """Effective Knudsen diffusion coefficients; [m^2/s]"""
        return self.D_kn_i(T) * self.factor


class Fick:
    """
    Wilke-Bosanquet model ('WB'): Fickian diffusion with effective diffusion coefficients from Knudsen and Wilke
    averaged diffusion. Equimolar diffusion: c_t follows from the composition and is not solved for.
    """
    solves_c_t = False

    def __init__(self, mixture, pore, space):
        self.mixture, self.pore, self.space = mixture, pore, space


    def D_eff_i(self, T, c_t, x_i):
        """Effective diffusion coefficients; [m^2/s]"""
        return self.pore.factor / (1 / self.pore.D_kn_i(T) + 1 / self.mixture.D_wilke_i(T, c_t, x_i))


    def molar_fluxes(self, T_vec, c_t_vec, x_i_mat):
        """
        Component molar fluxes at all interfaces inside the pellet, with diffusion coefficients interpolated
        from the nodes. Component n closes the fluxes to zero total molar flux.

        Returns:
            (casADi.SX(NrComp x r_steps + 1)): component molar fluxes (scaled by r_max) [mol/(m*s)]
        """
        space = self.space
        f_D_eff_i = node_function('f_D_eff_i', self.mixture.nr_comp, lambda T, c_t, x_i: [self.D_eff_i(T, c_t, x_i)])

        c_i_mat = x_i_mat * casADi.repmat(c_t_vec, self.mixture.nr_comp, 1)
        D_eff_i = space.interface_values(f_D_eff_i(T_vec, c_t_vec, x_i_mat))
        N_i = - D_eff_i[:-1, :] * space.gradients(c_i_mat)[:-1, :]

        return casADi.vertcat(N_i, - casADi.sum1(N_i))


class DustyGas:
    """
    Common part of the dusty gas ('DGM') and the binary friction ('BFM') model, which differ only in the
    placeholders alpha_i and beta_i. The total concentration c_t is solved for.
    """
    solves_c_t = True

    def __init__(self, mixture, pore, space):
        self.mixture, self.pore, self.space = mixture, pore, space


    def molar_fluxes(self, T_vec, c_t_vec, x_i_mat):
        """
        Component molar fluxes at all interfaces inside the pellet.
        Alpha is interpolated from the nodes, all other parameters are evaluated with the interface values.

        Returns:
            (casADi.SX(NrComp x r_steps + 1)): component molar fluxes (scaled by r_max) [mol/(m*s)]
        """
        space = self.space
        nr_comp = self.mixture.nr_comp
        f_alpha_i = node_function('f_alpha_i', nr_comp, lambda T, c_t, x_i: [self.alpha_i(T, c_t, x_i)])

        # Flux of a single interface, mapped over all interfaces.
        T, c_t, grad_T, grad_c_t = [casADi.SX.sym(name) for name in ('T', 'c_t', 'grad_T', 'grad_c_t')]
        x_i, alpha_i, grad_x_i = [casADi.SX.sym(name, nr_comp) for name in ('x_i', 'alpha_i', 'grad_x_i')]
        f_flux = casADi.Function(
            'f_dusty_gas_flux',
            [T, c_t, x_i, alpha_i, grad_T, grad_c_t, grad_x_i],
            [self.interface_flux(T, c_t, x_i, alpha_i, grad_T, grad_c_t, grad_x_i)]
            )

        return f_flux(
            space.interface_values(T_vec),
            space.interface_values(c_t_vec),
            space.interface_values(x_i_mat),
            space.interface_values(f_alpha_i(T_vec, c_t_vec, x_i_mat)),
            space.gradients(T_vec),
            space.gradients(c_t_vec),
            space.gradients(x_i_mat),
            )


    def interface_flux(self, T, c_t, x_i, alpha_i, grad_T, grad_c_t, grad_x_i):
        """
        Component molar fluxes at one interface,
        N = - c_t * D^-1 @ (grad(x_i) + alpha_i * x_i / (c_t * T) * (T * grad(c_t) + c_t * grad(T))),
        with D_ii = beta_i + sum_{k != i}(x_k / D_eff_ik) and D_ij = - x_i / D_eff_ij.

        Args:
            T, c_t, x_i (casADi.SX()): interface values [K], [mol/m^3], [-]
            alpha_i (casADi.SX()): interpolated "alpha" placeholder [-]
            grad_T, grad_c_t, grad_x_i (casADi.SX()): dimensionless gradients at the interface

        Returns:
            (casADi.SX()): component molar fluxes (scaled by r_max) [mol/(m*s)]
        """
        # Inverse effective binary diffusion coefficients, zero diagonal.
        inv_D_eff_ij = self.mixture.inv_D_ij(T, c_t, x_i) / self.pore.factor

        D_matrix = (
                    casADi.diag(self.beta_i(T, c_t, x_i) + casADi.mtimes(inv_D_eff_ij, x_i))
                    - inv_D_eff_ij * casADi.repmat(x_i, 1, self.mixture.nr_comp)
                    )

        driving_force = grad_x_i + alpha_i * x_i / (c_t * T) * (T * grad_c_t + c_t * grad_T)

        return - c_t * casADi.solve(D_matrix, driving_force)


class DGM(DustyGas):
    """Dusty gas model, E. A. Mason, A. P. Malinauskas, R. B. Evans, "Flow and Diffusion of Gases in Porous Media" (1967)."""

    def alpha_i(self, T, c_t, x_i):
        """Viscous contribution to the driving force; [-]"""
        mixture = self.mixture
        return 1 + (self.pore.B_0 * mixture.p_t(T, c_t, x_i)) / (mixture.eta_fl(T, x_i) * self.pore.D_kn_eff_i(T))


    def beta_i(self, T, c_t, x_i):
        """Knudsen friction; [s/m^2]"""
        return 1 / self.pore.D_kn_eff_i(T)


class BFM(DustyGas):
    """
    Binary friction model, P. J. A. M. Kerkhof, "A modified Maxwell-Stefan model for transport through inert
    membranes: the binary friction model" (1996).
    """

    def alpha_i(self, T, c_t, x_i):
        return casADi.DM.ones(self.mixture.nr_comp)


    def beta_i(self, T, c_t, x_i):
        """Knudsen and viscous friction; [s/m^2]"""
        return 1 / (self.pore.D_kn_eff_i(T) + self.pore.B_0 / self.mixture.kappa_i(T, c_t, x_i))


DIFFUSION_MODELS = {'WB': Fick, 'DGM': DGM, 'BFM': BFM}


def diffusion_model(name, mixture, pore, space):
    """The diffusion model called "name" (see DIFFUSION_MODELS)."""
    if name not in DIFFUSION_MODELS:
        raise ValueError(f"Unknown diffusion model '{name}'; choose from {list(DIFFUSION_MODELS)}.")
    return DIFFUSION_MODELS[name](mixture, pore, space)
