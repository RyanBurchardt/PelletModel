import casadi as casADi
import numpy as np
from scipy.constants import R
from componentdata import COMPONENTS


class Mixture:
    """
    Physical properties of an ideal gas mixture of the given components (see "componentdata").
    All methods take the state of a single node: temperature T [K], total concentration c_t [mol/m^3]
    and the column of molar fractions x_i [-], ordered like "components".
    """

    def __init__(self, components):
        unknown = [name for name in components if name not in COMPONENTS]
        if unknown:
            raise ValueError(f"Unknown components {unknown}; available are {list(COMPONENTS)} (see componentdata.py).")

        self.components = list(components)
        self.nr_comp = len(components)
        data = [COMPONENTS[name] for name in components]

        # Component data, row = component, column(s) = value(s).
        self.M_i = np.array([c.M for c in data])
        self.eta_coeff = np.array([c.eta_coeff for c in data])
        self.lambda_coeff = np.array([c.lambda_coeff for c in data])
        self.shomate_coeff = np.array([c.shomate_coeff for c in data])

        # Temperature- and composition-independent parts of the mixing rules, as numerical (n x n) matrices,
        # so that the symbolic expressions only contain the variable parts. Row: component i, column: component j.
        M = self.M_i
        self.off_diagonal = 1 - np.eye(self.nr_comp)

        # Wilke / Mason-Saxena interaction parameter
        # Phi_ij = (1 + sqrt(eta_i / eta_j) * (M_j / M_i)^(1/4))^2 / sqrt(8 * (1 + M_i / M_j)).
        self.wilke_M_ratio = (M[None, :] / M[:, None]) ** (1 / 4)
        self.wilke_norm = 1 / np.sqrt(8 * (1 + M[:, None] / M[None, :]))

        # Fuller binary diffusion coefficients D_ij = fuller_A_ij * T^1.75 / p[bar]; [m^2/s].
        # Factor 1e3 converts molar masses from kg/mol to g/mol, factor 1e-4 from cm^2/s to m^2/s.
        M_g = M * 1e3
        v_13 = np.array([c.fuller_volume for c in data]) ** (1 / 3)
        fuller_A = (
                    1e-4 * 0.00143 * np.sqrt(1 / M_g[:, None] + 1 / M_g[None, :])
                    / (np.sqrt(2) * (v_13[:, None] + v_13[None, :]) ** 2)
                    )
        # Inverse with zero diagonal: Maxwell-Stefan sums only run over pairs j != i.
        self.fuller_A_inv_off = self.off_diagonal / fuller_A


    def index(self, name):
        """Row of the component "name" in x_i and all component arrays."""
        return self.components.index(name)


    def p_i(self, T, c_t, x_i):
        """Partial pressures; [Pa]"""
        return (R * c_t * T) * x_i


    def p_t(self, T, c_t, x_i):
        """Total pressure as the sum of the partial pressures; [Pa]"""
        return R * c_t * T * casADi.sum1(x_i)


    def M_fl(self, x_i):
        """
        Molar mass of the fluid; [kg/mol]. Also accepts a matrix of molar fractions
        (one column per node) and then returns one molar mass per column.
        """
        return casADi.mtimes(self.M_i[None, :], x_i)


    def rho_fl(self, c_t, x_i):
        """Density of the fluid; [kg/m^3]"""
        return c_t * self.M_fl(x_i)


    def cp_fl(self, T, x_i):
        """Molar heat capacity of the mixture, Shomate equation as used in the NIST Chemistry WebBook; [J/(mol*K)]"""
        # Shomate equation uses t = T / 1000.
        t = T / 1000
        t_pow = casADi.vertcat(1, t, t ** 2, t ** 3, 1 / t ** 2)
        cp_i = casADi.mtimes(self.shomate_coeff[:, :5], t_pow)

        return casADi.dot(x_i, cp_i)


    def H_f_i(self, T):
        """Enthalpies of formation of the components at T, Shomate equation as used in the NIST Chemistry WebBook; [J/mol]"""
        # Shomate equation uses t = T / 1000; factor 1e3 converts kJ to J.
        t = T / 1000
        t_pow = casADi.vertcat(t, t ** 2 / 2, t ** 3 / 3, t ** 4 / 4, - 1 / t, 1)

        return 1e3 * casADi.mtimes(self.shomate_coeff[:, :6], t_pow)


    def eta_i(self, T):
        """Dynamic viscosities of the components (assumed pressure independent), polynomial in T; [Pa*s]"""
        return casADi.mtimes(self.eta_coeff, casADi.vertcat(1, T, T ** 2, T ** 3, T ** 4))


    def lambda_i(self, T):
        """Thermal conductivities of the components (assumed pressure independent), polynomial in T; [W/(m*K)]"""
        return casADi.mtimes(self.lambda_coeff, casADi.vertcat(1, T, T ** 2, T ** 3, T ** 4))


    def wilke_sums(self, T, x_i):
        """
        Denominators sum_j(x_j * Phi_ij) of the Wilke mixing rule, shared by the viscosity (Wilke),
        the thermal conductivity (Mason-Saxena) and the BFM "kappa" parameter.
        C. R. Wilke, "A Viscosity Equation for Gas Mixtures" (1950); [-]
        """
        # sqrt(eta_i / eta_j) as outer product of sqrt(eta_i) and 1 / sqrt(eta_j).
        sqrt_eta = casADi.sqrt(self.eta_i(T))
        eta_ratio = casADi.mtimes(sqrt_eta, (1 / sqrt_eta).T)

        # Off-diagonal entries via the correlation, diagonal entries Phi_ii = 1.
        Phi = (1 + eta_ratio * self.wilke_M_ratio) ** 2 * (self.wilke_norm * self.off_diagonal) + np.eye(self.nr_comp)

        return casADi.mtimes(Phi, x_i)


    def eta_fl(self, T, x_i):
        """Viscosity of the mixture, Wilke (1950); [Pa*s]"""
        return casADi.dot(x_i, self.eta_i(T) / self.wilke_sums(T, x_i))


    def lambda_fl(self, T, x_i):
        """
        Thermal conductivity of the mixture (assumed pressure independent). Mixing rule from E. A. Mason,
        S. C. Saxena, "Approximate Formula for the Thermal Conductivity of Gas Mixtures" (1958); [W/(m*K)]
        """
        return casADi.dot(x_i, self.lambda_i(T) / self.wilke_sums(T, x_i))


    def kappa_i(self, T, c_t, x_i):
        """
        Fractional viscous contributions of the components for the Binary Friction Model
        (Donaubauer & Hinrichsen, 2018, https://doi.org/10.1016/j.ces.2018.03.048); [s]
        """
        return self.eta_i(T) / (self.p_t(T, c_t, x_i) * self.wilke_sums(T, x_i))


    def inv_D_ij(self, T, c_t, x_i):
        """
        Inverse binary diffusion coefficients 1 / D_ij for i != j, with zeros on the diagonal, as they appear in
        all Maxwell-Stefan type sums over j != i. D_ij after E. N. Fuller, P. D. Schettler, J. C. Giddings,
        "New Method for Prediction of Binary Gas-Phase Diffusion Coefficients" (1966); [s/m^2]
        """
        p_t_bar = self.p_t(T, c_t, x_i) * 1e-5
        return self.fuller_A_inv_off * (p_t_bar / T ** 1.75)


    def D_wilke_i(self, T, c_t, x_i):
        """Wilke averaged diffusion coefficients D_i = (1 - x_i) / sum_{j != i}(x_j / D_ij), Fairbanks & Wilke (1950); [m^2/s]"""
        return (1 - x_i) / casADi.mtimes(self.inv_D_ij(T, c_t, x_i), x_i)
