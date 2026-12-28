"""
Heat and mass transfer through the fluid film between the fluid and the pellet surface.
Correlations for infinite slab and infinite cylinder: V. Gnielinski, VDI-Waermeatlas, 11th edition (2013), chapters G4 and G6.
Correlation for sphere: W. Ranz, W. Marshall, "Evaporation from Drops", Chemical Engineering Progress 1952, 48, 141-146.
"""
import casadi as casADi
import numpy as np


def flat_plate(Re, X):
    """Superposition of the laminar and turbulent flat plate correlations, Nu(Re, Pr) or Sh(Re, Sc)."""
    laminar = 0.664 * casADi.sqrt(Re) * X ** (1 / 3)
    turbulent = (0.037 * Re ** 0.8 * X) / (1 + 2.443 * Re ** -0.1 * (X ** (2 / 3) - 1))
    return casADi.sqrt(laminar ** 2 + turbulent ** 2)


def cylinder(Re, X):
    return 0.3 + flat_plate(Re, X)


def sphere(Re, X):
    # Turbulent and laminar regime.
    return 2 + 0.6 * casADi.sqrt(Re) * X ** (1 / 3)


class FilmTransfer:

    def __init__(self, mixture, particle, velocity):
        self.mixture = mixture
        self.velocity = velocity
        self.r_max = r_max = particle['r_max']

        # Characteristic length for the Reynolds number [m] and Nu / Sh correlation of the particle shape.
        match particle['n']:
            case 0:
                self.L, self.correlation = 2 * r_max, flat_plate
            case 1:
                self.L, self.correlation = np.pi * r_max, cylinder
            case 2:
                self.L, self.correlation = 2 * r_max, sphere
            case n:
                raise ValueError(f"Unknown particle shape factor n = {n}; choose 0 (slab), 1 (cylinder) or 2 (sphere).")


    def coefficients(self, T, c_t, x_i):
        """
        Heat and mass transfer coefficients for the film state (T, c_t, x_i).

        Returns:
            (casADi.SX(), casADi.SX(NrComp)): heat transfer coefficient [W/(K*m^2)], mass transfer coefficients [m/s]
        """
        mixture = self.mixture
        eta_fl = mixture.eta_fl(T, x_i)
        rho_fl = mixture.rho_fl(c_t, x_i)
        lambda_fl = mixture.lambda_fl(T, x_i)
        D_wilke_i = mixture.D_wilke_i(T, c_t, x_i)

        Re = self.velocity * rho_fl * self.L / eta_fl
        Pr = eta_fl * mixture.cp_fl(T, x_i) / (lambda_fl * mixture.M_fl(x_i))
        Sc_i = eta_fl / (rho_fl * D_wilke_i)

        alpha = self.correlation(Re, Pr) * lambda_fl / self.L
        beta_i = self.correlation(Re, Sc_i) * D_wilke_i / self.L

        return alpha, beta_i


    def fluxes(self, T_vec, c_t_vec, x_i_mat):
        """
        Heat and component molar fluxes from the fluid (last node) to the surface (second to last node),
        scaled by r_max like the fluxes inside the pellet. The coefficients are evaluated at the average state.

        Returns:
            (casADi.SX(), casADi.SX(NrComp)): heat flux [W/m], component molar fluxes [mol/(m*s)]
        """
        surface, fluid = -2, -1
        alpha, beta_i = self.coefficients(
            (T_vec[fluid] + T_vec[surface]) / 2,
            (c_t_vec[fluid] + c_t_vec[surface]) / 2,
            (x_i_mat[:, fluid] + x_i_mat[:, surface]) / 2,
            )
        heat_flux = - alpha * self.r_max * (T_vec[fluid] - T_vec[surface])
        molar_fluxes = (
                        - beta_i * self.r_max
                        * (c_t_vec[fluid] * x_i_mat[:, fluid] - c_t_vec[surface] * x_i_mat[:, surface])
                        )

        return heat_flux, molar_fluxes
