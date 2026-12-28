import casadi as casADi
import numpy as np
from dataclasses import dataclass
from typing import NamedTuple
from scipy.constants import R
from mixture import Mixture
from kinetics import Kinetics
from transport import PoreStructure, diffusion_model
from film import FilmTransfer
from boundary import FluidBoundary
from spatialdiscretization import SpatialDiscretization, node_function


@dataclass
class Field:
    """
    Quantities that are solved for at every node, one row each: differential in the cells, algebraic at
    the surface (flux continuity) and in the fluid (boundary condition). These are T, c_t and the molar
    fractions x_0 ... x_{n-2}. The closing fraction x_n is no field: sum(x_i) = 1 determines it at every node.
    """
    symbols: casADi.SX        # Node values, rows x (r_steps + 2).
    ode: casADi.SX            # Time derivatives in the cells, rows x r_steps.
    flux: casADi.SX           # Fluxes at all interfaces, rows x (r_steps + 2).
    fluid_value: casADi.SX    # Prescribed values in the fluid, rows x 1.
    initial: np.ndarray       # Initial values everywhere, one per row.


class Fluxes(NamedTuple):
    """
    Fluxes at the interfaces (see "SpatialDiscretization"), one column per interface.
    Inside the pellet they are based on dimensionless gradients d/d(xi), i.e. scaled by r_max.
    """
    heat: casADi.SX           # Heat flux, 1 x interfaces; [W/m]
    total: casADi.SX          # Total molar flux, 1 x interfaces; [mol/(m*s)]
    components: casADi.SX     # Component molar fluxes, NrComp x interfaces; [mol/(m*s)]

    @classmethod
    def from_molar(cls, heat, molar_fluxes):
        """Fluxes from the heat flux and the component molar fluxes; the total molar flux is their sum."""
        return cls(heat, casADi.sum1(molar_fluxes), molar_fluxes)


class NodeSymbols(NamedTuple):
    """Symbols of an assembled DAE system: time, DAE states and the node values built from them."""
    t: casADi.SX              # Time
    x: casADi.SX              # Differential states, 1 x nx
    z: casADi.SX              # Algebraic states, 1 x nz
    T: casADi.SX              # Temperature at all nodes (constant T_0 if isothermal), 1 x nodes
    c_t: casADi.SX            # Total concentration at all nodes (expression of x_i for 'WB'), 1 x nodes
    x_i: casADi.SX            # Molar fractions of all components at all nodes, NrComp x nodes


class PelletModel:
    """
    The physical submodels of a pellet, created once from its settings (see "Parameters"), and the DAE system
    built from them. Also usable for post-processing, e.g. PelletModel(params).mixture.eta_fl(T, x_i).
    """

    def __init__(self, params):
        print("Setting up pellet model...")
        if len(params.BC['x_0_i']) != len(params.components) - 1:
            raise ValueError("BC['x_0_i'] needs the molar fractions of all components but the last one.")

        self.params = params
        self.mixture = Mixture(params.components)
        self.kinetics = Kinetics(self.mixture, params.reactions)
        self.space = SpatialDiscretization(params.numerics['r_steps'])
        self.diffusion = diffusion_model(params.diff_model, self.mixture, PoreStructure(params.particle, self.mixture), self.space)
        self.film = FilmTransfer(self.mixture, params.particle, params.fluid['velocity'])
        self.fluid = FluidBoundary(params)

        # The temperature is solved for unless the model is isothermal (then T = T_0 everywhere).
        self.T_is_state = not params.isothermal
        # 'DGM' and 'BFM' solve for c_t; for 'WB' (equimolar diffusion) c_t follows from the composition.
        self.c_t_is_state = self.diffusion.solves_c_t

        # Symbols of the assembled DAE system, set by "assemble".
        self.symbols = None


    def assemble(self):
        """
        Sets up the DAE system and its consistent initial values.

        Returns:
            (dict, casADi.DM, casADi.DM): DAE dictionary for casADi.integrator, initial differential and algebraic states
        """
        print("Assembling object for integration...")
        t = casADi.SX.sym('t')
        T_vec, c_t_vec, x_i_mat = self.get_vars()

        # Fluxes at all interfaces, evaluated once and shared by the cell balances and the surface conditions.
        fluxes = self.fluxes(T_vec, c_t_vec, x_i_mat)
        ODE_T_vec, ODE_c_t_vec, ODE_x_i_mat = self.get_ODE(T_vec, c_t_vec, x_i_mat, fluxes)
        T_fl, x_fl = self.fluid.state(t)
        T_0 = self.params.BC['T_0']

        fields = []
        if self.T_is_state:
            fields.append(Field(T_vec, ODE_T_vec, fluxes.heat, T_fl, np.array([T_0])))
        if self.c_t_is_state:
            fields.append(Field(c_t_vec, ODE_c_t_vec, fluxes.total, self.ideal_gas_c_t(T_fl), np.array([self.ideal_gas_c_t(T_0)])))
        fields.append(Field(x_i_mat[:-1, :], ODE_x_i_mat, fluxes.components[:-1, :], x_fl, self.x_0_full()[:-1]))

        DAE = self.get_dae_system(fields, x_i_mat, t)
        x0, z0 = self.get_initial_conditions(fields)

        # Keep the symbols, so that results can be mapped back onto the nodes (see "node_states").
        self.symbols = NodeSymbols(t, DAE['x'], DAE['z'], T_vec, c_t_vec, x_i_mat)

        return DAE, x0, z0


    def node_states(self):
        """
        casADi Function that maps the DAE states of one time onto T, c_t and x_i at all nodes (columns as in
        "SpatialDiscretization"). The DAE variables were built from these symbols, so no index bookkeeping
        is needed: T and c_t are returned also if they are not solved for (isothermal, 'WB'), and x_n everywhere.

        Inputs:  t (1 x 1), x (differential states, column), z (algebraic states, column), as from the integrator
        Outputs: T (1 x nodes) [K], c_t (1 x nodes) [mol/m^3], x_i (NrComp x nodes) [-]
        """
        if self.symbols is None:
            self.assemble()
        s = self.symbols

        return casADi.Function(
            'node_states', [s.t, s.x.T, s.z.T], [s.T, s.c_t, s.x_i],
            ['t', 'x', 'z'], ['T', 'c_t', 'x_i'],
            )


    def ideal_gas_c_t(self, T):
        """Total concentration of an ideal gas at the boundary pressure p_0; [mol/m^3]"""
        return (self.params.BC['p_0'] * 1e5) / (R * T)


    def x_0_full(self):
        """Base boundary molar fractions of all components, including the closing component n; [-]"""
        x_0_i = np.array(self.params.BC['x_0_i'])
        return np.append(x_0_i, 1 - np.sum(x_0_i))


    def get_vars(self):
        """
        Node values of T, c_t and x_i; columns as described in "SpatialDiscretization".
        T and c_t are symbolic if they are states, otherwise expressions.
        """
        nr_nodes = self.space.r_steps + 2
        x_i_mat = casADi.SX.sym('x_i', self.mixture.nr_comp, nr_nodes)

        if self.T_is_state:
            T_vec = casADi.SX.sym('T', 1, nr_nodes)
        else:
            T_vec = casADi.SX.ones(1, nr_nodes) * self.params.BC['T_0']

        if self.c_t_is_state:
            c_t_vec = casADi.SX.sym('c_t', 1, nr_nodes)
        else:
            # At constant pressure, equimolar diffusion keeps c_t * M_fl constant.
            M_fl = self.mixture.M_fl
            c_t_vec = self.ideal_gas_c_t(self.params.BC['T_0']) * M_fl(self.x_0_full()) / M_fl(x_i_mat)

        return T_vec, c_t_vec, x_i_mat


    def fluxes(self, T_vec, c_t_vec, x_i_mat):
        """
        Heat, total and component molar fluxes at all r_steps + 2 interfaces: inside the particle,
        from the last cell to the surface, and through the film from the fluid to the surface.

        Returns:
            Fluxes: heat, total and component molar fluxes, r_steps + 2 columns each
        """
        heat_flux = - self.params.particle['lambda_eff'] * self.space.gradients(T_vec)
        inner_fluxes = Fluxes.from_molar(heat_flux, self.diffusion.molar_fluxes(T_vec, c_t_vec, x_i_mat))
        film_fluxes = Fluxes.from_molar(*self.film.fluxes(T_vec, c_t_vec, x_i_mat))

        return Fluxes(*(casADi.horzcat(inner, film) for inner, film in zip(inner_fluxes, film_fluxes)))


    def get_ODE(self, T_vec, c_t_vec, x_i_mat, fluxes):
        """
        Balances of all cells. Only cells carry differential variables, hence ODEs.
        All ODEs are created; those of T and c_t are only used if T and c_t are states.

        Returns:
            (casADi.SX(1 x r_steps), casADi.SX(1 x r_steps), casADi.SX(NrComp - 1 x r_steps)): dT/dt, dc_t/dt, dx_i/dt for i < n
        """
        particle = self.params.particle
        r_steps = self.space.r_steps
        eps = particle['epsilon']
        rho_s = particle['rho_s']
        T_c, c_t_c, x_i_c = T_vec[:, :r_steps], c_t_vec[:, :r_steps], x_i_mat[:, :r_steps]

        # Divergence of fluxes over all cells; the film flux (last column) does not enter any cell.
        D = self.space.divergence_matrix(particle['n'], particle['r_max'])

        def div(flux):
            return casADi.mtimes(flux[:, :r_steps + 1], D)

        # Reaction terms per kg catalyst and heat capacity of the fluid in every cell.
        f_cell_terms = node_function(
            'f_cell_terms', self.mixture.nr_comp,
            lambda T, c_t, x_i: [*self.kinetics.source_terms(T, c_t, x_i), self.mixture.cp_fl(T, x_i)]
            )
        r_i, H_react, cp_fl = f_cell_terms(T_c, c_t_c, x_i_c)

        # Molar source terms of all components per pellet volume; [mol/(m^3*s)]
        src_i = (1 - eps) * rho_s * r_i

        # (1) Total concentration: eps * dc_t/dt = -div(N_t) + sum(src_i).
        ODE_c_t_vec = (- div(fluxes.total) + casADi.sum1(src_i)) / eps

        # (2) Molar fractions: eps * c_t * dx_i/dt = -div(N_i) + src_i - eps * x_i * dc_t/dt.
        # For 'WB', c_t is no independent variable, hence no correction term.
        nr_indep = self.mixture.nr_comp - 1
        ODE_x_i_mat = (- div(fluxes.components[:-1, :]) + src_i[:-1, :]) / casADi.repmat(eps * c_t_c, nr_indep, 1)
        if self.c_t_is_state:
            ODE_x_i_mat -= x_i_c[:-1, :] * casADi.repmat(ODE_c_t_vec / c_t_c, nr_indep, 1)

        # (3) Energy. The term eps * cp_fl * T * dc_t/dt is omitted: in the complete balance it cancels
        # against the enthalpy transported by the molar fluxes (sum_i h_i * div(N_i)). The remaining
        # convective term -sum_i N_i * cp_i * dT/dr is considered part of lambda_eff / neglected,
        # as is the pressure work eps * dp/dt.
        ODE_T_vec = (
                    (- div(fluxes.heat) - (1 - eps) * rho_s * H_react)
                    / ((1 - eps) * rho_s * particle['cp_s'] + eps * c_t_c * cp_fl)
                    )

        return ODE_T_vec, ODE_c_t_vec, ODE_x_i_mat


    def get_dae_system(self, fields, x_i_mat, t):
        """
        Orders variables and equations. Differential: the fields' cell values, row by row.
        Algebraic: x_n in the cells, then the fields and x_n at the surface, then the fields and x_n in the fluid.
        """
        print("Getting DAE system...")
        r_steps = self.space.r_steps
        x_n = x_i_mat[-1, :]

        def row_by_row(mat):
            # Concatenate the rows of a matrix into one row vector.
            return casADi.vec(mat.T).T

        def closure(cols):
            return 1 - casADi.sum1(x_i_mat[:, cols])

        diff_vars = casADi.hcat([row_by_row(f.symbols[:, :r_steps]) for f in fields])
        alg_vars = casADi.hcat(
            [x_n[:r_steps]]
            + [f.symbols[:, -2].T for f in fields] + [x_n[-2]]
            + [f.symbols[:, -1].T for f in fields] + [x_n[-1]]
            )

        ODE = casADi.hcat([row_by_row(f.ode) for f in fields])
        # Surface: flux continuity; fluid: prescribed values. x_n is closed at every node.
        ALG_surf = casADi.vcat([f.flux[:, -2] - f.flux[:, -1] for f in fields] + [closure(-2)])
        ALG_fl = casADi.vcat([f.fluid_value - f.symbols[:, -1] for f in fields] + [closure(-1)])
        ALG = casADi.hcat([closure(slice(0, r_steps)), ALG_surf.T, ALG_fl.T])

        # Merge common subexpressions (e.g. identical property evaluations at the same state).
        ODE, ALG = casADi.cse([ODE, ALG])

        return {'x': diff_vars, 'z': alg_vars, 't': t, 'ode': ODE, 'alg': ALG}


    def get_initial_conditions(self, fields):
        """
        Uniform initial state: the fields at their initial values, x_n at its base boundary value.
        Ordered like the variables in "get_dae_system".

        Returns:
            (casADi.DM, casADi.DM): initial differential and algebraic states (rows)
        """
        print('Getting initial conditions')
        r_steps = self.space.r_steps
        initial = np.concatenate([f.initial for f in fields])
        x_n = self.x_0_full()[-1]

        x0 = np.repeat(initial, r_steps)
        z0 = np.hstack([np.full(r_steps, x_n), initial, x_n, initial, x_n])

        return casADi.DM(x0).T, casADi.DM(z0).T
