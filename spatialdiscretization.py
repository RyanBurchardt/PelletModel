import casadi as casADi
import numpy as np

class SpatialDiscretization:
    """
    Finite volume grid over the dimensionless radius xi = r / r_max in [0, 1], with r_steps cells of width h.

    Columns of the state matrices (nodes):
        0 ... r_steps - 1 : cell centroids r_c
        r_steps           : pellet surface
        r_steps + 1       : fluid
    Columns of the flux matrix (interfaces between a "western" and an "eastern" node):
        0                 : pellet center (cell 0 is mirrored onto itself, hence zero gradient)
        k                 : between node k - 1 and node k
        r_steps           : between the last cell and the surface
        r_steps + 1       : film between surface and fluid (set up by "PelletProperties")
    """

    def __init__(self, r_steps):
        h = 1 / r_steps
        self.r_steps = r_steps
        self.h = h

        # Positions of cell centroids and cell interfaces.
        self.r_c = np.linspace(h / 2, 1 - h / 2, r_steps)
        self.r_f = np.linspace(0, 1, r_steps + 1)

        # Western and eastern node of every interface inside the pellet.
        self.west = [0] + list(range(r_steps))
        self.east = list(range(r_steps + 1))

        # Distance between western and eastern node, and relative distance gamma of the interface from the western node.
        h_nodes = np.full(r_steps + 1, h)
        h_nodes[[0, -1]] = h / 2
        self.inv_h_nodes = 1 / h_nodes
        self.gamma = (h / 2) / h_nodes


    def interface_values(self, phi):
        """
        Linear interpolation of node values onto the interfaces inside the pellet.

        Args:
            phi (casADi.SX(rows x r_steps + 2)): node values, one row per quantity

        Returns:
            casADi.SX(rows x r_steps + 1): interface values
        """
        gamma = self.per_row(self.gamma, phi.size1())
        return phi[:, self.east] * gamma + phi[:, self.west] * (1 - gamma)


    def gradients(self, phi):
        """
        First order differences between the nodes adjacent to each interface inside the pellet.

        Args:
            phi (casADi.SX(rows x r_steps + 2)): node values, one row per quantity

        Returns:
            casADi.SX(rows x r_steps + 1): gradients d(phi)/d(xi) at the interfaces
        """
        return (phi[:, self.east] - phi[:, self.west]) * self.per_row(self.inv_h_nodes, phi.size1())


    def divergence_matrix(self, n, r_max):
        """
        Sparse matrix D such that "fluxes[:, :r_steps + 1] @ D" yields the divergence of the fluxes over
        every cell, 1 / (r^n * r_max) * d(r^n * N)/dr, for the dimensionless fluxes N = - D * d(phi)/d(xi).

        Args:
            n (int): particle shape factor (0: slab, 1: cylinder, 2: sphere)
            r_max (float): particle radius [m]

        Returns:
            casADi.DM(r_steps + 1 x r_steps): divergence operator [1/m^2]
        """
        cells = np.arange(self.r_steps)
        scale = 1 / (self.r_c ** n * self.h * r_max ** 2)
        D = np.zeros((self.r_steps + 1, self.r_steps))
        D[cells + 1, cells] = scale * self.r_f[1:] ** n
        D[cells, cells] = - scale * self.r_f[:-1] ** n

        return casADi.sparsify(casADi.DM(D))


    @staticmethod
    def per_row(row, nr_rows):
        """Repeats a numerical row vector for elementwise operations with a matrix of nr_rows rows."""
        return casADi.repmat(casADi.DM(row).T, nr_rows, 1)


def node_function(name, nr_comp, method):
    """
    casADi Function of the state of a single node, (T, c_t, x_i) -> method(T, c_t, x_i), where method returns a
    list of outputs. Called with one column per node, casADi maps it over all columns.
    """
    T = casADi.SX.sym('T')
    c_t = casADi.SX.sym('c_t')
    x_i = casADi.SX.sym('x_i', nr_comp)

    return casADi.Function(name, [T, c_t, x_i], method(T, c_t, x_i))
