import json
import casadi as casADi
import numpy as np
import xarray as xr


def to_dataset(model, times, xf, zf):
    """
    Sorts the integration results into an xarray Dataset with named dimensions.

    Dimensions:
        t         : output times [s]
        xi        : dimensionless radius of the cell centroids and of the surface (xi = 1)
        component : names of the components
    Coordinates along xi: r [m] and location ('cell' or 'surface').
    The fluid has no radial position; its values are separate variables over t.

    Args:
        model (PelletModel): the assembled model that was integrated
        times (array): output times, one per column of xf and zf [s]
        xf, zf (casADi.DM): differential and algebraic states, one column per output time

    Returns:
        xr.Dataset: T, c_t, x (pellet) and T_fluid, c_t_fluid, x_fluid, with the settings as attribute
    """
    nt = len(times)
    states = model.node_states().map(nt)(t=casADi.DM(times).T, x=xf, z=zf)

    def per_time(name):
        # Mapped outputs are concatenated horizontally, one block of rows x nodes per time.
        values = np.array(states[name])
        rows = values.shape[0]
        return values.reshape(rows, nt, -1).transpose(1, 0, 2)  # t x rows x nodes

    T, c_t, x_i = per_time('T')[:, 0, :], per_time('c_t')[:, 0, :], per_time('x_i')

    space = model.space
    params = model.params
    xi = np.append(space.r_c, 1.0)
    pellet, fluid = slice(0, space.r_steps + 1), -1

    T_info = {'units': 'K', 'long_name': 'temperature'}
    if not model.T_is_state:
        T_info['note'] = 'not solved for: isothermal, T = T_0'
    c_t_info = {'units': 'mol/m^3', 'long_name': 'total concentration'}
    if not model.c_t_is_state:
        c_t_info['note'] = 'not solved for: follows from the composition at constant pressure'
    x_info = {'units': '-', 'long_name': 'molar fraction'}

    ds = xr.Dataset(
        data_vars={
            'T': (('t', 'xi'), T[:, pellet], T_info),
            'c_t': (('t', 'xi'), c_t[:, pellet], c_t_info),
            'x': (('t', 'component', 'xi'), x_i[:, :, pellet], x_info),
            'T_fluid': ('t', T[:, fluid], {**T_info, 'long_name': 'fluid temperature'}),
            'c_t_fluid': ('t', c_t[:, fluid], {**c_t_info, 'long_name': 'fluid total concentration'}),
            'x_fluid': (('t', 'component'), x_i[:, :, fluid], {**x_info, 'long_name': 'fluid molar fraction'}),
            },
        coords={
            't': ('t', times, {'units': 's', 'long_name': 'time'}),
            'xi': ('xi', xi, {'units': '-', 'long_name': 'dimensionless radius r / r_max'}),
            'r': ('xi', xi * params.particle['r_max'], {'units': 'm', 'long_name': 'radius'}),
            'location': ('xi', ['cell'] * space.r_steps + ['surface']),
            'component': ('component', list(params.components)),
            },
        attrs={
            'title': 'Pellet model results',
            # As JSON text, since file formats like netCDF do not store nested dictionaries.
            'settings': json.dumps(params.settings()),
            },
        )

    return ds


def settings(ds):
    """Settings of the simulation that produced the Dataset, as a dictionary."""
    return json.loads(ds.attrs['settings'])
