from parameters import Parameters
from integrator import Integrator
import numpy as np


# Instanciate, but do not run, pellet object.
params = Parameters()

# Choose the components and their initial mol fractions in the parameters. 
# The last component is calculated implicitly.
params.components = [
    "A",
    "B",
    "C",
    "D",
    "E"
  ]
params.BC['x_0_i'] = [0.2, 0.5, 0.05, 0.05] # Do not include mol fraction of nth component, it is calculated implicitly.

# Choose a dynamic boundary condition for the fluid stream. 
params.fluid['boundary'] = 'wave' 

# generate pellet functions and variables based on pellet instance and its parameters 
# (which were modified above), integrate it, and return the resuls.
integrator = Integrator(params)
res = integrator.integrate()  # xarray Dataset, sorted by time, radius and component
print(res)

# Examples: temperature profile at the last output time, fraction of C at the surface over time.
print(f"Temperature at last time: {res.T.isel(t=-1).values}")
print(f"Fraction of C at surface: {res.x.sel(component='C', xi=1).values}")

