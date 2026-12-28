import copy
import numpy as np
from reactions import DUMMY_REACTION


def to_builtin(value):
     """Copy of a setting in which numpy numbers and arrays, which JSON does not know, are replaced by Python ones."""
     if isinstance(value, dict):
          return {key: to_builtin(entry) for key, entry in value.items()}
     if isinstance(value, (list, tuple)):
          return [to_builtin(entry) for entry in value]
     if isinstance(value, (np.generic, np.ndarray)):
          return value.tolist()
     return value


class Parameters:
     """
     User settings of a pellet simulation. The physical data of the components are kept in "componentdata",
     the reactions and their constants in "reactions".

     The operating conditions and particle properties are fictitious, like the component and reaction data. They
     describe no real catalyst and differ from the values of the original thesis model.
     """

     # Boundary conditions for the simulation
     BC = {
          'T_0': 550, # Base boundary temperature of fluid; [K]
          'x_0_i': [0.2, 0.5, 0.05, 0.05], # Base boundary molar fractions of fluid. ATTENTION: Do not enter Nth componenet fraction!! [-]
          'p_0': 5 # Pressure of fluid; [Bar]
          }

     # Array of components in the simulation (see "componentdata"). The last one closes the molar fractions.
     components = ['A', 'B', 'C', 'D', 'E']

     # Reactions in the simulation (see "reactions"). Components that take part in no reaction are inert.
     reactions = [DUMMY_REACTION]

     
     # Set reaction system to Isothermal (True).
     isothermal = False

     # Particle properties (fictitious)
     particle = { 
               'r_max' : 1.5e-3, # Particle radius; [m]
               'n' : 2,            # Particle shape factor; [-]
               'd_pore' : 20e-9, # Pore diameter; [m]
               'epsilon' : 0.4, # Particle porosity; [-]
               'tau_sq' : 3, # Pore tortuosity (squared); [-]
               'cp_s' : 1000,  # Non-porours catalyst cp-value; [J / (K * kg)] 
               'rho_s' : 3000, # # Non-porours catalyst density; [kg / m^3]
               'lambda_eff' : 0.5 # Effective particle conductivity; [W / (m * K)] 
               }
     

     # Diffusion model
     diff_model = 'DGM' # Choose from "DGM", "BFM", "WB"

    
     # Setings of the fluid stream.
     fluid = {
               'velocity' : 0.5, # [m/s]
               'boundary' : 'steady', # Choose from 'steady' 'wave', 'smooth step', 'square wave', 'steps'
               'T_amp' : 5, # Temperature amplitude for 'wave', 'smooth step', 'square wave' [K]
               'x_amp' : 0.05, # Amlitudes of component 0 for 'wave', 'smooth step', 'square wave' Component 1 changes reciprocally.  [-]
               'T_freq' : 1, # Frequency of temperature oscillation for 'wave', 'square wave' [s^-1]; switching time for 'smooth step' [s]
               'x_freq' : 1, # Frequency of oscillation of components 0 and 1 for 'wave', 'square wave' [s^-1]; switching time for 'smooth step' [s]
               'T_steps' : [(5, 1), (6, 2), (8, 3), (-10, 4)], # Tuples of new temperature amplitude and starting time of said amplitude for 'steps' ([K], [s])
               'x_steps' : [(0.05, 1), (-0.03, 2), (0.08, 3), (0.1, 4)] # Tuples of new composition amplitude and starting time of said amplitude for 'steps' ([-], [s])
             }


     # Time-related variables.
     time = {
              't_0' : 0, # Start-time of simulation; [s]
              't_max' : 5, # End-time of simulation; [s]
              'dt_save' : 0.05, # Interval at which results are saved, does not influence the solver steps; [s]
          }
     

     # Define numerical setup of particle and integrator.
     numerics = { 
                   'r_steps' : 100,      # Radial steps [-]
                   'solver' : 'idas',
                   'options' : {
                              "abstol": 1e-12,
                              "reltol": 1e-12,
                              "monitor": "",
                              "max_num_steps": 1e4, 
                              "print_time": False,
                              "verbose": False,
                               },
                    'Heavyside-K' : 15e3 # Steepness of the tanh approximation of the Heaviside step in the fluid boundary conditions; [1/s]
               }
     
     
     def __init__(self):
          # The class attributes above are the defaults. Every instance gets its own deep copies of the
          # dictionaries and lists, so that e.g. params.BC['x_0_i'] = ... only changes this instance and not
          # the defaults of all instances created afterwards (e.g. in parameter studies).
          for name, value in vars(Parameters).items():
               if isinstance(value, (dict, list)):
                    setattr(self, name, copy.deepcopy(value))


     def settings(self):
          """User settings as a JSON-compatible dictionary, e.g. to document a simulation case."""
          return to_builtin({
               'BC': self.BC,
               'components': self.components,
               'reactions': [reaction.name for reaction in self.reactions],
               'isothermal': self.isothermal,
               'particle': self.particle,
               'diff_model': self.diff_model,
               'fluid': self.fluid,
               'numerics': self.numerics,
               'time': self.time,
               })
