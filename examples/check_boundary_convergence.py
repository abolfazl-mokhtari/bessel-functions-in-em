"""Print cap-boundary errors away from the discontinuous circular edge."""

import numpy as np

from cylindrical_electrostatics import CylinderProblem, potential

r = np.linspace(0, 0.9, 301)
for terms in (5, 10, 20, 40, 80):
    problem = CylinderProblem(terms=terms)
    error = np.max(np.abs(potential(r, problem.half_height, problem) - problem.voltage))
    print(f"terms={terms:2d}: max cap error for r/a <= 0.9 is {error:.6e}")
