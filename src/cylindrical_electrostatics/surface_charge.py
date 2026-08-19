"""Surface charge on conductors bounding the cylindrical vacuum domain."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .electric_field import electric_field
from .potential import CylinderProblem

VACUUM_PERMITTIVITY = 8.854_187_812_8e-12


def cap_surface_charge(
    r: ArrayLike,
    problem: CylinderProblem = CylinderProblem(),
    epsilon: float = VACUUM_PERMITTIVITY,
    inward_offset: float | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return a regularized cap-charge estimate from the interior field.

    The normal is defined from each conductor into the vacuum domain. It is
    ``-z_hat`` on the top cap and ``+z_hat`` on the bottom cap. Consequently,
    symmetry gives equal charge density on the two caps. Direct termwise
    differentiation at the discontinuous boundary is not numerically
    convergent under a simple truncation. The field is therefore sampled a
    small distance inside the vacuum. By default this distance is
    ``2*radius/terms``, which tends to zero while damping unresolved modes.
    """

    radius = np.asarray(r, dtype=float)
    if inward_offset is None:
        inward_offset = min(
            2 * problem.radius / problem.terms,
            problem.half_height / 4,
        )
    if not np.isfinite(inward_offset) or not 0 < inward_offset < problem.half_height:
        raise ValueError("inward_offset must lie between zero and half_height.")
    top_z = problem.half_height - inward_offset
    bottom_z = -problem.half_height + inward_offset
    _top_radial, top_axial = electric_field(radius, top_z, problem)
    _bottom_radial, bottom_axial = electric_field(
        radius, bottom_z, problem
    )
    return -epsilon * top_axial, epsilon * bottom_axial


def wall_surface_charge(
    z: ArrayLike,
    problem: CylinderProblem = CylinderProblem(),
    epsilon: float = VACUUM_PERMITTIVITY,
) -> NDArray[np.float64]:
    """Return charge density on the inward face of the cylindrical wall.

    The conductor-to-vacuum normal is ``-r_hat`` on the wall.
    """

    height = np.asarray(z, dtype=float)
    radial, _axial = electric_field(problem.radius, height, problem)
    return -epsilon * radial
