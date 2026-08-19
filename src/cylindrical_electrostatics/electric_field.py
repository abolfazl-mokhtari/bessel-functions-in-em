"""Analytical electric-field components from the Bessel series."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import j0, j1

from .potential import (
    CylinderProblem,
    _coordinates,
    _cosh_ratio,
    _sinh_ratio,
    _term_axis,
)


def electric_field(
    r: ArrayLike, z: ArrayLike, problem: CylinderProblem = CylinderProblem()
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return radial and axial components ``(E_r, E_z)`` inside the domain."""

    radius, height = _coordinates(r, z, problem)
    zeros = _term_axis(problem.zeros, radius.ndim)
    radial_argument = zeros * radius / problem.radius
    scaled_z = zeros * height / problem.radius
    scaled_height = zeros * problem.half_height / problem.radius
    prefactor = 2 * problem.voltage / (problem.radius * j1(zeros))

    radial = np.sum(
        prefactor * j1(radial_argument) * _cosh_ratio(scaled_z, scaled_height),
        axis=0,
    )
    axial = -np.sum(
        prefactor * j0(radial_argument) * _sinh_ratio(scaled_z, scaled_height),
        axis=0,
    )
    return radial, axial
