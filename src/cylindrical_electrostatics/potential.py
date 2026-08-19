"""Potential inside a finite cylinder from a Fourier-Bessel series."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import j0, j1, jn_zeros


@dataclass(frozen=True)
class CylinderProblem:
    """Geometry and truncation for the cylindrical boundary-value problem.

    The vacuum domain is ``0 <= r <= radius`` and
    ``-half_height <= z <= half_height``. The two caps are held at
    ``voltage`` and the cylindrical wall at zero potential, apart from the
    idealized discontinuity where a cap meets the wall.
    """

    radius: float = 1.0
    half_height: float = 1.0
    voltage: float = 1.0
    terms: int = 50

    def __post_init__(self) -> None:
        if not math.isfinite(self.radius) or self.radius <= 0:
            raise ValueError("radius must be finite and positive.")
        if not math.isfinite(self.half_height) or self.half_height <= 0:
            raise ValueError("half_height must be finite and positive.")
        if not math.isfinite(self.voltage):
            raise ValueError("voltage must be finite.")
        if not isinstance(self.terms, int) or self.terms <= 0:
            raise ValueError("terms must be a positive integer.")

    @property
    def zeros(self) -> NDArray[np.float64]:
        """The first ``terms`` positive zeros of :math:`J_0`."""

        return jn_zeros(0, self.terms)


def _coordinates(
    r: ArrayLike, z: ArrayLike, problem: CylinderProblem
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    radius = np.asarray(r, dtype=float)
    height = np.asarray(z, dtype=float)
    radius, height = np.broadcast_arrays(radius, height)
    tolerance = 1e-12 * max(problem.radius, problem.half_height, 1.0)
    if not np.all(np.isfinite(radius)) or not np.all(np.isfinite(height)):
        raise ValueError("Coordinates must be finite.")
    if np.any(radius < -tolerance) or np.any(radius > problem.radius + tolerance):
        raise ValueError("r must lie inside the cylindrical domain.")
    if np.any(np.abs(height) > problem.half_height + tolerance):
        raise ValueError("z must lie inside the cylindrical domain.")
    return radius, height


def _term_axis(values: NDArray[np.float64], dimensions: int) -> NDArray[np.float64]:
    return values.reshape((-1,) + (1,) * dimensions)


def _cosh_ratio(
    scaled_z: NDArray[np.float64], scaled_height: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Evaluate cosh(scaled_z)/cosh(scaled_height) without overflow."""

    absolute = np.abs(scaled_z)
    return (
        np.exp(absolute - scaled_height)
        * (1 + np.exp(-2 * absolute))
        / (1 + np.exp(-2 * scaled_height))
    )


def _sinh_ratio(
    scaled_z: NDArray[np.float64], scaled_height: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Evaluate sinh(scaled_z)/cosh(scaled_height) without overflow."""

    absolute = np.abs(scaled_z)
    return (
        np.sign(scaled_z)
        * np.exp(absolute - scaled_height)
        * (1 - np.exp(-2 * absolute))
        / (1 + np.exp(-2 * scaled_height))
    )


def potential(
    r: ArrayLike, z: ArrayLike, problem: CylinderProblem = CylinderProblem()
) -> NDArray[np.float64]:
    """Evaluate the truncated axisymmetric potential series.

    Positive Bessel zeros are indexed mathematically from ``n=1``. SciPy's
    returned array element zero therefore represents :math:`\alpha_{0,1}`.
    """

    radius, height = _coordinates(r, z, problem)
    zeros = _term_axis(problem.zeros, radius.ndim)
    radial_argument = zeros * radius / problem.radius
    scaled_z = zeros * height / problem.radius
    scaled_height = zeros * problem.half_height / problem.radius
    coefficients = (
        2 * problem.voltage / (zeros * j1(zeros))
    )
    values = coefficients * j0(radial_argument) * _cosh_ratio(
        scaled_z, scaled_height
    )
    return np.sum(values, axis=0)
