import numpy as np
import pytest

from cylindrical_electrostatics import (
    CylinderProblem,
    cap_surface_charge,
    electric_field,
    potential,
    wall_surface_charge,
)


def test_side_wall_boundary_condition() -> None:
    problem = CylinderProblem(terms=30)
    z = np.linspace(-0.95, 0.95, 31)
    assert np.max(np.abs(potential(problem.radius, z, problem))) < 1e-12


def test_cap_boundary_condition_away_from_corner() -> None:
    problem = CylinderProblem(terms=80)
    r = np.linspace(0, 0.85, 60)
    values = potential(r, problem.half_height, problem)
    # The boundary expansion converges slowly at the axis; this tolerance is
    # an observed truncation error rather than an extrapolated claim.
    assert np.max(np.abs(values - problem.voltage)) < 0.09


def test_potential_is_even_and_axial_field_is_odd() -> None:
    problem = CylinderProblem(terms=35)
    r = np.array([0.0, 0.25, 0.75])
    z = np.array([0.1, 0.3, 0.7])
    assert np.allclose(potential(r, z, problem), potential(r, -z, problem))
    radial_plus, axial_plus = electric_field(r, z, problem)
    radial_minus, axial_minus = electric_field(r, -z, problem)
    assert np.allclose(radial_plus, radial_minus)
    assert np.allclose(axial_plus, -axial_minus)


def test_radial_field_is_regular_on_axis() -> None:
    radial, _axial = electric_field(0.0, np.linspace(-0.8, 0.8, 15))
    assert np.max(np.abs(radial)) < 1e-14


def test_analytical_field_matches_numerical_gradient() -> None:
    problem = CylinderProblem(terms=50)
    r, z, step = 0.43, 0.28, 1e-5
    numerical_r = -(
        potential(r + step, z, problem) - potential(r - step, z, problem)
    ) / (2 * step)
    numerical_z = -(
        potential(r, z + step, problem) - potential(r, z - step, problem)
    ) / (2 * step)
    analytical_r, analytical_z = electric_field(r, z, problem)
    assert analytical_r == pytest.approx(float(numerical_r), rel=2e-6)
    assert analytical_z == pytest.approx(float(numerical_z), rel=2e-6)


def test_surface_charge_sign_and_cap_symmetry() -> None:
    problem = CylinderProblem(terms=60)
    cap_r = np.linspace(0, 0.8, 40)
    top, bottom = cap_surface_charge(cap_r, problem)
    assert np.allclose(top, bottom)
    assert np.all(top > 0)
    wall = wall_surface_charge(np.linspace(-0.8, 0.8, 41), problem)
    assert np.all(wall < 0)


def test_interior_series_converges() -> None:
    r = np.array([0.1, 0.4, 0.7])
    z = np.array([0.0, 0.2, 0.5])
    reference = potential(r, z, CylinderProblem(terms=80))
    error_10 = np.linalg.norm(potential(r, z, CylinderProblem(terms=10)) - reference)
    error_30 = np.linalg.norm(potential(r, z, CylinderProblem(terms=30)) - reference)
    assert error_30 < error_10


def test_invalid_geometry_and_coordinates_are_rejected() -> None:
    with pytest.raises(ValueError):
        CylinderProblem(radius=0)
    with pytest.raises(ValueError):
        potential(1.1, 0)
    with pytest.raises(ValueError):
        electric_field(0.5, 1.1)
    with pytest.raises(ValueError):
        cap_surface_charge(0.5, inward_offset=0)
