"""Regenerate all representative figures used by the README and report."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from cylindrical_electrostatics import (
    CylinderProblem,
    cap_surface_charge,
    electric_field,
    potential,
    wall_surface_charge,
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "figures"
OUTPUT.mkdir(exist_ok=True)
PROBLEM = CylinderProblem(terms=60)


def potential_and_field_2d() -> None:
    r = np.linspace(0, PROBLEM.radius, 180)
    z = np.linspace(-0.98 * PROBLEM.half_height, 0.98 * PROBLEM.half_height, 280)
    radius, height = np.meshgrid(r, z)
    phi = potential(radius, height, PROBLEM)
    field_r, field_z = electric_field(radius, height, PROBLEM)

    fig, axis = plt.subplots(figsize=(6.8, 5.2), constrained_layout=True)
    contour = axis.contourf(radius, height, phi, levels=30, cmap="viridis")
    fig.colorbar(contour, ax=axis, label="potential / V")
    path = axis.streamplot(
        r, z, field_r, field_z, color="white", density=1.1,
        linewidth=0.65, arrowsize=0.7,
    )
    path.lines.set_alpha(0.8)
    axis.set(xlabel="radial coordinate r / a", ylabel="axial coordinate z / a",
             title="Potential and electric field in the meridional plane")
    fig.savefig(OUTPUT / "potential_cross_section.png", dpi=180)
    plt.close(fig)

    magnitude = np.hypot(field_r, field_z)
    safe = np.where(magnitude > 0, magnitude, 1)
    fig, axis = plt.subplots(figsize=(6.8, 5.2), constrained_layout=True)
    axis.streamplot(
        r, z, field_r / safe, field_z / safe, density=1.4,
        color=np.log10(np.maximum(magnitude, 1e-8)), cmap="plasma",
        linewidth=0.8,
    )
    axis.set(xlabel="radial coordinate r / a", ylabel="axial coordinate z / a",
             title="Electric-field direction (normalized for visibility)")
    fig.savefig(OUTPUT / "electric_field_2d.png", dpi=180)
    plt.close(fig)


def electric_field_3d() -> None:
    radii = np.linspace(0.08, 0.92, 7)
    angles = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    heights = np.linspace(-0.85, 0.85, 9)
    radius, angle, height = np.meshgrid(radii, angles, heights, indexing="ij")
    field_r, field_z = electric_field(radius, height, PROBLEM)
    field_x = field_r * np.cos(angle)
    field_y = field_r * np.sin(angle)
    magnitude = np.sqrt(field_x**2 + field_y**2 + field_z**2)
    field_x /= magnitude
    field_y /= magnitude
    field_z /= magnitude
    x = radius * np.cos(angle)
    y = radius * np.sin(angle)

    fig = plt.figure(figsize=(7, 6), constrained_layout=True)
    axis = fig.add_subplot(111, projection="3d")
    axis.quiver(x, y, height, field_x, field_y, field_z,
                length=0.12, normalize=False, color="#2166ac", linewidth=0.5)
    theta = np.linspace(0, 2 * np.pi, 100)
    for z_value in (-1, 1):
        axis.plot(np.cos(theta), np.sin(theta), z_value, color="0.3", lw=0.8)
    axis.set(xlabel="x / a", ylabel="y / a", zlabel="z / a",
             title="Three-dimensional electric-field directions")
    axis.set_box_aspect((1, 1, 1.5))
    fig.savefig(OUTPUT / "electric_field_3d.png", dpi=180)
    plt.close(fig)


def surface_charge_figures() -> None:
    # The exact corner is omitted because the ideal boundary condition is
    # discontinuous there and the surface charge is singular.
    r = np.linspace(0, 0.98 * PROBLEM.radius, 350)
    top, bottom = cap_surface_charge(r, PROBLEM)
    z = np.linspace(-0.98 * PROBLEM.half_height, 0.98 * PROBLEM.half_height, 400)
    wall = wall_surface_charge(z, PROBLEM)

    fig, axis = plt.subplots(figsize=(6.4, 4.2), constrained_layout=True)
    axis.plot(r, top, label="top cap")
    axis.plot(r, bottom, "--", label="bottom cap")
    axis.set(xlabel="r / a", ylabel=r"surface charge density $\sigma$ / C m$^{-2}$",
             title="Regularized charge estimate on the two caps")
    axis.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    axis.grid(alpha=0.25)
    axis.legend()
    fig.savefig(OUTPUT / "surface_charge_caps.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(6.4, 4.2), constrained_layout=True)
    axis.plot(z, wall, color="#b2182b")
    axis.set(xlabel="z / a", ylabel=r"surface charge density $\sigma$ / C m$^{-2}$",
             title="Charge on the grounded cylindrical wall")
    axis.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    axis.grid(alpha=0.25)
    fig.savefig(OUTPUT / "surface_charge_wall.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    potential_and_field_2d()
    electric_field_3d()
    surface_charge_figures()
    for figure in sorted(OUTPUT.glob("*.png")):
        print(figure)
