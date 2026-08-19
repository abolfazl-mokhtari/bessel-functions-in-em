# Electromagnetism and Bessel Functions

An analytical and numerical study of an electrostatic boundary-value problem in cylindrical geometry, completed entirely by **Abolfazl Mokhtari** as a course-based mathematical physics project. It uses separation of variables, Fourier-Bessel expansions, analytical field derivatives, and numerical convergence checks to calculate the potential, electric field, and induced surface charge inside a finite cylindrical boundary.

## Boundary-value problem

The axisymmetric vacuum domain is

$$
0\le r<a,\qquad -b<z<b.
$$

The circular caps at $z=\pm b$ are held at potential $V$, while the cylindrical wall at $r=a$ is grounded. The cap and wall conditions are discontinuous at their circular junction; numerical comparisons therefore exclude the exact corner.

With $Z''/Z=k^2$ and angular mode $\nu$, the radial equation is

$$
R''+\frac{1}{r}R'+\left(k^2-\frac{\nu^2}{r^2}\right)R=0.
$$

This sign structure is essential: it leads to ordinary Bessel functions $J_\nu(kr)$, while the axial factor is hyperbolic. Axisymmetry sets $\nu=0$, regularity at $r=0$ excludes $Y_0$, and the wall condition selects the positive zeros $\alpha_{0,n}$ of $J_0$, indexed from $n=1$.

The resulting potential is

$$
\Phi(r,z)=\sum_{n=1}^{\infty}
\frac{2V}{\alpha_{0,n}J_1(\alpha_{0,n})}
J_0\!\left(\frac{\alpha_{0,n}r}{a}\right)
\frac{\cosh(\alpha_{0,n}z/a)}{\cosh(\alpha_{0,n}b/a)}.
$$

## Electric field and numerical evaluation

The code differentiates the series analytically to obtain $E_r=-\partial_r\Phi$ and $E_z=-\partial_z\Phi$. Hyperbolic-function ratios are evaluated in a scaled form to avoid overflow for large mode number or aspect ratio.

![Potential and electric field](figures/potential_cross_section.png)

![Three-dimensional field directions](figures/electric_field_3d.png)

The three-dimensional plot shows normalized field directions, not integrated field lines; arrow lengths are not field magnitudes.

## Surface charge and normal convention

Surface charge is defined by

$$
\sigma=\varepsilon_0\mathbf E\cdot\hat{\mathbf n}_{c\to\Omega},
$$

where $\hat{\mathbf n}_{c\to\Omega}$ points from each conductor into the vacuum domain. It is $-\hat z$ on the top cap, $+\hat z$ on the bottom cap, and $-\hat r$ on the wall. The two caps therefore have equal positive charge density by reflection symmetry for $V>0$; the grounded wall has negative charge density away from the corner. A simple truncation of the termwise cap derivative is oscillatory at the discontinuous boundary. The numerical cap curve is therefore evaluated a documented distance $2a/N$ inside the vacuum, where $N$ is the number of retained modes. This interior/Abel-type regularization tends toward the boundary as $N$ increases and is reported as an estimate, not an exact resolved edge value.

![Surface charge on the caps](figures/surface_charge_caps.png)

![Surface charge on the wall](figures/surface_charge_wall.png)

The ideal discontinuous boundary produces an edge singularity. Truncated series near the corner show Gibbs-type behavior, so the plots stop at 98% of the cap radius or half-height and do not claim resolved edge values.

## Validation

The test suite checks:

- the grounded-wall boundary condition;
- cap-potential agreement away from the corner;
- even $z$-symmetry of the potential and the corresponding field symmetry;
- regular radial field at the axis;
- analytical field components against centered numerical derivatives;
- equal regularized cap-charge signs and the opposite wall-charge sign;
- convergence of the truncated series at interior points.

## Repository structure

```text
src/cylindrical_electrostatics/  potential, field, and surface-charge modules
examples/                        figure generation and convergence check
figures/                         regenerated outputs with descriptive names
tests/                           boundary, symmetry, derivative, and convergence tests
docs/report/                     corrected technical report and compiled PDF
```

## Installation and reproduction

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
```

Activate the environment (`source .venv/bin/activate` on macOS/Linux or `.venv\Scripts\activate` on Windows), then run:

```bash
python -m pip install -e .
python -m pip install pytest
python examples/generate_figures.py
python examples/check_boundary_convergence.py
pytest
```

To rebuild the report, run `pdflatex report.tex` twice from `docs/report/` in a TeX distribution with the standard AMS, graphics, geometry, and hyperref packages.

## Scope and limitations

- The model is electrostatic, axisymmetric, and assumes ideal conductors.
- The boundary values are discontinuous at the cap-wall junction.
- Surface charge close to the sharp ideal edge is singular and not numerically resolved here.
- Series truncation is explicit through `CylinderProblem(terms=...)`; accuracy depends on position and truncation.
- The calculation addresses one boundary-value problem rather than a general-purpose PDE solver.

## Project context

- **Author:** Abolfazl Mokhtari
- **Context:** Coursework / computational study in mathematical physics
