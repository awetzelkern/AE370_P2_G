# AE 370 Group Project 2 · Acoustic transmission through a graded foam wall

This project models how a layered wall attenuates a 100 Hz engine tone traveling into a cabin. We solve a one-dimensional damped wave equation, examine the stability and accuracy of the numerical method, and use it to study how foam thickness affects transmission loss.

## Where to start

| File | What to look for |
|---|---|
| [main.ipynb](main.ipynb) | The graded-foam study. Sections 1–3 define the model and examine the sparse Jacobian, stiffness, and stability. Section 4 checks the solver and compares it with a frequency-domain reference. Sections 5–7 report the design results, sweep foam thickness, and visualize the pressure wave. |
| [exact_comparison.ipynb](exact_comparison.ipynb) | The constant-foam benchmark. It compares the same time-domain solver with a closed-form steady-state solution at two probes, then examines grid and time-step refinement. |
| [acoustics.py](acoustics.py) | The shared source, material properties, wall geometry, spatial discretization, and solvers. |

### Reproduce the results

1. Open a terminal in this directory and install the dependencies with `python3 -m pip install -r requirements.txt`.
2. Open either notebook in VS Code with the Jupyter extension or in JupyterLab. Select the Python environment where you installed the dependencies. Run the cells from top to bottom.
3. The final cell of the main notebook generates and displays `graded_wall.gif`. You can skip it when reviewing the numerical results. Set `RUN_RADAU = True` in section 7 to run the optional Radau simulation with one-sided boundary discretization.

## Physical model

The domain is 2 m long. A 28 Pa peak sinusoid enters at the left boundary and ramps up over two periods. The wall begins at 1.000 m and consists of **1 mm of aluminum, 49 mm of foam, and 10 mm of Nomex**. The air-side probes sit at 0.5 m on the engine side and 1.5 m on the cabin side. Radiating boundary conditions let outgoing waves leave the domain.

In the graded foam, density and damping increase toward the cabin side while sound speed decreases. The profiles are illustrative, and the nominal material parameters are used for the 100 Hz study. The pressure equation is

$$
\kappa (p_{tt}+\gamma p_t) = \partial_x(\rho^{-1}\partial_x p),
\qquad \kappa = \frac{1}{\rho c^2},
$$

where $\rho$ is density, $c$ is sound speed, and $\gamma$ is the damping rate.

## Numerical method and verification

The spatial discretization uses pressure fluxes between nodes and averages the material coefficients over grid intervals. Integrals split at material interfaces so the 1 mm aluminum skin contributes even on the default 4 mm grid. Within the graded foam, these integrals use 12-point Gauss–Legendre quadrature. The time integrator uses the second-order backward differentiation formula (BDF2), with a trapezoidal first step and a reused sparse LU factorization. The default run uses 500 spatial intervals and a 50 µs time step through 0.15 s.

| 100 Hz case | BDF2 transmission loss | Reference transmission loss | Absolute difference |
|---|---:|---:|---:|
| Graded foam | 11.0304 dB | 11.0209 dB | 0.0096 dB |
| Constant foam | 11.0450 dB | 11.0357 dB | 0.0093 dB |

For **graded foam**, the reference numerically integrates the harmonic pressure and flux equations through the continuous material profile. For **constant foam**, the reference uses the closed-form sine and cosine solutions in each layer and matches pressure and flux at the interfaces. Both references include the surrounding air and the same radiating boundary conditions. In the constant-foam comparison, the largest pressure error over the final two cycles is below **0.15%** of the analytical peak at each probe.

## Reading the results

- **Transmission loss** uses the ratio of incident to transmitted pressure amplitude. The transmitted amplitude comes from a sinusoidal fit to the final two cycles at the cabin probe. The engine-side probe measures incident and reflected waves together, so its total pressure is a separate quantity.
- **Baseline wall** transmits a peak pressure of 7.86 Pa, equivalent to **108.88 dB SPL** for the modeled tone. The fitted amplitudes indicate that roughly 92% of the incident power is reflected and 8% is transmitted.
- **Thickness sweep** keeps the same foam property profiles as functions of fractional depth. As the foam grows from 1 to 10 cm, BDF2 transmission loss rises from **8.85 to 13.10 dB**.

The reported cabin level is the unweighted SPL of a single tone at one probe. The study verifies the solver against benchmarks for the one-dimensional model. Assessing actual cabin exposure would also require the full noise spectrum, other transmission paths, and exposure measurements.
