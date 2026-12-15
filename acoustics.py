"""One-dimensional acoustic wall model. All inputs use SI units."""
import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_ivp
from scipy.sparse import bmat, diags, identity
from scipy.sparse.linalg import splu

L = 2.0                  # domain length (m)
N_BASE = 500             # number of subintervals in the base grid (501 nodes, dx = 4 mm)
freq = 100               # source frequency (Hz)
omega = 2.0 * np.pi * freq
A = 28                  # incident wave amplitude (Pa)
T_RAMP = 2.0 / freq      # the source is ramped up over two periods (s)
t_end = 0.15             # simulation end time (150 ms)
Nt_eval = 300            # number of time snapshots used for the animation
P_REF = 20e-6            # reference pressure for dB SPL (Pa)

# ---------------------------------------------------------------- materials
# (density [kg/m^3], sound speed [m/s], damping [1/s] - DEPENDENT ON FREQUENCY)
MATERIALS = { # AT 100 Hz
    "cruise_air":      (0.4,  298,  0.05),  
    "aluminum": (2700.0, 6400.0, 0.2),    # Bulk longitudinal wave; low structural loss (eta ~ 6e-4)
    "nomex":    (40.0,   450.0,  8.0),    # Lightweight honeycomb core; moderate damping (eta ~ 0.025)
    "foam":     (30.0,   180.0,  150.0),  # Open-cell acoustic foam; slowed effective wave speed + strong loss
    "cabin_air": (0.99,  332,  0.05)
}

RHO_CRUISE, C_CRUISE, LOSS_CRUISE = MATERIALS["cruise_air"]
RHO_CABIN,  C_CABIN,  LOSS_CABIN  = MATERIALS["cabin_air"]
Z_CRUISE = RHO_CRUISE * C_CRUISE
Z_CABIN  = RHO_CABIN * C_CABIN

def wall_with_foam(h):
    # The base wall with the foam layer h metres thick (aluminum skin in front, Nomex behind).
    if h <= 0:
        raise ValueError("Foam thickness must be positive")
    return [(1.000, 1.001, "aluminum"), (1.001, 1.001 + h, "foam"), (1.001 + h, 1.011 + h, "nomex")]


WALL_LAYERS = wall_with_foam(0.049)

def wall_extent(wall_layers):
    if not wall_layers: return None
    return min(s for s,_,_ in wall_layers), max(e for _,e,_ in wall_layers)

def air_name(x, wall_layers=WALL_LAYERS):
    ext = wall_extent(wall_layers)
    return "cabin_air" if ext is not None and x >= ext[1] else "cruise_air"

def end_speeds(wall_layers=WALL_LAYERS):          # no wall (uniform-air tests) -> cruise air at both ends
    return C_CRUISE, (C_CABIN if wall_layers else C_CRUISE)

def properties(material, u):
    """Local (density, speed, damping) at fractional depth u in a layer."""
    rho, c, gamma = MATERIALS[material]
    if material == "foam":
        # Illustrative grading from the aluminum side to the Nomex side.
        rho *= 1 + 0.35 * np.tanh(3 * (u - 0.5))
        c *= 1 - 0.15 * np.sin(np.pi * (u - 0.5))
        gamma *= 0.6 + 0.8 * u**2
    return rho, c, gamma


def grid(n):
    # Nodes x_j = j dx, j = 0..n, with dx = L/n.
    return np.linspace(0.0, L, n + 1), L / n


def material_profile(xx, wall_layers=WALL_LAYERS):
    xx = np.asarray(xx, dtype=float)

    ext = wall_extent(wall_layers)
    x_back = np.inf if ext is None else ext[1]

    rho_ = np.where(xx >= x_back,
                    RHO_CABIN, RHO_CRUISE).astype(float)
    c_ = np.where(xx >= x_back,
                  C_CABIN, C_CRUISE).astype(float)
    g_ = np.where(xx >= x_back,
                  LOSS_CABIN, LOSS_CRUISE).astype(float)

    for start, end, material in wall_layers:
        mask = (xx >= start) & (xx < end)
        u = (xx[mask] - start) / (end - start)

        rho_[mask], c_[mask], g_[mask] = properties(material, u)

    return rho_, c_, g_


def layer_name_at(xj, wall_layers=WALL_LAYERS):
    for s, e, m in wall_layers:
        if s <= xj < e:
            return m
    return air_name(xj, wall_layers)


# ---------------------------------------------------------------- the incident wave
def ramp(t):
    # Smooth switch-on: 0 for t <= 0, sin^2(pi t / (2 T_RAMP)) up to T_RAMP, then 1.
    t = np.asarray(t, dtype=float)
    return np.where(t <= 0, 0.0, np.where(t < T_RAMP, np.sin(np.pi * t / (2 * T_RAMP))**2, 1.0))


def ramp_dot(t):
    t = np.asarray(t, dtype=float)
    return np.where((t > 0) & (t < T_RAMP), (np.pi / (2 * T_RAMP)) * np.sin(np.pi * t / T_RAMP), 0.0)


def f_inc(t):
    # Incident (right-going) wave at x = 0, in Pa: f(t) = A r(t) sin(omega t). Works on arrays.
    t = np.asarray(t, dtype=float)
    return A * ramp(t) * np.sin(omega * t)


def f_inc_dot(t):
    # f'(t): the source term that enters the boundary condition at x = 0.
    t = np.asarray(t, dtype=float)
    return A * (ramp_dot(t) * np.sin(omega * t) + ramp(t) * omega * np.cos(omega * t))


# Split cells at interfaces before applying Gauss-Legendre quadrature.
points, weights = np.polynomial.legendre.leggauss(12)


def cell_average(a, b, prop, wall_layers=WALL_LAYERS):
    """Integrate the requested coefficient, including partial cells and air gaps."""
    air = prop(*MATERIALS["cruise_air"])
    total = air * (b - a)
    ext = wall_extent(wall_layers)
    if ext is not None:
        behind = np.maximum(0, b - np.maximum(a, ext[1]))
        total = total + (prop(*MATERIALS["cabin_air"]) - air) * behind
    for start, end, material in wall_layers:
        left = np.maximum(a, start)
        width = np.maximum(0, np.minimum(b, end) - left)
        if material == "foam":
            x = left[..., None] + width[..., None] * (points + 1) / 2
            u = np.clip((x - start) / (end - start), 0, 1)
            average = prop(*properties(material, u)) @ (weights / 2)
        else:
            average = prop(*MATERIALS[material])
        total = total + (average - air) * width
    return total / (b - a)


def coefficients(x, dx, wall_layers):
    # cell averages at the nodes, and the average of rho over [x_j, x_{j+1}] at the faces
    kappa = cell_average(x - dx / 2, x + dx / 2, lambda r, c, g: 1.0 / (r * c * c), wall_layers)
    kappa_gamma = cell_average(x - dx / 2, x + dx / 2, lambda r, c, g: g / (r * c * c), wall_layers)
    b = 1.0 / cell_average(x[:-1], x[1:], lambda r, c, g: r, wall_layers)      # b_{j+1/2}, j = 0..n-1

    return kappa, kappa_gamma / kappa, b


def build_M(n, wall_layers=WALL_LAYERS):
    # The 2(n+1) x 2(n+1) matrix M of y' = M y + g(t), y = [p_0..p_n, v_0..v_n], for n subintervals.
    #
    # Returns
    # -------
    # M : scipy.sparse matrix in csc format
    x, dx = grid(n)
    kappa, d, b = coefficients(x, dx, wall_layers)
    b_left = np.append(b[0], b)       # b_{j-1/2}; the ghost face at x_0 copies b_{1/2}
    b_right = np.append(b, b[-1])     # b_{j+1/2}; the ghost face at x_n copies b_{n-1/2}
    main = -(b_left + b_right) / (kappa * dx**2)
    upper = b / (kappa[:-1] * dx**2)  # K[j, j+1]
    lower = b / (kappa[1:] * dx**2)   # K[j, j-1]
    upper[0] *= 2.0                   # row 0: ghost value mirrors p_1, so the coupling is doubled
    lower[-1] *= 2.0                  # row n: same
    K = diags([lower, main, upper], [-1, 0, 1], format="csc")
    c_left, c_right = end_speeds(wall_layers)
    d[0]  += 2.0 * c_left  / dx
    d[-1] += 2.0 * c_right / dx
    
    return bmat([[None, identity(n + 1)], [K, -diags(d)]], format="csc")


def g_vec(t, n, f_dot=f_inc_dot):
    # The vector g(t), length 2(n+1): the incident wave enters the v_0 row.
    dx = L / n
    g = np.zeros(2 * (n + 1))
    g[n + 1] = 4.0 * C_CRUISE * f_dot(t) / dx
    return g

def wave_rhs(y, t, M, n):
    # f(y, t) = M y + g(t): the right-hand side of the first-order system.
    return M @ y + g_vec(t, n)


def jacobian(y, t, M):
    # Jacobian of wave_rhs with respect to y: constant, equal to M (the IVP is linear).
    return M

def forward_euler(M, g, y_start, t_end, dt):
    # March y' = M y + g(t) with forward Euler (Lecture 10).
    n_steps = int(round(t_end / dt))
    y = np.empty((n_steps + 1, np.size(y_start)))
    y[0] = y_start
    for k in range(n_steps):
        y[k + 1] = y[k] + dt * (M @ y[k] + g(k * dt))
    return y, np.arange(n_steps + 1) * dt


def bdf2_zeta_max(w):
    # Largest root modulus of (3 - 2w) zeta^2 - 4 zeta + 1 = 0  (BDF2 applied to y' = lambda y, w = dt lambda).
    w = np.asarray(w, dtype=complex)
    s = np.sqrt(1 + 2 * w)
    return np.maximum(np.abs((2 + s) / (3 - 2 * w)), np.abs((2 - s) / (3 - 2 * w)))

def bdf2_wave(M, g, y_start, t_end, dt):
    # March y' = M y + g(t) from t = 0 to t_end with BDF2, started with one trapezoid step.
    #
    # Parameters
    # ----------
    # M : sparse matrix, (N, N)
    # g : function of t returning an array of length N
    # y_start : array of length N, the state at t = 0
    #
    # Returns
    # -------
    # y : ndarray, shape (number of steps + 1, N); row k is the state at times[k]
    # times : ndarray, the times k dt
    N = M.shape[0]
    n_steps = int(round(t_end / dt))
    times = dt * np.arange(n_steps + 1)
    y = np.zeros((n_steps + 1, N))
    y[0] = y_start
    I = identity(N, format="csc")

    # one trapezoid step: (I - dt/2 M) y^1 = (I + dt/2 M) y^0 + dt/2 (g_0 + g_1)
    lu_start = splu((I - 0.5 * dt * M).tocsc())
    y[1] = lu_start.solve((I + 0.5 * dt * M) @ y[0] + 0.5 * dt * (g(times[0]) + g(times[1])))

    # BDF2: (3I - 2 dt M) y^{k+1} = 4 y^k - y^{k-1} + 2 dt g_{k+1}; the matrix is the same at every step, so factor once
    lu = splu((3.0 * I - 2.0 * dt * M).tocsc())
    for k in range(1, n_steps):
        y[k + 1] = lu.solve(4.0 * y[k] - y[k - 1] + 2.0 * dt * g(times[k + 1]))
    return y, times

def fit_amplitude(times, signal):
    # Least-squares amplitude of a sin(omega t) + b cos(omega t) fitted to the signal.
    B = np.column_stack([np.sin(omega * times), np.cos(omega * times)])
    return np.hypot(*np.linalg.lstsq(B, signal, rcond=None)[0])


def run_wall(wall_layers, n, dt, t_final=t_end):
    # March the full problem with our BDF2.  Returns (y, times).
    M = build_M(n, wall_layers)
    return bdf2_wave(M, lambda t: g_vec(t, n), np.zeros(2 * (n + 1)), t_final, dt)


def tl_from_pressure_ratio(ratio, power=True):
    tl = -20 * np.log10(ratio)
    return tl + 10 * np.log10(Z_CABIN / Z_CRUISE) if power else tl

def transmission_loss(y, times, n, x_probe=1.5, n_periods=2, power=True):
    x, dx = grid(n); j = int(round(x_probe / dx))
    window = times >= times[-1] - n_periods / freq - 1e-12
    return tl_from_pressure_ratio(fit_amplitude(times[window], y[window, j]) / A, power)



def harmonic_reference(wall=WALL_LAYERS, f=freq):
    """Numerical |R|, |T| at 0.5 and 1.5 m with the same radiating ends as BDF2."""
    w = 2 * np.pi * f
    admittance_left  = 1j * w / Z_CRUISE
    admittance_right = 1j * w / (Z_CABIN if wall else Z_CRUISE)
    state = np.array([1, -admittance_right])
    edges = sorted({0, 0.5, 1.5, L, *(x for a, b, _ in wall for x in (a, b))})
    pressure = {}
    for left, right in reversed(list(zip(edges, edges[1:]))):
        layer = next(((a,b,m) for a,b,m in wall if a <= left and right <= b),
             (0, L, air_name(0.5 * (left + right), wall)))
        start, end, material = layer

        def derivative(x, y):
            rho, c, gamma = properties(material, (x - start) / (end - start))
            p, q = y
            return rho * q, (1j * w * gamma - w**2) * p / (rho * c**2)

        result = solve_ivp(derivative, (right, left), state, method="DOP853",
                           rtol=1e-11, atol=1e-13)
        if not result.success:
            raise RuntimeError(result.message)
        state = result.y[:, -1]
        pressure[left] = state[0]

    # Enforce q(0) = i w (p(0) - 2) / (rho_air c_air) for unit incidence.
    scale = 2 / (state[0] - state[1] / admittance_left)
    incident = np.exp(-1j * w * 0.5 / C_CRUISE)
    return abs(scale * pressure[0.5] - incident), abs(scale * pressure[1.5])


def radau_snapshots(wall=WALL_LAYERS, n=N_BASE, times=None):
    """Alternative discretization with one-sided pressure conditions at both ends."""
    if times is None:
        times = np.linspace(0, t_end, Nt_eval)
    x, dx = grid(n)
    kappa, damping, b = coefficients(x, dx, wall)
    interior = kappa[1:-1]
    coupling = sp.diags(
        [b[:-1], -(b[:-1] + b[1:]), b[1:]], [0, 1, 2], shape=(n-1, n+1)
    )
    K = diags(1 / (interior * dx**2)) @ coupling
    boundary = sp.lil_matrix((n+1, n+1))
    c_left, c_right = end_speeds(wall)
    stencil = np.array([-3, 4, -1]) / (2 * dx)
    boundary[0, :3]   = c_left  * stencil
    boundary[-1, -3:] = c_right * stencil[::-1]
    velocity = sp.eye(n+1, n-1, k=-1)
    M = bmat([[boundary, velocity], [K, -diags(damping[1:-1])]], format="csc")

    def rhs(t, y):
        dy = M @ y
        dy[0] += 2 * f_inc_dot(t)
        return dy

    result = solve_ivp(rhs, (0, times[-1]), np.zeros(M.shape[0]), method="Radau",
                       rtol=1e-8, atol=1e-12, jac=M, t_eval=times)
    if not result.success:
        raise RuntimeError(result.message)
    return x, result.y[:n+1]
