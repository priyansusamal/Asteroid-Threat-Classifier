"""Orbital mechanics: Kepler elements -> state vectors, numerical N-body-lite propagation.

Units: AU, days, radians internally. Gravity: Sun (point mass) + optional Earth perturbation.
This is a heliocentric ecliptic-J2000 model. It is NOT an impact predictor: no planetary
perturbations beyond Earth, no non-gravitational forces, no covariance/uncertainty propagation.
"""
from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp

K = 0.01720209895                 # Gaussian gravitational constant
MU_SUN = K ** 2                   # AU^3 / day^2
MU_EARTH = MU_SUN / 332946.0487   # Earth/Sun mass ratio
KMS_TO_AUD = 86400.0 / 1.495978707e8
AU_KM = 1.495978707e8
J2000 = 2451545.0
EARTH = dict(a=1.00000261, e=0.01671123, i=-0.00001531, om=0.0, w=102.93768193, ma=100.46457166 - 102.93768193)


def kepler_E(M, e, tol=1e-13):
    M = np.mod(M, 2 * np.pi)
    E = M + e * np.sin(M) if e < 0.8 else np.pi * np.ones_like(M)
    for _ in range(60):
        d = (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
        E = E - d
        if np.max(np.abs(d)) < tol:
            break
    return E


def _rot(om, i, w):
    co, so, ci, si, cw, sw = np.cos(om), np.sin(om), np.cos(i), np.sin(i), np.cos(w), np.sin(w)
    return np.array([[co * cw - so * sw * ci, -co * sw - so * cw * ci, so * si],
                     [so * cw + co * sw * ci, -so * sw + co * cw * ci, -co * si],
                     [sw * si, cw * si, ci]])


def elements_to_state(a, e, i, om, w, ma, mu=MU_SUN, dM=0.0):
    """Degrees in, AU & AU/day out. dM: extra mean anomaly (rad) to advance."""
    i, om, w, M = np.radians([i, om, w, ma]); M = M + dM
    E = float(kepler_E(np.array([M]), e)[0])
    r_pf = np.array([a * (np.cos(E) - e), a * np.sqrt(1 - e ** 2) * np.sin(E), 0.0])
    rn = a * (1 - e * np.cos(E))
    v_pf = np.sqrt(mu * a) / rn * np.array([-np.sin(E), np.sqrt(1 - e ** 2) * np.cos(E), 0.0])
    R = _rot(om, i, w)
    return R @ r_pf, R @ v_pf


def earth_position(jd):
    jd = np.atleast_1d(jd).astype(float)
    n = K / EARTH["a"] ** 1.5
    out = np.empty((len(jd), 3))
    for k, t in enumerate(jd):
        out[k] = elements_to_state(**EARTH, dM=n * (t - J2000))[0]
    return out


def orbit_path(a, e, i, om, w, npts=720):
    """Closed geometric orbit (for plotting)."""
    E = np.linspace(0, 2 * np.pi, npts)
    r_pf = np.stack([a * (np.cos(E) - e), a * np.sqrt(1 - e ** 2) * np.sin(E), np.zeros_like(E)])
    R = _rot(*np.radians([om, i, w])[[0, 1, 2]])
    return (R @ r_pf).T


def apsides(a, e):
    return a * (1 - e), a * (1 + e)


@dataclass
class SimResult:
    t_jd: np.ndarray
    pos: np.ndarray
    vel: np.ndarray
    earth: np.ndarray
    dist_earth: np.ndarray
    min_dist_au: float
    min_dist_jd: float
    energy_drift: float


def propagate(a, e, i, om, w, ma, epoch_jd, years=5.0, dv_kms=(0, 0, 0), include_earth=True,
              steps=1500, rtol=1e-11, atol=1e-13) -> SimResult:
    """Integrate from epoch for `years` (negative = backwards) with DOP853."""
    r0, v0 = elements_to_state(a, e, i, om, w, ma)
    v0 = v0 + np.asarray(dv_kms, float) * KMS_TO_AUD
    T = years * 365.25
    t_eval = np.linspace(0, T, steps)

    def f(t, y):
        r, v = y[:3], y[3:]
        acc = -MU_SUN * r / np.linalg.norm(r) ** 3
        if include_earth:
            re = earth_position(epoch_jd + t)[0]
            d = re - r
            acc += MU_EARTH * (d / np.linalg.norm(d) ** 3 - re / np.linalg.norm(re) ** 3)
        return np.concatenate([v, acc])

    sol = solve_ivp(f, (0, T), np.concatenate([r0, v0]), t_eval=t_eval, method="DOP853", rtol=rtol, atol=atol)
    pos, vel = sol.y[:3].T, sol.y[3:].T
    jd = epoch_jd + sol.t
    earth = earth_position(jd)
    dist = np.linalg.norm(pos - earth, axis=1)
    k = int(np.argmin(dist))
    eps = lambda r, v: 0.5 * np.dot(v, v) - MU_SUN / np.linalg.norm(r)
    e0 = eps(pos[0], vel[0])
    drift = abs((eps(pos[-1], vel[-1]) - e0) / e0)
    return SimResult(jd, pos, vel, earth, dist, float(dist[k]), float(jd[k]), float(drift))


def jd_to_iso(jd):
    from datetime import datetime, timedelta
    return (datetime(2000, 1, 1, 12) + timedelta(days=float(jd) - J2000)).strftime("%Y-%m-%d")
PLANETS = {  # J2000 mean elements: a, e, i, Omega, varpi, L  (deg), colour, draw radius
    "Mercury": (0.38709927, 0.20563593, 7.00497902, 48.33076593, 77.45779628, 252.25032350, "#b5b5b5", .010),
    "Venus":   (0.72333566, 0.00677672, 3.39467605, 76.67984255, 131.60246718, 181.97909950, "#e8c07a", .018),
    "Mars":    (1.52371034, 0.09339410, 1.84969142, 49.55953891, -23.94362959, -4.55343205, "#e0643c", .015),
    "Jupiter": (5.20288700, 0.04838624, 1.30439695, 100.47390909, 14.72847983, 34.39644051, "#d9a36a", .045),
}


def planet_data(jds):
    """Return list of dicts (name,color,radius,path,track) for the context planets."""
    out = []
    for name, (a, e, i, om, vp, L, col, rad) in PLANETS.items():
        w, ma = vp - om, L - vp
        n = K / a ** 1.5
        track = np.array([elements_to_state(a, e, i, om, w, ma, dM=n * (jd - J2000))[0] for jd in jds])
        out.append(dict(name=name, color=col, radius=rad, path=orbit_path(a, e, i, om, w), track=track))
    return out