"""Kerr QNM bounce radii (Arnaudo & Withers, arXiv:2611.03791) and their crossing times for an equatorial plunge.

Units M = 1. Two QNM families converge from different bounce radii:
  oblate  (Re w_n -> m Omega_H; our prograde/co-rotating overtones):  r*(r_ob) = Re r*(ia)          (their Eq. 3)
  prolate (Re w_n -> negative limit; our retrograde/mirror overtones): x(r_pr) = Re x(r_c)          (their Eq. 5)
For a source at the bounce the QNM sum converges for observer retarded times u >= t_B - U, with U = Re r*(ia)
(oblate) or Re x(r_c) (prolate); at a = 0 this is the Schwarzschild u_B = t_B (r*(r_B) = 0).
Checked against the paper: a -> 0 gives 2.556929, a -> 1 gives 1 + sqrt(2), and the a = 0.7 boundary values of
their Sec. V (5.352306, 5.481912, 1.316981, 1.249528) are reproduced to 6 decimals.
"""

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq


def horizons(a):
    return 1 + np.sqrt(1 - a * a), 1 - np.sqrt(1 - a * a)


def rstar(r, a):
    """Kerr tortoise coordinate (their Eq. 4); complex r allowed (principal logs only change the imaginary part)."""
    rp, rm = horizons(a)
    return r + 2 * rp / (rp - rm) * np.log((r - rp) / 2 + 0j) - 2 * rm / (rp - rm) * np.log((r - rm) / 2 + 0j)


def _g(r, a):
    """dx/dr - dr*/dr of the prolate optical metric (their Eq. 6); regular at both horizons."""
    return (np.sqrt(r * (r**3 + a * a * r + 2 * a * a) + 0j) - (r * r + a * a)) / (r * r - 2 * r + a * a)


def x_prolate(r, a):
    """Prolate tortoise coordinate for real r > r_+, normalised so that x - r* -> 0 at infinity."""
    return rstar(r, a).real - quad(lambda s: _g(s, a).real, r, np.inf, limit=400)[0]


def _re_x_rc(a, R=60.0):
    """Re x(r_c), r_c the root of r^3 + a^2 r + 2a^2 = 0 with Re, Im > 0 (their Eq. 7): integrate g in from
    infinity along the real axis to Re r_c, then vertically up to r_c."""
    z = [w for w in np.roots([1, 0, a * a, 2 * a * a]) if w.real > 0 and w.imag > 0][0]
    along = quad(lambda s: _g(s, a).real, z.real, np.inf, limit=400)[0]
    up = quad(lambda y: (1j * _g(z.real + 1j * y, a)).real, 0, z.imag, limit=400)[0]
    return (rstar(z, a) - along + up).real


def bounce(a):
    """{"oblate": (r_bounce, U), "prolate": (r_bounce, U)}."""
    rp = horizons(a)[0]
    U_ob, U_pr = rstar(1j * a, a).real, _re_x_rc(a)
    return {"oblate": (brentq(lambda r: rstar(r, a).real - U_ob, rp + 1e-9, 5), U_ob),
            "prolate": (brentq(lambda r: x_prolate(r, a) - U_pr, rp + 1e-9, 5), U_pr)}


def isco_energy_momentum(a):
    """(r_ISCO, E, L) of the prograde equatorial ISCO."""
    Z1 = 1 + (1 - a * a)**(1 / 3) * ((1 + a)**(1 / 3) + (1 - a)**(1 / 3))
    Z2 = np.sqrt(3 * a * a + Z1 * Z1)
    r = 3 + Z2 - np.sqrt((3 - Z1) * (3 + Z1 + 2 * Z2))
    v = 1 / np.sqrt(r)
    den = np.sqrt(1 - 3 * v**2 + 2 * a * v**3)
    return r, (1 - 2 * v**2 + a * v**3) / den, np.sqrt(r) * (1 - 2 * a * v**3 + a * a * v**4) / den


def light_ring(a):
    """Prograde equatorial photon-orbit radius."""
    return 2 * (1 + np.cos(2 / 3 * np.arccos(-a)))


def bounce_minus_light_ring(a):
    """{family: u_B - u_LR} for the critical plunge from the ISCO, u = t - r* (u_LR as in arXiv:2512.07959)."""
    _, E, L = isco_energy_momentum(a)
    r_lr = light_ring(a)

    def dt_dr(r):
        D, P = r * r - 2 * r + a * a, E * (r * r + a * a) - a * L
        return -((r * r + a * a) / D * P + a * (L - a * E)) / np.sqrt(P * P - D * (r * r + (L - a * E)**2))

    return {fam: quad(dt_dr, r_lr, r_b)[0] - U + rstar(r_lr, a).real for fam, (r_b, U) in bounce(a).items()}
