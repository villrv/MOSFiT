"""Definitions for the `Recombination` class."""
import numpy as np
from numba import njit

from mosfit.constants import C_CGS, DAY_CGS, FOUR_PI, KM_CGS, M_SUN_CGS
from mosfit.modules.transforms.transform import Transform


# Important: Only define one ``Module`` class per file.

# Stefan-Boltzmann constant (cgs).
_SIGMA_SB = 5.670374e-5
# Diffusion constant of the lowest eigenmode of a uniform sphere,
# t_diff = kappa M / (beta c R) (Arnett 1980).
_BETA = 4.0 * np.pi ** 3 / 9.0
# Outer power law truncated where it is 1e-4 of the density at the break.
_LOG_CONTRAST = 4.0
_N_PROF = 4001
_PROFILE_CACHE = {}


def _profile(delta, n):
    """Tabulate a broken power-law density profile in velocity coordinate.

    rho ∝ x^-delta for x < 1 and x^-n for 1 <= x <= x_max, where x = v / v_t.
    ``n <= 0`` selects a uniform sphere (x_max = 1). Returns the grid, the
    enclosed mass fraction mu(x), h(x) = x mu(x), x_max and <x^2>.
    """
    key = (float(delta), float(n))
    if key in _PROFILE_CACHE:
        return _PROFILE_CACHE[key]
    if n <= 0.0:
        x_max = 1.0
        x = np.linspace(0.0, x_max, _N_PROF)
        dm = x ** 2
    else:
        x_max = 10.0 ** (_LOG_CONTRAST / n)
        x = np.linspace(0.0, x_max, _N_PROF)
        with np.errstate(divide='ignore'):
            dm = np.where(x < 1.0, x ** (2.0 - delta), x ** (2.0 - n))
        dm[0] = 0.0 if delta < 2.0 else dm[1]
    cum = np.concatenate(([0.0], np.cumsum(
        0.5 * (dm[1:] + dm[:-1]) * np.diff(x))))
    mu = cum / cum[-1]
    x2 = np.concatenate(([0.0], np.cumsum(
        0.5 * (dm[1:] * x[1:] ** 2 + dm[:-1] * x[:-1] ** 2) *
        np.diff(x))))[-1] / cum[-1]
    out = (x, mu, x * mu, x_max, x2)
    _PROFILE_CACHE[key] = out
    return out


@njit(cache=True)
def _integrate(t, heat, R0, v_t, kappa, M, E_th0, T_ph, m_mix,
               x_tab, mu_tab, h_tab, x_max):
    """Integrate the recombination-wave light curve.

    Generalizes Zampieri et al. (2003) / Pumo & Cosentino (2025) to an
    arbitrary homologous density profile, given as the enclosed mass
    fraction mu(x) in the velocity coordinate x = v / v_t. The scale radius
    is R(t) = R0 / x_max + v_t t, so the outer edge starts at R0.

    Before recombination starts, the whole ejecta diffuse as in Arnett
    (1980), with Y = E R evolving as dY/dt = R (S - L) and
    L = beta c x_max Y / (kappa M). Once L drops to 4 pi sigma T^4 (x_max R)^2,
    the ionized core inside the front x_i radiates as a photosphere at the
    front, L = 4 pi sigma T^4 (x_i R)^2, with diffusion time
    kappa M mu(x_i) / (beta c x_i R). Its energy is then
    Y = (4 pi sigma T^4 kappa M / beta c) R^2 x_i mu(x_i), and
    dY/dt = R (S_i - L) moves the front. For a uniform sphere
    (mu = x^3, x_max = 1) this is exactly the Zampieri et al. equation.

    All times in seconds, cgs units. ``heat`` is the deposited radioactive
    heating (gamma trapping applied); 56Ni is mixed uniformly in mass out to
    mass fraction ``m_mix``. Returns the luminosity averaged over each step
    and x_i at each ``t`` (in units of x_max, so 1 before recombination).
    """
    n = len(t)
    lum = np.zeros(n - 1)
    xs = np.ones(n)
    K = FOUR_PI * _SIGMA_SB * T_ph ** 4
    bcx = _BETA * C_CGS * x_max / (kappa * M)
    A = K * kappa * M / (_BETA * C_CGS)
    Rs0 = R0 / x_max
    Y = E_th0 * Rs0
    ionized = True
    onset = False
    for k in range(n - 1):
        dt = t[k + 1] - t[k]
        H0 = heat[k]
        H1 = heat[k + 1]
        if not onset:
            R_mid = Rs0 + v_t * 0.5 * (t[k] + t[k + 1])
            b = R_mid * bcx
            a = R_mid * 0.5 * (H0 + H1)
            Y_eq = a / b
            Y = Y_eq + (Y - Y_eq) * np.exp(-b * dt)
            R_new = Rs0 + v_t * t[k + 1]
            L = bcx * Y
            lum[k] = L
            if L <= K * (x_max * R_new) ** 2:
                onset = True
                Y = A * R_new * R_new * x_max  # continuous at x_i = x_max
            continue

        if not ionized:
            lum[k] = 0.5 * (H0 + H1)
            xs[k + 1] = 0.0
            continue

        tt = t[k]
        e_out = 0.0
        while tt < t[k + 1] and Y > 0.0:
            R = Rs0 + v_t * tt
            x = np.interp(Y / (A * R * R), h_tab, x_tab)
            mu = np.interp(x, x_tab, mu_tab)
            H = H0 + (H1 - H0) * (tt - t[k]) / dt
            fcore = min(1.0, mu / m_mix)
            L_ph = K * (x * R) ** 2
            dYdt = R * (fcore * H - L_ph)
            h = t[k + 1] - tt
            if dYdt < 0.0:
                h = min(h, 0.05 * Y / -dYdt)
                h = max(h, 1.0e-6 * dt)
            e_out += (L_ph + (1.0 - fcore) * H) * h
            Y = Y + dYdt * h
            tt += h
        if Y <= 0.0:
            ionized = False
            Y = 0.0
            e_out += 0.5 * (H0 + H1) * max(t[k + 1] - tt, 0.0)
        lum[k] = e_out / dt
        if ionized:
            R_new = Rs0 + v_t * t[k + 1]
            xs[k + 1] = np.interp(
                Y / (A * R_new * R_new), h_tab, x_tab) / x_max
        else:
            xs[k + 1] = 0.0
    return lum, xs


class Recombination(Transform):
    """Recombination-wave diffusion model for hydrogen-rich SNe.

    Homologous ejecta with a broken power-law density profile in velocity,
    rho ∝ v^-delta inside the break velocity and v^-n outside
    (``rho_delta``, ``rho_n``; ``rho_n`` <= 0 gives a uniform sphere). The
    outer edge starts at ``radius_star``. Radiation diffuses out as in
    Arnett (1980) until the photosphere cools to ``temperature``; then a
    recombination front moves inward, following Zampieri et al. (2003) and
    Pumo & Cosentino (2025) generalized to this profile, with the luminosity
    set by a photosphere at the front. Compact progenitors give 87A-like
    domes; extended ones give plateaus.

    ``vejecta`` is the uniform-sphere-equivalent velocity,
    E_K = (3/10) M vejecta^2, for any profile; the break velocity is
    derived from it. ``temperature`` is the effective temperature of the
    photosphere at the front (Zampieri et al.'s T_ion = temperature / 2^1/4).
    The initial thermal energy is ``fthermal`` times E_K. 56Ni (raw heating
    from the ``nickelcobalt`` engine) is mixed uniformly in mass out to mass
    fraction ``nimix``; heating outside the ionized core escapes directly.
    """

    N_INT_TIMES = 3000
    TRAP_CONST = 3.0 * M_SUN_CGS / (FOUR_PI * KM_CGS ** 2)

    _REFERENCES = [
        {'bibcode': '1980ApJ...237..541A'},
        {'bibcode': '2003MNRAS.338..711Z'},
        {'bibcode': '2025arXiv250209752P'}
    ]

    def process(self, **kwargs):
        """Process module."""
        Transform.process(self, **kwargs)
        kappa = kwargs[self.key('kappa')]
        kappa_gamma = kwargs[self.key('kappagamma')]
        m_ej = kwargs[self.key('mejecta')] * M_SUN_CGS
        v_ej = kwargs[self.key('vejecta')] * KM_CGS
        R0 = kwargs[self.key('radius_star')]
        T_ph = kwargs[self.key('temperature')]
        m_mix = kwargs[self.key('nimix')]
        f_th = kwargs[self.key('fthermal')]
        delta = kwargs.get(self.key('rho_delta'), 0.0)
        n_out = kwargs.get(self.key('rho_n'), 0.0)

        new_lums = np.zeros_like(self._times_to_process, dtype=float)
        if len(self._dense_times_since_exp) < 2:
            return {self.dense_key('luminosities'): new_lums}

        x_tab, mu_tab, h_tab, x_max, x2 = _profile(delta, n_out)
        v_t = v_ej * np.sqrt(0.6 / x2)
        E_th0 = f_th * 0.3 * m_ej * v_ej ** 2

        t_max = max(self._dense_times_since_exp[-1],
                    np.max(self._times_to_process), 1.0)
        t_int = np.concatenate(([0.0], np.geomspace(
            1.0e-3, t_max, self.N_INT_TIMES)))

        # Raw heating, interpolated, then gamma-ray trapping.
        heat = np.interp(t_int, self._dense_times_since_exp,
                         self._dense_luminosities, left=0.0, right=0.0)
        trap = (self.TRAP_CONST * kappa_gamma * m_ej / M_SUN_CGS /
                (v_ej / KM_CGS) ** 2) / DAY_CGS ** 2
        with np.errstate(divide='ignore', over='ignore'):
            heat = heat * -np.expm1(-trap / np.maximum(t_int, 1e-10) ** 2)

        lum, x_i = _integrate(
            t_int * DAY_CGS, heat, R0, v_t, kappa, m_ej, E_th0, T_ph, m_mix,
            x_tab, mu_tab, h_tab, x_max)
        t_mid = 0.5 * (t_int[1:] + t_int[:-1])

        mask = self._times_to_process >= 0.0
        new_lums[mask] = np.interp(self._times_to_process[mask], t_mid, lum)
        new_lums[~np.isfinite(new_lums)] = 0.0

        return {self.dense_key('luminosities'): new_lums,
                self.key('recombination_xi'): np.interp(
                    np.maximum(self._times_to_process, 0.0), t_int, x_i),
                self.key('tau_diffusion'): kappa * m_ej / (
                    _BETA * C_CGS * R0) / DAY_CGS}
