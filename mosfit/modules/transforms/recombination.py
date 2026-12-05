"""Definitions for the `Recombination` class."""
import numpy as np
from numba import njit

from mosfit.constants import C_CGS, DAY_CGS, FOUR_PI, KM_CGS, M_SUN_CGS
from mosfit.modules.transforms.transform import Transform


# Important: Only define one ``Module`` class per file.

# Stefan-Boltzmann constant (cgs).
_SIGMA_SB = 5.670374e-5


@njit(cache=True)
def _integrate(t, heat, R0, v, t_d, E_th0, T_ph, m_mix):
    """Integrate the recombination-wave light curve.

    Follows Zampieri et al. (2003) / Pumo & Cosentino (2025). Before
    recombination starts, the whole sphere diffuses as in Arnett (1980):

        d(phi)/dt = (R / R0) [S / E_th0 - phi / t_d],    L = E_th0 phi / t_d.

    Once L drops to 4 pi sigma R^2 T_ph^4, the temperature profile is
    rescaled to the ionized core, sin(pi x / x_i) / (pi x / x_i), so it
    vanishes at the front, and the luminosity is that of a photosphere at the
    front, L = 4 pi sigma (x_i R)^2 T_ph^4. Energy conservation then gives
    one equation for u = R^2 x_i^4:

        du/dt = R [S_i - 4 pi sigma T_ph^4 R^2 x_i^2] /
                (4 pi sigma T_ph^4 R0 t_d).

    All times in seconds, cgs units. ``heat`` is the deposited radioactive
    heating (gamma trapping applied). Returns the luminosity averaged over
    each step (assigned to the step midpoint) and x_i at each ``t``.
    """
    n = len(t)
    lum = np.zeros(n - 1)
    xs = np.ones(n)
    K = FOUR_PI * _SIGMA_SB * T_ph ** 4
    phi = 1.0
    u = -1.0  # < 0 until recombination starts
    for k in range(n - 1):
        dt = t[k + 1] - t[k]
        H0 = heat[k]
        H1 = heat[k + 1]
        if u < 0.0:
            # Arnett (1980) phase, x_i = 1; exact update for
            # d(phi)/dt = a - b phi with R at the step midpoint.
            R_mid = R0 + v * 0.5 * (t[k] + t[k + 1])
            b = (R_mid / R0) / t_d
            a = (R_mid / R0) * 0.5 * (H0 + H1) / E_th0
            phi_eq = a / b
            phi = phi_eq + (phi - phi_eq) * np.exp(-b * dt)
            R_new = R0 + v * t[k + 1]
            L = E_th0 * phi / t_d
            lum[k] = L
            if L <= K * R_new * R_new:
                u = R_new * R_new  # recombination starts, x_i = 1
            continue

        if u <= 0.0:
            # Fully recombined: heating escapes directly.
            lum[k] = 0.5 * (H0 + H1)
            xs[k + 1] = 0.0
            continue

        # Recombination phase: substep so u changes by <= 5% per substep.
        tt = t[k]
        e_out = 0.0
        while tt < t[k + 1] and u > 0.0:
            R = R0 + v * tt
            x = (u / (R * R)) ** 0.25
            H = H0 + (H1 - H0) * (tt - t[k]) / dt
            fcore = min(1.0, x ** 3 / m_mix)
            L_ph = K * R * R * x * x
            dudt = R * (fcore * H - L_ph) / (K * R0 * t_d)
            h = t[k + 1] - tt
            if dudt < 0.0:
                h = min(h, 0.05 * u / -dudt)
                h = max(h, 1.0e-6 * dt)
            e_out += (L_ph + (1.0 - fcore) * H) * h
            u = u + dudt * h
            tt += h
        if u <= 0.0:
            # Front reached the centre within this step: heating for the
            # remainder of the step escapes directly.
            u = 0.0
            e_out += 0.5 * (H0 + H1) * max(t[k + 1] - tt, 0.0)
        lum[k] = e_out / dt
        R_new = R0 + v * t[k + 1]
        xs[k + 1] = (u / (R_new * R_new)) ** 0.25 if u > 0.0 else 0.0
    return lum, xs




class Recombination(Transform):
    """Recombination-wave diffusion model for hydrogen-rich SNe.

    A homologously expanding, uniform-density sphere with an initial radius
    (``radius_star``) and outer velocity (``vejecta``). Radiation diffuses
    out as in Arnett (1980) until the photosphere cools to ``temperature``;
    then a recombination front moves inward, following Zampieri et al.
    (2003) and Pumo & Cosentino (2025), with the luminosity set by a
    photosphere at the front. Compact progenitors give 87A-like domes;
    extended ones give plateaus.

    ``temperature`` is the effective temperature of the photosphere at the
    front. Zampieri et al. write L = 2 pi a c R_i^2 T_ion^4, which
    corresponds to T_ion = temperature / 2^(1/4) (e.g. 6000 K <-> 5045 K).

    The initial thermal energy is ``fthermal`` times the kinetic energy
    (3/10) M v^2. 56Ni (passed in as raw heating from the ``nickelcobalt``
    engine) is mixed uniformly out to mass fraction ``nimix``; heating that
    falls outside the ionized core escapes directly.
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

        new_lums = np.zeros_like(self._times_to_process, dtype=float)
        if len(self._dense_times_since_exp) < 2:
            return {self.dense_key('luminosities'): new_lums}

        E_th0 = f_th * 0.3 * m_ej * v_ej ** 2
        # Lowest diffusion eigenmode of a uniform sphere of radius R0.
        t_d = 9.0 * kappa * m_ej / (4.0 * np.pi ** 3 * C_CGS * R0)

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
            t_int * DAY_CGS, heat, R0, v_ej, t_d, E_th0, T_ph, m_mix)
        t_mid = 0.5 * (t_int[1:] + t_int[:-1])

        mask = self._times_to_process >= 0.0
        new_lums[mask] = np.interp(self._times_to_process[mask], t_mid, lum)
        new_lums[~np.isfinite(new_lums)] = 0.0

        return {self.dense_key('luminosities'): new_lums,
                self.key('recombination_xi'): np.interp(
                    np.maximum(self._times_to_process, 0.0), t_int, x_i),
                self.key('tau_diffusion'): t_d / DAY_CGS}
