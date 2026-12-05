"""Definitions for the `Recombination` class."""
import numpy as np
from numba import njit

from mosfit.constants import C_CGS, DAY_CGS, FOUR_PI, KM_CGS, M_SUN_CGS
from mosfit.modules.transforms.transform import Transform


# Important: Only define one ``Module`` class per file.

# Radiation constant a = 4 sigma / c (cgs).
_A_RAD = 7.5657e-15
# Recombination energy per gram for X = 0.7, Y = 0.3 (H: 13.6 eV; He: 79 eV
# per atom).
_Q_REC = 0.7 * 13.598 * 1.602e-12 / 1.6726e-24 + \
    0.3 * 79.0 * 1.602e-12 / (4.0 * 1.6726e-24)

# Lookup tables for the Arnett & Fu (1989) spatial profile
# psi(x) = sin(pi x) / (pi x), and g(x) = pi^2 int_0^x psi(y) y^2 dy, which is
# both the fraction of the core's radiation energy inside x and the
# normalized flux leaving x (so g(1) = 1).
_X_TAB = np.linspace(0.0, 1.0, 4001)
_PSI_TAB = np.sinc(_X_TAB)
_G_TAB = (np.sin(np.pi * _X_TAB) -
          np.pi * _X_TAB * np.cos(np.pi * _X_TAB)) / np.pi


@njit(cache=True)
def _integrate(t, heat, R0, v, t_d0, E_th0, T0, T_rec, M, m_mix,
               x_tab, psi_tab, g_tab):
    """Integrate the recombination-wave light curve.

    All times in seconds and all quantities in cgs units. ``heat`` is the
    deposited radioactive heating at each ``t`` (gamma trapping already
    applied). Returns the luminosity averaged over each step (assigned to the
    step midpoint) and the ionized radius fraction ``x_i`` at each ``t``.
    """
    n = len(t)
    lum = np.zeros(n - 1)
    xs = np.ones(n)
    psi_rev = psi_tab[::-1]
    x_rev = x_tab[::-1]
    phi = 1.0
    x = 1.0
    for k in range(n - 1):
        dt = t[k + 1] - t[k]
        R_mid = R0 + v * 0.5 * (t[k] + t[k + 1])
        R_new = R0 + v * t[k + 1]
        H = 0.5 * (heat[k] + heat[k + 1])
        if x <= 1.0e-4:
            # Fully recombined: heating escapes directly.
            lum[k] = H
            xs[k + 1] = 0.0
            continue

        # Fraction of the heating deposited inside the ionized core
        # (56Ni uniformly mixed out to mass coordinate m_mix).
        fcore = min(1.0, x ** 3 / m_mix)
        g = np.interp(x, x_tab, g_tab)

        # Evolve phi exactly for d(phi)/dt = a - b phi over the step.
        b = (R_mid / R0) / t_d0
        a = (R_mid / R0) * fcore * H / (E_th0 * g)
        phi_eq = a / b
        phi_new = phi_eq + (phi - phi_eq) * np.exp(-b * dt)

        # The recombination front sits where T(x) = T_rec, i.e.
        # psi(x) = (T_rec / T0)^4 (R / R0)^4 / phi. It only moves inward.
        target = (T_rec / T0) ** 4 * (R_new / R0) ** 4 / phi_new
        if target >= 1.0:
            x_new = 0.0
        else:
            x_new = min(x, np.interp(target, psi_rev, x_rev))
        g_new = np.interp(x_new, x_tab, g_tab)

        # Luminosity: diffusion from the core, radiation released by the
        # shell crossing the front, recombination energy, and heating that
        # is deposited in already-recombined (transparent) material.
        L_diff = E_th0 * phi_new * g_new / t_d0
        E_shell = E_th0 * (R0 / R_new) * phi_new * (g - g_new)
        E_rec = _Q_REC * M * (x ** 3 - x_new ** 3)
        L_out = (1.0 - fcore) * H
        lum[k] = L_diff + (E_shell + E_rec) / dt + L_out

        phi = phi_new
        x = x_new
        xs[k + 1] = x
    return lum, xs



class Recombination(Transform):
    """Recombination-wave diffusion model for hydrogen-rich SNe.

    A homologously expanding, uniform-density sphere with an initial radius
    (``radius_star``) and outer velocity (``vejecta``), whose radiation
    diffuses out as in Arnett (1980) while an inward-moving recombination
    front (Arnett & Fu 1989; Nagy et al. 2014) makes the outer, recombined
    layers transparent. Compact progenitors give 87A-like domes; extended
    ones give plateaus.

    The initial thermal energy is ``fthermal`` times the kinetic energy
    (3/10) M v^2. 56Ni (passed in as raw heating from the ``nickelcobalt``
    engine) is mixed uniformly out to mass fraction ``nimix``; heating that
    falls outside the ionized core escapes directly.
    """

    N_INT_TIMES = 3000
    TRAP_CONST = 3.0 * M_SUN_CGS / (FOUR_PI * KM_CGS ** 2)

    _REFERENCES = [
        {'bibcode': '1980ApJ...237..541A'},
        {'bibcode': '1989ApJ...340..396A'},
        {'bibcode': '2014A&A...571A..77N'}
    ]

    def process(self, **kwargs):
        """Process module."""
        Transform.process(self, **kwargs)
        kappa = kwargs[self.key('kappa')]
        kappa_gamma = kwargs[self.key('kappagamma')]
        m_ej = kwargs[self.key('mejecta')] * M_SUN_CGS
        v_ej = kwargs[self.key('vejecta')] * KM_CGS
        R0 = kwargs[self.key('radius_star')]
        T_rec = kwargs[self.key('temperature')]
        m_mix = kwargs[self.key('nimix')]
        f_th = kwargs[self.key('fthermal')]

        new_lums = np.zeros_like(self._times_to_process, dtype=float)
        if len(self._dense_times_since_exp) < 2:
            return {self.dense_key('luminosities'): new_lums}

        E_th0 = f_th * 0.3 * m_ej * v_ej ** 2
        # Lowest diffusion eigenmode of a uniform sphere of radius R0.
        t_d0 = 9.0 * kappa * m_ej / (4.0 * np.pi ** 3 * C_CGS * R0)
        T0 = (np.pi ** 2 * E_th0 / (FOUR_PI * _A_RAD * R0 ** 3)) ** 0.25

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
            t_int * DAY_CGS, heat, R0, v_ej, t_d0, E_th0, T0, T_rec, m_ej,
            m_mix, _X_TAB, _PSI_TAB, _G_TAB)
        t_mid = 0.5 * (t_int[1:] + t_int[:-1])

        mask = self._times_to_process >= 0.0
        new_lums[mask] = np.interp(self._times_to_process[mask], t_mid, lum)
        new_lums[~np.isfinite(new_lums)] = 0.0

        return {self.dense_key('luminosities'): new_lums,
                self.key('recombination_xi'): np.interp(
                    np.maximum(self._times_to_process, 0.0), t_int, x_i),
                self.key('tau_diffusion'): t_d0 / DAY_CGS}
