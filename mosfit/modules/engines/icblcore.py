"""MOSFiT engine: main peak of a stripped-envelope / Ic-BL supernova on the `physicsni` eigenmode solver.

Same solver as `physicsni` (mosfit/solvers/eigenmode_lc.py: eigenmode diffusion through any density profile,
angle-averaged gamma-ray transport, 56Ni mixed to `fmix`), but for core collapse:

* E_k is free, through `vejecta` (km/s) with the Arnett convention E_k = (3/10) M_ej v_ej^2, so values
  compare directly with MOSFiT's `default`/`magni` models and with published Ic-BL fits.
* An optional magnetar (Ostriker & Gunn 1971 dipole spin-down, as in MOSFiT's `magnetar` engine) heats the
  inner ejecta. It is on when `Pspin` and `Bfield` are inputs and off otherwise. Its deposition uses the
  Wang et al. (2015) trapping factor 1 - exp(-A/t^2), A = 3 kappa_mag M_ej / (4 pi v_ej^2), with `kappamag`
  (cm^2/g) the effective opacity to the magnetar's high-energy photons.

Density profile: $MOSFIT_ICBL_PROFILE (default `broken_power_law`: rho ~ v^-1 inside, v^-10 outside, the
Chevalier & Soker / Matzner & McKee shape for stripped stars; `exponential` and `scalzo` also work).

Outputs dense luminosities and photospheric radii (tau = 2/3) for `physicsphotosphere`, plus the derived
`ekinetic` (erg), `mnickel` (Msun), `vmax` (km/s) and `tpeakbol` (rest days since explosion).
"""
import os

import numpy as np

from mosfit.modules.engines.engine import Engine
from mosfit.solvers.eigenmode_lc import DAY, MSUN, EigenmodeSolver


# Important: Only define one ``Module`` class per file.


class IcBLCore(Engine):
    """Ni + optional magnetar main peak for Ic-BL supernovae (eigenmode solver)."""

    PROFILE = os.environ.get('MOSFIT_ICBL_PROFILE', 'broken_power_law')
    N_INT = 500
    W_MIX = 0.05
    FLOOR_A, FLOOR_B = 1.02, 0.01       # innermost allowed Ni edge, as in `physicsni`
    MAG_EDGE = 0.1                      # magnetar heats the inner 10% of the mass (smoothed step)
    PEAK_GRID = np.arange(2.0, 90.01, 0.5)
    _models = {}

    _REFERENCES = [
        {'bibcode': '2000ApJ...530..757P'},
        {'bibcode': '1971ApJ...164L..95O'},
        {'bibcode': '2015ApJ...799..107W'}
    ]

    def _solver(self):
        if self.PROFILE not in self._models:
            self._models[self.PROFILE] = EigenmodeSolver(self.PROFILE, n_modes=30)
        return self._models[self.PROFILE]

    def magnetar_input(self, t_s, p_ms, b14, m_ns=1.4, theta_pb=np.pi / 2):
        """Spin-down power (erg/s) at t_s seconds after explosion (Nicholl et al. 2017 form)."""
        e_p = 2.6e52 * (m_ns / 1.4) ** 1.5 * p_ms ** -2
        t_p = 1.3e5 * b14 ** -2 * p_ms ** 2 * (m_ns / 1.4) ** 1.5 * np.sin(theta_pb) ** -2
        return 2.0 * e_p / t_p / (1.0 + 2.0 * t_s / t_p) ** 2

    def process(self, **kwargs):
        """Process module."""
        times = np.asarray(kwargs[self.key('dense_times')], dtype=float)
        t_exp = kwargs[self.key('resttexplosion')]
        m_ej = kwargs[self.key('mejecta')]
        v_ej = kwargs[self.key('vejecta')] * 1e5                   # cm/s
        e_k = 0.3 * m_ej * MSUN * v_ej ** 2
        m_ni = kwargs[self.key('fnickel')] * m_ej
        fmin = min(0.999, self.FLOOR_A * m_ni / m_ej + self.FLOOR_B)
        f_mix = fmin + (1.0 - fmin) * kwargs[self.key('fmix')]
        kappa = kwargs[self.key('kappa')]
        kappa_g = kwargs[self.key('kappagamma')]

        mod = self._solver()
        extra = None
        p_ms = kwargs.get(self.key('Pspin'))
        b14 = kwargs.get(self.key('Bfield'))
        if p_ms is not None and b14 is not None:
            m_ns = kwargs.get(self.key('Mns'), 1.4)
            theta = kwargs.get(self.key('thetaPB'), np.pi / 2)
            k_mag = kwargs.get(self.key('kappamag'), 0.1)
            a_trap = 3.0 * k_mag * m_ej * MSUN / (4.0 * np.pi * v_ej ** 2)
            shape = mod.fm * 0.5 * (1.0 - np.tanh((mod.qc - self.MAG_EDGE) / self.W_MIX))
            extra = (lambda t: self.magnetar_input(t, p_ms, b14, m_ns, theta) * -np.expm1(-a_trap / t ** 2),
                     shape)

        lum = np.zeros_like(times)
        rph = np.zeros_like(times)
        ts = times - t_exp
        good = ts > 1e-3
        n_good = int(good.sum())
        t_peak = np.nan
        v_max = 0.0
        if m_ni < 0.95 * m_ej and n_good:
            try:
                r = mod.light_curve(np.r_[ts[good], self.PEAK_GRID], m_ej, e_k, m_ni, f_mix=f_mix,
                                    w_mix=self.W_MIX, kappa0=kappa, kappa_gamma=kappa_g,
                                    n_int=self.N_INT, extra_heating=extra)
                lum[good] = np.maximum(r['L'][:n_good], 0.0)
                rph[good] = r['R_ph'][:n_good]
                v_max = r['v_max']
                t_peak = float(self.PEAK_GRID[np.argmax(r['L'][n_good:])])
            except ValueError:
                pass
        lum[~np.isfinite(lum)] = 0.0
        return {self.dense_key('luminosities'): lum,
                self.dense_key('physradius'): rph,
                self.key('vmax'): v_max / 1e5,
                self.key('ekinetic'): e_k,
                self.key('mnickel'): m_ni,
                self.key('tpeakbol'): t_peak}
