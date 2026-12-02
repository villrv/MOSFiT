"""Cooling emission of a shock-heated extended shell (envelope or close CSM), added as a second blackbody.

Piro, Haynie & Yao (2021, ApJ 909, 209): an extended shell of mass `menv` (Msun) and radius `renv` (cm)
given energy `eenv` (erg) by the shock, with an n = 10 outer / delta = 1.1 inner power-law density and
opacity `kappaenv` (cm^2/g):

    v_t  = [(n-5)(5-d) / ((n-3)(3-d))]^1/2 (2 E/M)^1/2
    t_d  = [3 kappa K M / ((n-1) v_t c)]^1/2,          K = (n-3)(3-d) / (4 pi (n-d))
    L    = pi (n-1) / (3 (n-5)) c R v_t^2 / kappa x { (t_d/t)^(4/(n-2))           t < t_d
                                                    exp(-((t/t_d)^2 - 1) / 2)     t > t_d }
    t_ph = [3 kappa K M / (2 (n-1) v_t^2)]^1/2
    R_ph = v_t t x { (t_ph/t)^(2/(n-1))                                    t < t_ph
                     [(d-1)/(n-1) ((t/t_ph)^2 - 1) + 1]^(-1/(d-1))          t > t_ph }

with T = (L / 4 pi sigma R_ph^2)^1/4. This module runs after the main-peak SED (its `inputs` list that SED)
and adds the shell's blackbody to the existing `seds`, and its luminosity to `luminosities` (used for
bolometric points), so the shell and the main peak keep separate temperatures. The shell's mass is not
removed from the core ejecta (it is small by construction).
"""
import numpy as np
from mosfit.constants import C_CGS, M_SUN_CGS
from mosfit.modules.seds.blackbody import Blackbody


# Important: Only define one ``Module`` class per file.


class PiroShell(Blackbody):
    """Piro et al. (2021) extended-shell cooling emission as an extra blackbody."""

    N, DELTA = 10.0, 1.1
    K = (N - 3.0) * (3.0 - DELTA) / (4.0 * np.pi * (N - DELTA))
    VT_FAC = np.sqrt((N - 5.0) * (5.0 - DELTA) / ((N - 3.0) * (3.0 - DELTA)))
    DAY = 86400.0

    _REFERENCES = [
        {'bibcode': '2021ApJ...909..209P'}
    ]

    @classmethod
    def shell(cls, t_s, m_env, r_env, e_env, kappa):
        """Luminosity (erg/s), photospheric radius (cm) and temperature (K) at t_s seconds after explosion."""
        n, d = cls.N, cls.DELTA
        m = m_env * M_SUN_CGS
        v_t = cls.VT_FAC * np.sqrt(2.0 * e_env / m)
        t_d = np.sqrt(3.0 * kappa * cls.K * m / ((n - 1.0) * v_t * C_CGS))
        t_ph = np.sqrt(3.0 * kappa * cls.K * m / (2.0 * (n - 1.0) * v_t ** 2))
        t = np.maximum(np.asarray(t_s, dtype=float), 1.0)
        l0 = np.pi * (n - 1.0) / (3.0 * (n - 5.0)) * C_CGS * r_env * v_t ** 2 / kappa
        lum = np.where(t < t_d, l0 * (t_d / t) ** (4.0 / (n - 2.0)),
                       l0 * np.exp(-0.5 * ((t / t_d) ** 2 - 1.0)))
        rad = np.where(t < t_ph, (t_ph / t) ** (2.0 / (n - 1.0)) * v_t * t,
                       ((d - 1.0) / (n - 1.0) * ((t / t_ph) ** 2 - 1.0) + 1.0) ** (-1.0 / (d - 1.0)) * v_t * t)
        with np.errstate(divide='ignore', invalid='ignore'):
            temp = (lum / (cls.STEF_CONST * rad ** 2)) ** 0.25
        bad = ~(np.isfinite(lum) & np.isfinite(temp) & (lum > 0)) | (np.asarray(t_s) <= 0)
        lum = np.where(bad, 0.0, lum)
        temp = np.where(bad, 0.0, temp)
        rad = np.where(bad, 0.0, rad)
        return lum, rad, temp

    def process(self, **kwargs):
        """Process module."""
        kwargs = self.prepare_input(self.key('luminosities'), **kwargs)
        core_lum = np.asarray(kwargs[self.key('luminosities')], dtype=float)
        t_s = (np.asarray(kwargs['rest_times'], dtype=float) - kwargs[self.key('resttexplosion')]) * self.DAY
        lum, rad, temp = self.shell(t_s, kwargs[self.key('menv')], kwargs[self.key('renv')],
                                    kwargs[self.key('eenv')], kwargs[self.key('kappaenv')])
        kw = dict(kwargs)
        kw[self.key('luminosities')] = lum
        kw[self.key('radiusphot')] = rad
        kw[self.key('temperaturephot')] = temp
        out = super(PiroShell, self).process(**kw)
        total = core_lum + lum
        out['luminosities_out'] = total
        out[self.key('luminosities')] = total
        out[self.key('shellluminosities')] = lum
        return out
