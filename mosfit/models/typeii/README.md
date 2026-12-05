# `typeii` model: EXPERIMENTAL, NOT READY FOR PRODUCTION

**Do not use this model for science results.** It is under development on the
`typeii-recombination` branch. Its parameters, defaults and calibration may
change, and it fails some validation tests (below).

## What it is

A semi-analytic recombination-wave model for hydrogen-rich SNe:

- Arnett (1980) diffusion until the photosphere cools to `temperature`, then a
  recombination front following Zampieri et al. (2003) / Pumo & Cosentino
  (2025), with the luminosity set by a photosphere at the front.
- Generalized to a broken power-law density profile (`rho_delta`, `rho_n`;
  default 1 and 10; `rho_n <= 0` gives a uniform sphere), with an
  optical-depth-weighted diffusion time for the ionized core.
- 56Ni heating with gamma-ray trapping and uniform mixing out to mass
  fraction `nimix`; shock cooling (Piro & Kollmeier 2018) for early times.

## Known limitations

1. **Degeneracy.** A bolometric light curve constrains only T_ph^2 v,
   kappa M / v, v^2 R0 / kappa and kappa_gamma M / v^2 (plus M_Ni and
   mixing). M_ej, E_K and R0 depend on assumed or fixed kappa and T_ph unless
   R0 is known independently.
2. **SN 1987A (passes).** With R0 = 45 Rsun and kappa_gamma = 0.03 fixed,
   kappa and T_ph free, a fit to the Suntzeff et al. (1991) UVOIR light curve
   gives M_ej = 14.0 (+1.5/-2.0) Msun and E_K = 0.96 (+0.15/-0.24) foe, close
   to hydro models, with kappa = 0.22.
3. **Type IIP (fails).** The same test on SN 2012aw and SN 2005cs gives poor
   fits (0.06 to 0.09 dex rms): the plateau ends too early, the tail declines
   too fast, and M_ej and E_K come out 2 to 4 times below hydro values. The
   density profile was tuned on a compact (BSG) progenitor and is likely wrong
   for red supergiants.
4. **Calibration.** kappa ~ 0.22 comes from one object (SN 1987A) and has
   not been shown to transfer to other events.
5. **Not modelled:** circumstellar interaction, extra power sources (fallback
   accretion, magnetars), and departures of the photospheric color
   temperature from T_ph.
