# icbl_shell / icbl_shell_mag

Models for double-peaked broad-lined Ic supernovae such as SN 2025kg (EP250108a): a short, hot first peak
from a shock-heated extended shell, then a main peak powered by 56Ni (and, in `icbl_shell_mag`, a magnetar).
Built on the `ia_physics` eigenmode solver.

## Components

| Stage | Module | What it does |
| --- | --- | --- |
| Main peak | `engines/icblcore.py` | Eigenmode diffusion (`solvers/eigenmode_lc.py`) through a broken power-law density profile (rho ~ v^-1 inside, v^-10 outside), 56Ni mixed out to `fmix`, angle-averaged gamma-ray transport with `kappagamma`. E_k = 0.3 M_ej v_ej^2 is free through `vejecta`. Optional magnetar (Ostriker & Gunn spin-down) heats the inner 10% of the mass, with Wang et al. 2015 leakage through `kappamag`. |
| Main-peak colour | `photospheres/physicsphotosphere.py` + `blackbody` | tau = 2/3 photosphere from the solver, with a temperature floor `temperature`. |
| First peak | `seds/piroshell.py` | Piro, Haynie & Yao 2021 cooling of an extended shell (`menv`, `renv`, `eenv`, `kappaenv`), added as its own blackbody, so the two components keep separate temperatures. |
| Constraints | `constraints/icbl_constraints.py` | M_Ni < 0.95 M_ej; shell lighter and less energetic than the core. |

Switch the shell off by fixing `menv` to something tiny (e.g. `-F menv 1e-6`). Change the core density
profile with `MOSFIT_ICBL_PROFILE=exponential` (or `scalzo`, `uniform`).

## Parameters and priors

| Parameter | Prior | Notes |
| --- | --- | --- |
| `texplosion` | -5 to 0 d | Relative to the first data point. For EP events, set the data so t = 0 is the X-ray trigger and narrow this. |
| `mejecta` | 0.3-20 Msun, log | |
| `vejecta` | 5000-40000 km/s, log | Arnett convention; compare with Fe II velocities (~ 0.7-1x v_ej). |
| `fnickel` | 0.005-0.9, log | M_Ni / M_ej |
| `fmix` | 0-1 | 0 = Ni as central as allowed, 1 = mixed to the surface |
| `kappa` | 0.03-0.2, log | Many Ic-BL papers fix 0.07; consider fixing for comparison |
| `kappagamma` | 0.01-0.1, log | Poorly constrained without late data (> 40 d) |
| `temperature` | 3000-10000 K | Photospheric temperature floor |
| `menv` | 1e-3-1 Msun, log | Shell mass |
| `renv` | 1e11-1e15 cm, log | Shell radius |
| `eenv` | 1e47-1e52 erg, log | Energy given to the shell |
| `kappaenv` | fixed 0.2 | |
| `Pspin`, `Bfield`, `kappamag` | 1-30 ms; 0.1-30 x 1e14 G, log; 0.01-10, log | `icbl_shell_mag` only. `Mns` = 1.4, `thetaPB` = pi/2 fixed. |

## Run

```bash
python -m mosfit -e SN2025kg.json -m icbl_shell_mag -i 5000 -N 50 --no-copy-at-launch
```

## Checks done

- `ia_physics` light curves are unchanged by the solver edit (the new `extra_heating` argument defaults to off).
- Uniform density, fully trapped Ni: L_peak / heating at peak = 0.82 (Arnett's rule gives ~1 for one mode).
- Magnetar with full trapping radiates ~1/3 of the deposited energy over 3000 d; the rest goes to adiabatic expansion.
- Shell with 0.1 Msun, 5e13 cm, 3e50 erg: log L = 44.1 at 0.5 d, falling to 42.4 by 5 d, T ~ 50,000 K → 8,000 K.

## Known limitations

- The shell sits on top of the core rather than being part of one density profile; its mass is not removed from the core.
- Both components are blackbodies. Ic-BL spectra are line-blanketed in the UV, so UV points may need a suppressed SED (`blackbody_cutoff`) for the core.
- No cocoon or jet component; for choked-jet scenarios, replace `piroshell` with a cocoon-cooling module.
