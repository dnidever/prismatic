"""Wavelength calibration: arc lines, blind pattern matching, tilts.

The blind solver works on its own, with no other part of Prismatic::

    from prismatic.wavecal import solve_arc
    sol = solve_arc(arc_flux, 'lamp_lines.txt')     # no range or dispersion needed
    wave = sol(np.arange(len(arc_flux)))
    print(sol.meta['p_false'], sol.meta['reliable'])

The pieces: `find_lines` (detection and centroids), `solve_blind` (4-line
codes matched against an index of the line list, grown and verified, with a
false-alarm probability), `transfer_solution` (from one aperture to another
by cross-correlation), `measure_tilt` (slit tilts) and `fit_lsf` (a
Gauss-Hermite LSF whose Gaussian-fit center is zero, so it agrees with
the line centers that set the wavelengths).
"""

from .lines import find_lines
from .match import (solve_blind, ReferenceIndex, WavelengthSolution, quad_codes,
                    fit_solution, match_lines, refine_solution, transfer_solution)
from .tilt import measure_tilt
from .arc import solve_arc, read_linelist
from .lsf import fit_lsf, GaussHermiteLSF

__all__ = ['solve_arc', 'read_linelist', 'fit_lsf', 'GaussHermiteLSF', 'find_lines', 'solve_blind', 'ReferenceIndex',
           'WavelengthSolution', 'quad_codes', 'fit_solution', 'match_lines', 'measure_tilt',
           'refine_solution', 'transfer_solution']
