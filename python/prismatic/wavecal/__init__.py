"""Wavelength calibration: arc lines, blind pattern matching, tilts.

    from prismatic.wavecal import find_lines, solve_blind
    lines = find_lines(arc_spectrum.flux, x=arc_spectrum.s)
    sol = solve_blind(lines['x'], reference_wavelengths, flux=lines['flux'])
"""

from .lines import find_lines
from .match import (solve_blind, ReferenceIndex, WavelengthSolution, quad_codes,
                    fit_solution, match_lines, refine_solution, transfer_solution)
from .tilt import measure_tilt

__all__ = ['find_lines', 'solve_blind', 'ReferenceIndex', 'WavelengthSolution',
           'quad_codes', 'fit_solution', 'match_lines', 'measure_tilt',
           'refine_solution', 'transfer_solution']
