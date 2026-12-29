"""Spectral extraction.

The new extraction is one weighted linear model of the image (see DESIGN.md
section 5): `prismatic.extract.extract(image, apertures, ...)`.

The 2024 functions (boxcar/Horne/PSF column solves) live in
`prismatic.extract.legacy` and are re-exported here so older code keeps
working.
"""

from .legacy import *  # noqa: F401,F403
from .legacy import _solvecol, _extractcol  # noqa: F401

from .linear import extract, Spectrum, Extraction, estimate_errors  # noqa: E402,F401
