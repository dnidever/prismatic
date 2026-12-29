"""Aperture model: the map between detector pixels and spectral coordinates.

An aperture maps detector pixels (x, y) to trace coordinates (s, u): s is
the arc length along a B-spline centerline (along lines of constant
wavelength when the aperture has a tilt) and u the offset across it.  A
wavelength function maps s to wavelength.

Usage::

    from prismatic.aperture import Centerline, Aperture, Trace, ApertureSet

See DESIGN.md, section 4.
"""

from .functions import SmoothFunction
from .centerline import Centerline
from .profiles import GaussianProfile, BoxcarProfile, EmpiricalProfile
from .core import Aperture, Trace, Footprint
from .apertureset import ApertureSet

__all__ = ['SmoothFunction', 'Centerline', 'GaussianProfile', 'BoxcarProfile',
           'EmpiricalProfile', 'Aperture', 'Trace', 'Footprint', 'ApertureSet']
