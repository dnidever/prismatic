"""Aperture model: the map between detector pixels and spectral coordinates.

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
