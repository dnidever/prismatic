"""Prismatic: generic, zero-setup reduction of astronomical spectra.

Point :func:`~prismatic.reduce` at a directory of raw frames: it
classifies the frames from their pixels, measures the detector
properties, traces the apertures in the flats, solves the wavelengths
blind, extracts the spectra and logs every decision::

    import prismatic
    result = prismatic.reduce('night/', linelist='lamp.txt')
    print(result.summary())

The aperture classes :class:`Aperture`, :class:`ApertureSet` and
:class:`Centerline` are available at the top level.
"""
__all__ = ["aperture","trace","extract","identify","psf","tracing","wavecal",
           "io","detector","classify","pipeline","simulate","reduce",
           "Aperture","ApertureSet","Centerline"]
__version__ = '1.0.0'

from .aperture import Aperture, ApertureSet, Centerline
from .pipeline import reduce
