.. image:: docs/_static/logo/prismatic_banner.png
   :alt: Prismatic
   :width: 480px

Prismatic
=========

Generic spectroscopic extraction and calibration software that needs no setup.

Point it at a directory of raw frames.

- It finds the overscan, sorts the frames into bias, dark, flat, arc,
  science and standard from the pixels (headers are only a cross-check),
  and measures read noise and gain.
- It traces fibers or slits in the flats and measures slit tilts.
- It solves the wavelengths blind from a lamp line list
  ("astrometry.net for arcs"), and extracts the spectra.

Every decision is written to a log with its evidence.

Authors
-------

- **David Nidever** (Montana State University)
  
Installation
------------

To install the latest version::

    pip install git+https://github.com/dnidever/prismatic

On an Intel Mac use ``pip install --prefer-binary`` (numba/llvmlite have no
recent Intel-Mac wheels).

Quick start
-----------

Make a synthetic night and reduce it::

    prismatic simulate night/ --kind fiber
    prismatic reduce night/ --linelist night_linelist.txt -o products/

or from Python::

    import prismatic
    R = prismatic.reduce('night/', linelist=wavelengths)
    print(R.summary())          # what it found and decided
    R.write('products/')        # decision log, apertures, spectra

The pieces can be used on their own. ``prismatic.tracing.find_apertures(flat)``
finds fibers or slits. ``prismatic.extract.extract(image, apertures)`` runs
boxcar, optimal or joint (overlapping-trace) extraction with sky.
``prismatic.wavecal.solve_blind(lines, linelist)`` solves the wavelengths with
no prior. ``prismatic.wavecal.measure_tilt(arc, slit)`` measures slit tilts.
See DESIGN.md for the design and the state of each part.


Documentation
-------------

.. image:: https://readthedocs.org/projects/prismatic/badge/?version=latest
        :target: http://prismatic.readthedocs.io/

See `the documentation <http://prismatic.readthedocs.io>`_ for information on how
to install and use prismatic.

License
-------

.. image:: http://img.shields.io/badge/license-MIT-blue.svg?style=flat
        :target: https://github.com/dnidever/prismatic/blob/main/LICENSE
