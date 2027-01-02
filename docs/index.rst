Prismatic
=========

.. image:: _static/logo/prismatic_banner.svg
   :alt: Prismatic
   :width: 480px
   :align: center

Prismatic turns raw spectroscopic exposures into extracted, wavelength-calibrated
spectra with **no setup**. It is meant for nearly any spectrograph: single slit,
multislit masks and slitlets, and fibers. Echelle and slitless data are planned.

Point it at a directory of raw frames. Prismatic then:

* finds the overscan and measures the bias, read noise and gain;
* sorts the frames into bias, dark, flat, arc, science and standard from the
  pixels (header keywords are only a cross-check);
* finds the dispersion axis and groups frames by instrument setup;
* traces the fibers or slits in the flats, and measures slit tilts in the arcs;
* solves the wavelength scale blind from a lamp line list
  ("astrometry.net for arcs");
* extracts the spectra with one weighted linear model of the image, with the sky
  fitted and overlapping traces solved jointly.

Every decision is written to a log with its evidence and a confidence, and any of
them can be overridden.

.. warning::

   Prismatic is under active development. So far it has been tested on synthetic
   data. Tests on real data from many instruments are the next milestone.

.. toctree::
   :maxdepth: 2
   :caption: User guide

   install
   quickstart
   pipeline
   cli
   qa

.. toctree::
   :maxdepth: 2
   :caption: Methods

   apertures
   extraction
   tracing
   wavecal
   detector
   calibration
   testing

.. toctree::
   :maxdepth: 1
   :caption: Reference

   api/index
