The automatic pipeline
======================

:func:`prismatic.reduce` runs these steps. Each one writes entries to the decision log.

1. **Ingest.** Every 2D image in the directory is read. Exposure time, a frame-type
   word, the date and the object name are taken from common header keys when
   present. They are kept as *hints*.
2. **Overscan.** The overscan is found from the pixels, not from header sections
   (see :doc:`detector`).
3. **Classification.** Frames are typed from image features, judged as a set
   (see :ref:`classification`).
4. **Detector.** The master bias, read noise from bias pairs, the dark rate (smooth
   part plus hot pixels) and the gain from flat pairs.
5. **Setups.** Frames are grouped by shape and by how alike their flats' cross
   profiles are.
6. **Apertures.** The combined flat is traced into fibres or slits
   (see :doc:`tracing`).
7. **Tilts.** For slits, the tilt of the lines of constant wavelength is measured
   in the combined arc.
8. **Wavelengths.** The aperture with the most arc lines is solved blind. The
   others are transferred by cross-correlation, or solved blind if that fails
   (see :doc:`wavecal`).
9. **Flat field.** Fibre throughputs come from the flat.
10. **Extraction.** Fibre frames use the joint extraction, followed by the sky
    subtraction. In slits, an object is found and extracted optimally with the sky
    fitted.

.. _classification:

Frame classification
--------------------

The first stage uses features and rules, so it needs no training data and every
decision can be explained. The features of each frame, after the overscan is
subtracted, are:

``lit``
    The fraction of pixels well above the read noise.
``crs``
    Cosmic rays per million pixels (from single-frame detection).
``lineness``
    How peaked the light is along the dispersion axis: the fraction of the
    spectrum's light that sits above a 31-pixel running median.
``floor``
    The 20th percentile of the spectrum relative to its peak: the continuum under
    the lines.
``p99``
    The brightness.
``dominance``
    The light in the brightest aperture over the total.

Rules turn these into bias, dark, flat, arc, science or standard, each with a
confidence. Frames are then judged together:

* the dispersion axis comes from a vote of frames that are smooth along one axis;
* biases and darks are separated by exposure time, or by the largest gap in
  cosmic-ray density when there are no exposure times;
* arcs must share line positions. Arc candidates whose lines differ from the
  cleanest group's, and which carry many cosmic rays, are science frames
  dominated by sky lines;
* flats must look like each other.

Header types are compared last. When the pixels are clear, a disagreement is
logged as a warning and the pixels win. When they are not, the header wins.

The decision log
----------------

Each entry has a step, a subject, the decision, the evidence, a confidence and a
source (``auto``, ``header``, ``override`` or ``default``)::

    >>> for e in R.log.find('classify'):
    ...     print(e['subject'], e['decision'], round(e['confidence'], 2), e['source'])
    r0001.fits bias 0.99 auto
    ...
    >>> [e for e in R.log if e['decision'] == 'warning']   # disagreements and doubts

``R.log.summary()`` prints it, ``R.log.write('decisions.json')`` and
``DecisionLog.read`` save and restore it, and ``R.log.to_table()`` gives an astropy
table.

Products
--------

``Reduction.write(outdir)`` writes:

``decisions.json``
    The decision log.
``frames.ecsv``
    The frame table.
``apertures_setupN.fits``
    The apertures of each setup: centrelines, edges, profiles, tilts and
    wavelength solutions.
``spec_<frame>.fits``
    Extracted spectra, one extension per aperture.
``skysub_<frame>.fits``
    Fibre spectra after the throughput correction and sky subtraction.

All pixel positions are relative to the data section (the detector with the
overscan removed). Its origin is ``R.detector['origin']``.
