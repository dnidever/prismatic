The automatic pipeline
======================

:func:`prismatic.reduce` runs these steps. Each one writes entries to the decision log.

1. **Ingest.** Every 2D image in the directory is read. Exposure time, a frame-type
   word, the date and the object name are taken from common header keys when
   present. They are kept as *hints*.
   A mosaic camera whose frames carry a chip number (``CHIP``, ``CCDNUM``,
   ``DETECTOR``, ... with ``NCHIPS`` or ``NCCDS`` above 1; Magellan IMACS has
   eight CCDs, each written to its own file) is split by chip, and each chip
   is reduced as a detector of its own: its own overscan, bias, classification,
   setups and wavelengths. The products of chip ``c`` go to ``outdir/chip<c>/``,
   with one ``summary.json``, ``decisions.json``, ``frames.ecsv`` and
   ``stars.fits`` for the whole mosaic; log subjects are prefixed
   ``chip<c>/``, and the chips' calls for one exposure are compared. A
   slit whose spectrum runs from one chip across the gap onto the next is
   joined after all chips are done (see :ref:`stitching`).
   Amplifiers of one CCD (M2FS's ``OPAMP``) are assembled, not split.
2. **Overscan.** The overscan is found from the pixels, not from header sections
   (see :doc:`detector`).
3. **Classification.** Frames are typed from image features, judged as a set
   (see :ref:`classification`).
4. **Detector.** The master bias, read noise from bias pairs, the dark rate (smooth
   part plus hot pixels) and the gain from flat pairs.
5. **Setups.** Frames are grouped by shape, by instrument name (``INSTRUME``: the
   two arms of Magellan MIKE have detectors of the same shape) and by how alike
   their flats' cross profiles are. Arcs and science frames join the flat group they match
   clearly best (correlation at least 0.5, and 0.1 better than any other);
   otherwise they join the main group, the one with the most flats. A flat
   group that no arc or science frame joins (an odd flat after a lamp change,
   a twilight frame) is left out, with a warning.
6. **Apertures.** The combined flat is traced into fibers or slits
   (see :doc:`tracing`). Only flats that show the apertures sharply are
   combined: each flat is scored by how much sharper its profile is across the
   dispersion than along it, and flats below half the best score (flats
   through a diffuser, MIKE's "milky" flats, which blur the orders into each
   other) are left out, with a log entry.
7. **Tilts.** For slits, the tilt of the lines of constant wavelength is measured
   in the combined arc. The slit is resampled once on a grid of trace
   coordinates (s, u) and cut into strips along u, whose lines are followed
   across the slit (see :func:`prismatic.wavecal.measure_tilt`).
8. **Wavelengths.** Arcs are combined per lamp. Two arcs are the same lamp if
   their spectra correlate, or if most of the brightest lines of one are at
   lines of the other (more than chance gives), which keeps exposures of very
   different length together; such exposures are added, with cosmic rays
   replaced. The lamp and line list that give
   the most significant blind solution seed the setup. The other apertures are
   transferred by cross-correlation (or solved blind if that is better), the
   other lamps' lines refine every solution, and solutions inconsistent with
   the rest of the setup are flagged (see :ref:`several-lamps` in :doc:`wavecal`).
   In a setup of four or more slit apertures (echelle orders), neighboring
   orders share few wavelengths, so transfers do not work. Instead, the reliable
   orders are carried to the others through the grating equation: m·λ at a
   detector column is nearly the same in every order. The order numbers come
   from two reliable orders (their wavelength ratio at the same column), or
   from a search over the seed's order number and direction, scored on the
   nearest order. Each order is then predicted from a fit of m·λ(x, m) to the
   solved ones, shifted to its lines and refined. The number of hypotheses
   tried enters each false-alarm probability. The consistency test then uses
   m·λ against m at a common column. On FIRE, one blind seed gives the right
   order numbers (31 to 11). With a near-infrared ThAr list of lamp-measured
   argon (PypeIt's MOSFIRE and GNIRS lines) and the strongest Redman et al.
   (2014) thorium lines (``benchmarks/linelists``), 13 of the 21 orders are
   reliable, and 12 of them agree with FIREHOSE's own solution to 0.1 pixel.
   A list built from the NIST tables alone gives none: they hold few of the
   argon lines that dominate a ThAr lamp in the infrared.
   A slit mask with unrelated slits gets nothing from this step and is left
   as it was. In a slit mask the consistency test cannot use trends with the
   aperture number either: each slit's position in the mask sets its
   wavelength range. A trend test that would reject more than 30% of the
   reliable solutions is therefore skipped (the log says so), and each
   solution rests on its own false-alarm probability. On one IMACS chip the
   trend tests had rejected 12 of 30 solutions whose false-alarm
   probabilities were between 1e-7 and 1e-60.
9. **Flat field.** Fiber throughputs come from the flat.
10. **Extraction.** Fiber frames use the joint extraction, followed by the sky
    subtraction. In slits, an object is found and extracted optimally with the sky
    fitted. The slit's median profile is divided by the flat's (the sky lights
    a slit the way the flat does), and the object is its highest peak above the
    sky, at 5 sigma or more. The sky is the profile's median, or in a short
    profile (an echelle order ~10 px wide that a bright star fills) its 20th
    percentile; the noise is the largest of the pixel errors, 2% of the sky
    (left-over illumination and flat-field errors) and, in long profiles, the
    profile's scatter. When the slits are numbered echelle orders, all
    orders' profiles are also stacked, and orders where the star is too faint
    to find alone take its position and width from the stack. In a long slit
    (60 pixels or more) the star is found after a 31-pixel running median is
    subtracted from the profile, and peaks within max(6 px, 3% of the slit)
    of its ends are ignored: what the flat leaves along a long slit is broad
    and can outshine a faint star, while the star is narrow.

    A star is rarely at one place along the whole slit: atmospheric
    dispersion and the slit's alignment move it by several pixels from one
    end of the spectrum to the other (4 to 12 pixels on SMARTS, with a
    Gaussian sigma of 1.6). So the star is traced: its center and width are
    measured in 16 blocks along the slit (a Gaussian fit to each block's
    median profile) and fitted with smooth curves, a cubic for the center and
    a straight line for the width. The profile model is a Gaussian that follows
    them. A star too faint to trace keeps the constant profile. A Gaussian is
    close to a real star but not exact, so the outlier test allows a 5% model
    error (``SLIT_MODEL_ERROR``); otherwise the core of a bright star, at peak
    S/N ~10^4, is rejected. The share of each object's core pixels (within two
    sigma of the trace) that were rejected is recorded as the spectrum's
    ``core_rejected`` and summarized per setup. A profile that misses the star
    rejects most of its core, and its spectrum is then far noisier than a
    boxcar sum.
11. **Stacks.** Science exposures of one field are grouped without headers: same
    apertures, and a rank correlation above 0.8 of their per-aperture median
    fluxes. Each group is combined per aperture (inverse-variance weighted, with
    samples beyond 5 sigma of the exposures' median rejected) and written as
    ``stack_<first>+<n>.fits``. Groups whose barycentric corrections differ by more
    than 2 km/s are not stacked.
12. **Doppler** (optional). Every calibrated spectrum and every stack is fitted
    (see below).

.. _stitching:

Joining spectra split between chips
-----------------------------------

In a mosaic (e.g. IMACS) the spectrum of a slit can start on one chip and end
on the chip next to it along the dispersion. After every chip is reduced,
:func:`prismatic.pipeline.stitch.stitch_mosaic` finds these slits and joins the
two pieces.

- **Neighbors** come from the chip positions in the headers (``DETSEC``, or
  IMACS's ``CHOFFX``/``CHOFFY`` with ``SCALE``): side by side along the
  dispersion and aligned across it. Without positions nothing is joined.
- **Facing edges and orientation** come from the data, not the headers
  (IMACS chips 5-8 are turned by 180 degrees relative to 1-4, which no card
  says). Each trace that ends at a chip edge gives its position across the
  dispersion, its wavelength there and how fast the wavelength changes toward
  the edge. For each choice of edges and of mirroring, pairs of reliable
  ends qualify if the wavelength rises toward one edge and falls toward the
  other and the jump means a gap of -50 to 400 pixels. The pairs then vote on
  one cross offset (within 8 pixels, with a linear term for a small rotation)
  and one gap (within 20 pixels). The choice with the most votes wins if it
  has at least 3.
- **All ends** at the facing edges (reliable wavelengths or not) are then
  paired by position. A pair whose two pieces both have reliable wavelengths
  must also fit the gap.

The joined spectrum is the blue piece then the red piece, with no samples in
the gap. Nothing is resampled or rescaled. ``meta['edge_ratio']``, the red
piece's median flux over the blue one's next to the gap, shows how well the
chips' responses agree. Spectra of exposures and of stacks are joined.
``stitched_<exposure>.fits`` holds every slit of the mosaic once: joined
slits with ``PARTS`` (e.g. ``chip4:17,chip7:34``), ``GAP`` and ``EDGERAT``
in their headers, and the slits that lie on a single chip as they are.

On the IMACS mask 350-2 every chip pair (1+6, 2+5, 3+8, 4+7) comes out with
facing top edges, mirrored across the dispersion, and a gap of 56-58 pixels
(the header positions imply 82).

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
    The light in the brightest region across the dispersion over the total.
    A standard star puts most of its light in one region. So do a long-slit
    flat and an echelle flat, whose packed, curved orders blend together when
    the image is collapsed; they are told from a star by ``lit``, since a star
    lights a trace (under 30% of the detector) and these flats light much more.
``dom_width``
    The width of the dominant region as a fraction of the cross-dispersion
    axis (evidence only).
``topflat``
    How flat-topped the apertures are in a narrow band in the middle of the
    dispersion (width at 80% over width at 20% of each bump's height; about
    0.37 for a peaked fiber or star profile, 0.7 or more for a lamp filling a
    slit).
``fill``
    How much light falls between the apertures in that band (median over the
    bumps of the lowest level beside each over its peak): near 0 for separated
    apertures, 0.5 to 1 for a flat through a diffuser.

``along``, ``across``, ``band_agreement`` (evidence only)
    The correlation of the small-scale structure of the frame with itself
    shifted by 8 pixels along and across the dispersion, and the agreement of
    the narrow features of neighboring bands. Spectra are smooth along the
    dispersion (about 0.99); direct images and arcs are not.

Rules turn these into bias, dark, flat, arc, science or standard, each with a
confidence. The lit rows used for the lineness are those above 30% of the
95th percentile of the cross profile, not of its peak: the wide alignment
boxes of an IMACS mask are far brighter than the slits, and with the peak as
the reference only they were used (an arc then looked like a flat). Frames are then judged together:

* the dispersion axis comes from a vote of frames that are smooth along one axis;
* biases and darks are separated by exposure time, or by the largest gap in
  cosmic-ray density when there are no exposure times. An exposure that lights
  almost no pixel is searched for faint traces across the middle of the
  dispersion (a science frame of a faint object); if none is found and the
  header calls it an object, the header decides, since a dark and an object
  lost under the sky look alike;
* arcs must share line positions. Arc candidates whose lines differ from the
  cleanest group's, which carry many cosmic rays and were exposed more than 5
  times longer (and over 10 s), are science frames dominated by sky lines.
  Short exposures are arcs of another setup (MIKE's red arm, whose sharp,
  undersampled ThAr lines count as cosmic rays);
* a frame typed science whose lines are those of an arc (correlation above
  0.9), exposed no longer than twice the longest arc, is an arc with a
  continuum under it (FIRE's "ThAr twilight spectrum"); sky lines need long
  exposures and are not a lamp's lines;
* flats must look like each other. When the flats of a set are flat-topped
  (slit data), a flat must be flat-topped too, or fill the gaps between the
  apertures (a diffuser flat): a bright star in a long echelle slit lights the
  orders like a flat, but as a narrow peak in each.

Header types are compared last. When the pixels are clear, a disagreement is
logged as a warning and the pixels win. When they are not (a confidence of 60%
or less), the header wins.

One type comes from the header alone: ``image``, a direct image taken with the
disperser out of the beam (a disperser card such as ``DISPERSR``, ``GRISM`` or
``GRATING`` that names an imaging mode: IMACS writes ``f/2-Imaging``; see
:func:`prismatic.io.imaging_mode`). Such frames are listed but not reduced.
The pixels cannot make this call: a field of stars, the holes of a slit mask
and the dots of an echelle arc all have structure only on small scales, and
neighboring echelle orders do not agree either. A pixel rule for direct images
turned every MIKE and FIRE arc into one, and a test of whether the light falls
inside the flats' footprint failed too (mask images do; the red MIKE arc
lines partly do not).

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

Every step is also timed. The times are log entries of step ``timing``
(left out of ``R.log.summary()``), and ``R.log.timings()`` totals them by step.
``prismatic run`` prints each step's time as it ends, so a long night shows
how far it has got; from Python, pass ``progress=True`` (or ``verbose=True``).

Speed
-----

``nproc`` (``prismatic run -j N``) extracts the science frames in ``N``
worker processes, as well as running Doppler's fits in parallel. The frames
are independent, and the workers' results and log entries are put back in
frame order, so the products and the log are the same as with one process.
Parallel extraction needs the ``fork`` start method, so it is used on Linux
only; elsewhere the frames are extracted in turn. Each worker is held to one
linear-algebra thread (with :mod:`threadpoolctl`, when installed), so the
workers do not compete for the cores. On a Slurm cluster whose nodes have
SMT (hyperthreads), ``-c N`` may give only N/2 physical cores and their
sibling threads; ask for ``--threads-per-core=1`` so that each worker has a
core of its own (on Tempest this nearly doubles the speed of ``-j 8``).

Several steps take shortcuts that give the same answers as the direct
computation (``tests/test_fastpaths.py`` checks each against it):

* The cosmic-ray mask finds its candidates without median-filtering the
  whole frame. A 5x5 median is never below the smallest of its five
  column medians, and that cheap bound rules out most pixels.
* The design matrix computes the trapezoid overlap of a sub-pixel with the
  sample boxes only for sub-pixels that reach past a box edge (the others
  lie in one box), and sums duplicate entries with a linear-time count.
* Pixel-to-trace coordinates with a tilt use secant steps after the first
  Newton step, starting from the grid point that found the pixel.
* All the lines of a spectrum are fit together by one vectorized
  Levenberg-Marquardt iteration (with an active set for the bounds). A fit
  that does not converge, or fits poorly (reduced chi-square above 25,
  where a blend can have several minima), is redone on its own as before.
  The tilt measurement, which only follows lines across the slit, refits a
  poor fit only when it is also suspect (a parameter on a bound, or a width
  far above the expected one): on IMACS arcs nearly every bright line fits
  that poorly, and refitting each one made the tilts ten times slower.
* The boxcar windows of the arc extraction are built once per setup and
  reused for every lamp; the trace refinement fits use an analytic
  Jacobian.

Products
--------

``Reduction.write(outdir)`` writes:

``decisions.json``
    The decision log.
``summary.json``
    The main numbers in one small file (``R.metrics()``): frame types, and
    for each setup its kind, apertures, reliable wavelength solutions and
    their range, and frames; stacks, stars found, warnings and step times.
    The real-data benchmarks (``benchmarks/``) check this file.
``frames.ecsv``
    The frame table.
``apertures_setupN.fits``
    The apertures of each setup: centerlines, edges, profiles, tilts and
    wavelength solutions.
``spec_<frame>.fits``
    Extracted spectra, one extension per aperture.
``skysub_<frame>.fits``
    Fiber spectra after the throughput correction and sky subtraction.
``stack_<first>+<n>.fits``
    The exposures of one field combined per aperture (header ``NEXP`` and
    ``FRAME1``..). Doppler results for a stack are in ``stars_stack_<first>+<n>.fits``.

All pixel positions are relative to the data section (the detector with the
overscan removed). Its origin is ``R.detector['origin']``.

Doppler: stars, velocities and stellar parameters
-------------------------------------------------

With ``reduce(..., doppler=True)`` (``prismatic run --doppler``), every
wavelength-calibrated science and standard spectrum is fitted with
`Doppler <https://github.com/dnidever/doppler>`_
(:func:`prismatic.analysis.fit_stars`), which needs the ``doppler`` package.
Doppler gives the radial velocity, Teff, log g and [Fe/H]. Prismatic adds one
decision: does the spectrum look like a star? The best stellar model is
compared with a featureless continuum, and
``feature_sigma = sqrt(chi2_flat - chi2_star)`` measures how strongly stellar
lines are detected; at 10 or more (and with a finite velocity error) the
spectrum is called a star. Sky fibers and empty fibers are not, nor are the
slits of a frame where no object was found: those spectra are the sky (on a
moonlit night a solar spectrum, whose velocity is near zero), so they are fitted
but get ``status = 'sky'``, and they are not stacked with exposures where the
star was found.

The LSF is passed to Doppler as the Gaussian with the same FWHM as Prismatic's
Gauss-Hermite LSF. Doppler's model grids need at least about 3 model pixels per
FWHM of the observed LSF. A sharper spectrum (Magellan MIKE, R of 25,000 and
more) is smoothed to 4.2 model pixels per FWHM, binned by the same factor
(rounded down) and fitted again, with its LSF widened to match; the factor is
in the ``degrade`` column. The barycentric correction comes from the header
(site, pointing and time, including Magellan's ``UT-DATE`` with ``UT-START`` or
``UT-TIME`` in seconds; no lookup over the internet), and
``vhelio = vrel + bc``.
The strong telluric bands (O\ :sub:`2` B and A, the water bands near 7200, 8200
and 9300 Å) and the residuals of sky lines (where the subtracted sky stands above
its running median) are left out of the fit: the stellar models have neither,
and a long exposure fitted with them gives velocities off by hundreds of km/s.
Wavelengths are taken to be in air unless ``air=False`` (``--vacuum``).
Results go to ``stars_<frame>.fits`` and ``stars.fits``.
