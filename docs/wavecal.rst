Wavelengths: blind arc solutions
================================

Prismatic solves a wavelength scale without being told the wavelength range, the
dispersion or its direction. It needs only a list of lamp wavelengths that may
contain the lamp. The method borrows the idea of `astrometry.net
<https://astrometry.net>`_: match patterns that do not depend on the unknown
linear map, then verify the match and judge how likely it is to be chance.

.. figure:: _static/schematics/schem_wavecal.png
   :width: 100%
   :alt: Schematic of the blind wavelength solver

   The blind solver on one synthetic arc: (a) four lines give a code that does
   not depend on the linear dispersion, (b) it is looked up in a k-d tree of the
   line-list codes, (c) each hypothesis is ranked by its chance probability, and
   (d) the best are grown, refit and verified.

Line detection
--------------

:func:`~prismatic.wavecal.find_lines` removes the continuum and estimates the
noise from first differences of line-free pixels. It fits a pixel-integrated
Gaussian to every candidate above the threshold, which gives centers with
covariance errors. These centers define the wavelength scale, and the LSF below
is built to agree with them. (Samples are weighted by their errors, so for an
asymmetric LSF a faint line's center differs slightly from a bright one's:
about 0.05 px for :math:`h_3 = 0.08`. Equal weights would remove this but gave
noisier wavelengths in our tests.) Features much narrower or wider than the typical line (outside a factor 2)
are dropped, as are lines within one FWHM of either end. The typical width is
the median fitted FWHM of the lines within a factor 2 of the rough width of the
tallest peaks. Taking it from the lines of highest peak S/N fails where narrow
spikes (hot pixels) outnumber the lines: on FIRE orders that gave a 0.7-pixel
width and dropped every real 3.3-pixel ThAr line.

Codes
-----

Four lines with positions :math:`x_1 < x_2 < x_3 < x_4` give the code

.. math::

   t_2 = \frac{x_2 - x_1}{x_4 - x_1}, \qquad t_3 = \frac{x_3 - x_1}{x_4 - x_1} .

The code is unchanged by any map :math:`\lambda = a + b x`, so it is the same in
pixels and in wavelength. A reversed dispersion gives the code
:math:`(1 - t_3, 1 - t_2)`. The codes of groups of neighboring reference lines
are kept in a KD-tree (:class:`~prismatic.wavecal.ReferenceIndex`). Every
detected group is looked up, and each code that matches gives a local linear
hypothesis.

Ranking
-------

Each hypothesis predicts the wavelengths of the detected lines in a window around
its seed. The question is how many of them would land within the tolerance of a
reference line by chance. With :math:`n` lines in the window, a local reference
density :math:`\rho` and a tolerance :math:`\delta` in wavelength, the chance per
line is :math:`p = 1 - e^{-2\rho\delta}`. The score is the binomial tail
probability of :math:`k` or more matches. This stops a large, lenient dispersion
(which matches something everywhere) from winning by count alone.

Growth
------

The best distinct hypotheses are grown outwards in small steps, and the
polynomial degree rises as lines are added. Several guards apply:

* outside the fitted range, the match tolerance grows by the extrapolation
  uncertainty: the difference from a fit one degree lower;
* a step that disturbs the fit of the lines already matched is refused, which is
  how wrong matches across gaps in the line list are caught;
* the dispersion must keep its sign and vary by less than 3×;
* reference lines that are blended at the instrument's resolution are not used
  as anchors.

The final passes shrink the tolerance toward the residual scatter. The degree is
chosen by a BIC with a capped loss, and a leave-one-out check removes a single
bad match.

Significance
------------

The chance probability of the final solution, counting only the lines beyond the
four seeds, is multiplied by the number of hypotheses tried. This gives
``p_false``, and the solution is marked ``reliable`` when
``p_false < 1e-3``. Priors on the wavelength range or the dispersion only remove
hypotheses, so they also lower ``p_false``.

A blind solution's polynomial terms above linear were fitted to catch lines. In a
dense list, such as ThAr at a resolution of about 1 Å per pixel, a line falls near
some reference line by chance with probability :math:`p \sim 0.3`, and each such
term buys about one chance match. These matches are not counted either: one per
term when :math:`np \ge 1`, proportionally fewer for a sparse list. Without this
step, two wrong blind ThAr solutions of a real M2FS night passed with
``p_false`` of :math:`10^{-4}` and :math:`10^{-6}`.

Resolution levels
-----------------

A laboratory list, such as Fourier-transform measurements of a ThAr lamp, is far
sharper and denser than what a medium-resolution spectrograph sees. Lines closer
than the instrument's line width merge into one feature, with its center between
the laboratory wavelengths, and most listed lines are too faint to detect.
Matched against the raw list, the true solution does not stand out from chance
alignments. When the list has strengths, the search therefore also runs at a
ladder of resolving powers, R = 250 to 64,000, a factor 2 apart
(:mod:`prismatic.wavecal.multires`):

* At each R the list becomes a synthetic arc (Gaussian lines of FWHM λ/R). Its
  peaks are the features a spectrograph at that resolution measures, with their
  blended centers and summed strengths.
* Only the brightest features are kept: in every 30 resolution elements, about
  three times as many as there are bright detected lines per 30 line widths. Both
  sides of the match then hold mostly the same lines.
* The measured line width ties the level to the dispersion. At resolving power
  R, a line of FWHM *w* (in pixels) means :math:`|d\lambda/dx|/\lambda = 1/(R w)`.
  Each level keeps only hypotheses within a factor 1.6 of that, and its final
  solution must have that resolution along the whole aperture, within a factor
  2. A wrong solution grown by bending the polynomial drifts away from it.
* Matches are counted within 0.15 of the line width.
* The best solution of a level is refined on all of that level's features. Its
  significance is counted as for a blind solve, because the refit tunes the
  polynomial to that denser list.
* The raw list is one more level, tried first. A decisive result there (``p_false``
  below :math:`10^{-12}`) ends the search, so sparse lists cost what they did
  before. Every ``p_false`` is multiplied by the number of levels.

On synthetic arcs from a 3000-line list (strengths over 3.5 dex, a 0.3 dex
lamp-to-list scatter, 30% of the lines missing, 15 unlisted lines; three arcs at
each of R = 1500, 3000, 5000, 10,000 and 20,000), the raw list solves 1 of 15.
The levels solve 11: 2, 3, 3 and 2 of 3 at R = 3000 to 20,000, to 0.004–0.06 px
(one at 0.45 px). None of the wrong solutions is marked reliable. The very
blended R = 1500 arcs (three to four lines per resolution element) are still out
of reach. On FIRE orders, lists with every wavelength scaled by 0.7–1.4 gave no
false alarms in 56 trials (smallest p_false 0.4). A list without strengths, or
a detection with no measured line width, runs the raw search only.

Transfer between apertures
--------------------------

Short slits may have only about a dozen lines, which is too few for a blind search
over :math:`10^4` hypotheses. :func:`~prismatic.wavecal.transfer_solution`
cross-correlates an aperture's arc spectrum with a solved one and refines the
shifted solution with :func:`~prismatic.wavecal.refine_solution`. The number of
hypotheses is then the number of independent lags, about the range divided by
the line width, so the same lines give a reliable answer.

.. _several-lamps:

Several lamps
-------------

A dense lamp at low resolution is a forest of blends that no blind search can
solve, but it has many more lines than a sparse lamp (NeHgArXe, say). The pipeline
(:mod:`prismatic.pipeline.arcs`) therefore uses each lamp for what it is good at:

1. Arc frames are grouped by lamp (their spectra correlate), combined per lamp
   and extracted.
2. Every lamp is solved blind against every line list on the apertures with the
   most lines. The most significant (lamp, list) pair is the *primary* lamp, and
   its solutions that agree with the best one are the seeds.
3. The other apertures are transferred from their nearest solved neighbors (or
   solved blind if that is more significant). Apertures that are still not
   reliable get a second transfer from the nearest reliable ones.
4. Each other lamp is paired with the remaining list that matches the largest
   share of its lines. Its lines are matched only within three times the
   propagated uncertainty of the primary solution, only if exactly one
   reference line lies in that window, and only if they are not flagged as
   blends. The lamps' lines are then fitted together. The joint fit may depart
   from the primary solution only by three times its uncertainty: that fixes
   the primary's extrapolation beyond its last lines, but chance matches
   cannot tilt the result. The lamps' ``p_false`` values are combined with
   Fisher's method.
5. In a setup with at least five reliable apertures, the mean dispersion must be
   within 5% of the median, and the central wavelength within six robust sigmas
   (at least three pixels) of a quadratic trend with aperture number. The trend
   comes from a trimmed fit. Solutions that fail are marked not reliable, so a
   wrong solution cannot spread.

The line lists are given in any order (``-l thar.txt -l nehgarxe.txt``); each
solution's ``meta['lamps']`` records how many lines each lamp contributed.

Slit tilts
----------

:func:`~prismatic.wavecal.measure_tilt` extracts boxcar strips across a slit and
follows each line from strip to strip. It fits :math:`s(u) = s_0 + m u` per
line, then a smooth :math:`m(s)`, and converts that to the aperture's tilt.

Line spread function
--------------------

:func:`~prismatic.wavecal.fit_lsf` measures the LSF from the extracted arc
spectra (the pipeline does this for every setup and writes
``lsf_setup<N>.fits``). The profile, in samples :math:`\Delta x` from the line
center, is a Gauss-Hermite series

.. math::

   L(\Delta x) \propto G(y)\,\Big[1 + h_1 H_1(y) + \sum_{n=3}^{N} h_n H_n(y)\Big],
   \qquad y = \Delta x/\sigma,

with :math:`G` the unit Gaussian and :math:`H_n = \mathrm{He}_n/\sqrt{n!}` the
normalized probabilists' Hermite polynomials, which are orthonormal under
:math:`G`: the :math:`h_n` with :math:`n \ge 2` change neither the area nor the
first moment. (This differs from the normalization of van der Marel & Franx
1993, so the fitted :math:`h_3` and :math:`h_4` are not on their scale.) The
profile is integrated over each sample and normalized to unit sum.

**The center convention.** An asymmetric profile has no unique center: its
peak, mean and best-fitting Gaussian all differ. The arc-line centers, from the
Gaussian fits above, set the wavelength scale. So the LSF is built to agree
with them: :math:`h_1` is not free but is set so that the same Gaussian fit,
applied to the LSF itself with the weights of a bright (Poisson-limited) arc
line, gives a center of exactly zero. :math:`h_2` is fixed
at zero because it is degenerate with :math:`\sigma`. The wavelengths are
never changed by the LSF, and a model spectrum convolved with it lands where the
arc lines say it should.

**Fitting.** The brightest isolated lines are fitted one at a time, with the
center fixed at the line's Gaussian center. Unresolved blends are screened out
by their width relative to nearby lines and by the fit's :math:`\chi^2`. Then
:math:`\sigma` and each :math:`h_n` are fitted as smooth surfaces (Legendre
polynomials in position along the spectrum and in aperture number) with
clipping. :math:`h_1` is computed exactly on a grid and fitted the same way.
The order (0 = Gaussian, 4 or 6) is chosen by the median over lines of the
per-line BIC, so a few defective lines cannot force a higher order. With fewer
than three usable lines the LSF is a constant Gaussian, with a warning.

.. code-block:: python

   from prismatic.wavecal import fit_lsf, GaussHermiteLSF
   lsf = fit_lsf(arc_flux)                 # or a list of apertures
   dx, kernel = lsf.kernel(1024.0)         # pixel-integrated, sums to 1
   lsf.fwhm(1024.0), lsf.resolution(1024.0, wavelength_function)
   lsf = GaussHermiteLSF.read('lsf_setup1.fits')

On the command line, ``prismatic wavecal arc.fits -l lines.txt --lsf`` reports the
order, FWHM and resolving power and, with ``-o``, writes ``PREFIX_lsf.fits``.

The LSF is measured on the boxcar-extracted arcs. The profile-weighted
extraction of science frames has nearly the same LSF when the PSF changes little
across the aperture. For a wide slit that the object does not fill, the science
LSF is narrower than the arc's, as with any arc-based LSF.

.. _resolution:

Resolving power and the sky-line check
--------------------------------------

Right after the LSF, the pipeline turns it into the resolving power
:math:`R = \lambda/\mathrm{FWHM}`
(:func:`~prismatic.wavecal.resolution.setup_resolution`). The LSF gives the FWHM
in samples and each aperture's wavelength solution gives the dispersion, so R is
evaluated at 9 places along every aperture with a reliable solution. The median,
16th-84th percentiles and range are logged, printed in the summary
(``resolving power R = ...``), kept in ``summary.json`` and in the LSF file's
metadata, and shown in the QA report.

The arcs are often taken hours away from the science exposures. So for the
science and standard frames the pipeline also measures the widths of the
night-sky emission lines and compares them with the arc lines
(:func:`~prismatic.wavecal.resolution.sky_line_check`). For slits the fitted
sky spectrum is used; for fibers, the extracted spectra (every fiber sees the
sky lines). Both widths come from the same Gaussian line fits
(:func:`~prismatic.wavecal.find_lines`), and each sky line is compared with the
arc width at the same place in the same aperture (a quadratic of arc FWHM along
the spectrum), so the ratio does not depend on the profile's shape. The
frame's result is the median ratio over its lines (up to 40 apertures and 40
lines each), with its error and the medians in the blue and red thirds of the
spectrum. A ratio more than 10% from 1, with at least 10 lines, is logged as a
warning: the focus or resolution probably changed since the arcs. A night
with more than 10 frames in a setup has 10 of them checked, spread evenly
from the first to the last (the check takes about 25 s a frame on line-rich
infrared spectra). The results are in ``resolution.json``.

Only sky lines whose peak is at least half the sky continuum under them, and
that are less than twice as wide as the arc lines, are used: night-sky lines are
unresolved, while the bumps left between blended absorption lines of a moonlit
(solar) sky are broad and low. So changes of width up to a factor of two are
measured, and a frame without real sky lines (a short exposure, or the blue
under a bright moon) gets no ratio rather than a wrong one.

The check measures the resolution for light that fills the slit. A star in a
wide slit under good seeing can be sharper than both the arc and the sky lines.
Close doublets among the near-infrared OH lines broaden their fitted widths at
low resolution when they are not resolved; the median over many lines limits
that.

Performance on synthetic arcs
-----------------------------

The test arcs use a 600-line random lamp on 2048 px, with cubic dispersions of
0.3–1.5 Å/px. 20% of the list lines are missing from the lamp, 10 lamp lines are
missing from the list, and the noise is Poisson.

=====================================  =========  ==========================
Case (12 arcs each)                     Correct    Wrong but marked reliable
=====================================  =========  ==========================
Typical                                 12         0
40% of the list missing from the lamp   12         0
30 lamp lines not in the list           11         1
High resolution (8–20 lines)            6          0 (other 6 unreliable)
=====================================  =========  ==========================

The final rms is about 0.02 px and each solve takes 1–3 s.
