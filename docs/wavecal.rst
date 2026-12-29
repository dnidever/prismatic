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
noisier wavelengths in our tests.) Features much narrower or wider than the typical line are dropped, as are
lines within one FWHM of either end.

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

Transfer between apertures
--------------------------

Short slits may have only about a dozen lines, which is too few for a blind search
over :math:`10^4` hypotheses. :func:`~prismatic.wavecal.transfer_solution`
cross-correlates an aperture's arc spectrum with a solved one and refines the
shifted solution with :func:`~prismatic.wavecal.refine_solution`. The number of
hypotheses is then the number of independent lags, about the range divided by
the line width, so the same lines give a reliable answer.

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
