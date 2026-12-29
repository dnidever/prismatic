Wavelengths: blind arc solutions
================================

Prismatic solves a wavelength scale without being told the wavelength range, the
dispersion or its direction. It needs only a list of lamp wavelengths that may
contain the lamp. The method borrows the idea of `astrometry.net
<https://astrometry.net>`_: match patterns that do not depend on the unknown
linear map, then verify the match and judge how likely it is to be chance.

Line detection
--------------

:func:`~prismatic.wavecal.find_lines` removes the continuum and estimates the
noise from first differences of line-free pixels. It fits a pixel-integrated
Gaussian to every candidate above the threshold, which gives centres with
covariance errors. Features much narrower or wider than the typical line are
dropped, as are lines within one FWHM of either end.

Codes
-----

Four lines with positions :math:`x_1 < x_2 < x_3 < x_4` give the code

.. math::

   t_2 = \frac{x_2 - x_1}{x_4 - x_1}, \qquad t_3 = \frac{x_3 - x_1}{x_4 - x_1} .

The code is unchanged by any map :math:`\lambda = a + b x`, so it is the same in
pixels and in wavelength. A reversed dispersion gives the code
:math:`(1 - t_3, 1 - t_2)`. The codes of groups of neighbouring reference lines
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

The final passes shrink the tolerance towards the residual scatter. The degree is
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
