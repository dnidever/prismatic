Extraction: one linear model
============================

The image is modeled as (see panel (b) of the figure in :doc:`apertures`)

.. math::

   D_p = \sum_{a}\sum_{k} f_{ak}\, A_{ak}(p) \;+\; \sum_j c_j\, S_j(p) \;+\; n_p ,

where :math:`f_{ak}` is the flux in sample :math:`k` of aperture :math:`a`,
:math:`A_{ak}(p)` is the fraction of that sample's light that lands in pixel
:math:`p`, :math:`S_j` are sky basis functions and :math:`n_p` is the noise. The
fluxes and sky coefficients are found by weighted least squares with the inverse
variance.

The usual extraction methods are special cases of this model:

=============================  =================================================
Method                          Choice in the model
=============================  =================================================
``boxcar``                      A flat window and an area-weighted pixel sum
``optimal``                     Fitted profile, one aperture at a time (Horne)
``joint`` (default)             All apertures that share pixels, solved together
=============================  =================================================

The design matrix
-----------------

Each sample is a box in :math:`s`, spread across the trace by the profile. Pixels
are divided into sub-pixels. The share of a sub-pixel in each box is computed
exactly, because its projection onto :math:`s` is a trapezoid, and the profile is
averaged over the sub-pixel's extent in :math:`u`.

**Native sampling.** By default a sample edge is placed wherever the centerline
crosses a pixel boundary of its main axis, which gives one sample per column for a
trace along :math:`x`. Samples that are not in step with the pixels make the fit
nearly singular. For example, 1 px boxes with edges on pixel centers give errors
about 20× too large and a correlation of −0.98 between neighbors.

The sky
-------

With ``sky=True`` the sky is a cubic B-spline in :math:`s` times Legendre
polynomials in :math:`u` (Kelson 2003), fitted on the native pixels. Each pixel is
weighted by the fraction of it inside the sky region. Because the B-spline is in
the tilted coordinate, sky lines stay sharp on tilted slits and nothing is
resampled. Ignoring the tilt gives flux errors of several sigma.

The solver
----------

The fit is solved in tiles along the apertures and across groups of apertures.
Each tile has a margin along :math:`s` and includes two layers of overlapping
neighbors. Only pixels whose whole model lies inside the tile are used, so the
tiled and untiled results agree to :math:`10^{-5}\sigma`. A dense Cholesky solve
in each tile gives exact variances. Outliers are rejected iteratively at
5 sigma.

What the tests show
-------------------

* With native sampling, the residuals divided by the errors have a scatter of
  0.97–1.03 and no bias. This holds for aligned, offset, sloped, steep and curved
  traces, overlapping fibers, cosmic rays, dead columns and tilted slits.
* On sloped traces, neighboring samples are anti-correlated (about −0.2). The
  planned fix is the resolution matrix of Bolton & Schlegel (2010).
* One-at-a-time optimal extraction of overlapping fibers is biased by the
  neighbors' light. Joint extraction is not.
