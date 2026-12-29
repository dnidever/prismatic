Apertures: the coordinate map
=============================

Everything in Prismatic is built on an :class:`~prismatic.aperture.Aperture`. An
aperture maps between detector pixels and spectral coordinates for one fibre,
slit, slitlet or order:

.. math::

   (x, y) \;\leftrightarrow\; (s, u) \;\leftrightarrow\; (\lambda, u)

Here :math:`s` is the arc length along the trace, :math:`u` is the position
across it (along the slit for slits), and :math:`\lambda(s)` is the wavelength
solution.

Centreline
    A :class:`~prismatic.aperture.Centerline`: a cubic B-spline
    :math:`(x(s), y(s))` parameterized by arc length (checked to
    :math:`10^{-5}` px). It can be built from points, from a function, from
    :math:`y = p(x)` or :math:`x = p(y)`, or as a straight line. Nothing assumes
    that the trace runs along :math:`x`, or that it is single-valued in
    :math:`x` or :math:`y`. ``project(x, y)`` gives :math:`(s, u)` for any
    point.
Tilt
    The lines of constant wavelength make an angle :math:`\theta(s)` with the
    normal to the centreline. A pixel at :math:`(s, u)` therefore has the
    wavelength of the centreline at :math:`s + u \tan\theta(s)`.
Edges
    For slits, the lower and upper edges :math:`u_\pm(s)`. Fibres have no hard
    edges.
Profile
    :class:`~prismatic.aperture.GaussianProfile`,
    :class:`~prismatic.aperture.BoxcarProfile` or
    :class:`~prismatic.aperture.EmpiricalProfile`. Each is normalized and has an
    exact ``integrate(u0, u1, s)``.
Wavelength and illumination
    :class:`~prismatic.aperture.SmoothFunction` objects of :math:`s`
    (constant, Chebyshev or B-spline), used for every quantity that varies along
    the trace.

A :class:`~prismatic.aperture.Trace` is the narrow case: a Gaussian profile and no
edges. An :class:`~prismatic.aperture.ApertureSet` holds all the apertures on a
detector. It gives footprints, a label image, which apertures touch a pixel, and
the pairs that overlap. It reads and writes JSON and FITS.

``Aperture.render(flux)`` is the forward model of a spectrum on the detector. It
conserves flux to about :math:`10^{-5}` for traces and :math:`10^{-3}` for
hard-edged slits, and the simulator and the tests use it.
