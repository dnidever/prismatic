Tracing: apertures from flats
=============================

:func:`~prismatic.tracing.find_apertures` finds apertures with no instrument
information.

.. figure:: _static/schematics/schem_tracing.png
   :width: 100%
   :alt: Schematic of the tracing steps

   The tracing steps, drawn from a run of the code on a synthetic flat with nine
   curved fibers (one dead, one short): (a) dispersion axis, (b) fibers or slits,
   (c) peaks linked into traces, (d) refinement stretch by stretch, (e) trimming
   the ends.

Dispersion axis
    The image is averaged along each axis. The profile across the dispersion has
    sharp features (fiber peaks, slit edges) and the one along it does not. The
    sharpness of each is its steepest step over its signal level (not over its
    own range, which for a flat lit evenly along the dispersion is only noise).
    The ratio of the two is kept as the confidence.
Fiber or slit
    From the bumps of a central cross-section, each measured on its own local
    base, so faint and bright apertures count alike whatever the brightness
    gradient and scattered light. Bumps wider than 10 px are slits. Narrower
    ones are slits too if they are flat-topped (median width at 80% of their
    height over width at 20% above 0.6, where a Gaussian gives 0.37) and at
    least 4 px wide: packed echelle orders in a binned frame (Magellan MIKE at
    4x3 binning) are only about 10 px wide, but flat where fibers are peaked.
Fibers
    Peaks are found in binned columns, with sub-pixel centers from a parabola in
    log flux, and linked from bin to bin by predicted position. A smooth
    centerline is fitted through them. ``refine_traces`` then re-measures the
    center and the intrinsic width (a pixel-integrated Gaussian) in 25 px
    stretches, narrowing the window when a neighbor is close. Each trace's ends
    are cut where its light falls to half of the level just inside.
Slits
    Rising and falling edges of each cross-section are found with a local noise
    threshold, linked the same way, and paired into slits. The pairing allows no
    other rising edge in between. An edge must be a step of at least 30% of the
    level on its bright side, which ignores dust and ripples on a slit's top.
    The dark side is the lowest of the three pixels at the edge: between packed
    echelle orders the gap can be a single pixel, so a median over a wider
    window would measure the neighboring order instead. The local noise is the
    25th percentile of the gradient residuals (scaled to a Gaussian sigma), not
    their median, which edges lift where a third of the pixels are edges.

On synthetic flats with 12 curved fibers of varying width, centers are good to a
median of 0.004 px and widths to 1.5%. Slit edges are good to 0.15 px.
Echelle-like strongly curved orders are found too, and packed orders 10 px
wide with gaps shrinking from 3 px to 1 px (``test_packed_echelle_orders_with_one_pixel_gaps``).
