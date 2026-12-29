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
    ratio of the two is kept as the confidence.
Fiber or slit
    From the median width of the lit regions in a central cross-section. Regions
    wider than 10 px are slits.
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
    other rising edge in between.

On synthetic flats with 12 curved fibers of varying width, centers are good to a
median of 0.004 px and widths to 1.5%. Slit edges are good to 0.15 px.
Echelle-like strongly curved orders are found too.
