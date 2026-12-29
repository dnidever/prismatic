Tracing: apertures from flats
=============================

:func:`~prismatic.tracing.find_apertures` finds apertures with no instrument
information.

Dispersion axis
    The image is averaged along each axis. The profile across the dispersion has
    sharp features (fibre peaks, slit edges) and the one along it does not. The
    ratio of the two is kept as the confidence.
Fibre or slit
    From the median width of the lit regions in a central cross-section. Regions
    wider than 10 px are slits.
Fibres
    Peaks are found in binned columns, with sub-pixel centres from a parabola in
    log flux, and linked from bin to bin by predicted position. A smooth
    centreline is fitted through them. ``refine_traces`` then re-measures the
    centre and the intrinsic width (a pixel-integrated Gaussian) in 25 px
    stretches, narrowing the window when a neighbour is close. Each trace's ends
    are cut where its light falls to half of the level just inside.
Slits
    Rising and falling edges of each cross-section are found with a local noise
    threshold, linked the same way, and paired into slits. The pairing allows no
    other rising edge in between.

On synthetic flats with 12 curved fibres of varying width, centres are good to a
median of 0.004 px and widths to 1.5%. Slit edges are good to 0.15 px.
Echelle-like strongly curved orders are found too.
