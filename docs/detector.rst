Detector basics
===============

Overscan
    :func:`~prismatic.detector.find_overscan` looks for strips at the image
    edges that sit at the bias level next to lit area in the brightest frame. An
    unlit strip of real detector looks the same in a flat, but it collects cosmic
    rays in other frames. So a strip counts as overscan only if a run of columns
    with no cosmic rays as long as the one seen would be unlikely (below
    :math:`10^{-3}`) for detector pixels. Strips that cannot be judged are kept as
    data.
Read noise
    The clipped standard deviation of the difference of two biases, divided by
    :math:`\sqrt 2`. The MAD is biased on integer data.
Gain
    Photon transfer on flat pairs: pixels are binned by level, and each bin's
    variance of the difference against its mean gives the gain. Structured fibre
    and slit flats work as well as uniform ones.
Dark
    The median of the darks per second, kept as a smooth part plus the
    significant hot pixels. Subtracting a raw scaled dark would add noise that
    the error model does not know about.
Cosmic rays
    :func:`~prismatic.detector.cosmic_ray_mask` works on single frames. A pixel
    is flagged when it is well above its local median and much brighter than its
    neighbours in at least two of the four directions. This spares arc lines,
    traces, slit edges and their corners, which are bright in at most one
    direction.
