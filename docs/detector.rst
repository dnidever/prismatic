Detector basics
===============

Overscan
    :func:`~prismatic.detector.find_overscan` looks for strips at the image
    edges that sit at the bias level next to lit area in the brightest frame. An
    unlit strip of real detector looks the same in a flat, but it collects cosmic
    rays in other frames. So a strip counts as overscan if its outer run of
    columns with no hits is long enough that detector pixels would rarely (below
    :math:`10^{-3}`) look that clean. Overscan is not always free of hits,
    though: the parallel-overscan rows of Magellan/M2FS catch charge trails and
    hits in the serial register. So a longer strip with a few hits also counts,
    split from the detector at the change point of its hit rate, if its rate is
    under 10% of the detector's and so few hits would be unlikely (below
    :math:`10^{-3}` divided by the number of boundaries tried). Strips that
    cannot be judged are kept as data.
Read noise
    The clipped standard deviation of the difference of two biases, divided by
    :math:`\sqrt 2`. The MAD is biased on integer data.
Gain
    Photon transfer on flat pairs: pixels are binned by level, and each bin's
    variance of the difference against its mean gives the gain. Structured fiber
    and slit flats work as well as uniform ones.
Dark
    The median of the darks per second, kept as a smooth part plus the
    significant hot pixels. Subtracting a raw scaled dark would add noise that
    the error model does not know about.
Cosmic rays
    :func:`~prismatic.detector.cosmic_ray_mask` works on single frames. A pixel
    is flagged when it is well above its local median and much brighter than its
    neighbors in at least two of the four directions. This spares arc lines,
    traces, slit edges and their corners, which are bright in at most one
    direction.

Multi-amplifier exposures
-------------------------

Some instruments write each amplifier of a detector to its own file, e.g.
Magellan/M2FS ``r1152c1.fits`` ... ``r1152c4.fits``. Each piece has its own
overscan, bias and gain, and most pieces are stored mirrored, because every
amplifier reads out from its own corner. :func:`~prismatic.io.assemble_frames`
puts them back together before anything else happens:

Grouping
    Files whose names differ only in a trailing amplifier token (``c1``,
    ``amp2``, ``q3``, ``_4`` with ``OPAMP`` in the header, ...) and that share
    shape, exposure time and start time are pieces of one exposure. A bare
    frame number (``obj1``, ``obj2``) is never taken for an amplifier.
Overscan
    Found per amplifier on the pixel-by-pixel maximum of the brightest
    exposures: a flat and an arc together light every column, so the dark
    columns between arc lines are not mistaken for overscan. ``DATASEC``, when
    present, sets the exact boundary; disagreements are logged.
Layout
    Every arrangement of the pieces on a grid, each with one of four flips, is
    scored by how well the image continues across the seams. Touching pixels
    must correlate *and* line up with no shift: fibers continue across a seam to
    a few thousandths of a pixel, while a wrongly mirrored piece shows the same
    fibers shifted by their tilt (0.37 px on M2FS). Where a seam falls in a dark
    gap (M2FS has one between fiber bundles at the middle row), wide bands of
    1/6 and 1/3 of the piece reach the nearest lit fibers, whose arc lines still
    line up. The header (``CHOFFX``/``CHOFFY``) only chooses among mirror
    images of the whole mosaic, and the readout geometry (overscan faces the
    seams) only breaks ties.
Gains
    The flux ratio of the touching pixels across each lit seam, taken from the
    exposure where it is most constant along the seam (a flat, not an arc).
    Header gains link pieces that no lit seam connects and are compared with
    the measured ratios.

On the 2014 M2FS red camera the four pieces are placed as the readout corners
imply, and the measured gain ratios agree with the header values to 1.4%.
