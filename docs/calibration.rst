Flat fielding and sky
=====================

For fiber data, :mod:`prismatic.calib`:

Throughput
    Each fiber's flat spectrum is divided by the median flat spectrum of all
    fibers at the same wavelength, so the lamp's shape cancels. The ratio is
    smoothed.
Sky fibers
    After the throughput correction, the sky fibers are the faintest group, or
    they can be given with the ``sky_fibers`` override.
Sky model
    A cubic B-spline in wavelength fitted to all sky-fiber samples together, per
    unit wavelength. The fibers sample the sky at different sub-pixel phases, so
    the spline can be finer than one fiber's sampling (Kelson 2003).

On the synthetic fiber night, throughputs match the input to 0.1%. The sky-fiber
residuals are consistent with noise. After correction, the object fluxes of
different fibers agree to 1–3%.

For slits, the sky is part of the extraction model (see :doc:`extraction`).

Not yet: pixel flats, slit illumination along the slit, and flux calibration.
