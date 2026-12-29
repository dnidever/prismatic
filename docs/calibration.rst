Flat fielding and sky
=====================

For fibre data, :mod:`prismatic.calib`:

Throughput
    Each fibre's flat spectrum is divided by the median flat spectrum of all
    fibres at the same wavelength, so the lamp's shape cancels. The ratio is
    smoothed.
Sky fibres
    After the throughput correction, the sky fibres are the faintest group, or
    they can be given with the ``sky_fibers`` override.
Sky model
    A cubic B-spline in wavelength fitted to all sky-fibre samples together, per
    unit wavelength. The fibres sample the sky at different sub-pixel phases, so
    the spline can be finer than one fibre's sampling (Kelson 2003).

On the synthetic fibre night, throughputs match the input to 0.1%. The sky-fibre
residuals are consistent with noise. After correction, the object fluxes of
different fibres agree to 1–3%.

For slits, the sky is part of the extraction model (see :doc:`extraction`).

Not yet: pixel flats, slit illumination along the slit, and flux calibration.
