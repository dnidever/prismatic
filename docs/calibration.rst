Flat fielding and sky
=====================

For fiber data, :mod:`prismatic.calib`:

Throughput
    Each fiber's flat spectrum is divided by the median flat spectrum of all
    fibers at the same wavelength, so the lamp's shape cancels. The ratio is
    smoothed.
Sky fibers
    After the throughput correction, the sky fibers are the faintest group: within
    30% of the level of the faintest 5% of the fibers. Fibers without wavelengths
    (when others have them) and fibers with less than 30% of the median
    throughput (broken or partly lit) are not candidates. The sky fibers can also
    be given with the ``sky_fibers`` override.
Sky model
    A cubic B-spline in wavelength fitted to all sky-fiber samples together, per
    unit wavelength. The fibers sample the sky at different sub-pixel phases, so
    the spline can be finer than one fiber's sampling (Kelson 2003). After a
    first fit, a sky fiber whose median residual is a positive outlier (a faint
    star in the fiber) is dropped and the fit repeated. Fibers without wavelengths
    are not sky-subtracted.

On a real M2FS night, the two faintest fibers were broken fibers without
wavelengths. They set a level that no real sky fiber reached, so they became the
only sky fibers. The sky model was then built in pixels and evaluated in
Angstroms, where it is undefined, and every fiber lost its errors. The rules
above prevent this.

On the synthetic fiber night, throughputs match the input to 0.1%. The sky-fiber
residuals are consistent with noise. After correction, the object fluxes of
different fibers agree to 1–3%.

For slits, the sky is part of the extraction model (see :doc:`extraction`).

Not yet: pixel flats, slit illumination along the slit, and flux calibration.
