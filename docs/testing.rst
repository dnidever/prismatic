Testing
=======

Each part is tested on synthetic data with a known answer.
:func:`prismatic.simulate.simulate_night` writes complete raw nights: fibres or
slit masks, with overscan, gain, read noise, dark current, hot pixels, cosmic rays
and optional or wrong headers.

On a synthetic fibre night (8 fibres) and a slit-mask night (8 tilted
slitlets), 1024 px wide and with no headers at all:

* all 16 frames of each night are typed correctly;
* the gain is within 2% and the read noise within 1%;
* all 8 wavelength solutions are reliable, with errors of at most 0.04 px;
* the slit object fluxes are within 2% of the input;
* a wrong IMAGETYP is caught and logged.

The next milestone is a collection of real raw data from many instruments, with
known frame types and good reductions, run end to end.
