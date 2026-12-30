Command line
============

Installing Prismatic adds a ``prismatic`` command::

    prismatic reduce RAWDIR [-o OUTDIR] [--linelist FILE] [--override NAME=VALUE ...]
                     [--doppler [--vacuum] [-j N]]
    prismatic classify RAWDIR [--override NAME=TYPE ...]
    prismatic simulate OUTDIR [--kind fiber|slit] [--seed N]

``--doppler`` fits every wavelength-calibrated science spectrum with Doppler
(star or not, radial velocity, Teff, log g, [Fe/H]; see :doc:`pipeline`) using
``-j`` processes, and writes ``stars.fits``. Exposures stored as one file per
amplifier are assembled automatically (see :doc:`detector`).

``classify`` only sorts the frames and prints each one's type, confidence and
header type, plus any warnings. It is a quick way to see what Prismatic makes of a
directory. ``--override`` can be repeated. Besides frame types it accepts
``gain=``, ``readnoise=`` and ``kind=``.
