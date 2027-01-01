Command line
============

Installing Prismatic adds a ``prismatic`` command::

    prismatic reduce RAWDIR [-o OUTDIR] [-l FILE [-l FILE ...]] [--override NAME=VALUE ...]
                     [--doppler [--vacuum] [-j N]]
    prismatic classify RAWDIR [--override NAME=TYPE ...]
    prismatic qa OUTDIR [--max-apertures N] [--per-image N] [-o QADIR]
    prismatic simulate OUTDIR [--kind fiber|slit] [--seed N]

``-l`` (``--linelist``) names a lamp line list (wavelengths in the first column,
optional strengths in the second). Give it once per arc lamp, in any order; each
lamp is matched to its own list from the arcs (see :ref:`several-lamps`).

``--doppler`` fits every wavelength-calibrated science spectrum with Doppler
(star or not, radial velocity, Teff, log g, [Fe/H]; see :doc:`pipeline`) using
``-j`` processes, and writes ``stars.fits``. Exposures stored as one file per
amplifier are assembled automatically (see :doc:`detector`).

``qa`` writes the HTML quality-assessment report of a product directory to
``OUTDIR/qa/index.html`` (see :doc:`qa`); ``reduce --qa`` writes it at the end of
the reduction.

``classify`` only sorts the frames and prints each one's type, confidence and
header type, plus any warnings. It is a quick way to see what Prismatic makes of a
directory. ``--override`` can be repeated. Besides frame types it accepts
``gain=``, ``readnoise=`` and ``kind=``.
