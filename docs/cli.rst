Command line
============

Installing Prismatic adds a ``prismatic`` command::

    prismatic reduce RAWDIR [-o OUTDIR] [--linelist FILE] [--override NAME=VALUE ...]
    prismatic classify RAWDIR [--override NAME=TYPE ...]
    prismatic simulate OUTDIR [--kind fiber|slit] [--seed N]

``classify`` only sorts the frames and prints each one's type, confidence and
header type, plus any warnings. It is a quick way to see what Prismatic makes of a
directory. ``--override`` can be repeated. Besides frame types it accepts
``gain=``, ``readnoise=`` and ``kind=``.
