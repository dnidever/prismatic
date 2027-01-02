Benchmark line lists
====================

``thar_nir_arth600.txt``
    Near-infrared ThAr list (7500-26000 Å, air wavelengths in Å, relative
    strength, species) for the FIRE benchmark night: 145 argon lines
    measured in real lamps plus the 600 strongest thorium lines.  The
    argon lines are PypeIt's Keck MOSFIRE and Gemini GNIRS lists
    (BSD-3 license, PypeIt developers); the thorium lines are from the FTS
    atlas of Redman et al. (2014, ApJS 211, 4).  The two strength scales
    are tied together with one FIRE arc (ut131223), the only
    instrument-specific step: thorium strengths are multiplied by 0.264.
    Its wavelengths agree with FIREHOSE's line list (converted to air)
    to better than 5e-5 for 124 of its 177 lines.

``make_thar_nir.py``
    The script that builds it (see its docstring for the inputs).

On the FIRE night this list gives 13 reliable orders of 21 (the old
NIST-based list gave none); 12 of them agree with FIREHOSE's solution to
0.1 pixel (median), and the thirteenth to 1 pixel.  Whether it works as
well for other infrared echelles is not yet tested.
