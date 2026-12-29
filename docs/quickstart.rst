Quick start
===========

Reduce a night
--------------

.. code-block:: python

    import prismatic

    R = prismatic.reduce('raw/', linelist='lamp_lines.txt')
    print(R.summary())
    R.write('products/')

``reduce`` reads every 2D FITS image in the directory and decides what each one
is. The line list is a text file with one wavelength per line (the first column
is used), in the same units and air/vacuum convention you want out. Without a line
list everything except the wavelength solution is still done, and the log says so.

The result is a :class:`~prismatic.pipeline.Reduction`:

``R.frame_table()``
    Each frame's type, confidence, header type and exposure time.
``R.setups``
    One entry per instrument setup: the apertures, master calibrations, tilts and
    wavelength solutions.
``R.spectra``
    Frame name to :class:`~prismatic.extract.Extraction`: a
    :class:`~prismatic.extract.Spectrum` per aperture, with flux, inverse variance,
    mask, sky and wavelength.
``R.calibrated``
    Fibre science frames after the throughput correction and sky subtraction.
``R.log``
    The :class:`~prismatic.pipeline.DecisionLog`.

Try it on synthetic data
------------------------

.. code-block:: python

    from prismatic.simulate import simulate_night
    import numpy as np

    truth = simulate_night('night/', kind='slit', headers='none')
    R = prismatic.reduce('night/', linelist=truth['linelist'])
    print(R.frame_table())

``simulate_night`` writes a night of raw frames: biases, darks, flats, arcs,
science frames and a standard. It includes overscan, gain, read noise, dark
current, hot pixels and cosmic rays. It can write full headers, partial headers,
no headers, or a deliberately wrong one. It returns the true answer.

Override a decision
-------------------

.. code-block:: python

    R = prismatic.reduce('raw/', linelist=lines,
                         overrides={'r0042.fits': 'arc', 'gain': 1.8,
                                    'kind': 'slit', 'sky_fibers': [3, 17, 29]})

An override always wins, and the log records it with source ``override``.

Use the pieces on their own
---------------------------

.. code-block:: python

    from prismatic.tracing import find_apertures
    from prismatic.extract import extract
    from prismatic.wavecal import find_lines, solve_blind

    aps = find_apertures(flat)                    # fibres or slits, either axis
    ex = extract(science, aps, err=err)           # joint linear extraction
    lines = find_lines(arc_spectrum)
    sol = solve_blind(lines['x'], lamp_wavelengths, domain=(0, len(arc_spectrum)))
    print(sol, sol.meta['p_false'], sol.meta['reliable'])
