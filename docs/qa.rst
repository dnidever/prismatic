Quality assessment report
=========================

Prismatic makes its decisions alone, so a person should be able to look through
what it did. ``prismatic qa`` writes a static HTML report of a reduction for a
check by eye::

    prismatic run night/ -o out/ -l thar.txt --qa     # reduce, then write the report
    prismatic qa out/ -j 8                             # or: the report of existing products

and then open ``out/qa/index.html`` in a browser. From Python::

    R = prismatic.reduce('night/', linelist='thar.txt', outdir='out/')
    prismatic.qa.make_report('out/', reduction=R)

The report is plain HTML and PNG files: no server and nothing loaded from the
internet (the style and a few lines of script are inside every page), so the
``qa/`` directory can be copied to a laptop or a web area and opened there.

What is in it
-------------

``index.html``, the night:

* the summary of ``summary.json``: frame types, warnings, time, Doppler counts and,
  for a mosaic, the detectors and the stitched slits;
* one row per setup (per chip of a mosaic) with the number of apertures, the
  reliable wavelength solutions and the wavelength range; setups where some
  solutions are not reliable are marked;
* a card per setup with the apertures drawn on the master flat;
* the frame table of ``frames.ecsv``: type, confidence, header type and exposure
  time. Red rows are frames whose header type disagrees with the type from the
  pixels (science and standard count as the same); yellow rows have a type
  confidence below 0.7;
* every warning of the decision log;
* for a mosaic, a page of the stitched spectra (``stitched_*.fits``).

Tables can be sorted by clicking a heading, and long tables have a filter box.

``<setup>.html`` (``chip<id>_setup<k>.html`` for a mosaic), one setup:

* the apertures on the master flat and master arc, as thumbnails that open at
  full size; apertures without a reliable wavelength solution are drawn in orange;
* the wavelength solutions: an overview plot (residuals of the matched arc lines
  of all reliable apertures against wavelength, the rms of each solution, and
  ``log10 p_false`` with the 1e-3 threshold) and a table of every aperture
  (matched and detected lines, rms, ``p_false``, reliable, wavelength range,
  method);
* the LSF: FWHM along the spectrum for the first, middle and last aperture, and
  the profile at the middle, compared with a Gaussian of the same FWHM;
* links to a page per science frame and stack.

``<setup>_f_<frame>.html``, one frame or stack: a grid of all its spectra (24 per
image), labeled with the aperture id, S/N and, where Doppler ran, the velocity or
the Doppler status; sky fibers are gray. Below, a table with the Doppler results
of every spectrum.

``<setup>_ap<j>.html``, one aperture: the arc spectrum with the matched lines
marked and their residuals; the aperture's spectrum in every frame and stack (with
the subtracted sky); the Doppler fits (normalized spectrum, best model and
residuals) and results. The previous/next links, or the arrow keys, step through
the apertures (``u`` goes up to the setup page).

Size and speed
--------------

The report is bounded so that a night with hundreds of apertures (IMACS: ~350
slits on 8 chips) stays quick to make and to open:

* images are loaded lazily (``loading="lazy"``) and the setup cards use
  thumbnails;
* spectra longer than a few thousand samples are reduced before plotting, keeping
  each bin's minimum and maximum so that narrow features (lines, cosmic rays) stay
  visible;
* the master images are block-averaged to at most 2048 pixels on a side;
* plots use matplotlib's Agg backend (no display needed). Each plot takes about a
  second; there are about two per aperture and one per 24 spectra of each frame
  and stack. ``-j N`` (``make_report(..., nproc=N)``) makes them in ``N``
  processes.

The PNGs are written with a 64-color palette (256 for the images), which makes
plots of noisy spectra about three times smaller.

With ``-j 8`` on Tempest, reports from the real-data benchmarks took 27 s and
20 MB for M2FS (108 fibers, 8 exposures and a stack), 27 s and 22 MB for MIKE
(two arms), 6 s for FIRE, 54 s and 29 MB for an IMACS mosaic (8 chips, ~350
slits), and 44 s and 42 MB for a MIKE night reduced with ``--doppler`` (Doppler
fit plots for 35 orders in 16 exposures).

``--max-apertures N`` limits the aperture pages per setup, and ``--per-image``
sets the number of spectra per grid image.

Extra products for the report
-----------------------------

The report reads only the product directory, so it can be made at any time, on
another machine, from products that were copied around. Three things it shows are
not science products and exist only in memory during :func:`prismatic.reduce`:
the master flat and arc images, the arc lines behind each wavelength solution, and
Doppler's normalized spectra and models. :func:`prismatic.qa.write_qa_products`
writes them next to the other products, all named ``qa_*``:

``qa_images_setup<k>.fits``
    ``FLAT`` and ``ARC``: the master flat and master arc, block-averaged to at
    most 2048 pixels on a side (header ``BINX``, ``BINY``), tile-compressed with
    lossy quantization (fine for display). A few MB per setup at most.
``qa_wave_setup<k>.fits``
    ``APERTURES`` (one row per aperture: solved, reliable, ``p_false``, matched
    and detected lines, rms, method, wavelength range, echelle order), ``LINES``
    (every matched arc line: aperture, position, laboratory and fitted wavelength,
    residual in A and in samples) and ``ARCS``/``ARCS_S`` (the extracted arc
    spectra).
``qa_doppler_<frame>.fits``
    One table per fitted spectrum: wavelength, normalized flux and error, model
    and mask, as Doppler fitted it (kept by
    ``fit_stars(..., models=...)``).

We chose small extra files over making the report only from an in-memory
reduction, so that the report never needs the reduction to be rerun: it can be
remade (with other options, or after a change to the report) from the products
alone, and the files are small next to the spectra. ``make_report(outdir,
reduction=R)`` and ``prismatic run --qa`` write them before the report.

Products written without these files (by earlier versions) still give a report:
the aperture cards have no image, the wavelength table comes from the decision
log (no matched lines or arc spectra), and the Doppler results are shown as
tables without model curves.
