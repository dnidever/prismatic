# Prismatic design

Status: draft, 2026-12-28. This describes where Prismatic is going. The code does not do most of this yet.

## 1. Purpose

Prismatic turns raw spectroscopic exposures into calibrated 1D (and 2D) spectra for nearly any kind of spectrograph: long slit, multislit masks, slitlets, fibres, echelle, image slicers, and slitless data.

What sets it apart from existing codes:

- **Works out of the box.** Point it at a directory of raw frames and get spectra back. No instrument module, no setup file, no hand-made list of which frame is which. PypeIt, for example, reduces well once set up, but setting it up takes real time.
- **Figures things out from the data.** It sorts frames into bias, dark, flat, arc, science, standard and twilight; finds the dispersion axis; groups frames by instrument setup; builds traces and slit edges from the flats; and solves the wavelength scale from the arcs, without being told any of it.
- **One extraction model for every case.** Every kind of extraction is a special case of a single weighted linear model of the 2D image. Overlapping fibres and blended spectra are handled by fitting them jointly.

Related codes, to borrow from and interoperate with rather than compete with everywhere: PypeIt (slit/echelle reduction, Kelson-style sky subtraction), astropy specreduce, PyReduce (echelle), DESI specter / gpu_specter (spectroperfectionism).

## 2. Principles

1. **No configuration needed; everything can be overridden.** Every automatic decision can be replaced by one keyword argument or one line in an optional config file.
2. **Smart, and honest about it.** Each automatic decision is recorded with the evidence used and a confidence score. When confidence is low, Prismatic says so and stops (or flags the output) rather than quietly producing a wrong spectrum.
3. **Pixels first, headers as hints.** Frame types and setups are decided from the image content. Header keywords, when present and understood, raise or lower confidence but are never required.
4. **No resampling of raw pixels.** Sky and object are modelled on the native pixel grid. Rectified 2D images are only a display product.
5. **General by construction.** Instrument-specific knowledge lives in optional hint files (known line lamps, detector layout, typical dispersion). Not having one never blocks a reduction.
6. **Propagated errors and masks everywhere.** Every product carries an inverse variance and a bad-pixel mask.

## 3. Modes covered

| Mode | How it maps onto the core |
|---|---|
| Fibre (single, multi-object, bundles) | Narrow apertures: a trace plus a profile across it |
| Long slit | One wide aperture; object profile and sky fitted together along the slit |
| Multislit mask / slitlets | Many wide apertures, each with its own edges, tilt and wavelength solution |
| Echelle (incl. cross-dispersed) | Each order is an aperture; the wavelength solution is shared across orders |
| Image slicer IFU | Many short slits |
| Slitless / grism | Apertures from source positions; overlaps handled by the joint linear model |

## 4. Core model: the aperture map

The central object is an **Aperture**: the mapping between detector pixels and spectral coordinates for one slit, slitlet, fibre or order.

    (x, y)  <->  (lambda, u)

- `lambda` is wavelength (or, before the wavelength solution exists, the position `s` along the trace).
- `u` is the position across the aperture (for slits, the position along the slit; for fibres, the offset from the centre).

An aperture has:

- **Centreline**: a curve (x(s), y(s)), parameterized by distance along the trace, stored as a spline through vertices. A polynomial in x or in y is available as a special case. Nothing assumes the trace runs along x or is single-valued in x.
- **Edges**: for slits, the lower and upper edges u = ±w(s)/2. For fibres there are no hard edges; the profile sets the extent.
- **Tilt field**: the direction of constant wavelength at each point, which in general is not perpendicular to the centreline. It is measured from arc and sky lines.
- **Wavelength solution**: lambda(s), refined to lambda(s, u) through the tilt.
- **Profile** P(u; s) across the aperture: Gaussian with sigma(s), Gauss–Hermite, or an empirical spline. For extended objects in slits the object profile is fitted from the data.
- **Slit illumination**: relative throughput along u, from flats or twilight frames.

A **Trace** is the narrow case of an Aperture. The **ApertureSet** holds every aperture on a detector and answers questions such as which aperture(s) contribute to a pixel, footprints, and overlaps.

Key operations: `to_spectral(x, y) -> (lambda, u)`, `to_pixel(lambda, u) -> (x, y)`, `footprint()`, `overlap(other)`, serialization to and from FITS/ASDF.

## 5. Extraction: one linear model

The image is modelled as

    D(pixel) = sum over apertures a, samples k of  f[a,k] * A[a,k](pixel)  +  sky(pixel)  +  noise

- `A[a,k]` is the response of sample k of aperture a: its profile in u, spread in the dispersion direction over the pixels that sample touches (from the aperture map), weighted by the fraction of each pixel covered.
- `sky` is expanded in a smooth basis: b-splines in lambda with a low-order dependence in u (Kelson 2003), fitted on native pixels. The sky lines therefore come out sharp even when the slit is tilted.
- The solve is sparse weighted least squares, weighted by the inverse variance and the bad-pixel mask, in overlapping blocks along the dispersion direction so memory stays bounded.

The familiar methods are special cases:

| Method | Choice in the model |
|---|---|
| Boxcar | Flat profile inside a window, no overlaps |
| Horne / Marsh optimal | Fitted profile, one aperture at a time, iterative outlier rejection |
| Joint fibre extraction | All overlapping apertures solved together |
| Spectroperfectionism (Bolton & Schlegel 2010) | 2D PSF in A, then the decorrelating resolution matrix |

Default: profile-weighted extraction with joint fitting where apertures overlap. Spectroperfectionism is optional, for fibre instruments with a well-measured 2D PSF, because PSF errors turn into ringing.

Outputs per aperture: flux, inverse variance, mask, sky, wavelength, and the resolution (or the resolution matrix for spectroperfectionism). Also a 2D model image and residual image, which are the main diagnostic.

## 6. The automatic layer

Everything here produces inputs for the core and can be replaced by user input.

1. **Ingest.** Read every frame; record shape, binning, exposure time and whatever header keys are understood. Find overscan and prescan regions from the data (a flat, constant strip at the edge) and combine amplifiers.
2. **Detector basics.** Bias level, read noise and gain: from headers if present, otherwise from bias frames and the variance of flat pairs.
3. **Frame classification.** Features from each image: overall level relative to the bias, spatial structure, fraction of the detector lit, how peaked the signal is along the dispersion direction, cosmic-ray rate per second of exposure, and how alike frames are to each other. Each frame gets a type and a confidence. Approach, in stages:
   - **Stage 1: features plus rules.** Needs no training data, works from day one, and every decision can be explained in the decision log.
   - **Stage 2: a learned classifier on the same features** (e.g. gradient-boosted trees), behind the same interface. Training labels come almost for free from archive header keywords (IMAGETYP / OBSTYPE): noisy, but plentiful.
   - **Stage 3, only if needed: a small neural network on downsampled images**, for the cases features miss.
   - Frames are also judged **as a set**, not one at a time: arcs share line positions with each other, flats look like each other, plus exposure times and the order of the night. This context resolves most ambiguous cases.

   First guesses for the rules:

   | Frame | Signature |
   |---|---|
   | Bias | No structure, at the bias level, zero exposure time |
   | Dark | Like bias plus counts that scale with exposure time, hot pixels |
   | Flat | Bright, smooth light filling the apertures, little structure along dispersion |
   | Arc | Sparse narrow emission lines at the same positions in every aperture |
   | Science | Faint continuum plus sky lines, many cosmic rays, long exposure |
   | Standard | One bright continuum source, short exposure |
   | Twilight | Solar absorption spectrum filling the slit |

4. **Dispersion axis.** From the direction of the structure in the flat (the structure tensor of the image). Allowed to vary across the detector for echelle and slicer formats.
5. **Setup grouping.** Frames are grouped by instrument setup by comparing their flat trace patterns and arc line patterns, not by header keywords alone.
6. **Apertures from flats.** Find traces or slit edges in the combined flat (extending the existing `traceim` / `tracematch` code), fit centrelines, edges and profiles, and number them consistently across a setup. Decide fibre vs slit from the width and shape of the profile.
7. **Tilts.** From arc lines, refined with sky lines in the science frames.
8. **Wavelength solution with no prior.** A main goal of the project, and something that could stand as a tool of its own. Treated like "astrometry.net for arcs":
   - detect arc lines and their positions along each aperture;
   - build patterns from groups of lines (spacing ratios do not depend on the zero point or the scale of the dispersion);
   - match them against a hash of patterns from lamp line lists (Ne, Ar, Hg, Kr, Xe, Cu, ThAr, FeAr, ...), which also identifies the lamp;
   - confirm by fitting a full solution and counting matched lines; refine with sky lines; share the solution across apertures and orders.
   Hint files with a rough dispersion or wavelength range make this faster but are not required. This is the hardest piece and the highest risk.
9. **Flat fielding and illumination.** Pixel flat, aperture profile and slit illumination from the flats and twilight frames.
10. **Flux calibration** (later): find standards, identify the star (coordinates or spectral matching), derive the sensitivity function.

Every step writes an entry to a **decision log**: what was decided, from what evidence, with what confidence. The log is saved with the products and can be edited and fed back in as overrides.

## 7. Entry points

    import prismatic
    result = prismatic.reduce("path/to/raw/")         # everything automatic
    result.summary()                                   # what it found and decided, with confidence
    result = prismatic.reduce("path/", overrides={"frame123.fits": "arc"})

The same steps can be called on their own: `classify(frames)`, `find_apertures(flat)`, `solve_wavelength(arc, apertures)`, `extract(image, apertures, ...)`. A command-line tool `prismatic reduce path/` wraps `reduce`.

## 8. Package layout (proposed)

    prismatic/
      io/          reading frames, headers, writing products
      detector/    overscan, bias, gain, read noise, bad pixels
      classify/    frame features, classification, setup grouping
      aperture/    Aperture, Trace, ApertureSet, profiles, tilts
      tracing/     finding traces and slit edges in flats
      wavecal/     line detection, pattern matching, wavelength solutions, line lists
      extract/     linear model, sky basis, solvers, spectroperfectionism
      calib/       flat fielding, illumination, flux calibration
      pipeline/    reduce() driver, decision log, overrides
      hints/       optional instrument hint files
      utils/       Gaussian estimators (current gauss.py), robust statistics, plotting

## 9. Testing

- **Synthetic images** with known answers: curved, steep, tilted and overlapping traces; slits with tilted sky lines; echelle formats. Checks that flux and inverse variance come back correctly (residuals normalized by the errors have unit scatter).
- **A collection of real raw data** from many instruments, with the frame types and good reductions known. This is the real specification for "works out of the box". The archive-reduction project (reducing archive data that comes without reduced spectra) is both a user of Prismatic and the main source of this test data.
- Tests run in CI on the synthetic set and a small real subset.

## 10. Existing code: keep or replace

| Code | Plan |
|---|---|
| `gauss.py` (fast Gaussian estimators) | Keep, move to `utils` |
| `trace.py`: `traceim`, `tracematch`, `tracegauss` | Keep as the starting point for `tracing`; have them output Aperture objects |
| `trace.py`: `hornetrace`, `marshtrace` | Keep the profile-fitting ideas for the profile models |
| `trace.py`: `Trace`, `Traces` classes (incl. the uncommitted vertex/poly refactor) | Replace with `Aperture` / `Trace` / `ApertureSet`; reuse the footprint, mask and overlap logic |
| `extract.py`: boxcar, Horne, PSF, column solve for many fibres | Replace with the linear model; use them as reference results in tests |
| `specperfect.py` (2D Gaussian PSF, Bolton & Schlegel solve) | Keep the method; make it sparse and blocked inside `extract` |
| `identify.py` | Starting point for `wavecal` |
| `psf.py` | Empty stub; drop |

Milestone 1 (branch `milestone1-clean-base`, 2026-12-28) fixed what blocked importing and running: the missing `utils` module (added, with `weightedregression`), the hard `doppler` and `prometheus` imports, leftover `pdb.set_trace()` stops, the broken duplicate `extract()`, mixed tabs, and modern packaging (`pyproject.toml`, tests, CI). It also fixed three real bugs found by the synthetic tests: `tracegauss` stored profiles at the wrong index (every trace after the first lost its profiles), `gpars1` compared arrays of different length in its log-fit branch, and `quadratic_bisector` returned `None` (numba no longer accepts that). `trace()` is now a short driver (`traceim` → `tracematch` → `tracegauss`); the old version is kept as `_trace_legacy`.

Known issues left for later milestones: traced widths come out ~3% high, so PSF extraction is ~2% high; `kind='optimal'` returns exactly the boxcar answer; the legacy multi-fibre `extract()` returns only the last column; `marshtrace`, `identify` and vertex traces raise `NotImplementedError`; on a fresh install `dlnpyutils` needs `pandas` and `dill`, which it does not declare (listed in Prismatic's dependencies for now).

Milestone 2 (same branch, 2026-12-29) added the `prismatic.aperture` subpackage, the first piece of the new layout:

- `Centerline`: a cubic B-spline (x(s), y(s)) in arc length s, built from points (interpolating, or a least-squares fit with `nknots` for noisy traced centres), from any parametric function, from `y = p(x)` or `x = p(y)`, or as a straight line. The arc-length reparameterization is checked to 1e-5 px. `project(x, y)` gives (s, u) for any curve, including ones that are multi-valued in x and y; points beyond an end get s < 0 or s > length.
- `Aperture`: the coordinate map (x, y) <-> (s, u) <-> (wavelength, u) with a tilt theta(s) of the lines of constant wavelength, optional slit edges, wavelength solution lambda(s), and slit illumination. `footprint`, `mask`, `overlap`, `jacobian`, and `render` (forward model of a spectrum flux(s); conserves flux to ~1e-5 for traces, ~1e-3 for hard-edged slits).
- Profiles: `GaussianProfile` (sigma(s), centre offset), `BoxcarProfile` (between edges), `EmpiricalProfile` (tabulated in u at nodes in s). All normalized, with exact `integrate(u0, u1, s)`.
- `Trace`: the narrow case (Gaussian profile, no edges). `Trace.from_tracefinder` and the legacy `trace.Trace.to_aperture()` / `Traces.to_apertureset()` convert the old tracer's output.
- `ApertureSet`: footprints, a label image (-1 none, -2 overlap), `apertures_at(x, y)`, overlapping pairs, sorting, and reading/writing JSON or FITS. For now the FITS file is a binary table with summary columns plus each aperture's definition as JSON text; this leaves the FITS-versus-ASDF question in section 12 open.
- `SmoothFunction`: constant, Chebyshev or B-spline functions of s, used for every quantity that varies along the trace.

Not yet in the aperture model: tilt that varies with u (curved arc lines), a 2D PSF, and fitting profiles to data (milestones 3 and 4).

Milestone 3 (same branch, 2026-12-29) added the linear extraction in `prismatic.extract` (the 2024 functions moved to `prismatic.extract.legacy` and are still re-exported):

- `extract(image, apertures, method=...)` with `'boxcar'`, `'optimal'` (one aperture at a time, Horne-like) and `'joint'` (default: apertures that share pixels are solved together). It returns an `Extraction` with a `Spectrum` per aperture (flux, ivar, mask bits, coverage, sky, wavelength, sample widths), the model and residual images, the rejected pixels, and FITS output.
- Design matrix (`extract/design.py`): flux samples are boxes in s spread by the profile and mapped through the aperture, integrated over each pixel with sub-pixels. The share of each sub-pixel in each box is computed exactly (its projection on s is a trapezoid), and the profile is averaged over the sub-pixel's extent in u. Rendered images with 5x5 sub-pixels are less accurate than this model, so tests render with 11-21.
- Sky: a cubic B-spline in s times Legendre polynomials in u (Kelson 2003), weighted by the fraction of each pixel inside the sky region. On a tilted slit with sharp sky lines the object comes back unbiased with unit-scatter errors; ignoring the tilt gives errors of several sigma.
- Solver (`extract/solve.py`): weighted least squares in tiles along the apertures and across groups of apertures. Each tile fits a margin along s and two layers of overlapping neighbours, and only pixels whose whole model is inside the tile are used. Tiled and untiled results agree to 1e-5 sigma. Dense Cholesky in each tile gives exact variances. Iterative 5-sigma outlier rejection.
- Boxcar is an area-weighted pixel sum (not a least-squares fit with a flat profile, which is biased by a few per cent by partial pixels at the window edges). With `sky=True` the sky is fitted outside the window and subtracted first.

What the tests showed:

- **Samples must be in step with the pixels.** Boxes of 1 px whose edges fall on pixel centres make the fit nearly singular (errors ~20x too large, neighbour correlation -0.98). The default sampling is therefore *native*: an edge wherever the centreline crosses a pixel boundary of its dominant axis (one sample per column for a trace along x). `ds` can still be set.
- With native sampling the reported errors are right (flux minus truth over error has scatter 0.97-1.03 and no bias) for aligned, half-pixel-offset, sloped, steep and curved traces, overlapping fibres, cosmic rays, dead columns and tilted slits.
- On sloped traces the optimal errors are ~25% larger than on aligned ones and neighbouring samples are anti-correlated (about -0.2): the model separates light that each pixel mixes between samples. Boxcar errors there are smaller but positively correlated. Decorrelating the spectra (the resolution matrix of Bolton & Schlegel 2010) is the planned remedy.
- One-at-a-time optimal extraction of overlapping fibres is biased by the neighbours' light (and outlier rejection then removes good pixels); joint extraction is not.

Not yet: profile fitting from the data (traced widths are still used as given), the decorrelated / resolution-matrix output, a global scattered-light background, and speed work for large detectors (the tile loop is Python).

Milestone 4 (same branch, 2026-12-29) added `prismatic.tracing.find_apertures(flat)`, which finds apertures with no instrument information (synthetic data only so far):

- **Dispersion direction**: the image is averaged along each axis; the profile across the dispersion has sharp features (fibre peaks, slit edges) and the one along it does not. The ratio is kept as a confidence (about 12 for the fibre test flat, 1.5 for slits).
- **Fibre or slit**: from the median width of the bright regions in a central cross-section (wider than 10 px means slits).
- **Fibres**: peaks in binned columns (sub-pixel log-parabola centres), linked from bin to bin by predicted position, then a smoothing centreline. `refine_traces` re-measures centre and width in 25 px stretches with a pixel-integrated Gaussian (intrinsic width, not the pixel-smoothed one), narrowing the window when a neighbour is close. `trim_ends` cuts each trace where the light along it falls to half of the level just inside.
- **Slits**: rising and falling edges of the cross-section (local noise threshold, since Poisson noise on a bright slit top otherwise gives false edges), linked the same way, paired into slits with no other rising edge between; edges become lower(s), upper(s) relative to the mid-line centreline.
- Results in `ApertureSet.meta`: axis, axis confidence, kind, median width (the start of the decision log).

On synthetic flats: 12 curved fibres of varying width and throughput, all found in both orientations, centres median 0.004 px (95th percentile below 0.06 px), widths within 1.5%. Short fibres end within 1 px, and a dead fibre is correctly not found. Strongly curved echelle-like orders with growing spacing are found too. Six slitlets of different lengths and spectral coverage, in both orientations, have edges within 0.15 px and ends within 1.5 px. A single 220 px long slit is found. End to end, traces found on a flat then used to extract a science frame give unit-scatter, unbiased errors (std 1.00, mean 0.00).

Not yet: real data; fibres blended enough that the single-trace refinement window is too narrow; slit illumination along u; finding objects inside slits (an object profile for slit extraction); tilts (milestone 5).

Milestone 5 (same branch, 2026-12-29) added `prismatic.wavecal` (synthetic data only so far):

- **`find_lines`**: continuum removal, candidates above a noise threshold (noise from first differences of line-free pixels), a pixel-integrated Gaussian fit per line with covariance errors, removal of features much narrower or wider than the lines, and a blend flag. Centroid pulls have unit scatter.
- **`solve_blind`** ("astrometry.net for arcs"):
  - 4-line codes (t2, t3), invariant to any linear map, are built for neighbouring lines in the line list (a KD-tree) and in the detected list. A reversed dispersion matches the code (1−t3, 1−t2).
  - Each matching code gives a local linear hypothesis. Hypotheses are ranked by the binomial chance of their matches in a window, given the local density of reference lines, so a large dispersion does not win just by being lenient.
  - The best distinct hypotheses are grown outwards in small steps, with the degree rising as lines are added. Outside the fitted range the match tolerance grows by the extrapolation uncertainty (the difference from a fit one degree lower).
  - A step is refused if it disturbs the fit of the lines already matched; this is how wrong matches across gaps in the line list showed up.
  - Dispersions must keep their sign and vary by less than 3×. The final passes shrink the tolerance towards the residual scatter.
  - The winner has the lowest chance probability. `p_false` multiplies that by the number of hypotheses tested, and `reliable` means `p_false < 1e-3`.
  - Optional priors (wavelength range, dispersion range) only remove hypotheses.
- **`measure_tilt`**: boxcar strips across a slit (exact pixel areas), lines in the central strip followed strip by strip, s(u) = s0 + m u per line, a robust smooth m(s), and conversion to the aperture's tilt angle (an existing tilt is updated, so it can iterate).

On synthetic arcs: 600-line random lamp, 2048 px, cubic dispersions of 0.3–1.5 Å/px, 20% of list lines missing from the lamp, 10 unlisted lamp lines, Poisson noise.
- Blind solutions: 12/12 correct, in either direction, with rms ~0.02–0.03 px and errors below 0.1 px over the line range, in about 1–2 s each. With 40% of the list missing, still 12/12.
- With 30 unlisted lamp lines, 11/12 are correct (after the milestone 6 changes; 9/12 before), and 1 is wrong while marked reliable.
- At high resolution (0.05–0.12 Å/px, only 8–20 lines detected), 6/12 are correct and the other 6 are marked unreliable; none is wrong and reliable.
- Tilt: a 0.04–0.12 rad tilt varying along a curved slit is recovered to 1e-3 rad, which is 0.02 px across the slit.

Not yet:
- real lamp line lists and real arcs;
- use of line strengths in matching (the next big gain, especially against unlisted lines);
- several lamps or orders solved together, and a 2D (echelle/multi-fibre) solution that shares information between apertures;
- curved iso-wavelength lines (only a linear s(u) per line).

Milestone 6 (same branch, 2026-12-29) added the automatic layer: `prismatic.reduce(directory)`. Tested on synthetic nights only so far; `prismatic.simulate.simulate_night` writes fibre or slit-mask nights with overscan, bias, gain, read noise, dark current, hot pixels and cosmic rays, and optional or deliberately wrong headers.
- **io**: `read_frames` reads every 2D image in a directory. Common header keys are recorded as hints only (exposure time, type words, date).
- **detector**:
  - Overscan is found from the pixels. It is a strip at the bias level next to lit area in the brightest frame. Unlit detector looks the same in a flat but collects cosmic rays in other frames, so a strip counts as overscan only if its clean run of columns would be unlikely (below 1e-3) for detector pixels. Strips that can't be judged are kept as data, because cropping real pixels is worse than keeping a few unlit ones.
  - Read noise comes from bias pairs (clipped std, since the MAD is biased for integer data).
  - Gain comes from flat pairs, by binning pixels by level (photon transfer), so structured fibre and slit flats work.
  - Cosmic rays are flagged in single frames: a pixel dark in at least two of four directions, which spares lines, traces, slit edges and their corners.
- **classify** (stage 1: features plus rules):
  - Features: lit fraction, cosmic-ray density, lineness along the dispersion, continuum floor, brightness, and dominance of one aperture.
  - Frames are judged as a set. The dispersion axis comes from a vote of frames that are smooth along one axis (arcs don't vote). The bias/dark split uses the largest gap in cosmic-ray density when there are no exposure times. Arcs must agree with each other.
  - Science frames whose faint object is swamped by sky lines can pass the arc rule. Arc candidates are therefore grouped by shared lines, and a group with many more cosmic rays than the cleanest group is science (found 2026-12-29 on one of eight synthetic nights; afterwards 128/128 frames correct).
  - Headers are a cross-check: they win only when the pixels are unclear, and every disagreement is logged.
  - `group_setups` groups frames by shape, then by flat cross-profiles.
- **pipeline**:
  - `DecisionLog` records each decision with its evidence, confidence and source (auto, header, override, default), and is saved as JSON.
  - `reduce` runs overscan → classification → master bias, read noise, dark rate, gain → setups → combined flat → `find_apertures` → combined arc → slit tilts → arc spectra → wavelengths → science extraction.
  - The joint extraction is used for fibres. For slits, an object is found in each slit (median profile in u) and extracted optimally with the sky fitted.
  - Products are written to disk: decision log, frame table, apertures, spectra. All positions are relative to the data section (`detector['origin']`).
- **wavecal additions**:
  - `refine_solution` starts from a guess. `transfer_solution` solves an aperture by cross-correlating its arc with a solved one; the look-elsewhere factor is then the number of lags, so short slits with ~13 lines become reliable.
  - The polynomial degree is chosen by a robust BIC on common lines.
  - Lines blended in the reference list, and lines cut by the spectrum ends, are left out of the fits.
  - A leave-one-out check catches a single bad match.
  - The false-alarm odds don't count the 4 seed lines, and count only the hypotheses that survive priors.

Results on synthetic nights:
- Fibre night (8 fibres) and slit-mask night (8 tilted slitlets), both 1024 px wide: all 16 frames correctly typed with no headers at all, gain within 0.5% (fibre) and 2% (slit), read noise within 1%.
- 8/8 wavelength solutions reliable, with errors ≤ 0.04 px.
- Slit object fluxes within 2% of the input.
- About 50 s (fibre) and 120 s (slit) on the Mac.
- A wrong IMAGETYP is caught and logged; overrides win.

Also added on the same night:
- `prismatic.calib`: fibre throughputs from the flat (each fibre against the median of all fibres at the same wavelength) and sky subtraction. Sky fibres are found as the faintest group after correction, or can be given as an override. The sky model is a B-spline in wavelength fitted to all sky-fibre samples together; the fibres' different sub-pixel phases make it finer than one fibre's sampling (Kelson 2003). Throughputs are exact to 0.1%, sky-fibre residuals are below 1%, and object fluxes after correction agree across fibres to 1–3%.
- Two noise fixes found this way. First, the dark is now a smooth model plus significant hot pixels: subtracting the raw dark scaled ×3 added noise the error model didn't know about, which caused about 2,400 false rejections per frame. Second, the science frames get a second extraction pass with errors from the model, because errors from the data weight low pixels up and bias faint fluxes low.
- A `prismatic` command: `reduce`, `classify`, `simulate`.

Not yet:
- real data;
- pixel flats and slit illumination (fibre throughputs only);
- several objects per slit;
- the learned classifier (stage 2);
- twilight flats as a separate type;
- multiple amplifiers.

## 11. Milestones

1. **Clean base**: package imports, modern packaging, test suite running, current behaviour kept on a branch for reference.
2. **Aperture core**: Aperture/Trace/ApertureSet with the coordinate map, profiles, footprints, serialization; synthetic tests.
3. **Linear extraction**: sparse solver, sky basis, boxcar/optimal/joint as special cases; synthetic tests including overlaps and tilted slits.
4. **Apertures from flats**: tracing produces ApertureSets for fibre and slit data; first real data.
5. **Wavelength solution**: line detection, blind pattern matching, tilts.
6. **Automatic layer**: classification, setup grouping, decision log, `reduce()`.
7. **Real-data collection**: a growing set of instruments run end to end, tied to the archive project.
8. **Later**: flux calibration, spectroperfectionism, slitless, IFU cubes.

## 12. Open questions

- File format for products: multi-extension FITS (most familiar) vs ASDF (natural for aperture maps and splines). Possibly FITS for spectra, ASDF for calibrations.
- How far to share models across apertures (e.g. one 2D wavelength model across all orders or fibres, vs per-aperture fits followed by smoothing).
- Whether to read and write PypeIt calibrations (slit edges, wavelength solutions) for interoperability.
- Which real instruments form the first test collection.
- GPU support for the extraction solve (worth it for large fibre instruments) — not before the CPU version is solid.
