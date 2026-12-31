# Real-data benchmarks

The unit tests in `tests/` use simulated nights. These benchmarks reduce
real nights from different instruments and check the results against what
each night must give: frame types, one main setup with the right number of
apertures, reliable wavelengths in the right range, stars found, and a time
budget. Run them before merging any change to the automatic pipeline.

| Night | Instrument | Mode | What it tests |
|---|---|---|---|
| `m2fs_feb14` | Magellan M2FS LoRes | 108 fibers | two-lamp wavelengths (NeHgArXe + ThAr), sky fibers, stacking, Doppler |
| `fire_sub` | Magellan FIRE | near-IR echelle (one slit, ~21 orders) | flats that look like stars, setup grouping, tilts, ThAr in the near-IR (26 frames, quick) |
| `fire_ut131223` | Magellan FIRE | as above | a whole night: 100 frames, twilights, telluric stars, 3 RV standards |

Files:

- `nights.json`: the expectations; keys are described in `check.py`.
- `run_night.py`: reduce one night (writes `<night>/bench_out/` under the data root).
- `check.py`: compare the `summary.json` of each night with its expectations; exits 1 on any failure.
- `tempest.sbatch`: run the nights as a Slurm array on Tempest.

The data are not in the repository. On Tempest they are under
`/home/group/davidnidever/prismatic/data`:

```bash
cd benchmarks
sbatch --array=0-2 tempest.sbatch
python check.py nights.json --root /home/group/davidnidever/prismatic/data
```

When a change makes a night better, tighten its expectations in
`nights.json`, so the improvement can't be lost later.
