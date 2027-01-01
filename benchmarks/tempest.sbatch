#!/bin/bash
# Reduce and check the real-data benchmark nights on Tempest (MSU), one
# Slurm array task per night.  Submit from the benchmarks/ directory of the
# code copy to test:
#
#   sbatch --array=0-2 tempest.sbatch            # all nights in nights.json
#   NIGHTS="fire_sub" sbatch --array=0 tempest.sbatch
#
# Each task writes the night's products to <night>/bench_out under the data
# root and runs check.py on it; the log is bench.<job>_<task>.log.  Collect
# all results afterwards with
#
#   python check.py nights.json --root $ROOT
#
#SBATCH -J prism-bench
#SBATCH -A group-davidnidever
#SBATCH -p unsafe
#SBATCH --requeue
#SBATCH -c 8
# one process per physical core: by default -c 8 gives 4 cores and their
# SMT siblings, which halves the speed of each worker
#SBATCH --threads-per-core=1
#SBATCH --mem=48G
#SBATCH -t 03:00:00
#SBATCH -o /home/group/davidnidever/prismatic/bench.%A_%a.log
ROOT=/home/group/davidnidever/prismatic/data
ENV=/home/group/davidnidever/prismatic/env
HERE=${SLURM_SUBMIT_DIR:-$(pwd)}
# use the code next to this script, not the installed copy (no python -I:
# it would ignore PYTHONPATH)
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
export PYTHONPATH=$HERE/../python:$HOME/projects/dlnpyutils
cd "$HERE"
if [ -z "$NIGHTS" ]; then
    NIGHTS=$($ENV/bin/python -c "import json; print(' '.join(k for k in json.load(open('nights.json')) if not k.startswith('_')))")
fi
read -r -a LIST <<< "$NIGHTS"
NIGHT=${LIST[${SLURM_ARRAY_TASK_ID:-0}]}
echo "night $NIGHT, code $(cd .. && git rev-parse --short HEAD 2>/dev/null || echo unknown)"
$ENV/bin/python run_night.py nights.json "$NIGHT" --root $ROOT -j ${SLURM_CPUS_PER_TASK:-1}
$ENV/bin/python check.py nights.json "$NIGHT" --root $ROOT
