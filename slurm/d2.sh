#!/bin/bash
# One D2 actor on one GPU (docs/project/plan.md, section 3.1). Resumable: rerunning the same command continues from
# runs/d2/<name>/checkpoint.pt.
#   sbatch slurm/d2.sh chained false chained
#   sbatch slurm/d2.sh chained true  chained_sup
#   sbatch slurm/d2.sh flat    false flat
# Further arguments are key=value overrides of the config. CONFIG and RUNS pick the config and the runs folder, e.g.
#   CONFIG=configs/d2b_cluster.yaml RUNS=runs/d2b sbatch slurm/d2.sh chained false chained
#SBATCH --job-name=a3d-d2
#SBATCH --partition=medium_gpunew
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64000
#SBATCH --time=03:00:00
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err

set -euo pipefail
ACTOR=$1
SUPERVISED=$2
NAME=$3
shift 3
source /software/miniconda3/etc/profile.d/conda.sh
conda activate dreamer
export PYTHONUNBUFFERED=1
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
CONFIG=${CONFIG:-configs/d2_cluster.yaml}
RUNS=${RUNS:-runs/d2}
if [ -f "$RUNS/$NAME/final_eval.json" ]; then         # a finished run is never resumed: its logs are results
  echo "$RUNS/$NAME is finished; refusing to resume it" >&2
  exit 1
fi
python -m arc3_dreamer.train --config "$CONFIG" \
  --set actor="$ACTOR" supervised_start="$SUPERVISED" out="$RUNS/$NAME" "$@"
