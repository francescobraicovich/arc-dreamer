#!/bin/bash
# Before any D2 training, on one GPU: the test suite against the cluster's copies of arc3 and I-have-a-dreamer (the
# tests load the seed-0 supervised compositional run), the speed table, the D2 evaluation set (written once, before
# training), the random policy on it, and a 100-update pilot of the chained actor (crashes, memory, time per update).
#   cd arc_study_v2/arc3-dreamer && mkdir -p out err && sbatch slurm/check.sh
#SBATCH --job-name=a3d-check
#SBATCH --partition=medium_gpunew
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64000
#SBATCH --time=02:00:00
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err

set -euo pipefail
source /software/miniconda3/etc/profile.d/conda.sh
conda activate dreamer
export PYTHONUNBUFFERED=1
cd "$SLURM_SUBMIT_DIR"
BASE=$(cd .. && pwd)
RUN=$BASE/I-have-a-dreamer/runs/v2/supervised_compositional_seed0
export ARC3_DREAMER_TEST_RUN=$RUN
export ARC3_DREAMER_TEST_DATA=$BASE/I-have-a-dreamer/data/v2_slice.pt
nvidia-smi --query-gpu=name,memory.total --format=csv

echo "== tests"; python -m pytest -q tests/
echo "== speed"; python scripts/bench.py --run "$RUN" --data "$BASE/I-have-a-dreamer/data/v2_slice.pt" --device cuda --workers 14
if [ ! -f results/d2_eval_set.pt ]; then
  echo "== evaluation set"
  python scripts/make_eval_set.py --sources "$BASE/I-have-a-dreamer/data/v2_full.pt" "$BASE/I-have-a-dreamer/data/v2_eval.pt" \
    --out results/d2_eval_set.pt
fi
echo "== random policy"
python scripts/evaluate_random.py --eval-set results/d2_eval_set.pt --model-run "$RUN" --out results/d2_random.json \
  --workers 14 --device cuda
echo "== pilot"
rm -rf runs/d2_pilot
python -m arc3_dreamer.train --config configs/d2_cluster.yaml --set out=runs/d2_pilot updates=100 evaluations=1 log_every=5
nvidia-smi --query-gpu=memory.used --format=csv || true
