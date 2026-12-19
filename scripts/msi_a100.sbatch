#!/bin/bash -l
#SBATCH --job-name=qwen3-msi
#SBATCH --partition=msigpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=msi-%j.log

# Submit the pilot first. Submit the benchmark after checking the frozen targets.
# sbatch scripts/msi_a100.sbatch pilot
# sbatch scripts/msi_a100.sbatch benchmark
set -eo pipefail
case "$1" in
    pilot|benchmark) ;;
    *) echo "Choose pilot or benchmark."; exit 1 ;;
esac
cd "${SLURM_SUBMIT_DIR:?Submit from the project root.}"
test -f scripts/run_msi.py && test -f handoff/pilot_requests.csv || exit 1
if [ "$1" = benchmark ]; then
    test -s results/msi/targets.json || { echo "Missing pilot targets."; exit 1; }
fi

if ! command -v apptainer >/dev/null && ! command -v singularity >/dev/null; then
    module load apptainer || module load singularity
fi
runtime=$(command -v apptainer || command -v singularity)
mkdir -p results/msi_env
image="$PWD/results/msi_env/python312-bookworm.sif"
options=(--cleanenv --bind "$PWD:/project" --pwd /project --env HF_HOME=/project/results/msi_env/hf)
if [ ! -s "$image" ]; then
    "$runtime" pull "$image" docker://python:3.12-bookworm
fi

# Keep the environment and model cache under the ignored results directory.
if [ ! -f results/msi_env/ready ]; then
    "$runtime" exec "${options[@]}" "$image" bash -e <<'SETUP'
python3 -m venv results/msi_env/venv
source results/msi_env/venv/bin/activate
python -m pip install --no-cache-dir uv
uv pip install --only-binary vllm vllm==0.18.1 pandas==2.2.3 httpx==0.28.1 matplotlib
python -c 'import config, huggingface_hub as hub; hub.snapshot_download(config.MODEL_NAME, max_workers=4)'
touch results/msi_env/ready
SETUP
fi
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    options+=(--env "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES")
fi
exec "$runtime" exec --nv "${options[@]}" --env "SLURM_JOB_ID=${SLURM_JOB_ID:?}" \
    --env HF_HUB_OFFLINE=1 --env OMP_NUM_THREADS=4 --env NO_PROXY=127.0.0.1 \
    --env MPLBACKEND=Agg "$image" bash -ec '
    source results/msi_env/venv/bin/activate
    python -u scripts/run_msi.py "$1"
    if [ "$1" = benchmark ]; then
        python -u scripts/score_msi.py
    fi
' bash "$1"
