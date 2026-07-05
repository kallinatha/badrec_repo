#!/bin/bash
#SBATCH --gres=gpu:2
#SBATCH --job-name=badrec_run6
#SBATCH --output=badrec_run6_%j.out
# BadRec full experiment campaign on 2x NVIDIA L40 (HPE ProLiant DL380, SIT Tumakuru)
# Submit from HOME (only dir shared between master and GPU node).

set -e
source ~/torch-env/bin/activate

echo "Node: $(hostname)  GPUs: $CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=name,memory.total --format=csv

# Full pipeline (each suite writes results/<suite>/*.csv and results/preds/*.json)
python3 badrec_experiments.py --suite run3     --seeds 5 --out results/run3
python3 badrec_experiments.py --suite run4     --seeds 5 --out results/run4
python3 badrec_experiments.py --suite run5     --seeds 5 --out results/run5
python3 badrec_experiments.py --suite run6     --seeds 5 --out results/run6
python3 badrec_experiments.py --suite ablations --seeds 5 --out results/ablations

# Significance tests + summary tables
python3 analyze_results.py --results results/run6 --preds results/preds

echo "DONE"
