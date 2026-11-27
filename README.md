# BadRec: Temporal-Attention Spatiotemporal Network for Fine-Grained Badminton Stroke Recognition

This repository accompanies the manuscript *"A temporal-attention spatiotemporal
network for fine-grained badminton stroke recognition, with a parameter-efficient
distilled variant"* (Kallinatha H. D. and Purushottama Lingadevaru), published in
the *International Journal of Computers and Applications* (Taylor & Francis).

It contains the full experiment engine, the SLURM job scripts, every result CSV,
the **stored per-clip predictions** used for all significance tests, and scripts
to regenerate every figure in the paper.

---

## 1. Headline results (all reproducible from `results/`)

| Model | Accuracy | Macro-F1 | Notes |
|---|---|---|---|
| CNN (mean pool) | 63.8% | 0.614 | appearance only |
| ResNet-18 + GRU + temporal shift | 71.8% | 0.703 | lightweight Stage-one |
| MViT-v2-S (param-matched transformer) | 83.7% ± 1.2 | 0.831 | Kinetics-400 pretrained |
| r3d_18 (3D conv, hi-fi) | 88.7% ± 4.9 | 0.879 | 224px / 32f |
| r2plus1d_18 (3D conv, hi-fi) | 89.6% ± 1.4 | 0.892 | 224px / 32f |
| **r3d_18 + temporal attention (proposed)** | **91.9% ± 2.8** | **0.914** | McNemar p = 9e-4 vs global pool |
| r3d_18 (5-fold CV) | 89.2% ± 2.2 | 0.884 | robustness anchor |
| GRU student (distilled) | 73.4% ± 2.5 | 0.724 | 1/3 params, p = 0.14 |

The headline comparison (temporal attention vs global average pooling) is a
paired McNemar test on stored predictions: b = 44 corrected, c = 17 worsened,
chi^2 = 11.1, **p = 0.00087**.

---


> **Note on failed runs.** One high-resolution distillation attempt (`R6E`)
> did not converge and is **not** part of the paper. For full transparency it
> is kept, with an explanation, in `results/failed_runs/`. The distillation
> result reported in the paper is `R5D` (71.0% -> 73.4%, p = 0.14).

## 2. Hardware used

All high-resolution (224px / 32-frame 3D) experiments were run on the SIT
Tumakuru GPU server:

- **Server:** HPE ProLiant DL380 (P/N P52534-B21)
- **CPU:** 2 x Intel Xeon Gold 6542Y @ 2.9 GHz
- **RAM:** 512 GB (8 x 64 GB)
- **GPU:** 2 x NVIDIA L40 48 GB (passive)
- **OS:** Linux; **Scheduler:** SLURM (2-GPU job allocation)

Low-resolution ablations (112px / 16f recurrent-family studies) also run on a
single GPU or on Google Colab (see `BadRec_GRU_Colab.ipynb`).

---

## 3. Environment setup

```bash
bash setup_env.sh                 # creates a venv and installs requirements
# or manually:
python3 -m venv torch-env
source torch-env/bin/activate
pip install -r requirements.txt   # torch, torchvision, numpy, scipy, scikit-learn, pandas, matplotlib
```

---

## 4. Data preparation

The primary dataset is the public **Badminton Stroke Video Dataset** (Kaggle,
CC-BY-SA): 836 single-stroke clips across six classes
(BD 111, BNS 168, FC 119, FD 159, FL 174, FNS 105).

```bash
bash prepare_data.sh              # downloads & extracts datasets into data/
# Expected layout:
#   data/original/<class>/<clip>.mp4         (primary, 836 clips)
#   data/videobadminton/VideoBadminton_Dataset/...   (18-class, cross-dataset)
#   data/second/...                          (4-class, github.com/rishabh8904/badminton)
```

VideoBadminton (Zhi et al., 2024) must be obtained from its own release; Cross-dataset experiments are optional.

---

## 5. Running the experiments (SLURM)

The full campaign is driven by `run_all.slurm`. To submit on the SIT cluster:

```bash
# 1. SSH to the master node
ssh <username>@<cluster-node>
# 2. Place job script in your HOME (the only dir shared master<->GPU node)
# 3. Submit
sbatch run_all.slurm
# 4. Monitor
squeue -u <username>
tail -f badrec_run.out
```

`run_all.slurm` header (do not change `--gres=gpu:2`; the SIT setup caps at 2):

```bash
#!/bin/bash
#SBATCH --gres=gpu:2
#SBATCH --job-name=badrec_run6
#SBATCH --output=badrec_run6_%j.out
source ~/torch-env/bin/activate
python3 badrec_experiments.py --suite run6 --seeds 5 --out results/run6
```

### Individual experiment groups (`badrec_experiments.py --suite <name>`)

| Suite | What it runs | Key output |
|---|---|---|
| `run3` | 3D backbone family (r3d_18, mc3_18, r2plus1d_18), low-res | `R3A_kinetics3d.csv` |
| `run4` | hi-fi 3D (224/32), multitask, two-stream | `R4A_r3d_hifi.csv` |
| `run5` | distillation, TTA, MViT transformer, cross-dataset, balanced loss | `R5*.csv`, `E4_*.csv` |
| `run6` | **temporal attention**, r2plus1d hi-fi, 5-fold CV, per-class | `R6C_*.csv`, `R6D_*.csv` |
| `ablations` | shift-fraction sweep, augmentation sweep, compute cost | `E5_*.csv`, `E7_*.csv` |

Every run writes per-clip predictions to `results/preds/*.json`
(`{"acc":..,"macro_f1":..,"preds":[...],"ytrue":[...]}`), which is what makes
the significance tests exact and reproducible.

---

## 6. Reproducing the analysis and figures

```bash
# significance tests (reads results/preds/)
python3 analyze_results.py --results results/run6 --preds results/preds

# regenerate all paper figures into figures/
python3 make_figs.py      # Fig 1: architecture diagram
python3 make_figs2.py     # Fig 2 family progression; Fig 3 attention vs pool + McNemar
python3 make_figs3.py     # Fig 4 confusion; Fig 5 per-class + distillation; Fig 6 shift-fraction
```

To re-verify the headline McNemar from stored predictions:

```bash
python3 - <<'PY'
import json, glob, numpy as np, math
ta=[(np.array(json.load(open(f))['ytrue']),np.array(json.load(open(f))['preds'])) for f in sorted(glob.glob('results/preds/R6C_r3d_tempattn_s*.json'))]
ap=[(np.array(json.load(open(f))['ytrue']),np.array(json.load(open(f))['preds'])) for f in sorted(glob.glob('results/preds/R6C_r3d_avgpool_s*.json'))]
b=c=0
for (yt,pa),(_,pb) in zip(ta,ap):
    b+=int(((pa==yt)&(pb!=yt)).sum()); c+=int(((pa!=yt)&(pb==yt)).sum())
chi2=(abs(b-c)-1)**2/(b+c); p=math.erfc(math.sqrt(chi2/2))
print(f"tempattn acc={np.mean([(p_==y).mean() for y,p_ in ta]):.4f}  b={b} c={c} chi2={chi2:.2f} p={p:.5f}")
PY
```

---

## 7. Repository layout

```
badrec_experiments.py     # full experiment engine (all suites)
analyze_results.py        # significance tests + summary tables
run_all.slurm             # SLURM job script (2x L40)
setup_env.sh              # environment bootstrap
prepare_data.sh           # dataset download/extract
requirements.txt
BadRec_GRU_Colab.ipynb    # low-res ablations on Colab
make_figs*.py             # figure regeneration
results/run6/*.csv        # all result tables (42 files)
results/preds/*.json      # stored per-clip predictions (132 files)
tests/                    # smoke + integration tests
LICENSE
```

---

## 8. Citation
Please cite the following paper if you use code or the paper:


Kallinatha, H. D., & Lingadevaru, P. (2026). A temporal-attention spatiotemporal network for fine-grained badminton stroke recognition, with a parameter-efficient distilled variant. International Journal of Computers and Applications, 48(7), 601–614. https://doi.org/10.1080/1206212X.2026.2702396




```@article{Kallinatha15072026,
  author = {Kallinatha, H. D. and Lingadevaru, Purushottama},
  title = {A temporal-attention spatiotemporal network for fine-grained badminton stroke recognition, with a parameter-efficient distilled variant},
  journal = {International Journal of Computers and Applications},
  volume = {0},
  number = {0},
  pages = {1--14},
  year = {2026},
  publisher = {Taylor \& Francis},
  doi = {10.1080/1206212X.2026.2702396},
  url = {https://doi.org/10.1080/1206212X.2026.2702396}
}
```
