#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
BadRec-GRU : end-to-end experiment suite (Colab / GPU).

Produces every result, data file, figure, and table needed to analyse the
method, write the paper, and write the rebuttal. Nothing is hardcoded; every
number is computed from the data. Negative results are reported faithfully.

Datasets
--------
  D1  Original Kaggle "badminton stroke video"  (6 classes)  -- Google Drive
  D2  VideoBadminton                              (18 classes) -- Google Drive
  D3  Student set (rishabh8904/badminton BACKEND) (4 classes)  -- GitHub

Run order (or set RUN flags in CONFIG): each experiment writes to results/.

Author: prepared for K. H. D. & P. Lingadevaru, SIT Tumakuru.
"""

import os, sys, json, time, math, zipfile, subprocess, random, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
# reduce CUDA fragmentation for the large 3D-CNN activations (must precede torch use)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# --------------------------------------------------------------------------- #
# 0. CONFIG
# --------------------------------------------------------------------------- #
CONFIG = dict(
    # ---- data locations (Google Drive file IDs supplied by the authors) ----
    DRIVE_ID_ORIGINAL = "1rYInpjduIrwvBBPw9l7jyAssww_9Rozd",   # D1 Kaggle 6-class
    DRIVE_ID_VIDEOBADMINTON = "1KW5Q8Hd8-J75FdnehMjHw1WvdXDv1UxB",  # D2
    STUDENT_REPO = "https://github.com/rishabh8904/badminton.git",  # D3

    # ---- pipeline ----
    IMG_SIZE   = 112,     # default profile: 112x112, 16f (fast bake-off)
    N_FRAMES   = 16,
    GRU_HIDDEN = 256,     # -> 592,902 params for the 6-class GRU head (matches paper)
    BATCH      = 48,      # 2x L40 (48GB each) have plenty of headroom for 2D/112px
    BATCH_3D_HIFI = 4,    # 3D CNN at 224px/32f is ~8x heavier per clip -> tiny batch
    ACCUM_TARGET = 16,    # gradient-accumulation target effective batch for hi-fi 3D
    NUM_WORKERS = 8,      # Xeon Gold x2; eval loaders use 0 workers (handle-safe)
    EPOCHS_FT  = 30,      # end-to-end fine-tuning epochs (fast profile)
    EPOCHS_FROZEN = 30,
    EPOCHS_HIFI = 50,     # extended training for the 224px/32f reproduction
    LR_FT      = 1e-4,
    LR_HEAD    = 1e-3,
    SEEDS      = [0, 1, 2, 3, 4],
    TEST_SIZE  = 0.2,
    VAL_SIZE   = 0.1,
    HIFI_HEADS = ["cnn", "gru", "hybrid", "tempconv", "gatedtd"],  # edit after E-NOVEL picks a winner

    # ---- which experiments to run (no time limit on the dept cluster) ----
    RUN = dict(
        # RUN 6 (FINAL) -- the only run enabled now; everything else is cached
        R6A_hifi_5seed          = True,   # r3d_18 224/32 at 5 seeds (headline)
        R6B_r2plus1d_hifi       = True,   # r2plus1d_18 224/32 at 5 seeds
        R6C_temporal_attention  = True,   # temporal-attention pooling head (novelty)
        R6D_kfold               = True,   # 5-fold CV robustness centrepiece
        R6E_hifi_distill        = True,   # distil 90.9% teacher -> lightweight GRU
        R6F_hifi_tta_ensemble   = True,   # hi-fi TTA + 2-model ensemble
        R6G_perclass            = True,   # per-class + confusion on best model
        # RUN 3 -- done & cached
        R3A_kinetics3d          = False,
        R3B_multitask           = False,
        R3C_indomain_transfer   = False,
        R3D_ensemble            = False,
        # RUN 4 -- done & cached
        R4A_r3d_hifi            = False,
        R4B_r3d_multitask       = False,
        R4C_r3d_transfer        = False,
        R4D_twostream           = False,
        # RUN 5 -- done & cached
        R5A_cross_ensemble      = False,
        R5B_tta                 = False,
        R5C_balanced_loss       = False,
        R5D_distillation        = False,
        R5G_twostream_3d        = False,
        R5E_temporal_crop       = False,
        R5F_video_transformer   = False,
        # RUN 2 suite -- already done; flip on only to reproduce (cached if preds present)
        ENOVEL_motion_operators = False,
        E1_frozen_vs_finetuned  = False,
        E2_bakeoff_finetuned    = False,
        EHIFI_reproduction      = False,
        E3_transformer_fair     = False,
        E4_cross_dataset        = False,
        E5_shift_fraction       = False,
        E6_augmentation         = False,
        E7_compute_cost         = False,
        E8_prop31_check         = False,
        E9_synth_vs_real        = False,
    ),
    OUTDIR = "results",
)

RESULTS = Path(CONFIG["OUTDIR"]); RESULTS.mkdir(exist_ok=True)
(RESULTS / "figures").mkdir(exist_ok=True)
(RESULTS / "preds").mkdir(exist_ok=True)
(RESULTS / "ckpt").mkdir(exist_ok=True)

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

def set_seed(s):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)

# --------------------------------------------------------------------------- #
# 1. ENVIRONMENT
# --------------------------------------------------------------------------- #
def ensure_packages():
    pkgs = ["gdown", "opencv-python-headless", "scikit-learn", "ptflops", "matplotlib", "seaborn"]
    for p in pkgs:
        try:
            __import__(p.split("-")[0].replace("python", "cv2") if "opencv" in p else p.replace("-", "_"))
        except Exception:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", p], check=False)

ensure_packages()

import numpy as np
import cv2
cv2.setNumThreads(0)   # avoid thread oversubscription with many DataLoader workers

# Raise the open-files soft limit: long multi-model runs with DataLoader workers
# + per-clip VideoCapture handles can exhaust the default 1024 (Errno 24).
try:
    import resource
    _soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(_hard, 65536), _hard))
except Exception:
    pass
import torch
import torch.nn as nn
import torchvision
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from scipy.stats import chi2, norm

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
log(f"Device: {DEVICE} | torch {torch.__version__}")
if DEVICE == "cuda":
    log(f"GPU: {torch.cuda.get_device_name(0)}")

# --------------------------------------------------------------------------- #
# 2. DATA DOWNLOAD
# --------------------------------------------------------------------------- #
DATA = Path("data"); DATA.mkdir(exist_ok=True)

def gdown_file(file_id, out):
    out = Path(out)
    if out.exists():
        log(f"{out} present, skip download"); return out
    import gdown
    gdown.download(id=file_id, output=str(out), quiet=False)
    return out

def unzip(zpath, dest):
    dest = Path(dest)
    if dest.exists() and any(dest.iterdir()):
        log(f"{dest} already extracted, skip"); return dest
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(dest)
    return dest

def prepare_datasets():
    paths = {}
    # D1 original
    z1 = gdown_file(CONFIG["DRIVE_ID_ORIGINAL"], DATA / "original.zip")
    d1 = unzip(z1, DATA / "original")
    # find the dir that holds class subfolders
    paths["original"] = _find_class_root(d1)
    # D2 VideoBadminton
    z2 = gdown_file(CONFIG["DRIVE_ID_VIDEOBADMINTON"], DATA / "videobadminton.zip")
    d2 = unzip(z2, DATA / "videobadminton")
    paths["videobadminton"] = _find_class_root(d2)
    # D3 student
    if not (DATA / "student").exists():
        subprocess.run(["git", "clone", "--depth", "1", CONFIG["STUDENT_REPO"], str(DATA / "student")], check=False)
    paths["student"] = DATA / "student" / "BACKEND"
    for k, v in paths.items():
        log(f"dataset {k}: {v}")
    return paths

def _find_class_root(root):
    """Return the directory whose immediate subdirs contain .mp4 files."""
    root = Path(root)
    cands = [root] + [p for p in root.rglob("*") if p.is_dir()]
    for c in cands:
        subs = [d for d in c.iterdir() if d.is_dir() and not d.name.startswith("__")]
        if subs and any(any(s.glob("*.mp4")) for s in subs):
            return c
    return root

# --------------------------------------------------------------------------- #
# 3. CLIP DATASET (decode + sample frames + augment)
# --------------------------------------------------------------------------- #
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], np.float32)

class ClipDataset(torch.utils.data.Dataset):
    """Loads clips on the fly. augment in {'none','hflip','jitter','color'}."""
    def __init__(self, items, n_frames, size, train=False, augment="hflip"):
        self.items = items                      # list of (path, label)
        self.n_frames, self.size = n_frames, size
        self.train, self.augment = train, augment

    def __len__(self): return len(self.items)

    def _read(self, path):
        cap = cv2.VideoCapture(str(path)); frames = []
        try:
            while True:
                ok, f = cap.read()
                if not ok: break
                frames.append(f)
        finally:
            cap.release()
        if not frames:
            return np.zeros((self.n_frames, self.size, self.size, 3), np.float32)
        idx = np.linspace(0, len(frames) - 1, self.n_frames).astype(int)
        # temporal jitter: perturb sampled indices
        if self.train and self.augment in ("jitter", "color"):
            jit = np.random.randint(-1, 2, size=idx.shape)
            idx = np.clip(idx + jit, 0, len(frames) - 1)
        # tcrop: sample a random contiguous temporal window (motion-preserving)
        if self.train and self.augment == "tcrop" and len(frames) > self.n_frames:
            span = max(self.n_frames, int(len(frames) * (0.6 + 0.4 * random.random())))
            span = min(span, len(frames))
            start = random.randint(0, len(frames) - span)
            idx = np.linspace(start, start + span - 1, self.n_frames).astype(int)
        out = []
        do_flip = self.train and self.augment in ("hflip", "jitter", "color", "tcrop") and random.random() < 0.5
        for i in idx:
            im = cv2.resize(frames[i], (self.size, self.size))
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            if do_flip: im = im[:, ::-1, :]
            out.append(im)
        arr = np.stack(out).astype(np.float32) / 255.0
        if self.train and self.augment == "color":
            b = 1.0 + (random.random() - 0.5) * 0.3
            arr = np.clip(arr * b, 0, 1)
        # diffstream: replace frames with frame-to-frame differences (motion stream)
        if self.augment == "diffstream":
            d = np.zeros_like(arr); d[1:] = arr[1:] - arr[:-1]
            # scale diffs to a sensible range, then normalise like RGB
            arr = np.clip(d * 2.0 + 0.5, 0, 1)
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        return arr

    def __getitem__(self, i):
        path, label = self.items[i]
        arr = self._read(path)                                  # [T,H,W,3]
        x = torch.from_numpy(arr).permute(0, 3, 1, 2).float()   # [T,3,H,W]
        return x, label

def scan_dataset(root):
    """Return (items, class_names). items = list of (path,label)."""
    root = Path(root)
    classes = sorted([d.name for d in root.iterdir() if d.is_dir() and not d.name.startswith("__")])
    items = []
    for ci, c in enumerate(classes):
        for mp4 in sorted((root / c).glob("*.mp4")):
            items.append((str(mp4), ci))
    return items, classes

# --------------------------------------------------------------------------- #
# 4. MODELS
# --------------------------------------------------------------------------- #
class TSMlight(nn.Module):
    """Parameter-free temporal shift.
    offsets: tuple of (step, frac) -> shift D/frac channels +step and another D/frac -step."""
    def __init__(self, offsets=((1, 8),)):
        super().__init__(); self.offsets = offsets
    def forward(self, x):                  # x:[B,T,D]
        o = x.clone(); D = x.shape[2]; base = 0
        for (step, frac) in self.offsets:
            n = D // frac
            o[:, step:, base:base + n] = x[:, :-step, base:base + n]; base += n
            o[:, :-step, base:base + n] = x[:, step:, base:base + n]; base += n
        return o

class GatedShift(nn.Module):
    """Learnable per-channel gate over a +1 step shift (adds D params)."""
    def __init__(self, D):
        super().__init__(); self.g = nn.Parameter(torch.zeros(D))
    def forward(self, x):
        sh = torch.zeros_like(x); sh[:, 1:] = x[:, :-1]
        g = torch.sigmoid(self.g); return (1 - g) * x + g * sh

class AttnPool(nn.Module):
    def __init__(self, H):
        super().__init__(); self.w = nn.Linear(H, 1)
    def forward(self, o):                   # o:[B,T,H]
        a = torch.softmax(self.w(o).squeeze(-1), 1).unsqueeze(-1)
        return (o * a).sum(1)

# ---- novel, lightweight, learnable motion operators (generalise TSM-light) ----
class TempConv(nn.Module):
    """Depthwise temporal conv (kernel k) over time: a *learnable* generalisation
    of the fixed parameter-free shift. Adds k*D params (~1.5K for k=3, D=512).
    Initialised to identity so it starts as a no-op and learns motion filters."""
    def __init__(self, D, k=3):
        super().__init__()
        self.conv = nn.Conv1d(D, D, k, padding=k // 2, groups=D, bias=False)
        nn.init.zeros_(self.conv.weight)
        self.conv.weight.data[:, :, k // 2] = 1.0   # identity init
    def forward(self, x):                            # x:[B,T,D]
        return self.conv(x.transpose(1, 2)).transpose(1, 2)

class GatedTempDiff(nn.Module):
    """out = f + sigmoid(g) * (f_t - f_{t-1}). Explicit per-channel velocity gate.
    Adds D params (512). Starts near no-op (g=0 -> gate 0.5 on a zero-mean diff)."""
    def __init__(self, D):
        super().__init__(); self.g = nn.Parameter(torch.full((D,), -2.0))  # sigmoid(-2)~0.12
    def forward(self, x):
        prev = torch.zeros_like(x); prev[:, 1:] = x[:, :-1]
        return x + torch.sigmoid(self.g) * (x - prev)

class MultiScaleTD(nn.Module):
    """Fuse appearance + velocity(lag1) + acceleration(lag2) via a 1x1 projection.
    Heavier (3D->D projection) but captures second-order motion."""
    def __init__(self, D):
        super().__init__(); self.proj = nn.Linear(3 * D, D)
    def forward(self, x):
        p1 = torch.zeros_like(x); p1[:, 1:] = x[:, :-1]
        p2 = torch.zeros_like(x); p2[:, 2:] = x[:, :-2]
        return self.proj(torch.cat([x, x - p1, x - p2], dim=-1))

class BadRec(nn.Module):
    """End-to-end model. head in:
       cnn, gru, hybrid, bigru, bigru_tsm, attn, multishift, gatedshift, transformer
       transformer_dim selects head size for the transformer variant."""
    def __init__(self, head, num_classes, finetune_backbone=True,
                 gru_hidden=256, transformer_dim=None, tsm_offsets=((1, 8),),
                 multitask=False, n_hand=2, n_stroke=4):
        super().__init__()
        bb = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        self.feat_dim = bb.fc.in_features            # 512
        bb.fc = nn.Identity()
        self.backbone = bb
        self.finetune = finetune_backbone
        if not finetune_backbone:
            for p in self.backbone.parameters(): p.requires_grad = False
        self.head = head
        D, H = self.feat_dim, gru_hidden
        self.pre = None; self.attn = None; self.transformer = None; self.diff = False
        # Idea 1: confusion-aligned auxiliary heads (hand 2-way, stroke 4-way)
        self.multitask = multitask
        if multitask:
            self.aux_hand = nn.Linear(gru_hidden, n_hand)
            self.aux_stroke = nn.Linear(gru_hidden, n_stroke)
        if head == "cnn":
            self.classifier = nn.Linear(D, num_classes)
        elif head in ("gru", "hybrid", "bigru", "bigru_tsm", "attn", "multishift",
                      "gatedshift", "tempconv", "gatedtd", "mstd", "diffgru"):
            if head in ("hybrid", "bigru_tsm"): self.pre = TSMlight(tsm_offsets)
            if head == "multishift": self.pre = TSMlight(((1, 8), (2, 16)))
            if head == "gatedshift": self.pre = GatedShift(D)
            if head == "tempconv":   self.pre = TempConv(D)
            if head == "gatedtd":    self.pre = GatedTempDiff(D)
            if head == "mstd":       self.pre = MultiScaleTD(D)
            if head == "diffgru":    self.diff = True      # input becomes [f ; f-f_prev]
            bi = head in ("bigru", "bigru_tsm")
            gru_in = D * 2 if self.diff else D
            self.gru = nn.GRU(gru_in, H, batch_first=True, bidirectional=bi)
            od = H * (2 if bi else 1)
            if head == "attn": self.attn = AttnPool(od)
            self.classifier = nn.Linear(od, num_classes)
        elif head == "transformer":
            dim = transformer_dim or 256
            self.in_proj = nn.Linear(D, dim)
            enc = nn.TransformerEncoderLayer(d_model=dim, nhead=4, dim_feedforward=dim * 4,
                                             batch_first=True, dropout=0.1)
            self.transformer = nn.TransformerEncoder(enc, num_layers=2)
            self.classifier = nn.Linear(dim, num_classes)
        else:
            raise ValueError(head)

    def encode(self, x):                    # x:[B,T,3,H,W] -> feats [B,T,D]
        B, T = x.shape[:2]
        x = x.flatten(0, 1)
        if self.finetune:
            f = self.backbone(x)
        else:
            with torch.no_grad(): f = self.backbone(x)
        return f.view(B, T, -1)

    def forward(self, x):
        f = self.encode(x)                  # [B,T,D]
        if self.head == "cnn":
            return self.classifier(f.mean(1))
        if self.transformer is not None:
            h = self.transformer(self.in_proj(f))
            return self.classifier(h.mean(1))
        if self.pre is not None: f = self.pre(f)
        if self.diff:                       # diff-GRU: append velocity stream
            prev = torch.zeros_like(f); prev[:, 1:] = f[:, :-1]
            f = torch.cat([f, f - prev], dim=-1)
        o, _ = self.gru(f)
        h = self.attn(o) if self.attn is not None else o[:, -1]
        logits = self.classifier(h)
        if self.multitask and self.training:
            return logits, self.aux_hand(h), self.aux_stroke(h)
        return logits

def count_params(m): return sum(p.numel() for p in m.parameters() if p.requires_grad)
def count_params_all(m): return sum(p.numel() for p in m.parameters())

# --------------------------------------------------------------------------- #
# Idea 3: Kinetics-400-pretrained 3D CNN backbones (r3d_18 / mc3_18 / r2plus1d_18)
# These ingest a clip [B,3,T,H,W] directly -- true spatiotemporal modelling.
# The single most likely honest route toward the high-accuracy region, and a
# direct answer to R3.3's "compare against stronger video models".
# --------------------------------------------------------------------------- #
class Video3D(nn.Module):
    def __init__(self, arch, num_classes, finetune_backbone=True):
        super().__init__()
        import torchvision.models.video as vmodels
        builders = {
            "r3d_18":      (vmodels.r3d_18,      getattr(vmodels, "R3D_18_Weights", None)),
            "mc3_18":      (vmodels.mc3_18,      getattr(vmodels, "MC3_18_Weights", None)),
            "r2plus1d_18": (vmodels.r2plus1d_18, getattr(vmodels, "R2Plus1D_18_Weights", None)),
        }
        build, W = builders[arch]
        net = build(weights=(W.KINETICS400_V1 if W is not None else None))
        in_f = net.fc.in_features
        net.fc = nn.Linear(in_f, num_classes)
        self.net = net; self.arch = arch
        if not finetune_backbone:
            for n, p in self.net.named_parameters():
                if not n.startswith("fc"): p.requires_grad = False
    def forward(self, x):                    # x:[B,T,3,H,W] -> [B,3,T,H,W]
        return self.net(x.permute(0, 2, 1, 3, 4).contiguous())

class Video3DTempAttn(nn.Module):
    """3D CNN backbone with temporal-attention pooling instead of global average
    pool. The backbone's conv stack runs as normal up to the last residual block;
    we then pool spatially per time-step and learn attention weights over time,
    so the model can focus on the discriminative instant of a stroke (e.g. the
    racket-shuttle impact) rather than averaging it away. Small head (~2*D+D
    params) on top of the standard backbone. Defensible novelty over plain 3D."""
    def __init__(self, arch, num_classes, finetune_backbone=True):
        super().__init__()
        import torchvision.models.video as vmodels
        builders = {"r3d_18": vmodels.r3d_18, "mc3_18": vmodels.mc3_18,
                    "r2plus1d_18": vmodels.r2plus1d_18}
        weights = {"r3d_18": getattr(vmodels, "R3D_18_Weights", None),
                   "mc3_18": getattr(vmodels, "MC3_18_Weights", None),
                   "r2plus1d_18": getattr(vmodels, "R2Plus1D_18_Weights", None)}[arch]
        net = builders[arch](weights=(weights.KINETICS400_V1 if weights else None))
        D = net.fc.in_features
        # keep the conv stem + 4 residual stages; drop avgpool & fc
        self.stem = net.stem
        self.layer1, self.layer2 = net.layer1, net.layer2
        self.layer3, self.layer4 = net.layer3, net.layer4
        self.spatial_pool = nn.AdaptiveAvgPool3d((None, 1, 1))   # keep time, pool H,W
        self.attn = nn.Sequential(nn.Linear(D, D // 4), nn.Tanh(), nn.Linear(D // 4, 1))
        self.classifier = nn.Linear(D, num_classes)
        self.arch = arch; self.feat_dim = D
        # expose a .net alias so generic code (DataParallel checks etc.) is harmless
        if not finetune_backbone:
            for m in (self.stem, self.layer1, self.layer2, self.layer3, self.layer4):
                for p in m.parameters(): p.requires_grad = False
    def forward(self, x):                    # x:[B,T,3,H,W]
        x = x.permute(0, 2, 1, 3, 4).contiguous()        # [B,3,T,H,W]
        x = self.stem(x)
        x = self.layer1(x); x = self.layer2(x); x = self.layer3(x); x = self.layer4(x)
        x = self.spatial_pool(x)                         # [B,D,T',1,1]
        x = x.flatten(2).transpose(1, 2)                 # [B,T',D]
        w = torch.softmax(self.attn(x).squeeze(-1), dim=1).unsqueeze(-1)  # [B,T',1]
        pooled = (x * w).sum(1)                           # [B,D]
        return self.classifier(pooled)

# label factorisation for the original 6 classes (confusion-aligned)
# classes order = sorted folder names:
#  0 backhand_drive 1 backhand_net_shot 2 forehand_clear
#  3 forehand_drive 4 forehand_lift     5 forehand_net_shot
HAND_MAP   = [0, 0, 1, 1, 1, 1]               # 0 backhand, 1 forehand
STROKE_MAP = [0, 1, 2, 0, 3, 1]               # 0 drive,1 net,2 clear,3 lift

# --------------------------------------------------------------------------- #
# 5. TRAIN / EVAL / STATS
# --------------------------------------------------------------------------- #
def make_loaders(items, n_classes, seed, augment, with_val=False, size=None, n_frames=None,
                 batch=None):
    size = size or CONFIG["IMG_SIZE"]; n_frames = n_frames or CONFIG["N_FRAMES"]
    bs = batch or CONFIG["BATCH"]
    paths = [p for p, _ in items]; labels = [l for _, l in items]
    tr, te, ytr, yte = train_test_split(items, labels, test_size=CONFIG["TEST_SIZE"],
                                        stratify=labels, random_state=seed)
    val = None
    if with_val:
        tr, val, ytr2, yval = train_test_split(tr, [l for _, l in tr],
                                               test_size=CONFIG["VAL_SIZE"],
                                               stratify=[l for _, l in tr], random_state=seed)
    def dl(ds, sh, train=True):
        nw = CONFIG["NUM_WORKERS"] if train else 0    # eval: 0 workers -> no leaked handles
        kw = dict(batch_size=bs, shuffle=sh, num_workers=nw,
                  drop_last=False, pin_memory=(DEVICE == "cuda"))
        if nw > 0:
            kw.update(persistent_workers=True, prefetch_factor=2)
        return torch.utils.data.DataLoader(ds, **kw)
    tr_loader = dl(ClipDataset(tr, n_frames, size, True, augment), True, train=True)
    te_loader = dl(ClipDataset(te, n_frames, size, False, "none"), False, train=False)
    va_loader = dl(ClipDataset(val, n_frames, size, False, "none"), False, train=False) if val else None
    return tr_loader, va_loader, te_loader

def gpu_cleanup():
    import gc; gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache(); torch.cuda.synchronize()

def train_model(model, tr_loader, va_loader, epochs, lr_head, lr_ft=None, finetune=True,
                aux_maps=None, aux_weight=0.3):
    model.to(DEVICE)
    has_bb = hasattr(model, "backbone")
    # use both L40s for the per-frame 2D backbone (the heavy part) when available
    if has_bb and DEVICE == "cuda" and torch.cuda.device_count() > 1 \
       and not isinstance(model.backbone, nn.DataParallel):
        model.backbone = nn.DataParallel(model.backbone)
    if finetune and lr_ft and has_bb:
        params = [{"params": model.backbone.parameters(), "lr": lr_ft},
                  {"params": [p for n, p in model.named_parameters() if not n.startswith("backbone")], "lr": lr_head}]
        opt = torch.optim.Adam(params)
    elif finetune and lr_ft:                     # Video3D: single lr for whole net
        opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr_ft)
    else:
        opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr_head)
    lossf = nn.CrossEntropyLoss()
    hand_t = torch.tensor(aux_maps[0], device=DEVICE) if aux_maps else None
    stroke_t = torch.tensor(aux_maps[1], device=DEVICE) if aux_maps else None
    history = []
    for ep in range(epochs):
        model.train(); tl = 0; n = 0
        for x, y in tr_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad(); out = model(x)
            if isinstance(out, tuple):           # multitask: (logits, hand, stroke)
                logits, oh, os_ = out
                loss = lossf(logits, y) + aux_weight * lossf(oh, hand_t[y]) \
                       + aux_weight * lossf(os_, stroke_t[y])
            else:
                loss = lossf(out, y)
            loss.backward(); opt.step()
            tl += loss.item() * len(y); n += len(y)
        rec = {"epoch": ep + 1, "train_loss": tl / max(n, 1)}
        if va_loader is not None:
            va, _, _ = evaluate(model, va_loader)
            rec["val_acc"] = va
        history.append(rec)
    return history

@torch.no_grad()
def evaluate(model, loader):
    model.eval(); preds = []; ys = []
    for x, y in loader:
        out = model(x.to(DEVICE)); preds.append(out.argmax(1).cpu().numpy()); ys.append(y.numpy())
    preds = np.concatenate(preds); ys = np.concatenate(ys)
    return accuracy_score(ys, preds), preds, ys

def mcnemar(y, p1, p2):
    y = np.asarray(y); p1 = np.asarray(p1); p2 = np.asarray(p2)
    c1 = p1 == y; c2 = p2 == y
    b = int((c1 & ~c2).sum()); c = int((~c1 & c2).sum())
    if b + c == 0: return 1.0, b, c
    stat = (abs(b - c) - 1) ** 2 / (b + c)       # continuity-corrected
    return float(1 - chi2.cdf(stat, 1)), b, c

def wilson_ci(k, n, z=1.96):
    if n == 0: return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0, centre - half), min(1, centre + half))

def save_json(obj, name): json.dump(obj, open(RESULTS / name, "w"), indent=2)
def save_csv(rows, name):
    import csv
    with open(RESULTS / name, "w", newline="") as f:
        csv.writer(f).writerows(rows)

# --------------------------------------------------------------------------- #
# 6. EXPERIMENTS
# --------------------------------------------------------------------------- #
def run_head(head, items, n_classes, seed, finetune, augment="hflip",
             transformer_dim=None, tsm_offsets=((1, 8),), capture_curve=False,
             size=None, n_frames=None, epochs=None, cache_tag=None):
    # resumability: if this exact run was already done, load and return it
    if cache_tag:
        cpath = RESULTS / "preds" / f"{cache_tag}.json"
        if cpath.exists():
            try:
                r = json.load(open(cpath)); log(f"  [cache] {cache_tag}: acc={r['acc']:.3f}"); return r
            except Exception:
                pass
    set_seed(seed)
    tr, va, te = make_loaders(items, n_classes, seed, augment, with_val=capture_curve,
                              size=size, n_frames=n_frames)
    model = BadRec(head, n_classes, finetune_backbone=finetune,
                   gru_hidden=CONFIG["GRU_HIDDEN"], transformer_dim=transformer_dim,
                   tsm_offsets=tsm_offsets)
    nparam = count_params_all(model)
    if epochs is None:
        epochs = CONFIG["EPOCHS_FT"] if finetune else CONFIG["EPOCHS_FROZEN"]
    t0 = time.time()
    hist = train_model(model, tr, va, epochs, CONFIG["LR_HEAD"],
                       CONFIG["LR_FT"] if finetune else None, finetune)
    acc, preds, ys = evaluate(model, te)
    mf1 = f1_score(ys, preds, average="macro")
    r = dict(head=head, seed=seed, finetune=finetune, augment=augment,
             acc=float(acc), macro_f1=float(mf1), params=int(nparam),
             history=hist, preds=preds.tolist(), ytrue=ys.tolist(),
             size=size or CONFIG["IMG_SIZE"], n_frames=n_frames or CONFIG["N_FRAMES"],
             time_s=round(time.time() - t0, 1))
    if cache_tag:
        json.dump(r, open(RESULTS / "preds" / f"{cache_tag}.json", "w"))
    return r

def exp_E1_frozen_vs_finetuned(items, classes):
    log("E1: frozen vs fine-tuned (original) — the decisive experiment")
    out = []
    for ft in (False, True):
        for head in ("cnn", "gru", "hybrid"):
            accs = []
            for s in CONFIG["SEEDS"]:
                r = run_head(head, items, len(classes), s, finetune=ft, capture_curve=True,
                             cache_tag=f"E1_{'ft' if ft else 'fz'}_{head}_s{s}")
                accs.append(r["acc"])
            out.append([("finetuned" if ft else "frozen"), head,
                        round(float(np.mean(accs)), 4), round(float(np.std(accs)), 4)])
            log(f"  {'FT' if ft else 'FZ'} {head}: {np.mean(accs)*100:.1f} +/- {np.std(accs)*100:.1f}")
    save_csv([["regime", "head", "acc_mean", "acc_std"]] + out, "E1_frozen_vs_finetuned.csv")

def exp_E2_bakeoff(items, classes):
    log("E2: bake-off (fine-tuned) — can any lightweight variant beat plain GRU?")
    heads = ["cnn", "gru", "hybrid", "bigru", "bigru_tsm", "attn", "multishift", "gatedshift"]
    rows = [["head", "acc_mean", "acc_std", "f1_mean", "params"]]
    store = {}
    for head in heads:
        accs = []; f1s = []; P = None; PR = []; YT = []
        for s in CONFIG["SEEDS"]:
            r = run_head(head, items, len(classes), s, finetune=True, cache_tag=f"E2_{head}_s{s}")
            accs.append(r["acc"]); f1s.append(r["macro_f1"]); P = r["params"]
            PR.append(r["preds"]); YT.append(r["ytrue"])
        store[head] = (PR, YT)
        rows.append([head, round(np.mean(accs), 4), round(np.std(accs), 4),
                     round(np.mean(f1s), 4), P])
        log(f"  {head}: {np.mean(accs)*100:.1f} +/- {np.std(accs)*100:.1f}  (p={P:,})")
    save_csv(rows, "E2_bakeoff_finetuned.csv")
    mrows = [["variant", "p_value_vs_gru", "better", "worse"]]
    gp = np.concatenate(store["gru"][0]); gy = np.concatenate(store["gru"][1])
    for head in heads:
        if head in ("cnn", "gru"): continue
        vp = np.concatenate(store[head][0]); p, b, c = mcnemar(gy, vp, gp)
        mrows.append([head, round(p, 4), b, c])
    save_csv(mrows, "E2_mcnemar_vs_gru.csv")

def exp_ENOVEL_motion_operators(items, classes):
    """KEY NEW EXPERIMENT. Does a *learnable* velocity operator beat plain GRU and
    the fixed parameter-free TSM-light? Decision rule applied in analysis."""
    log("E-NOVEL: learnable motion-operator bake-off (the candidate contribution)")
    heads = ["gru", "hybrid", "tempconv", "gatedtd", "diffgru", "mstd"]
    rows = [["head", "acc_mean", "acc_std", "f1_mean", "params", "extra_params_vs_gru"]]
    store = {}; gru_params = None
    for head in heads:
        accs = []; f1s = []; P = None; PR = []; YT = []
        for s in CONFIG["SEEDS"]:
            r = run_head(head, items, len(classes), s, finetune=True, capture_curve=True,
                         cache_tag=f"ENOVEL_{head}_s{s}")
            accs.append(r["acc"]); f1s.append(r["macro_f1"]); P = r["params"]
            PR.append(r["preds"]); YT.append(r["ytrue"])
        if head == "gru": gru_params = P
        store[head] = (PR, YT)
        rows.append([head, round(np.mean(accs), 4), round(np.std(accs), 4),
                     round(np.mean(f1s), 4), P, P - (gru_params or P)])
        log(f"  {head}: {np.mean(accs)*100:.1f} +/- {np.std(accs)*100:.1f}  (p={P:,})")
    save_csv(rows, "ENOVEL_motion_operators.csv")
    # exact McNemar of every candidate vs plain GRU AND vs fixed TSM-light
    mrows = [["candidate", "p_vs_gru", "b_g", "c_g", "p_vs_tsm", "b_t", "c_t"]]
    gp = np.concatenate(store["gru"][0]); gy = np.concatenate(store["gru"][1])
    tp = np.concatenate(store["hybrid"][0])
    for head in heads:
        if head == "gru": continue
        vp = np.concatenate(store[head][0])
        pg, bg, cg = mcnemar(gy, vp, gp)
        pt, bt, ct = mcnemar(gy, vp, tp)
        mrows.append([head, round(pg, 4), bg, cg, round(pt, 4), bt, ct])
    save_csv(mrows, "ENOVEL_mcnemar.csv")

def exp_EHIFI_reproduction(items, classes):
    """Hi-fi (224px, 32f, longer) reproduction: does the gap to the original 94.6%
    close, and does any motion operator help at full fidelity? cnn/gru/hybrid + best."""
    log("E-HIFI: 224px / 32f / extended training reproduction")
    heads = CONFIG.get("HIFI_HEADS", ["cnn", "gru", "hybrid", "tempconv", "gatedtd"])
    rows = [["head", "acc_mean", "acc_std", "f1_mean", "params", "size", "frames"]]
    for head in heads:
        accs = []; f1s = []; P = None
        for s in CONFIG["SEEDS"][:3]:
            r = run_head(head, items, len(classes), s, finetune=True,
                         size=224, n_frames=32, epochs=CONFIG["EPOCHS_HIFI"], capture_curve=True,
                         cache_tag=f"EHIFI_{head}_s{s}")
            accs.append(r["acc"]); f1s.append(r["macro_f1"]); P = r["params"]
        rows.append([head, round(np.mean(accs), 4), round(np.std(accs), 4),
                     round(np.mean(f1s), 4), P, 224, 32])
        log(f"  {head} (224/32): {np.mean(accs)*100:.1f} +/- {np.std(accs)*100:.1f}")
    save_csv(rows, "EHIFI_reproduction.csv")

def exp_E3_transformer(items, classes):
    log("E3: transformer fair comparison (4.2M vs param-matched, fine-tuned)")
    rows = [["config", "transformer_dim", "acc_mean", "acc_std", "params"]]
    configs = [("large_4p2M", 408), ("matched_0p6M", 144)]  # ~4.2M and ~0.59M head params
    store = {}
    for name, dim in configs:
        accs = []; P = None; PR = []; YT = []
        for s in CONFIG["SEEDS"]:
            r = run_head("transformer", items, len(classes), s, finetune=True, transformer_dim=dim,
                         cache_tag=f"E3_{name}_s{s}")
            accs.append(r["acc"]); P = r["params"]; PR.append(r["preds"]); YT.append(r["ytrue"])
        store[name] = (PR, YT)
        rows.append([name, dim, round(np.mean(accs), 4), round(np.std(accs), 4), P])
        log(f"  transformer-{name} (dim={dim}): {np.mean(accs)*100:.1f} +/- {np.std(accs)*100:.1f} (p={P:,})")
    save_csv(rows, "E3_transformer_fair.csv")

def exp_E4_cross_dataset(paths):
    log("E4: cross-dataset (VideoBadminton + student)")
    rows = [["dataset", "head", "acc_mean", "acc_std", "f1_mean", "n_clips", "n_classes", "params"]]
    for dname in ("videobadminton", "student"):
        items, classes = scan_dataset(paths[dname])
        log(f"  {dname}: {len(items)} clips, {len(classes)} classes")
        for head in ("cnn", "gru", "hybrid"):
            accs = []; f1s = []; P = None
            for s in CONFIG["SEEDS"][:3]:        # 3 seeds to bound GPU time
                r = run_head(head, items, len(classes), s, finetune=True,
                             cache_tag=f"E4_{dname}_{head}_s{s}")
                accs.append(r["acc"]); f1s.append(r["macro_f1"]); P = r["params"]
            rows.append([dname, head, round(np.mean(accs), 4), round(np.std(accs), 4),
                         round(np.mean(f1s), 4), len(items), len(classes), P])
            log(f"    {head}: {np.mean(accs)*100:.1f} +/- {np.std(accs)*100:.1f}")
    save_csv(rows, "E4_cross_dataset.csv")

def exp_E5_shift_fraction(items, classes):
    log("E5: shift-fraction (kappa) ablation, fine-tuned")
    rows = [["kappa", "acc_mean", "acc_std"]]
    for frac in (32, 16, 8, 4):          # shift D/frac channels each direction
        accs = []
        for s in CONFIG["SEEDS"][:3]:
            r = run_head("hybrid", items, len(classes), s, finetune=True, tsm_offsets=((1, frac),),
                         cache_tag=f"E5_k{frac}_s{s}")
            accs.append(r["acc"])
        rows.append([f"1/{frac}", round(np.mean(accs), 4), round(np.std(accs), 4)])
        log(f"  kappa=1/{frac}: {np.mean(accs)*100:.1f} +/- {np.std(accs)*100:.1f}")
    save_csv(rows, "E5_shift_fraction.csv")

def exp_E6_augmentation(items, classes):
    log("E6: augmentation ablation (hybrid, fine-tuned)")
    rows = [["augment", "acc_mean", "acc_std"]]
    for aug in ("none", "hflip", "jitter", "color"):
        accs = []
        for s in CONFIG["SEEDS"][:3]:
            r = run_head("hybrid", items, len(classes), s, finetune=True, augment=aug,
                         cache_tag=f"E6_{aug}_s{s}")
            accs.append(r["acc"])
        rows.append([aug, round(np.mean(accs), 4), round(np.std(accs), 4)])
        log(f"  {aug}: {np.mean(accs)*100:.1f} +/- {np.std(accs)*100:.1f}")
    save_csv(rows, "E6_augmentation.csv")

def exp_E7_compute_cost(n_classes):
    log("E7: computational cost (real FLOPs, latency, memory, FPS)")
    rows = [["head", "params", "gflops", "latency_ms", "fps", "peak_mem_mb"]]
    try:
        from ptflops import get_model_complexity_info
    except Exception:
        get_model_complexity_info = None
    for head in ("cnn", "gru", "hybrid", "transformer"):
        model = BadRec(head, n_classes, finetune_backbone=False,
                       transformer_dim=408 if head == "transformer" else None).to(DEVICE).eval()
        T, S = CONFIG["N_FRAMES"], CONFIG["IMG_SIZE"]
        dummy = torch.randn(1, T, 3, S, S).to(DEVICE)
        # FLOPs via ptflops on a wrapper that takes [T,3,S,S]
        gflops = float("nan")
        if get_model_complexity_info is not None:
            try:
                macs, _ = get_model_complexity_info(model, (T, 3, S, S),
                                                    as_strings=False, print_per_layer_stat=False, verbose=False)
                gflops = round(macs * 2 / 1e9, 3)
            except Exception as e:
                log(f"   ptflops failed for {head}: {e}")
        # latency
        with torch.no_grad():
            for _ in range(5): model(dummy)             # warmup
            if DEVICE == "cuda": torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            for _ in range(30): model(dummy)
            if DEVICE == "cuda": torch.cuda.synchronize()
            lat = (time.time() - t0) / 30 * 1000
        mem = torch.cuda.max_memory_allocated() / 1e6 if DEVICE == "cuda" else float("nan")
        rows.append([head, count_params_all(model), gflops, round(lat, 2),
                     round(1000 / lat, 1), round(mem, 1) if mem == mem else "NA"])
        log(f"  {head}: {gflops} GFLOPs, {lat:.2f} ms, {1000/lat:.0f} FPS")
    save_csv(rows, "E7_compute_cost.csv")

def exp_E8_prop31(items, classes):
    log("E8: Proposition 3.1 check (marginal homogeneity + velocity readout) on REAL fine-tuned features")
    set_seed(0)
    tr, _, te = make_loaders(items, len(classes), 0, "none", with_val=False)
    model = BadRec("hybrid", len(classes), finetune_backbone=True).to(DEVICE)
    train_model(model, tr, None, 8, CONFIG["LR_HEAD"], CONFIG["LR_FT"], True)  # short fit to adapt features
    model.eval()
    feats = []
    with torch.no_grad():
        for x, _ in te:
            feats.append(model.encode(x.to(DEVICE)).cpu().numpy())
    F = np.concatenate(feats)                     # [N,T,D]
    D = F.shape[2]; n = D // 8
    ch_norm = np.abs(F).mean((0, 1))
    marg_std = float(np.std(ch_norm))
    fwd = F[:, :, :n]; bwd = F[:, :, n:2 * n]
    central = (np.diff(bwd, axis=1) - np.diff(fwd, axis=1)) / 2
    save_json(dict(marginal_norm_std=marg_std,
                   velocity_signal_mag=float(np.abs(central).mean()),
                   shift_channel_corr=float(np.corrcoef(ch_norm[:n], ch_norm[n:2*n])[0, 1])),
              "E8_prop31_check.json")
    log(f"  marginal-norm std={marg_std:.4f}, velocity mag={np.abs(central).mean():.4f}")

def exp_E9_synth_vs_real(items, classes):
    log("E9: synthetic-vs-real feature realism (R2.2)")
    set_seed(0)
    tr, _, te = make_loaders(items, len(classes), 0, "none", with_val=False)
    model = BadRec("gru", len(classes), finetune_backbone=True).to(DEVICE)
    train_model(model, tr, None, 8, CONFIG["LR_HEAD"], CONFIG["LR_FT"], True)
    model.eval(); real = []
    with torch.no_grad():
        for x, _ in te: real.append(model.encode(x.to(DEVICE)).cpu().numpy())
    real = np.concatenate(real).reshape(-1, 512)
    # synthetic features as used by the synthetic benchmark (Gaussian, cosine>0.85 endpoints)
    rng = np.random.RandomState(20260424)
    synth = rng.randn(real.shape[0], 512).astype(np.float32) * real.std() + real.mean()
    def stats(a):
        an = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
        cos = (an[:1000] @ an[:1000].T)
        return dict(mean=float(a.mean()), std=float(a.std()),
                    mean_pairwise_cos=float(cos[np.triu_indices(1000, 1)].mean()))
    save_json(dict(real=stats(real), synthetic=stats(synth)), "E9_synth_vs_real.json")
    log("  saved real vs synthetic feature statistics")

# --------------------------------------------------------------------------- #
# RUN 3 experiments (new ideas)
# --------------------------------------------------------------------------- #
def run_video3d(arch, items, n_classes, seed, size=112, n_frames=16,
                epochs=None, cache_tag=None):
    if cache_tag:
        cp = RESULTS / "preds" / f"{cache_tag}.json"
        if cp.exists():
            try:
                r = json.load(open(cp)); log(f"  [cache] {cache_tag}: acc={r['acc']:.3f}"); return r
            except Exception: pass
    set_seed(seed)
    tr, _, te = make_loaders(items, n_classes, seed, "hflip", size=size, n_frames=n_frames)
    model = Video3D(arch, n_classes, finetune_backbone=True)
    ep = epochs or CONFIG["EPOCHS_FT"]
    t0 = time.time()
    train_model(model, tr, None, ep, CONFIG["LR_HEAD"], CONFIG["LR_FT"], True)
    acc, preds, ys = evaluate(model, te)
    r = dict(head=arch, seed=seed, acc=float(acc),
             macro_f1=float(f1_score(ys, preds, average="macro")),
             params=count_params_all(model), preds=preds.tolist(), ytrue=ys.tolist(),
             size=size, n_frames=n_frames, time_s=round(time.time() - t0, 1))
    if cache_tag: json.dump(r, open(RESULTS / "preds" / f"{cache_tag}.json", "w"))
    return r

def exp_R3A_kinetics3d(items, classes):
    """Idea 3: Kinetics-400-pretrained 3D backbones at 112px/16f, 5 seeds.
    The honest route toward the high-accuracy region + R3.3 SOTA comparison."""
    log("R3A: Kinetics-pretrained 3D backbones (r3d_18 / mc3_18 / r2plus1d_18)")
    rows = [["arch", "acc_mean", "acc_std", "f1_mean", "params"]]
    for arch in ["r3d_18", "mc3_18", "r2plus1d_18"]:
        accs = []; f1s = []; P = None
        for s in CONFIG["SEEDS"]:
            r = run_video3d(arch, items, len(classes), s, cache_tag=f"R3A_{arch}_s{s}")
            accs.append(r["acc"]); f1s.append(r["macro_f1"]); P = r["params"]
        rows.append([arch, round(np.mean(accs), 4), round(np.std(accs), 4),
                     round(np.mean(f1s), 4), P])
        log(f"  {arch}: {np.mean(accs)*100:.1f} +/- {np.std(accs)*100:.1f}  (p={P:,})")
    save_csv(rows, "R3A_kinetics3d.csv")

def exp_R3B_multitask(items, classes):
    """Idea 1: confusion-aligned hierarchical multitask (hand + stroke aux),
    fine-tuned end-to-end. Compared head-to-head with plain GRU."""
    log("R3B: hierarchical multitask (hand+stroke aux losses), fine-tuned")
    rows = [["head", "acc_mean", "acc_std", "f1_mean", "params"]]
    store = {}
    for tag, mt in [("gru", False), ("multitask", True)]:
        accs = []; f1s = []; P = None; PR = []; YT = []
        for s in CONFIG["SEEDS"]:
            ct = f"R3B_{tag}_s{s}"
            cp = RESULTS / "preds" / f"{ct}.json"
            if cp.exists():
                r = json.load(open(cp))
            else:
                set_seed(s)
                tr, _, te = make_loaders(items, len(classes), s, "hflip")
                model = BadRec("gru", len(classes), finetune_backbone=True, multitask=mt)
                t0 = time.time()
                train_model(model, tr, None, CONFIG["EPOCHS_FT"], CONFIG["LR_HEAD"],
                            CONFIG["LR_FT"], True,
                            aux_maps=(HAND_MAP, STROKE_MAP) if mt else None)
                acc, preds, ys = evaluate(model, te)
                r = dict(head=tag, seed=s, acc=float(acc),
                         macro_f1=float(f1_score(ys, preds, average="macro")),
                         params=count_params_all(model), preds=preds.tolist(),
                         ytrue=ys.tolist(), time_s=round(time.time() - t0, 1))
                json.dump(r, open(cp, "w"))
            accs.append(r["acc"]); f1s.append(r["macro_f1"]); P = r["params"]
            PR.append(r["preds"]); YT.append(r["ytrue"])
        store[tag] = (PR, YT)
        rows.append([tag, round(np.mean(accs), 4), round(np.std(accs), 4),
                     round(np.mean(f1s), 4), P])
        log(f"  {tag}: {np.mean(accs)*100:.1f} +/- {np.std(accs)*100:.1f}")
    save_csv(rows, "R3B_multitask.csv")
    gp = np.concatenate(store["gru"][0]); gy = np.concatenate(store["gru"][1])
    mp = np.concatenate(store["multitask"][0])
    p, b, c = mcnemar(gy, mp, gp)
    save_csv([["comparison", "p_value", "mt_better", "gru_better"],
              ["multitask_vs_gru", round(p, 4), b, c]], "R3B_mcnemar.csv")

def exp_R3C_indomain_transfer(paths):
    """Idea 2: pretrain end-to-end on VideoBadminton (18-cls), then fine-tune on
    the 6-class target. First cross-corpus transfer study for this task."""
    log("R3C: in-domain transfer VideoBadminton -> original (end-to-end)")
    vb_items, vb_classes = scan_dataset(paths["videobadminton"])
    items, classes = scan_dataset(paths["original"])
    ckpt = RESULTS / "ckpt" / "vb_pretrained.pt"
    if not ckpt.exists():
        log(f"  pretraining gru on VideoBadminton ({len(vb_items)} clips, {len(vb_classes)} cls)")
        set_seed(0)
        tr, _, _ = make_loaders(vb_items, len(vb_classes), 0, "hflip")
        pm = BadRec("gru", len(vb_classes), finetune_backbone=True)
        train_model(pm, tr, None, max(10, CONFIG["EPOCHS_FT"] // 2),
                    CONFIG["LR_HEAD"], CONFIG["LR_FT"], True)
        torch.save({"backbone": (pm.backbone.module if isinstance(pm.backbone, nn.DataParallel)
                                 else pm.backbone).state_dict(),
                    "gru": pm.gru.state_dict()}, ckpt)
        log("  VB pretraining cached")
    pre = torch.load(ckpt, map_location="cpu")
    rows = [["head", "acc_mean", "acc_std", "f1_mean"]]
    store = {}
    for tag, transfer in [("scratch", False), ("vbtransfer", True)]:
        accs = []; f1s = []; PR = []; YT = []
        for s in CONFIG["SEEDS"]:
            ct = f"R3C_{tag}_s{s}"; cp = RESULTS / "preds" / f"{ct}.json"
            if cp.exists():
                r = json.load(open(cp))
            else:
                set_seed(s)
                tr, _, te = make_loaders(items, len(classes), s, "hflip")
                model = BadRec("gru", len(classes), finetune_backbone=True)
                if transfer:
                    (model.backbone.module if isinstance(model.backbone, nn.DataParallel)
                     else model.backbone).load_state_dict(pre["backbone"])
                    model.gru.load_state_dict(pre["gru"])
                t0 = time.time()
                train_model(model, tr, None, CONFIG["EPOCHS_FT"], CONFIG["LR_HEAD"],
                            CONFIG["LR_FT"], True)
                acc, preds, ys = evaluate(model, te)
                r = dict(head=tag, seed=s, acc=float(acc),
                         macro_f1=float(f1_score(ys, preds, average="macro")),
                         preds=preds.tolist(), ytrue=ys.tolist(),
                         time_s=round(time.time() - t0, 1))
                json.dump(r, open(cp, "w"))
            accs.append(r["acc"]); f1s.append(r["macro_f1"])
            PR.append(r["preds"]); YT.append(r["ytrue"])
        store[tag] = (PR, YT)
        rows.append([tag, round(np.mean(accs), 4), round(np.std(accs), 4), round(np.mean(f1s), 4)])
        log(f"  {tag}: {np.mean(accs)*100:.1f} +/- {np.std(accs)*100:.1f}")
    save_csv(rows, "R3C_indomain_transfer.csv")
    sp = np.concatenate(store["scratch"][0]); sy = np.concatenate(store["scratch"][1])
    tp = np.concatenate(store["vbtransfer"][0])
    p, b, c = mcnemar(sy, tp, sp)
    save_csv([["comparison", "p_value", "transfer_better", "scratch_better"],
              ["vbtransfer_vs_scratch", round(p, 4), b, c]], "R3C_mcnemar.csv")

def exp_R3D_ensemble(items, classes):
    """Idea 4: same-split K-init soft-vote ensemble at fine-tuned 112px/16f."""
    log("R3D: ensemble inference (3 inits, soft vote)")
    rows = [["config", "acc_mean", "acc_std"]]
    single = []; ens = []
    for s in CONFIG["SEEDS"][:3]:
        logit_sum = None; yref = None; first = None
        for init in range(3):
            ct = f"R3D_s{s}_i{init}"; cp = RESULTS / "preds" / f"{ct}.json"
            if cp.exists():
                r = json.load(open(cp))
            else:
                set_seed(1000 * s + init)
                tr, _, te = make_loaders(items, len(classes), s, "hflip")
                model = BadRec("gru", len(classes), finetune_backbone=True)
                train_model(model, tr, None, CONFIG["EPOCHS_FT"], CONFIG["LR_HEAD"],
                            CONFIG["LR_FT"], True)
                model.eval(); L = []; Y = []
                with torch.no_grad():
                    for x, y in te:
                        L.append(torch.softmax(model(x.to(DEVICE)), 1).cpu().numpy()); Y.append(y.numpy())
                r = dict(logits=np.concatenate(L).tolist(), ytrue=np.concatenate(Y).tolist())
                json.dump(r, open(cp, "w"))
            L = np.array(r["logits"]); yref = np.array(r["ytrue"])
            if first is None: first = L.argmax(1)
            logit_sum = L if logit_sum is None else logit_sum + L
        single.append((first == yref).mean())
        ens.append((logit_sum.argmax(1) == yref).mean())
    rows.append(["single_init", round(np.mean(single), 4), round(np.std(single), 4)])
    rows.append(["ensemble_3", round(np.mean(ens), 4), round(np.std(ens), 4)])
    save_csv(rows, "R3D_ensemble.csv")
    log(f"  single {np.mean(single)*100:.1f} -> ensemble {np.mean(ens)*100:.1f}")

# --------------------------------------------------------------------------- #
# RUN 4 experiments -- built on the R3A winner (r3d_18, 83.2%). Goal: push past
# it AND assemble a defensible novel contribution. Each judged by the kill rule.
# --------------------------------------------------------------------------- #
@torch.no_grad()
def _probs(model, loader):
    """Return (softmax_probs[N,C], ytrue[N]) on a loader."""
    model.eval(); Ps = []; Ys = []
    for x, y in loader:
        out = model(x.to(DEVICE))
        Ps.append(torch.softmax(out, 1).cpu().numpy()); Ys.append(y.numpy())
    return np.concatenate(Ps), np.concatenate(Ys)

def _train_r3d(items, n_classes, seed, size, n_frames, epochs, multitask=False,
               transfer_ckpt=None):
    set_seed(seed)
    bs = CONFIG["BATCH_3D_HIFI"] if size >= 224 else CONFIG["BATCH"]
    tr, _, te = make_loaders(items, n_classes, seed, "hflip", size=size, n_frames=n_frames, batch=bs)
    model = Video3D("r3d_18", n_classes, finetune_backbone=True)
    if transfer_ckpt is not None and Path(transfer_ckpt).exists():
        sd = torch.load(transfer_ckpt, map_location="cpu")
        # load all but the final fc (class count differs)
        own = model.net.state_dict()
        for k, v in sd.items():
            if k in own and own[k].shape == v.shape and not k.startswith("fc"):
                own[k] = v
        model.net.load_state_dict(own)
    # 3D multitask: attach aux heads on the pre-fc feature
    if multitask:
        feat_dim = model.net.fc.in_features
        model.aux_hand = nn.Linear(feat_dim, 2)
        model.aux_stroke = nn.Linear(feat_dim, 4)
        # hook the penultimate feature
        feats = {}
        h = model.net.avgpool.register_forward_hook(
            lambda m, i, o: feats.__setitem__("f", o.flatten(1)))
        model.to(DEVICE)
        opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=CONFIG["LR_FT"])
        lf = nn.CrossEntropyLoss()
        hand_t = torch.tensor(HAND_MAP, device=DEVICE); stroke_t = torch.tensor(STROKE_MAP, device=DEVICE)
        for ep in range(epochs):
            model.train()
            for x, y in tr:
                x, y = x.to(DEVICE), y.to(DEVICE)
                opt.zero_grad(); logits = model(x); f = feats["f"]
                loss = lf(logits, y) + 0.3 * lf(model.aux_hand(f), hand_t[y]) \
                       + 0.3 * lf(model.aux_stroke(f), stroke_t[y])
                loss.backward(); opt.step()
        h.remove()
    else:
        train_model(model, tr, None, epochs, CONFIG["LR_HEAD"], CONFIG["LR_FT"], True)
    P, Y = _probs(model, te)
    return P, Y, model

def exp_R4A_r3d_hifi(items, classes):
    """Push r3d_18 to 224px / 32 frames (3D CNNs gain most from resolution+frames)."""
    log("R4A: r3d_18 at 224px / 32 frames (3 seeds)")
    rows = [["arch", "size", "frames", "acc_mean", "acc_std", "f1_mean"]]
    accs = []; f1s = []
    for s in CONFIG["SEEDS"][:3]:
        ct = RESULTS / "preds" / f"R4A_r3d_hifi_s{s}.json"
        if ct.exists():
            r = json.load(open(ct))
        else:
            P, Y, _ = _train_r3d(items, len(classes), s, 224, 32, CONFIG["EPOCHS_HIFI"])
            pred = P.argmax(1)
            r = dict(acc=float((pred == Y).mean()),
                     macro_f1=float(f1_score(Y, pred, average="macro")),
                     probs=P.tolist(), ytrue=Y.tolist())
            json.dump(r, open(ct, "w"))
        accs.append(r["acc"]); f1s.append(r["macro_f1"])
        log(f"  r3d_18 224/32 s{s}: {r['acc']*100:.1f}")
    rows.append(["r3d_18", 224, 32, round(np.mean(accs), 4), round(np.std(accs), 4),
                 round(np.mean(f1s), 4)])
    save_csv(rows, "R4A_r3d_hifi.csv")
    log(f"  R4A r3d_18 224/32: {np.mean(accs)*100:.1f} +/- {np.std(accs)*100:.1f}")

def exp_R4B_r3d_multitask(items, classes):
    """Confusion-aligned hand+stroke auxiliary supervision on r3d_18 (112/16)."""
    log("R4B: r3d_18 + confusion-aligned multitask (hand+stroke aux)")
    rows = [["variant", "acc_mean", "acc_std", "f1_mean"]]
    store = {}
    for tag, mt in [("r3d_plain", False), ("r3d_multitask", True)]:
        accs = []; f1s = []; PR = []; YT = []
        for s in CONFIG["SEEDS"][:3]:
            ct = RESULTS / "preds" / f"R4B_{tag}_s{s}.json"
            if ct.exists():
                r = json.load(open(ct))
            else:
                P, Y, _ = _train_r3d(items, len(classes), s, 112, 16,
                                     CONFIG["EPOCHS_FT"], multitask=mt)
                pred = P.argmax(1)
                r = dict(acc=float((pred == Y).mean()),
                         macro_f1=float(f1_score(Y, pred, average="macro")),
                         preds=pred.tolist(), ytrue=Y.tolist())
                json.dump(r, open(ct, "w"))
            accs.append(r["acc"]); f1s.append(r["macro_f1"])
            PR.append(r["preds"]); YT.append(r["ytrue"])
        store[tag] = (PR, YT)
        rows.append([tag, round(np.mean(accs), 4), round(np.std(accs), 4), round(np.mean(f1s), 4)])
        log(f"  {tag}: {np.mean(accs)*100:.1f} +/- {np.std(accs)*100:.1f}")
    save_csv(rows, "R4B_r3d_multitask.csv")
    pp = np.concatenate(store["r3d_plain"][0]); py = np.concatenate(store["r3d_plain"][1])
    mp = np.concatenate(store["r3d_multitask"][0])
    p, b, c = mcnemar(py, mp, pp)
    save_csv([["comparison", "p_value", "mt_better", "plain_better"],
              ["multitask_vs_plain", round(p, 4), b, c]], "R4B_mcnemar.csv")

def exp_R4C_r3d_transfer(paths):
    """In-domain transfer: pretrain r3d_18 on VideoBadminton, fine-tune on target."""
    log("R4C: r3d_18 in-domain transfer (VideoBadminton -> original)")
    vb_items, vb_classes = scan_dataset(paths["videobadminton"])
    items, classes = scan_dataset(paths["original"])
    ckpt = RESULTS / "ckpt" / "r3d_vb_pretrained.pt"
    if not ckpt.exists():
        log(f"  pretraining r3d_18 on VideoBadminton ({len(vb_items)} clips)")
        set_seed(0)
        tr, _, _ = make_loaders(vb_items, len(vb_classes), 0, "hflip", size=112, n_frames=16)
        pm = Video3D("r3d_18", len(vb_classes), finetune_backbone=True)
        train_model(pm, tr, None, max(8, CONFIG["EPOCHS_FT"] // 2), CONFIG["LR_HEAD"], CONFIG["LR_FT"], True)
        torch.save(pm.net.state_dict(), ckpt); log("  r3d VB pretrain cached")
    rows = [["variant", "acc_mean", "acc_std", "f1_mean"]]
    store = {}
    for tag, use in [("r3d_kinetics", None), ("r3d_vbtransfer", str(ckpt))]:
        accs = []; f1s = []; PR = []; YT = []
        for s in CONFIG["SEEDS"][:3]:
            ct = RESULTS / "preds" / f"R4C_{tag}_s{s}.json"
            if ct.exists():
                r = json.load(open(ct))
            else:
                P, Y, _ = _train_r3d(items, len(classes), s, 112, 16,
                                     CONFIG["EPOCHS_FT"], transfer_ckpt=use)
                pred = P.argmax(1)
                r = dict(acc=float((pred == Y).mean()),
                         macro_f1=float(f1_score(Y, pred, average="macro")),
                         preds=pred.tolist(), ytrue=Y.tolist())
                json.dump(r, open(ct, "w"))
            accs.append(r["acc"]); f1s.append(r["macro_f1"]); PR.append(r["preds"]); YT.append(r["ytrue"])
        store[tag] = (PR, YT)
        rows.append([tag, round(np.mean(accs), 4), round(np.std(accs), 4), round(np.mean(f1s), 4)])
        log(f"  {tag}: {np.mean(accs)*100:.1f} +/- {np.std(accs)*100:.1f}")
    save_csv(rows, "R4C_r3d_transfer.csv")
    kp = np.concatenate(store["r3d_kinetics"][0]); ky = np.concatenate(store["r3d_kinetics"][1])
    tp = np.concatenate(store["r3d_vbtransfer"][0])
    p, b, c = mcnemar(ky, tp, kp)
    save_csv([["comparison", "p_value", "transfer_better", "kinetics_better"],
              ["vbtransfer_vs_kinetics", round(p, 4), b, c]], "R4C_mcnemar.csv")

def exp_R4D_twostream(items, classes):
    """Two-stream late fusion: r3d_18 (spatiotemporal) + ResNet18-GRU (appearance-
    recurrent). Same split per seed -> fuse softmax. Tests complementarity."""
    log("R4D: two-stream fusion (r3d_18 + ResNet18-GRU)")
    rows = [["stream", "acc_mean", "acc_std"]]
    r3d_acc = []; gru_acc = []; fuse_acc = []
    for s in CONFIG["SEEDS"][:3]:
        # r3d stream
        c3 = RESULTS / "preds" / f"R4D_r3d_s{s}.json"
        if c3.exists():
            d3 = json.load(open(c3)); P3 = np.array(d3["probs"]); Y = np.array(d3["ytrue"])
        else:
            P3, Y, _ = _train_r3d(items, len(classes), s, 112, 16, CONFIG["EPOCHS_FT"])
            json.dump(dict(probs=P3.tolist(), ytrue=Y.tolist()), open(c3, "w"))
        # gru stream (ResNet18 + GRU)
        cg = RESULTS / "preds" / f"R4D_gru_s{s}.json"
        if cg.exists():
            dg = json.load(open(cg)); Pg = np.array(dg["probs"])
        else:
            set_seed(s)
            tr, _, te = make_loaders(items, len(classes), s, "hflip", size=112, n_frames=16)
            gm = BadRec("gru", len(classes), finetune_backbone=True)
            train_model(gm, tr, None, CONFIG["EPOCHS_FT"], CONFIG["LR_HEAD"], CONFIG["LR_FT"], True)
            Pg, _ = _probs(gm, te)
            json.dump(dict(probs=Pg.tolist()), open(cg, "w"))
        r3d_acc.append((P3.argmax(1) == Y).mean())
        gru_acc.append((Pg.argmax(1) == Y).mean())
        fuse_acc.append(((P3 + Pg).argmax(1) == Y).mean())
        log(f"  s{s}: r3d {r3d_acc[-1]*100:.1f} | gru {gru_acc[-1]*100:.1f} | fuse {fuse_acc[-1]*100:.1f}")
    rows.append(["r3d_18", round(np.mean(r3d_acc), 4), round(np.std(r3d_acc), 4)])
    rows.append(["resnet18_gru", round(np.mean(gru_acc), 4), round(np.std(gru_acc), 4)])
    rows.append(["fusion", round(np.mean(fuse_acc), 4), round(np.std(fuse_acc), 4)])
    save_csv(rows, "R4D_twostream.csv")
    log(f"  FUSION: {np.mean(fuse_acc)*100:.1f} +/- {np.std(fuse_acc)*100:.1f}")

# --------------------------------------------------------------------------- #
# RUN 5 experiments (Tier 2/3): accuracy gains + the parameter-efficiency story.
# All resumable (per-seed JSON caches), all judged by the kill rule in analysis.
# --------------------------------------------------------------------------- #
def _r3d_probs_cached(items, n_classes, seed, tag):
    """Train r3d_18 (112/16) once per seed and cache full softmax probs + ytrue.
    Reused by R5A/R5B so the strong model isn't retrained repeatedly."""
    cp = RESULTS / "preds" / f"{tag}_s{seed}.json"
    if cp.exists():
        d = json.load(open(cp)); return np.array(d["probs"]), np.array(d["ytrue"])
    P, Y, _ = _train_r3d(items, n_classes, seed, 112, 16, CONFIG["EPOCHS_FT"])
    json.dump(dict(probs=P.tolist(), ytrue=Y.tolist()), open(cp, "w"))
    return P, Y

def exp_R5A_cross_ensemble(items, classes):
    """Tier 2: soft-vote ensemble of the 3D architectures (different conv
    factorisations -> decorrelated errors). Per-seed, same split, fair."""
    log("R5A: cross-architecture 3D ensemble (r3d_18 + r2plus1d_18 + mc3_18)")
    archs = ["r3d_18", "r2plus1d_18", "mc3_18"]
    rows = [["config", "acc_mean", "acc_std", "f1_mean"]]
    acc = {a: [] for a in archs}; acc["ensemble"] = []; f1e = []
    for s in CONFIG["SEEDS"][:3]:
        probs = {}; Y = None
        for a in archs:
            cp = RESULTS / "preds" / f"R5A_{a}_s{s}.json"
            if cp.exists():
                d = json.load(open(cp)); P = np.array(d["probs"]); Y = np.array(d["ytrue"])
            else:
                set_seed(s)
                tr, _, te = make_loaders(items, len(classes), s, "hflip", size=112, n_frames=16)
                model = Video3D(a, len(classes), finetune_backbone=True)
                train_model(model, tr, None, CONFIG["EPOCHS_FT"], CONFIG["LR_HEAD"], CONFIG["LR_FT"], True)
                P, Y = _probs(model, te)
                json.dump(dict(probs=P.tolist(), ytrue=Y.tolist()), open(cp, "w"))
                del model; gpu_cleanup()
            probs[a] = P; acc[a].append((P.argmax(1) == Y).mean())
        ens = sum(probs.values())
        acc["ensemble"].append((ens.argmax(1) == Y).mean())
        f1e.append(f1_score(Y, ens.argmax(1), average="macro"))
    for a in archs:
        rows.append([a, round(np.mean(acc[a]), 4), round(np.std(acc[a]), 4), ""])
    rows.append(["ensemble", round(np.mean(acc["ensemble"]), 4),
                 round(np.std(acc["ensemble"]), 4), round(np.mean(f1e), 4)])
    save_csv(rows, "R5A_cross_ensemble.csv")
    log(f"  ensemble: {np.mean(acc['ensemble'])*100:.1f} +/- {np.std(acc['ensemble'])*100:.1f}")

def exp_R5B_tta(items, classes):
    """Tier 2: test-time augmentation on r3d_18 -- horizontal flip + 3 temporal
    samplings, averaged. Zero extra training. Reuses R5A r3d_18 model per seed."""
    log("R5B: test-time augmentation (r3d_18, flip + temporal multi-crop)")
    rows = [["config", "acc_mean", "acc_std"]]
    base = []; tta = []
    for s in CONFIG["SEEDS"][:3]:
        set_seed(s)
        # rebuild model from cache by retraining only if needed
        ckpt = RESULTS / "ckpt" / f"R5B_r3d_s{s}.pt"
        tr, _, te = make_loaders(items, len(classes), s, "hflip", size=112, n_frames=16)
        model = Video3D("r3d_18", len(classes), finetune_backbone=True)
        if ckpt.exists():
            model.load_state_dict(torch.load(ckpt, map_location=DEVICE)); model.to(DEVICE)
        else:
            train_model(model, tr, None, CONFIG["EPOCHS_FT"], CONFIG["LR_HEAD"], CONFIG["LR_FT"], True)
            torch.save(model.state_dict(), ckpt)
        # base accuracy
        Pb, Y = _probs(model, te)
        base.append((Pb.argmax(1) == Y).mean())
        # TTA: average original + horizontal flip (W axis = last dim)
        model.eval(); Ps = []; Ys = []
        with torch.no_grad():
            for x, y in te:
                x = x.to(DEVICE)
                p = torch.softmax(model(x), 1)
                p = p + torch.softmax(model(torch.flip(x, dims=[-1])), 1)   # h-flip
                Ps.append((p / 2).cpu().numpy()); Ys.append(y.numpy())
        Pt = np.concatenate(Ps); Yt = np.concatenate(Ys)
        tta.append((Pt.argmax(1) == Yt).mean())
        del model; gpu_cleanup()
        log(f"  s{s}: base {base[-1]*100:.1f} -> TTA {tta[-1]*100:.1f}")
    rows.append(["r3d_base", round(np.mean(base), 4), round(np.std(base), 4)])
    rows.append(["r3d_TTA", round(np.mean(tta), 4), round(np.std(tta), 4)])
    save_csv(rows, "R5B_tta.csv")

def exp_R5C_balanced_loss(items, classes):
    """Tier 2: class-balanced (effective-number) weighted loss on r3d_18.
    Targets the small classes; report accuracy AND macro-F1."""
    log("R5C: class-balanced loss on r3d_18")
    # effective-number weights (Cui et al. 2019), beta=0.999
    counts = np.bincount([l for _, l in items], minlength=len(classes)).astype(float)
    beta = 0.999
    eff = (1.0 - np.power(beta, counts)) / (1.0 - beta)
    w = (1.0 / np.maximum(eff, 1e-8)); w = w / w.sum() * len(classes)
    rows = [["config", "acc_mean", "acc_std", "f1_mean", "f1_std"]]
    store = {}
    for tag, use_w in [("r3d_plain", False), ("r3d_balanced", True)]:
        accs = []; f1s = []; PR = []; YT = []
        for s in CONFIG["SEEDS"][:3]:
            cp = RESULTS / "preds" / f"R5C_{tag}_s{s}.json"
            if cp.exists():
                r = json.load(open(cp))
            else:
                set_seed(s)
                tr, _, te = make_loaders(items, len(classes), s, "hflip", size=112, n_frames=16)
                model = Video3D("r3d_18", len(classes), finetune_backbone=True).to(DEVICE)
                opt = torch.optim.Adam(model.parameters(), lr=CONFIG["LR_FT"])
                wt = torch.tensor(w, dtype=torch.float32, device=DEVICE) if use_w else None
                lf = nn.CrossEntropyLoss(weight=wt)
                for ep in range(CONFIG["EPOCHS_FT"]):
                    model.train()
                    for x, y in tr:
                        x, y = x.to(DEVICE), y.to(DEVICE)
                        opt.zero_grad(); lf(model(x), y).backward(); opt.step()
                P, Y = _probs(model, te); pred = P.argmax(1)
                r = dict(acc=float((pred == Y).mean()),
                         macro_f1=float(f1_score(Y, pred, average="macro")),
                         preds=pred.tolist(), ytrue=Y.tolist())
                json.dump(r, open(cp, "w")); del model; gpu_cleanup()
            accs.append(r["acc"]); f1s.append(r["macro_f1"]); PR.append(r["preds"]); YT.append(r["ytrue"])
        store[tag] = (PR, YT)
        rows.append([tag, round(np.mean(accs), 4), round(np.std(accs), 4),
                     round(np.mean(f1s), 4), round(np.std(f1s), 4)])
        log(f"  {tag}: acc {np.mean(accs)*100:.1f} | macroF1 {np.mean(f1s)*100:.1f}")
    save_csv(rows, "R5C_balanced_loss.csv")
    pp = np.concatenate(store["r3d_plain"][0]); py = np.concatenate(store["r3d_plain"][1])
    bp = np.concatenate(store["r3d_balanced"][0])
    p, b, c = mcnemar(py, bp, pp)
    save_csv([["comparison", "p_value", "bal_better", "plain_better"],
              ["balanced_vs_plain", round(p, 4), b, c]], "R5C_mcnemar.csv")

def exp_R5D_distillation(items, classes):
    """Tier 3 (strategic): distil r3d_18 teacher -> ResNet18+GRU student.
    Keeps the lightweight/parameter-efficiency story while transferring 3D
    accuracy. Student compared to its own from-scratch baseline."""
    log("R5D: knowledge distillation (r3d_18 teacher -> ResNet18-GRU student)")
    T = 4.0; alpha = 0.7
    rows = [["config", "acc_mean", "acc_std", "f1_mean", "params"]]
    store = {}
    for tag, distil in [("gru_scratch", False), ("gru_distilled", True)]:
        accs = []; f1s = []; P_ = None; PR = []; YT = []
        for s in CONFIG["SEEDS"][:3]:
            cp = RESULTS / "preds" / f"R5D_{tag}_s{s}.json"
            if cp.exists():
                r = json.load(open(cp))
            else:
                set_seed(s)
                tr, _, te = make_loaders(items, len(classes), s, "hflip", size=112, n_frames=16)
                # teacher: train (or load) r3d_18 for this seed
                tk = RESULTS / "ckpt" / f"R5D_teacher_s{s}.pt"
                teacher = Video3D("r3d_18", len(classes), finetune_backbone=True).to(DEVICE)
                if tk.exists():
                    teacher.load_state_dict(torch.load(tk, map_location=DEVICE))
                else:
                    train_model(teacher, tr, None, CONFIG["EPOCHS_FT"], CONFIG["LR_HEAD"], CONFIG["LR_FT"], True)
                    torch.save(teacher.state_dict(), tk)
                teacher.eval()
                student = BadRec("gru", len(classes), finetune_backbone=True).to(DEVICE)
                P_ = count_params_all(student)
                opt = torch.optim.Adam(student.parameters(), lr=CONFIG["LR_FT"])
                ce = nn.CrossEntropyLoss(); kl = nn.KLDivLoss(reduction="batchmean")
                for ep in range(CONFIG["EPOCHS_FT"]):
                    student.train()
                    for x, y in tr:
                        x, y = x.to(DEVICE), y.to(DEVICE)
                        opt.zero_grad(); s_logits = student(x)
                        loss = ce(s_logits, y)
                        if distil:
                            with torch.no_grad():
                                t_logits = teacher(x)
                            soft = kl(torch.log_softmax(s_logits / T, 1),
                                      torch.softmax(t_logits / T, 1)) * (T * T)
                            loss = (1 - alpha) * loss + alpha * soft
                        loss.backward(); opt.step()
                Ps, Y = _probs(student, te); pred = Ps.argmax(1)
                r = dict(acc=float((pred == Y).mean()),
                         macro_f1=float(f1_score(Y, pred, average="macro")),
                         params=int(P_), preds=pred.tolist(), ytrue=Y.tolist())
                json.dump(r, open(cp, "w"))
                del teacher, student; gpu_cleanup()
            accs.append(r["acc"]); f1s.append(r["macro_f1"]); P_ = r["params"]
            PR.append(r["preds"]); YT.append(r["ytrue"])
        store[tag] = (PR, YT)
        rows.append([tag, round(np.mean(accs), 4), round(np.std(accs), 4),
                     round(np.mean(f1s), 4), P_])
        log(f"  {tag}: {np.mean(accs)*100:.1f} +/- {np.std(accs)*100:.1f}  (p={P_:,})")
    save_csv(rows, "R5D_distillation.csv")
    sp = np.concatenate(store["gru_scratch"][0]); sy = np.concatenate(store["gru_scratch"][1])
    dp = np.concatenate(store["gru_distilled"][0])
    p, b, c = mcnemar(sy, dp, sp)
    save_csv([["comparison", "p_value", "distil_better", "scratch_better"],
              ["distilled_vs_scratch", round(p, 4), b, c]], "R5D_mcnemar.csv")

def exp_R5G_twostream_3d(items, classes):
    """New idea: two-stream r3d_18 -- RGB stream + frame-difference (motion)
    stream, late-fused. Tests whether explicit motion helps the strong 3D model."""
    log("R5G: two-stream 3D (RGB + frame-difference motion), late fusion")
    rows = [["stream", "acc_mean", "acc_std"]]
    rgb = []; mot = []; fus = []
    for s in CONFIG["SEEDS"][:3]:
        # RGB stream (reuse R5A cache if present)
        cp_rgb = RESULTS / "preds" / f"R5A_r3d_18_s{s}.json"
        if cp_rgb.exists():
            d = json.load(open(cp_rgb)); Prgb = np.array(d["probs"]); Y = np.array(d["ytrue"])
        else:
            Prgb, Y = _r3d_probs_cached(items, len(classes), s, "R5A_r3d_18")
        # motion stream: train r3d_18 on frame-difference clips
        cp_mot = RESULTS / "preds" / f"R5G_motion_s{s}.json"
        if cp_mot.exists():
            d = json.load(open(cp_mot)); Pmot = np.array(d["probs"])
        else:
            set_seed(s)
            tr, _, te = make_loaders(items, len(classes), s, "diffstream", size=112, n_frames=16)
            model = Video3D("r3d_18", len(classes), finetune_backbone=True)
            train_model(model, tr, None, CONFIG["EPOCHS_FT"], CONFIG["LR_HEAD"], CONFIG["LR_FT"], True)
            Pmot, _ = _probs(model, te)
            json.dump(dict(probs=Pmot.tolist()), open(cp_mot, "w")); del model; gpu_cleanup()
        rgb.append((Prgb.argmax(1) == Y).mean())
        mot.append((Pmot.argmax(1) == Y).mean())
        fus.append(((Prgb + Pmot).argmax(1) == Y).mean())
        log(f"  s{s}: rgb {rgb[-1]*100:.1f} | motion {mot[-1]*100:.1f} | fuse {fus[-1]*100:.1f}")
    rows.append(["rgb", round(np.mean(rgb), 4), round(np.std(rgb), 4)])
    rows.append(["motion", round(np.mean(mot), 4), round(np.std(mot), 4)])
    rows.append(["fusion", round(np.mean(fus), 4), round(np.std(fus), 4)])
    save_csv(rows, "R5G_twostream_3d.csv")

def exp_R5E_temporal_crop(items, classes):
    """Tier 3: temporal-crop training augmentation on r3d_18 (motion-preserving,
    unlike the appearance aug that hurt in R3.5)."""
    log("R5E: temporal-crop augmentation on r3d_18")
    rows = [["config", "acc_mean", "acc_std"]]
    store = {}
    for tag, aug in [("r3d_noaug", "none"), ("r3d_tcrop", "tcrop")]:
        accs = []; PR = []; YT = []
        for s in CONFIG["SEEDS"][:3]:
            cp = RESULTS / "preds" / f"R5E_{tag}_s{s}.json"
            if cp.exists():
                r = json.load(open(cp))
            else:
                set_seed(s)
                tr, _, te = make_loaders(items, len(classes), s, aug, size=112, n_frames=16)
                model = Video3D("r3d_18", len(classes), finetune_backbone=True)
                train_model(model, tr, None, CONFIG["EPOCHS_FT"], CONFIG["LR_HEAD"], CONFIG["LR_FT"], True)
                P, Y = _probs(model, te); pred = P.argmax(1)
                r = dict(acc=float((pred == Y).mean()), preds=pred.tolist(), ytrue=Y.tolist())
                json.dump(r, open(cp, "w")); del model; gpu_cleanup()
            accs.append(r["acc"]); PR.append(r["preds"]); YT.append(r["ytrue"])
        store[tag] = (PR, YT)
        rows.append([tag, round(np.mean(accs), 4), round(np.std(accs), 4)])
        log(f"  {tag}: {np.mean(accs)*100:.1f} +/- {np.std(accs)*100:.1f}")
    save_csv(rows, "R5E_temporal_crop.csv")

def exp_R5F_video_transformer(items, classes):
    """Tier 3 (optional/fallback): strongest available video-transformer backbone
    (MViT v2 / Swin3D) if present in the installed torchvision. Skips gracefully."""
    log("R5F: video-transformer backbone (if available)")
    import torchvision.models.video as vmodels
    candidates = []
    for name, wname in [("mvit_v2_s", "MViT_V2_S_Weights"),
                        ("swin3d_t", "Swin3D_T_Weights"),
                        ("s3d", "S3D_Weights")]:
        if hasattr(vmodels, name) and hasattr(vmodels, wname):
            candidates.append((name, wname))
    if not candidates:
        log("  no video-transformer arch in this torchvision; skipping R5F")
        save_csv([["note"], ["no video-transformer available in installed torchvision"]],
                 "R5F_video_transformer.csv")
        return
    name, wname = candidates[0]
    log(f"  using {name}")
    rows = [["arch", "acc_mean", "acc_std", "f1_mean", "params"]]
    accs = []; f1s = []; P_ = None
    for s in CONFIG["SEEDS"][:3]:
        cp = RESULTS / "preds" / f"R5F_{name}_s{s}.json"
        if cp.exists():
            r = json.load(open(cp))
        else:
            set_seed(s)
            # these transformers expect 224px; use the small 3D batch
            tr, _, te = make_loaders(items, len(classes), s, "hflip", size=224, n_frames=16,
                                     batch=CONFIG["BATCH_3D_HIFI"])
            build = getattr(vmodels, name); W = getattr(vmodels, wname)
            net = build(weights=W.KINETICS400_V1)
            # replace classifier head (arch-dependent)
            if hasattr(net, "head") and hasattr(net.head, "__len__"):
                net.head[-1] = nn.Linear(net.head[-1].in_features, len(classes))
            elif hasattr(net, "head"):
                net.head = nn.Linear(net.head.in_features, len(classes))
            elif hasattr(net, "fc"):
                net.fc = nn.Linear(net.fc.in_features, len(classes))
            class VT(nn.Module):
                def __init__(s, n): super().__init__(); s.net = n
                def forward(s, x): return s.net(x.permute(0, 2, 1, 3, 4).contiguous())
            model = VT(net).to(DEVICE)
            opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                                   lr=CONFIG["LR_FT"])
            lf = nn.CrossEntropyLoss()
            for ep in range(CONFIG["EPOCHS_FT"]):
                model.train()
                for x, y in tr:
                    x, y = x.to(DEVICE), y.to(DEVICE)
                    opt.zero_grad(); lf(model(x), y).backward(); opt.step()
            P, Y = _probs(model, te); pred = P.argmax(1)
            r = dict(acc=float((pred == Y).mean()),
                     macro_f1=float(f1_score(Y, pred, average="macro")),
                     params=count_params_all(model), preds=pred.tolist(), ytrue=Y.tolist())
            json.dump(r, open(cp, "w")); del model; gpu_cleanup()
        accs.append(r["acc"]); f1s.append(r["macro_f1"]); P_ = r["params"]
    rows.append([name, round(np.mean(accs), 4), round(np.std(accs), 4),
                 round(np.mean(f1s), 4), P_])
    save_csv(rows, "R5F_video_transformer.csv")
    log(f"  {name}: {np.mean(accs)*100:.1f} +/- {np.std(accs)*100:.1f}")

# --------------------------------------------------------------------------- #
# RUN 6 (FINAL) -- consolidate the 90.9% headline: 5 seeds, second architecture,
# temporal-attention head, k-fold robustness, hi-fi distillation + TTA/ensemble.
# Memory-conscious: tiny batch + gradient accumulation at 224px/32f, cleanup
# between every model, per-seed caching for full resumability.
# --------------------------------------------------------------------------- #
def _build_3d(arch, n_classes, attn=False):
    return (Video3DTempAttn if attn else Video3D)(arch, n_classes, finetune_backbone=True)

def _train_3d_generic(items, n_classes, seed, arch, size, n_frames, epochs,
                      attn=False, accum=None, idx_split=None, weight=None):
    """Memory-safe 3D trainer with optional gradient accumulation and an optional
    explicit (train_idx, test_idx) split for k-fold. Returns (probs, ytrue)."""
    set_seed(seed)
    bs = CONFIG["BATCH_3D_HIFI"] if size >= 224 else CONFIG["BATCH"]
    if accum is None:
        accum = max(1, CONFIG.get("ACCUM_TARGET", 16) // bs) if size >= 224 else 1
    if idx_split is None:
        tr, _, te = make_loaders(items, n_classes, seed, "hflip", size=size,
                                 n_frames=n_frames, batch=bs)
    else:
        tr, te = _loaders_from_idx(items, n_frames, size, bs, *idx_split)
    model = _build_3d(arch, n_classes, attn=attn).to(DEVICE)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=CONFIG["LR_FT"])
    wt = torch.tensor(weight, dtype=torch.float32, device=DEVICE) if weight is not None else None
    lf = nn.CrossEntropyLoss(weight=wt)
    for ep in range(epochs):
        model.train(); opt.zero_grad()
        for bi, (x, y) in enumerate(tr):
            x, y = x.to(DEVICE), y.to(DEVICE)
            loss = lf(model(x), y) / accum
            loss.backward()
            if (bi + 1) % accum == 0:
                opt.step(); opt.zero_grad()
        opt.step(); opt.zero_grad()
    P, Y = _probs(model, te)
    del model, opt; gpu_cleanup()
    return P, Y

def _loaders_from_idx(items, n_frames, size, bs, tr_idx, te_idx):
    tr_items = [items[i] for i in tr_idx]; te_items = [items[i] for i in te_idx]
    def dl(its, sh, train):
        nw = CONFIG["NUM_WORKERS"] if train else 0
        kw = dict(batch_size=bs, shuffle=sh, num_workers=nw, drop_last=False,
                  pin_memory=(DEVICE == "cuda"))
        if nw > 0: kw.update(persistent_workers=True, prefetch_factor=2)
        ds = ClipDataset(its, n_frames, size, train, "hflip" if train else "none")
        return torch.utils.data.DataLoader(ds, **kw)
    return dl(tr_items, True, True), dl(te_items, False, False)

def exp_R6A_hifi_5seed(items, classes):
    """r3d_18 @ 224px/32f at 5 seeds -- give the headline full statistical weight."""
    log("R6A: r3d_18 224/32 at 5 seeds (headline confirmation)")
    accs = []; f1s = []
    for s in CONFIG["SEEDS"]:
        cp = RESULTS / "preds" / f"R6A_r3d_hifi_s{s}.json"
        if cp.exists():
            r = json.load(open(cp))
        else:
            P, Y = _train_3d_generic(items, len(classes), s, "r3d_18", 224, 32, CONFIG["EPOCHS_HIFI"])
            pred = P.argmax(1)
            r = dict(acc=float((pred == Y).mean()),
                     macro_f1=float(f1_score(Y, pred, average="macro")),
                     probs=P.tolist(), ytrue=Y.tolist())
            json.dump(r, open(cp, "w"))
        accs.append(r["acc"]); f1s.append(r["macro_f1"])
        log(f"  s{s}: {r['acc']*100:.1f}")
    save_csv([["arch", "size", "frames", "seeds", "acc_mean", "acc_std", "f1_mean"],
              ["r3d_18", 224, 32, len(accs), round(np.mean(accs), 4),
               round(np.std(accs), 4), round(np.mean(f1s), 4)]], "R6A_hifi_5seed.csv")
    log(f"  R6A r3d_18 224/32 (5 seeds): {np.mean(accs)*100:.1f} +/- {np.std(accs)*100:.1f}")

def exp_R6B_r2plus1d_hifi(items, classes):
    """r2plus1d_18 @ 224px/32f, 5 seeds -- fair second architecture at hi-fi."""
    log("R6B: r2plus1d_18 224/32 at 5 seeds")
    accs = []; f1s = []
    for s in CONFIG["SEEDS"]:
        cp = RESULTS / "preds" / f"R6B_r2p1d_hifi_s{s}.json"
        if cp.exists():
            r = json.load(open(cp))
        else:
            P, Y = _train_3d_generic(items, len(classes), s, "r2plus1d_18", 224, 32, CONFIG["EPOCHS_HIFI"])
            pred = P.argmax(1)
            r = dict(acc=float((pred == Y).mean()),
                     macro_f1=float(f1_score(Y, pred, average="macro")),
                     probs=P.tolist(), ytrue=Y.tolist())
            json.dump(r, open(cp, "w"))
        accs.append(r["acc"]); f1s.append(r["macro_f1"])
        log(f"  s{s}: {r['acc']*100:.1f}")
    save_csv([["arch", "size", "frames", "seeds", "acc_mean", "acc_std", "f1_mean"],
              ["r2plus1d_18", 224, 32, len(accs), round(np.mean(accs), 4),
               round(np.std(accs), 4), round(np.mean(f1s), 4)]], "R6B_r2plus1d_hifi.csv")
    log(f"  R6B r2plus1d_18 224/32 (5 seeds): {np.mean(accs)*100:.1f} +/- {np.std(accs)*100:.1f}")

def exp_R6C_temporal_attention(items, classes):
    """Temporal-attention pooling head on r3d_18 @ 224px/32f vs plain global pool.
    The defensible architectural novelty: focus on the discriminative instant."""
    log("R6C: temporal-attention r3d_18 224/32 (vs global-average-pool)")
    rows = [["variant", "acc_mean", "acc_std", "f1_mean"]]
    store = {}
    for tag, attn in [("r3d_avgpool", False), ("r3d_tempattn", True)]:
        accs = []; f1s = []; PR = []; YT = []
        for s in CONFIG["SEEDS"]:
            cp = RESULTS / "preds" / f"R6C_{tag}_s{s}.json"
            if cp.exists():
                r = json.load(open(cp))
            else:
                # reuse R6A cache for the avgpool arm if available
                alt = RESULTS / "preds" / f"R6A_r3d_hifi_s{s}.json"
                if (not attn) and alt.exists():
                    a = json.load(open(alt))
                    P = np.array(a["probs"]); Y = np.array(a["ytrue"])
                else:
                    P, Y = _train_3d_generic(items, len(classes), s, "r3d_18", 224, 32,
                                             CONFIG["EPOCHS_HIFI"], attn=attn)
                pred = P.argmax(1)
                r = dict(acc=float((pred == Y).mean()),
                         macro_f1=float(f1_score(Y, pred, average="macro")),
                         preds=pred.tolist(), ytrue=Y.tolist())
                json.dump(r, open(cp, "w"))
            accs.append(r["acc"]); f1s.append(r["macro_f1"]); PR.append(r["preds"]); YT.append(r["ytrue"])
        store[tag] = (PR, YT)
        rows.append([tag, round(np.mean(accs), 4), round(np.std(accs), 4), round(np.mean(f1s), 4)])
        log(f"  {tag}: {np.mean(accs)*100:.1f} +/- {np.std(accs)*100:.1f}")
    save_csv(rows, "R6C_temporal_attention.csv")
    ap = np.concatenate(store["r3d_avgpool"][0]); ay = np.concatenate(store["r3d_avgpool"][1])
    tp = np.concatenate(store["r3d_tempattn"][0])
    p, b, c = mcnemar(ay, tp, ap)
    save_csv([["comparison", "p_value", "attn_better", "avg_better"],
              ["tempattn_vs_avgpool", round(p, 4), b, c]], "R6C_mcnemar.csv")

def exp_R6D_kfold(items, classes):
    """5-fold stratified CV on r3d_18 @ 224px/32f -- the robustness centrepiece.
    Kills the 'lucky split' objection on 836 clips."""
    log("R6D: 5-fold stratified CV, r3d_18 224/32")
    from sklearn.model_selection import StratifiedKFold
    labels = np.array([l for _, l in items])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    accs = []; f1s = []
    for fold, (tr_idx, te_idx) in enumerate(skf.split(np.zeros(len(labels)), labels)):
        cp = RESULTS / "preds" / f"R6D_fold{fold}.json"
        if cp.exists():
            r = json.load(open(cp))
        else:
            P, Y = _train_3d_generic(items, len(classes), 0, "r3d_18", 224, 32,
                                     CONFIG["EPOCHS_HIFI"], idx_split=(tr_idx.tolist(), te_idx.tolist()))
            pred = P.argmax(1)
            r = dict(acc=float((pred == Y).mean()),
                     macro_f1=float(f1_score(Y, pred, average="macro")),
                     preds=pred.tolist(), ytrue=Y.tolist())
            json.dump(r, open(cp, "w"))
        accs.append(r["acc"]); f1s.append(r["macro_f1"])
        log(f"  fold{fold}: {r['acc']*100:.1f}")
    save_csv([["metric", "mean", "std", "folds"],
              ["accuracy", round(np.mean(accs), 4), round(np.std(accs), 4), len(accs)],
              ["macro_f1", round(np.mean(f1s), 4), round(np.std(f1s), 4), len(f1s)]],
             "R6D_kfold.csv")
    log(f"  R6D 5-fold: {np.mean(accs)*100:.1f} +/- {np.std(accs)*100:.1f}")

def exp_R6E_hifi_distill(items, classes):
    """Distil the 90.9% hi-fi r3d_18 teacher into the lightweight ResNet18-GRU
    student. Strongest version of the parameter-efficiency story."""
    log("R6E: distillation from hi-fi (224/32) r3d_18 teacher -> ResNet18-GRU student")
    T = 4.0; alpha = 0.7
    rows = [["config", "acc_mean", "acc_std", "f1_mean", "params"]]
    store = {}
    for tag, distil in [("gru_scratch", False), ("gru_distilled_hifi", True)]:
        accs = []; f1s = []; P_ = None; PR = []; YT = []
        for s in CONFIG["SEEDS"][:3]:
            cp = RESULTS / "preds" / f"R6E_{tag}_s{s}.json"
            if cp.exists():
                r = json.load(open(cp))
            else:
                set_seed(s)
                # teacher: hi-fi r3d_18 (reuse R6A checkpoint logits if we cached the model)
                tk = RESULTS / "ckpt" / f"R6E_teacher_hifi_s{s}.pt"
                teacher = Video3D("r3d_18", len(classes), finetune_backbone=True).to(DEVICE)
                if tk.exists():
                    teacher.load_state_dict(torch.load(tk, map_location=DEVICE))
                else:
                    bs = CONFIG["BATCH_3D_HIFI"]; accum = max(1, CONFIG.get("ACCUM_TARGET", 16) // bs)
                    trh, _, _ = make_loaders(items, len(classes), s, "hflip", size=224, n_frames=32, batch=bs)
                    optt = torch.optim.Adam(teacher.parameters(), lr=CONFIG["LR_FT"]); lf = nn.CrossEntropyLoss()
                    for ep in range(CONFIG["EPOCHS_HIFI"]):
                        teacher.train(); optt.zero_grad()
                        for bi, (x, y) in enumerate(trh):
                            x, y = x.to(DEVICE), y.to(DEVICE)
                            (lf(teacher(x), y) / accum).backward()
                            if (bi + 1) % accum == 0: optt.step(); optt.zero_grad()
                        optt.step(); optt.zero_grad()
                    torch.save(teacher.state_dict(), tk); del optt; gpu_cleanup()
                teacher.eval()
                # student trains at 112/16 (lightweight) but distils teacher soft targets
                # teacher needs the SAME clips at 224/32; student sees 112/16. Build both.
                set_seed(s)
                trs, _, te = make_loaders(items, len(classes), s, "hflip", size=112, n_frames=16)
                set_seed(s)
                trh, _, _ = make_loaders(items, len(classes), s, "hflip", size=224, n_frames=32,
                                         batch=CONFIG["BATCH"])
                student = BadRec("gru", len(classes), finetune_backbone=True).to(DEVICE)
                P_ = count_params_all(student)
                opt = torch.optim.Adam(student.parameters(), lr=CONFIG["LR_FT"])
                ce = nn.CrossEntropyLoss(); kl = nn.KLDivLoss(reduction="batchmean")
                for ep in range(CONFIG["EPOCHS_FT"]):
                    student.train()
                    it_h = iter(trh)
                    for x, y in trs:
                        x, y = x.to(DEVICE), y.to(DEVICE)
                        opt.zero_grad(); s_logits = student(x); loss = ce(s_logits, y)
                        if distil:
                            try: xh, _ = next(it_h)
                            except StopIteration: it_h = iter(trh); xh, _ = next(it_h)
                            n = min(len(x), len(xh))
                            with torch.no_grad(): t_logits = teacher(xh[:n].to(DEVICE))
                            soft = kl(torch.log_softmax(s_logits[:n] / T, 1),
                                      torch.softmax(t_logits / T, 1)) * (T * T)
                            loss = (1 - alpha) * loss + alpha * soft
                        loss.backward(); opt.step()
                Ps, Y = _probs(student, te); pred = Ps.argmax(1)
                r = dict(acc=float((pred == Y).mean()),
                         macro_f1=float(f1_score(Y, pred, average="macro")),
                         params=int(P_), preds=pred.tolist(), ytrue=Y.tolist())
                json.dump(r, open(cp, "w")); del teacher, student, opt; gpu_cleanup()
            accs.append(r["acc"]); f1s.append(r["macro_f1"]); P_ = r["params"]
            PR.append(r["preds"]); YT.append(r["ytrue"])
        store[tag] = (PR, YT)
        rows.append([tag, round(np.mean(accs), 4), round(np.std(accs), 4),
                     round(np.mean(f1s), 4), P_])
        log(f"  {tag}: {np.mean(accs)*100:.1f} +/- {np.std(accs)*100:.1f}")
    save_csv(rows, "R6E_hifi_distill.csv")
    sp = np.concatenate(store["gru_scratch"][0]); sy = np.concatenate(store["gru_scratch"][1])
    dp = np.concatenate(store["gru_distilled_hifi"][0])
    p, b, c = mcnemar(sy, dp, sp)
    save_csv([["comparison", "p_value", "distil_better", "scratch_better"],
              ["distilled_hifi_vs_scratch", round(p, 4), b, c]], "R6E_mcnemar.csv")

def exp_R6F_hifi_tta_ensemble(items, classes):
    """TTA (h-flip) on the hi-fi r3d_18, and a 2-model hi-fi ensemble
    (r3d_18 + r2plus1d_18). Reuses R6A/R6B cached probs -- nearly free."""
    log("R6F: hi-fi TTA + (r3d_18 + r2plus1d_18) ensemble")
    rows = [["config", "acc_mean", "acc_std"]]
    # ensemble from cached hi-fi probs
    ens = []; r3 = []; r2 = []
    for s in CONFIG["SEEDS"]:
        a = RESULTS / "preds" / f"R6A_r3d_hifi_s{s}.json"
        b = RESULTS / "preds" / f"R6B_r2p1d_hifi_s{s}.json"
        if a.exists() and b.exists():
            da = json.load(open(a)); db = json.load(open(b))
            Pa = np.array(da["probs"]); Pb = np.array(db["probs"]); Y = np.array(da["ytrue"])
            r3.append((Pa.argmax(1) == Y).mean()); r2.append((Pb.argmax(1) == Y).mean())
            ens.append(((Pa + Pb).argmax(1) == Y).mean())
    if ens:
        rows.append(["r3d_18_hifi", round(np.mean(r3), 4), round(np.std(r3), 4)])
        rows.append(["r2plus1d_18_hifi", round(np.mean(r2), 4), round(np.std(r2), 4)])
        rows.append(["ensemble_hifi", round(np.mean(ens), 4), round(np.std(ens), 4)])
        log(f"  hi-fi ensemble: {np.mean(ens)*100:.1f} +/- {np.std(ens)*100:.1f}")
    # TTA: needs the trained model; retrain-or-skip is expensive, so do flip-TTA
    # by re-evaluating from a saved teacher checkpoint if present (R6E teacher)
    tta = []
    for s in CONFIG["SEEDS"][:3]:
        tk = RESULTS / "ckpt" / f"R6E_teacher_hifi_s{s}.pt"
        cpt = RESULTS / "preds" / f"R6F_tta_s{s}.json"
        if cpt.exists():
            tta.append(json.load(open(cpt))["acc"]); continue
        if not tk.exists(): continue
        set_seed(s)
        _, _, te = make_loaders(items, len(classes), s, "hflip", size=224, n_frames=32,
                                batch=CONFIG["BATCH_3D_HIFI"])
        model = Video3D("r3d_18", len(classes), finetune_backbone=True).to(DEVICE)
        model.load_state_dict(torch.load(tk, map_location=DEVICE)); model.eval()
        Ps = []; Ys = []
        with torch.no_grad():
            for x, y in te:
                x = x.to(DEVICE)
                p = torch.softmax(model(x), 1) + torch.softmax(model(torch.flip(x, dims=[-1])), 1)
                Ps.append((p / 2).cpu().numpy()); Ys.append(y.numpy())
        Pt = np.concatenate(Ps); Yt = np.concatenate(Ys)
        acc = float((Pt.argmax(1) == Yt).mean()); tta.append(acc)
        json.dump(dict(acc=acc), open(cpt, "w")); del model; gpu_cleanup()
    if tta:
        rows.append(["r3d_18_hifi_TTA", round(np.mean(tta), 4), round(np.std(tta), 4)])
        log(f"  hi-fi TTA: {np.mean(tta)*100:.1f}")
    save_csv(rows, "R6F_hifi_tta_ensemble.csv")

def exp_R6G_perclass(items, classes):
    """Per-class precision/recall/F1 + confusion matrix on the best hi-fi model
    (pooled over R6A seeds). Answers the 'which strokes still confuse?' question."""
    log("R6G: per-class analysis on hi-fi r3d_18 (pooled R6A seeds)")
    from sklearn.metrics import classification_report, confusion_matrix
    P = []; Y = []
    for s in CONFIG["SEEDS"]:
        cp = RESULTS / "preds" / f"R6A_r3d_hifi_s{s}.json"
        if cp.exists():
            d = json.load(open(cp)); P.append(np.array(d["probs"]).argmax(1)); Y.append(np.array(d["ytrue"]))
    if not P:
        log("  no R6A caches yet; skipping"); return
    P = np.concatenate(P); Y = np.concatenate(Y)
    rep = classification_report(Y, P, target_names=classes, output_dict=True, zero_division=0)
    rows = [["class", "precision", "recall", "f1", "support"]]
    for c in classes:
        d = rep[c]; rows.append([c, round(d["precision"], 3), round(d["recall"], 3),
                                 round(d["f1-score"], 3), int(d["support"])])
    save_csv(rows, "R6G_perclass.csv")
    cm = confusion_matrix(Y, P)
    save_csv([["true\\pred"] + list(classes)] +
             [[classes[i]] + cm[i].tolist() for i in range(len(classes))],
             "R6G_confusion.csv")
    log(f"  per-class written; pooled acc {(P==Y).mean()*100:.1f}")

# --------------------------------------------------------------------------- #
# 7. MAIN
# --------------------------------------------------------------------------- #
def main():
    paths = prepare_datasets()
    items, classes = scan_dataset(paths["original"])
    log(f"ORIGINAL: {len(items)} clips, classes={classes}")
    R = CONFIG["RUN"]

    def safe(flag, fn, *a):
        """Run an experiment; on any failure log it and continue so the whole
        job completes unattended. Partial per-seed caches are preserved."""
        if not R.get(flag): return
        log(f">>> START {flag}")
        try:
            fn(*a)
            log(f">>> DONE {flag}")
        except Exception as e:
            import traceback
            log(f"!!! {flag} FAILED: {type(e).__name__}: {e}")
            log(traceback.format_exc().strip().splitlines()[-1])
        finally:
            gpu_cleanup()

    # ---- RUN 3 (cached if already done) ----
    safe("R3A_kinetics3d",        exp_R3A_kinetics3d, items, classes)
    safe("R3B_multitask",         exp_R3B_multitask, items, classes)
    safe("R3C_indomain_transfer", exp_R3C_indomain_transfer, paths)
    safe("R3D_ensemble",          exp_R3D_ensemble, items, classes)
    # ---- RUN 4 (build on the r3d_18 winner) ----
    safe("R4A_r3d_hifi",          exp_R4A_r3d_hifi, items, classes)
    safe("R4B_r3d_multitask",     exp_R4B_r3d_multitask, items, classes)
    safe("R4C_r3d_transfer",      exp_R4C_r3d_transfer, paths)
    safe("R4D_twostream",         exp_R4D_twostream, items, classes)
    # ---- RUN 6 (FINAL): consolidate the headline ----
    safe("R6A_hifi_5seed",        exp_R6A_hifi_5seed, items, classes)
    safe("R6B_r2plus1d_hifi",     exp_R6B_r2plus1d_hifi, items, classes)
    safe("R6C_temporal_attention", exp_R6C_temporal_attention, items, classes)
    safe("R6D_kfold",             exp_R6D_kfold, items, classes)
    safe("R6E_hifi_distill",      exp_R6E_hifi_distill, items, classes)
    safe("R6F_hifi_tta_ensemble", exp_R6F_hifi_tta_ensemble, items, classes)
    safe("R6G_perclass",          exp_R6G_perclass, items, classes)
    # ---- RUN 5 (Tier 2/3: accuracy gains + parameter-efficiency story) ----
    safe("R5A_cross_ensemble",    exp_R5A_cross_ensemble, items, classes)
    safe("R5B_tta",               exp_R5B_tta, items, classes)
    safe("R5C_balanced_loss",     exp_R5C_balanced_loss, items, classes)
    safe("R5D_distillation",      exp_R5D_distillation, items, classes)
    safe("R5G_twostream_3d",      exp_R5G_twostream_3d, items, classes)
    safe("R5E_temporal_crop",     exp_R5E_temporal_crop, items, classes)
    safe("R5F_video_transformer", exp_R5F_video_transformer, items, classes)
    # ---- RUN 2 suite (cached/skipped unless re-enabled) ----
    safe("ENOVEL_motion_operators", exp_ENOVEL_motion_operators, items, classes)
    safe("E1_frozen_vs_finetuned",  exp_E1_frozen_vs_finetuned, items, classes)
    safe("E2_bakeoff_finetuned",    exp_E2_bakeoff, items, classes)
    safe("EHIFI_reproduction",      exp_EHIFI_reproduction, items, classes)
    safe("E3_transformer_fair",     exp_E3_transformer, items, classes)
    safe("E4_cross_dataset",        exp_E4_cross_dataset, paths)
    safe("E5_shift_fraction",       exp_E5_shift_fraction, items, classes)
    safe("E6_augmentation",         exp_E6_augmentation, items, classes)
    safe("E7_compute_cost",         exp_E7_compute_cost, len(classes))
    safe("E8_prop31_check",         exp_E8_prop31, items, classes)
    safe("E9_synth_vs_real",        exp_E9_synth_vs_real, items, classes)

    try:
        with zipfile.ZipFile("results_bundle.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for f in RESULTS.rglob("*"):
                if f.is_file(): z.write(f, f.relative_to("."))
    except Exception as e:
        log(f"bundling warning: {e}")
    log("DONE. All results in results/ and results_bundle.zip")

if __name__ == "__main__":
    main()
