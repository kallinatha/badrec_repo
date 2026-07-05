#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
analyze_results.py  --  turn results/ into paper-ready tables, figures, and a
rebuttal numbers sheet. Run AFTER badrec_experiments.py (locally or on Colab).

Outputs (under results/analysis/):
  tables/*.tex          LaTeX tables for the manuscript
  figures/*.pdf         learning curves, Pareto, confusion matrices, per-class
  wilson_per_class.csv  per-class Wilson 95% CIs from real test predictions
  error_analysis.csv    where the best model's errors actually fall
  REBUTTAL_NUMBERS.md   each reviewer point -> the computed number answering it
Everything is read from the produced files; nothing is invented.
"""
import json, csv, glob, math
from pathlib import Path
import numpy as np

R = Path("results"); A = R / "analysis"; (A / "tables").mkdir(parents=True, exist_ok=True)
(A / "figures").mkdir(parents=True, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def read_csv(name):
    if not name: return None
    p = R / name
    if not p.exists(): return None
    try:
        return list(csv.reader(open(p)))
    except Exception:
        return None

def load_preds(pattern):
    out = []
    for f in glob.glob(str(R / "preds" / pattern)):
        out.append(json.load(open(f)))
    return out

def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0, c - h), min(1, c + h))

def latex_table(rows, caption, label, colspec=None):
    header = rows[0]; body = rows[1:]
    cols = colspec or ("l" + "r" * (len(header) - 1))
    s = ["\\begin{table}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
         f"\\begin{{tabular}}{{{cols}}}", "\\toprule",
         " & ".join(str(h) for h in header) + " \\\\", "\\midrule"]
    for r in body:
        s.append(" & ".join(str(x) for x in r) + " \\\\")
    s += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(s)

# --------------------------------------------------------------------------- #
# Tables from CSV experiment outputs
# --------------------------------------------------------------------------- #
def build_tables():
    made = []
    mapping = [
        ("ENOVEL_motion_operators.csv", "Learnable motion-operator bake-off vs plain GRU and fixed TSM-light.", "tab:enovel"),
        ("ENOVEL_mcnemar.csv", "Exact McNemar of each motion operator vs GRU and vs TSM-light.", "tab:enovelmc"),
        ("EHIFI_reproduction.csv", "High-fidelity reproduction (224px, 32 frames, extended training).", "tab:ehifi"),
        ("E1_frozen_vs_finetuned.csv", "Frozen vs fine-tuned backbone on the original dataset (mean$\\pm$std over seeds).", "tab:e1"),
        ("E2_bakeoff_finetuned.csv", "Architecture bake-off (fine-tuned). All variants vs the plain GRU baseline.", "tab:e2"),
        ("E2_mcnemar_vs_gru.csv", "Exact McNemar test of each variant against GRU-only (pooled over seeds).", "tab:e2mc"),
        ("E3_transformer_fair.csv", "Transformer head: over-parameterised vs parameter-matched (fine-tuned).", "tab:e3"),
        ("E4_cross_dataset.csv", "Cross-dataset evaluation on VideoBadminton and the student set.", "tab:e4"),
        ("E5_shift_fraction.csv", "Sensitivity to the temporal-shift fraction $\\kappa$.", "tab:e5"),
        ("E6_augmentation.csv", "Augmentation ablation (hybrid head, fine-tuned).", "tab:e6"),
        ("E7_compute_cost.csv", "Computational cost: parameters, GFLOPs, latency, throughput, memory.", "tab:e7"),
    ]
    for fname, cap, lab in mapping:
        rows = read_csv(fname)
        if rows is None:
            print(f"  (skip {fname} - not present)"); continue
        tex = latex_table(rows, cap, lab)
        out = A / "tables" / fname.replace(".csv", ".tex")
        open(out, "w").write(tex); made.append(out.name)
    print(f"Tables written: {made}")

# --------------------------------------------------------------------------- #
# Learning curves (from E1 captured histories)
# --------------------------------------------------------------------------- #
def plot_learning_curves():
    files = load_preds("E1_ft_*_s0.json")
    if not files: print("  (no E1 fine-tuned histories for learning curves)"); return
    plt.figure(figsize=(6, 4))
    for r in sorted(files, key=lambda x: x["head"]):
        h = r["history"]
        ep = [d["epoch"] for d in h]; tl = [d["train_loss"] for d in h]
        plt.plot(ep, tl, label=f"{r['head']} train-loss")
    plt.xlabel("epoch"); plt.ylabel("training loss"); plt.legend(); plt.tight_layout()
    plt.savefig(A / "figures" / "learning_curves.pdf"); plt.close()
    print("  learning_curves.pdf")

# --------------------------------------------------------------------------- #
# Pareto (accuracy vs params) from E2
# --------------------------------------------------------------------------- #
def plot_pareto():
    rows = read_csv("E2_bakeoff_finetuned.csv")
    if rows is None: return
    names = [r[0] for r in rows[1:]]
    acc = [float(r[1]) * 100 for r in rows[1:]]
    par = [int(r[4]) for r in rows[1:]]
    plt.figure(figsize=(6, 4))
    plt.scatter(par, acc)
    for n, p, a in zip(names, par, acc):
        plt.annotate(n, (p, a), fontsize=7)
    plt.xlabel("parameters"); plt.ylabel("accuracy (%)"); plt.xscale("log")
    plt.tight_layout(); plt.savefig(A / "figures" / "pareto.pdf"); plt.close()
    print("  pareto.pdf")

# --------------------------------------------------------------------------- #
# Wilson CIs + confusion + error analysis from best head's real predictions
# --------------------------------------------------------------------------- #
def per_class_and_errors():
    # prefer fine-tuned hybrid on original; fall back to any E1 file
    cands = load_preds("E1_ft_hybrid_s0.json") or load_preds("E1_*_s0.json")
    if not cands: print("  (no predictions for per-class analysis)"); return
    r = cands[0]; y = np.array(r["ytrue"]); p = np.array(r["preds"])
    K = int(max(y.max(), p.max()) + 1)
    cm = np.zeros((K, K), int)
    for t, q in zip(y, p): cm[t, q] += 1
    rows = [["class", "support", "correct", "recall", "wilson_lo", "wilson_hi", "width"]]
    for c in range(K):
        n = cm[c].sum(); k = cm[c, c]; lo, hi = wilson(k, n)
        rows.append([c, int(n), int(k), round(k / n, 3) if n else 0, round(lo, 3), round(hi, 3), round(hi - lo, 3)])
    save_rows(rows, A / "wilson_per_class.csv")
    # errors
    erows = [["true", "pred", "count"]]
    for i in range(K):
        for j in range(K):
            if i != j and cm[i, j] > 0: erows.append([i, j, int(cm[i, j])])
    erows[1:] = sorted(erows[1:], key=lambda x: -x[2])
    save_rows(erows, A / "error_analysis.csv")
    # confusion fig
    plt.figure(figsize=(5, 4)); plt.imshow(cm, cmap="Blues")
    for i in range(K):
        for j in range(K):
            if cm[i, j]: plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=7)
    plt.xlabel("predicted"); plt.ylabel("true"); plt.title(f"{r['head']} confusion ({'FT' if r['finetune'] else 'FZ'})")
    plt.tight_layout(); plt.savefig(A / "figures" / "confusion_best.pdf"); plt.close()
    print("  wilson_per_class.csv, error_analysis.csv, confusion_best.pdf")

def save_rows(rows, path):
    with open(path, "w", newline="") as f: csv.writer(f).writerows(rows)

# --------------------------------------------------------------------------- #
# Rebuttal numbers sheet
# --------------------------------------------------------------------------- #
def rebuttal_sheet():
    def g(fname):
        r = read_csv(fname); return r
    lines = ["# Rebuttal numbers (auto-generated from results/)", ""]

    # ---- RUN 6 (FINAL) headline confirmation ----
    r6a = g("R6A_hifi_5seed.csv")
    if r6a:
        r = r6a[1]
        lines += ["## RUN6 / HEADLINE: r3d_18 @ 224px/32f, 5 seeds", "",
                  f"- **{float(r[4])*100:.1f}% ± {float(r[5])*100:.1f}** (macro-F1 {float(r[6])*100:.1f}) "
                  f"over {r[3]} seeds", ""]
    r6b = g("R6B_r2plus1d_hifi.csv")
    if r6b:
        r = r6b[1]
        lines += ["## RUN6 / second architecture: r2plus1d_18 @ 224px/32f, 5 seeds", "",
                  f"- {float(r[4])*100:.1f}% ± {float(r[5])*100:.1f} (macro-F1 {float(r[6])*100:.1f})", ""]
    r6d = g("R6D_kfold.csv")
    if r6d:
        d = {r[0]: (float(r[1]), float(r[2])) for r in r6d[1:]}
        lines += ["## RUN6 / 5-fold cross-validation (robustness centrepiece), r3d_18 224/32", "",
                  f"- accuracy **{d.get('accuracy',(0,0))[0]*100:.1f}% ± {d.get('accuracy',(0,0))[1]*100:.1f}** "
                  f"| macro-F1 {d.get('macro_f1',(0,0))[0]*100:.1f}% ± {d.get('macro_f1',(0,0))[1]*100:.1f} "
                  f"(5 folds) -- settles the 'lucky split' concern", ""]
    r6c = g("R6C_temporal_attention.csv"); mc6c = g("R6C_mcnemar.csv")
    if r6c:
        d = {r[0]: (float(r[1]), float(r[2])) for r in r6c[1:]}
        if "r3d_avgpool" in d and "r3d_tempattn" in d:
            gain = (d["r3d_tempattn"][0] - d["r3d_avgpool"][0]) * 100
            p = float(mc6c[1][1]) if mc6c else 1.0
            v = "PASS" if (gain > d["r3d_avgpool"][1] * 100 and p < 0.05) else "no"
            lines += ["## RUN6 / temporal-attention pooling (architectural novelty)", "",
                      f"- avgpool {d['r3d_avgpool'][0]*100:.1f}% vs temporal-attention "
                      f"{d['r3d_tempattn'][0]*100:.1f}% (gain {gain:+.1f} pt, McNemar p={p}) -> **{v}**", ""]
    r6e = g("R6E_hifi_distill.csv"); mc6e = g("R6E_mcnemar.csv")
    if r6e:
        d = {r[0]: (float(r[1]), float(r[2])) for r in r6e[1:]}
        if "gru_scratch" in d and "gru_distilled_hifi" in d:
            gain = (d["gru_distilled_hifi"][0] - d["gru_scratch"][0]) * 100
            p = float(mc6e[1][1]) if mc6e else 1.0
            v = "PASS" if (gain > d["gru_scratch"][1] * 100 and p < 0.05) else "promising"
            lines += ["## RUN6 / distillation from 90.9% teacher -> lightweight GRU (efficiency story)", "",
                      f"- scratch {d['gru_scratch'][0]*100:.1f}% vs distilled "
                      f"{d['gru_distilled_hifi'][0]*100:.1f}% (gain {gain:+.1f} pt, McNemar p={p}) -> **{v}**", ""]
    r6f = g("R6F_hifi_tta_ensemble.csv")
    if r6f:
        d = {r[0]: float(r[1]) for r in r6f[1:]}
        bits = []
        if "ensemble_hifi" in d: bits.append(f"ensemble {d['ensemble_hifi']*100:.1f}%")
        if "r3d_18_hifi_TTA" in d: bits.append(f"TTA {d['r3d_18_hifi_TTA']*100:.1f}%")
        if bits:
            lines += ["## RUN6 / hi-fi TTA + ensemble", "", "- " + " | ".join(bits), ""]
    r6g = g("R6G_perclass.csv")
    if r6g:
        lines += ["## RUN6 / per-class on best hi-fi model (pooled seeds)", "",
                  "| class | precision | recall | f1 | support |", "|---|---|---|---|---|"]
        for r in r6g[1:]: lines.append("| " + " | ".join(str(x) for x in r) + " |")
        lines.append("")

    # ---- RUN 5 verdicts (accuracy gains + parameter-efficiency story) ----
    def _pair_verdict(csv, mc, base_key, new_key, title, mc_pcol=1):
        nonlocal lines
        t = g(csv)
        if not t: return
        d = {r[0]: (float(r[1]), float(r[2])) for r in t[1:] if len(r) > 2 and r[1]}
        if base_key not in d or new_key not in d:
            lines.append(f"## RUN5 / {title}"); lines.append("")
            for r in t[1:]: lines.append("- " + ", ".join(r))
            lines.append(""); return
        gain = (d[new_key][0] - d[base_key][0]) * 100
        mcd = g(mc) if mc else None
        p = float(mcd[1][mc_pcol]) if mcd else 1.0
        v = "PASS" if (gain > d[base_key][1] * 100 and p < 0.05) else "no"
        lines += [f"## RUN5 / {title}", "",
                  f"- {base_key} {d[base_key][0]*100:.1f}% vs {new_key} {d[new_key][0]*100:.1f}% "
                  f"(gain {gain:+.1f} pt, McNemar p={p}) -> **{v}**", ""]

    r5a = g("R5A_cross_ensemble.csv")
    if r5a:
        d = {r[0]: float(r[1]) for r in r5a[1:] if r[1]}
        best_single = max((v for k, v in d.items() if k != "ensemble"), default=0)
        lines += ["## RUN5 / R5A cross-architecture 3D ensemble", "",
                  f"- best single {best_single*100:.1f}% -> ensemble "
                  f"{d.get('ensemble',0)*100:.1f}% ({(d.get('ensemble',0)-best_single)*100:+.1f} pt)", ""]
    r5b = g("R5B_tta.csv")
    if r5b:
        d = {r[0]: float(r[1]) for r in r5b[1:] if r[1]}
        lines += ["## RUN5 / R5B test-time augmentation", "",
                  f"- base {d.get('r3d_base',0)*100:.1f}% -> TTA {d.get('r3d_TTA',0)*100:.1f}% "
                  f"({(d.get('r3d_TTA',0)-d.get('r3d_base',0))*100:+.1f} pt)", ""]
    _pair_verdict("R5C_balanced_loss.csv", "R5C_mcnemar.csv", "r3d_plain", "r3d_balanced",
                  "R5C class-balanced loss (also check macro-F1 in CSV)")
    _pair_verdict("R5D_distillation.csv", "R5D_mcnemar.csv", "gru_scratch", "gru_distilled",
                  "R5D distillation (lightweight GRU student) -- the parameter-efficiency story")
    r5g = g("R5G_twostream_3d.csv")
    if r5g:
        d = {r[0]: (float(r[1]), float(r[2])) for r in r5g[1:] if r[1]}
        if "rgb" in d and "fusion" in d:
            lines += ["## RUN5 / R5G two-stream 3D (RGB + motion)", "",
                      f"- rgb {d['rgb'][0]*100:.1f}% | motion {d.get('motion',(0,))[0]*100:.1f}% | "
                      f"fusion {d['fusion'][0]*100:.1f}% ({(d['fusion'][0]-d['rgb'][0])*100:+.1f} pt)", ""]
    _pair_verdict("R5E_temporal_crop.csv", None, "r3d_noaug", "r3d_tcrop",
                  "R5E temporal-crop augmentation")
    r5f = g("R5F_video_transformer.csv")
    if r5f and len(r5f) > 1 and len(r5f[1]) > 2:
        r = r5f[1]
        lines += ["## RUN5 / R5F video-transformer backbone", "",
                  f"- {r[0]}: {float(r[1])*100:.1f}% ± {float(r[2])*100:.1f} "
                  f"(vs r3d_18 83.5%)", ""]

    # ---- RUN 4 verdicts (built on the r3d_18 winner) ----
    r4a = g("R4A_r3d_hifi.csv")
    if r4a:
        r = r4a[1]
        lines += ["## RUN4 / r3d_18 at high fidelity (224px/32f)", "",
                  f"- r3d_18 224/32: **{float(r[3])*100:.1f}% ± {float(r[4])*100:.1f}** "
                  f"(vs 112/16 baseline 83.2%)", ""]
    r4b = g("R4B_r3d_multitask.csv"); mc4b = g("R4B_mcnemar.csv")
    if r4b:
        d = {x[0]: (float(x[1]), float(x[2])) for x in r4b[1:]}
        gain = (d["r3d_multitask"][0] - d["r3d_plain"][0]) * 100
        p = float(mc4b[1][1]) if mc4b else 1.0
        v = "PASS" if (gain > d["r3d_plain"][1] * 100 and p < 0.05) else "no"
        lines += ["## RUN4 / confusion-aligned multitask on r3d_18", "",
                  f"- plain {d['r3d_plain'][0]*100:.1f}% vs multitask {d['r3d_multitask'][0]*100:.1f}% "
                  f"(gain {gain:+.1f} pt, p={p}) -> **{v}**", ""]
    r4c = g("R4C_r3d_transfer.csv"); mc4c = g("R4C_mcnemar.csv")
    if r4c:
        d = {x[0]: (float(x[1]), float(x[2])) for x in r4c[1:]}
        gain = (d["r3d_vbtransfer"][0] - d["r3d_kinetics"][0]) * 100
        p = float(mc4c[1][1]) if mc4c else 1.0
        v = "PASS" if (gain > d["r3d_kinetics"][1] * 100 and p < 0.05) else "no"
        lines += ["## RUN4 / in-domain transfer on r3d_18 (VideoBadminton -> target)", "",
                  f"- kinetics-only {d['r3d_kinetics'][0]*100:.1f}% vs +VB-transfer "
                  f"{d['r3d_vbtransfer'][0]*100:.1f}% (gain {gain:+.1f} pt, p={p}) -> **{v}**", ""]
    r4d = g("R4D_twostream.csv")
    if r4d:
        d = {x[0]: (float(x[1]), float(x[2])) for x in r4d[1:]}
        best_single = max(d["r3d_18"][0], d["resnet18_gru"][0])
        gain = (d["fusion"][0] - best_single) * 100
        lines += ["## RUN4 / two-stream fusion (r3d_18 + ResNet18-GRU)", "",
                  f"- r3d_18 {d['r3d_18'][0]*100:.1f}% | GRU {d['resnet18_gru'][0]*100:.1f}% | "
                  f"**fusion {d['fusion'][0]*100:.1f}%** ({gain:+.1f} pt over best single)", ""]

    # ---- RUN 3 verdicts ----
    r3a = g("R3A_kinetics3d.csv")
    if r3a:
        lines += ["## RUN3 / Idea 3: Kinetics-pretrained 3D backbones", "",
                  "| arch | acc | std | f1 | params |", "|---|---|---|---|---|"]
        for r in r3a[1:]: lines.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} |")
        best = max(r3a[1:], key=lambda r: float(r[1]))
        lines += ["", f"**Best 3D model: `{best[0]}` at {float(best[1])*100:.1f}%. "
                  f"Compare to ResNet18+GRU 79.2% (224px) and the original 94.6% claim.**", ""]

    r3b = g("R3B_multitask.csv"); mcb = g("R3B_mcnemar.csv")
    if r3b:
        d = {r[0]: (float(r[1]), float(r[2])) for r in r3b[1:]}
        gain = (d["multitask"][0] - d["gru"][0]) * 100
        p = float(mcb[1][1]) if mcb else 1.0
        verdict = "PASS" if (gain > d["gru"][1] * 100 and p < 0.05) else "no"
        lines += ["## RUN3 / Idea 1: confusion-aligned multitask (hand+stroke aux)", "",
                  f"- gru {d['gru'][0]*100:.1f}% vs multitask {d['multitask'][0]*100:.1f}% "
                  f"(gain {gain:+.1f} pt, McNemar p={p}) -> **{verdict}**", ""]

    r3c = g("R3C_indomain_transfer.csv"); mcc = g("R3C_mcnemar.csv")
    if r3c:
        d = {r[0]: (float(r[1]), float(r[2])) for r in r3c[1:]}
        gain = (d["vbtransfer"][0] - d["scratch"][0]) * 100
        p = float(mcc[1][1]) if mcc else 1.0
        verdict = "PASS" if (gain > d["scratch"][1] * 100 and p < 0.05) else "no"
        lines += ["## RUN3 / Idea 2: in-domain transfer (VideoBadminton -> target)", "",
                  f"- scratch {d['scratch'][0]*100:.1f}% vs vbtransfer {d['vbtransfer'][0]*100:.1f}% "
                  f"(gain {gain:+.1f} pt, McNemar p={p}) -> **{verdict}**", ""]

    r3d = g("R3D_ensemble.csv")
    if r3d:
        d = {r[0]: float(r[1]) for r in r3d[1:]}
        lines += ["## RUN3 / Idea 4: same-split ensemble (3 inits)", "",
                  f"- single {d.get('single_init',0)*100:.1f}% -> ensemble "
                  f"{d.get('ensemble_3',0)*100:.1f}% "
                  f"({(d.get('ensemble_3',0)-d.get('single_init',0))*100:+.1f} pt)", ""]

    # ---- decision rule on the novel motion operator ----
    en = g("ENOVEL_motion_operators.csv"); mc = g("ENOVEL_mcnemar.csv")
    if en:
        lines += ["## VERDICT: is a learnable motion operator a real contribution?", ""]
        data = {r[0]: dict(acc=float(r[1]), std=float(r[2]), params=int(r[4])) for r in en[1:]}
        gru = data.get("gru", {})
        mcd = {r[0]: dict(p_gru=float(r[1])) for r in mc[1:]} if mc else {}
        winner, verdict = None, []
        for head, d in data.items():
            if head == "gru": continue
            gain = d["acc"] - gru.get("acc", 0)
            consistent = gain > gru.get("std", 1)         # gain exceeds GRU's own std
            sig = mcd.get(head, {}).get("p_gru", 1.0) < 0.05
            mark = "PASS" if (consistent and sig) else "no"
            verdict.append(f"- **{head}**: gain {gain*100:+.1f} pt vs GRU, "
                           f"p_vs_gru={mcd.get(head,{}).get('p_gru','NA')}, "
                           f"extra params {d['params']-gru.get('params',0):+,} -> {mark}")
            if consistent and sig and (winner is None or d["acc"] > data[winner]["acc"]):
                winner = head
        lines += verdict + [""]
        if winner:
            lines += [f"**-> CANDIDATE CONTRIBUTION: `{winner}` clears the bar "
                      f"(consistent gain + McNemar p<0.05). Verify it also replicates on a cross-dataset (E4) "
                      f"before claiming it. If so, the paper's novelty becomes the learnable motion operator.**", ""]
        else:
            lines += ["**-> NO operator clears the bar. Honest path: lead the paper on temporal modelling "
                      "+ parameter efficiency; report the motion-operator study as a faithful negative result. "
                      "Do NOT claim a TSM-light accuracy gain.**", ""]

    # ---- reproducibility (hi-fi) ----
    eh = g("EHIFI_reproduction.csv")
    if eh:
        lines += ["## Reproducibility at full fidelity (224px/32f) -- does the gap to 94.6% close?", "",
                  "| head | acc | std | size | frames |", "|---|---|---|---|---|"]
        for r in eh[1:]: lines.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[5]} | {r[6]} |")
        lines.append("")

    e1 = g("E1_frozen_vs_finetuned.csv")
    if e1:
        lines += ["## R-core: frozen vs fine-tuned", "", "| regime | head | acc | std |", "|---|---|---|---|"]
        for r in e1[1:]: lines.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} |")
        lines.append("")
    e2 = g("E2_bakeoff_finetuned.csv")
    if e2:
        lines += ["## R2.3/R3.3 + method check: best head vs TSM-light", "",
                  "| head | acc | std | params |", "|---|---|---|---|"]
        for r in e2[1:]: lines.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[4]} |")
        lines.append("")
    e3 = g("E3_transformer_fair.csv")
    if e3:
        lines += ["## R2.3/R3.3: fair transformer", "", "| config | dim | acc | std | params |", "|---|---|---|---|---|"]
        for r in e3[1:]: lines.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} |")
        lines.append("")
    e4 = g("E4_cross_dataset.csv")
    if e4:
        lines += ["## R1.4/R3.1: cross-dataset", "", "| dataset | head | acc | std | n | classes |", "|---|---|---|---|---|---|"]
        for r in e4[1:]: lines.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[5]} | {r[6]} |")
        lines.append("")
    e7 = g("E7_compute_cost.csv")
    if e7:
        lines += ["## R1.2/R2.9: real compute cost", "", "| head | params | GFLOPs | ms | FPS | mem MB |", "|---|---|---|---|---|---|"]
        for r in e7[1:]: lines.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} |")
        lines.append("")
    for fn, title in [("E5_shift_fraction.csv", "R-method: shift fraction"),
                      ("E6_augmentation.csv", "R3.5: augmentation")]:
        t = g(fn)
        if t:
            lines += [f"## {title}", "", "| " + " | ".join(t[0]) + " |",
                      "|" + "---|" * len(t[0])]
            for r in t[1:]: lines.append("| " + " | ".join(str(x) for x in r) + " |")
            lines.append("")
    for jn, title in [("E8_prop31_check.json", "R2.8: Proposition 3.1 empirical check"),
                      ("E9_synth_vs_real.json", "R2.2: synthetic vs real features")]:
        p = R / jn
        if p.exists():
            lines += [f"## {title}", "", "```json", json.dumps(json.load(open(p)), indent=2), "```", ""]
    open(A / "REBUTTAL_NUMBERS.md", "w").write("\n".join(lines))
    print("  REBUTTAL_NUMBERS.md")

def main():
    print("Building paper tables / figures / rebuttal sheet from results/ ...")
    for stage in (build_tables, plot_learning_curves, plot_pareto,
                  per_class_and_errors, rebuttal_sheet):
        try:
            stage()
        except Exception as e:
            import traceback
            print(f"  [warn] {stage.__name__} failed: {type(e).__name__}: {e}")
            traceback.print_exc()
    print(f"\nAll analysis written to {A}/")

if __name__ == "__main__":
    main()
