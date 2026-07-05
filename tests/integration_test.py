"""Integration test: exercise the real train/eval/McNemar path on local data, CPU, tiny."""
import sys, types
# stub ensure_packages to avoid pip during import
import builtins
src = open('badrec_experiments.py').read()
src = src.replace(chr(10)+'ensure_packages()'+chr(10), chr(10)+'pass'+chr(10))
mod = types.ModuleType('be'); mod.__dict__['__name__']='be'
exec(compile(src, 'badrec_experiments.py', 'exec'), mod.__dict__)

# shrink config for a fast CPU smoke run
mod.CONFIG['EPOCHS_FT']=1; mod.CONFIG['EPOCHS_FROZEN']=1
mod.CONFIG['SEEDS']=[0]; mod.CONFIG['BATCH']=8

# point at local already-extracted ORIGINAL videos
items, classes = mod.scan_dataset('/home/claude/orig_extract')
# tiny subset: 8 clips per class
from collections import defaultdict
byc=defaultdict(list)
for p,l in items: byc[l].append((p,l))
small=[]
for l,v in byc.items(): small+=v[:25]
print(f"Test subset: {len(small)} clips, {len(classes)} classes")

# run one frozen head end-to-end (fast on CPU)
r = mod.run_head('hybrid', small, len(classes), seed=0, finetune=False, capture_curve=True)
print(f"run_head OK: head={r['head']} acc={r['acc']:.3f} params={r['params']:,} epochs_hist={len(r['history'])}")

# exact McNemar between two heads on same split
r2 = mod.run_head('gru', small, len(classes), seed=0, finetune=False)
p,b,c = mod.mcnemar(r['ytrue'], r['preds'], r2['preds'])
print(f"McNemar hybrid-vs-gru: p={p:.3f} b={b} c={c}")

# wilson
lo,hi = mod.wilson_ci(15,19)
print(f"Wilson(15/19)=[{lo:.3f},{hi:.3f}]")
print("INTEGRATION TEST PASSED")
