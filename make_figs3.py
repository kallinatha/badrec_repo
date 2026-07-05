import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np, json, glob
plt.rcParams.update({'font.family':'serif','font.size':10})
FIG='figures/'
names=['BD','BNS','FC','FD','FL','FNS']
# real pooled confusion from verified preds
ta=[(np.array(json.load(open(f))['ytrue']),np.array(json.load(open(f))['preds'])) for f in sorted(glob.glob('results/preds/R6C_r3d_tempattn_s*.json'))]
yt=np.concatenate([x[0] for x in ta]); yp=np.concatenate([x[1] for x in ta])
M=np.zeros((6,6),int)
for t,p in zip(yt,yp): M[t,p]+=1
Mn=M/M.sum(1,keepdims=True)
# FIG 4 confusion
fig,ax=plt.subplots(figsize=(5.4,4.6))
im=ax.imshow(Mn,cmap='Reds',vmin=0,vmax=1)
ax.set_xticks(range(6)); ax.set_yticks(range(6)); ax.set_xticklabels(names); ax.set_yticklabels(names)
ax.set_xlabel('Predicted'); ax.set_ylabel('True')
for i in range(6):
    for j in range(6):
        if Mn[i,j]>0.005: ax.text(j,i,f'{Mn[i,j]:.2f}',ha='center',va='center',color='white' if Mn[i,j]>0.5 else '#333',fontsize=8)
ax.set_title('Temporal-attention model: row-normalised confusion',fontsize=10)
cb=plt.colorbar(im,fraction=0.046,pad=0.04); cb.set_label('Rate',fontsize=8)
plt.tight_layout(); plt.savefig(FIG+'confusion_v2.pdf',bbox_inches='tight'); plt.savefig('/tmp/f4.png',dpi=105,bbox_inches='tight')
print("fig4 done")
# FIG 5 per-class + distillation
P=[];R=[];F=[]
for k in range(6):
    tp=M[k,k]; fp=M[:,k].sum()-tp; fn=M[k,:].sum()-tp
    p=tp/(tp+fp); r=tp/(tp+fn); P.append(p);R.append(r);F.append(2*p*r/(p+r))
fig,(ax1,ax2)=plt.subplots(1,2,figsize=(10,3.9),gridspec_kw={'width_ratios':[1.7,1]})
x=np.arange(6); w=0.26
ax1.bar(x-w,P,w,label='Precision',color='#6fa86f',edgecolor='#333',lw=0.7)
ax1.bar(x,R,w,label='Recall',color='#e6a35c',edgecolor='#333',lw=0.7)
ax1.bar(x+w,F,w,label='F$_1$',color='#c0504d',edgecolor='#333',lw=0.7)
ax1.set_xticks(x); ax1.set_xticklabels(names); ax1.set_ylim(0.75,1.01); ax1.set_ylabel('Score')
ax1.legend(fontsize=8,ncol=3,loc='lower center'); ax1.set_title('Per-class precision / recall / F$_1$ (temporal attention)',fontsize=9.5)
ax1.grid(axis='y',ls=':',alpha=0.4)
dm=['GRU\nfrom scratch','GRU\ndistilled']; da=[71.0,73.4]; de=[0.3,2.5]
ax2.bar(dm,da,yerr=de,capsize=5,color=['#9aa7b1','#4f81bd'],edgecolor='#333',lw=1.0)
for i,(v,e) in enumerate(zip(da,de)): ax2.text(i,v+e+0.3,f'{v:.1f}',ha='center',fontweight='bold')
ax2.set_ylim(66,78); ax2.set_ylabel('Test accuracy (%)'); ax2.set_title('Distilled student\n(11.8M params, $p{=}0.14$)',fontsize=9)
ax2.grid(axis='y',ls=':',alpha=0.4)
plt.tight_layout(); plt.savefig(FIG+'perclass_distill_v2.pdf',bbox_inches='tight'); plt.savefig('/tmp/f5.png',dpi=105,bbox_inches='tight')
print("fig5 done")
# FIG 6 shift-fraction ablation (the bridge from TSM)
fig,ax=plt.subplots(figsize=(5.2,3.6))
k=['1/32','1/16','1/8','1/4']; acc=[72.22,72.82,74.01,70.44]; err=[0.74,0.56,1.96,1.48]
ax.errorbar(range(4),acc,yerr=err,marker='o',capsize=4,color='#4f81bd',lw=1.5,ms=7)
ax.axvline(2,ls=':',color='#c0504d',alpha=0.6); ax.text(2,73.0,'  selected\n  $\\kappa{=}1/8$',color='#c0504d',fontsize=8)
ax.set_xticks(range(4)); ax.set_xticklabels(k); ax.set_xlabel('Shift fraction $\\kappa$'); ax.set_ylabel('Accuracy (%)')
ax.set_title('Temporal-shift fraction study (low-res GRU stage)',fontsize=9.5); ax.grid(ls=':',alpha=0.4)
plt.tight_layout(); plt.savefig(FIG+'shift_fraction_v2.pdf',bbox_inches='tight'); plt.savefig('/tmp/f6.png',dpi=105,bbox_inches='tight')
print("fig6 done")
