import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'font.family':'serif','font.size':10})
FIG='figures/'

# ===== FIG 2: design progression / family comparison (verified numbers) =====
# low-res family is the bridge; hi-fi 3D + attention is the destination
fig,ax=plt.subplots(figsize=(8.4,4.3))
models=['CNN\n(mean pool)','ResNet-18\n+GRU+shift','MViT-v2-S\n(matched)','r3d-18\n(hi-fi)','r2plus1d-18\n(hi-fi)','r3d-18 +\ntemporal attn']
acc=[63.8,71.8,83.7,88.7,89.6,91.9]; err=[1.7,1.9,1.2,4.9,1.4,2.8]
colors=['#9aa7b1','#8497b0','#e6a35c','#6fa86f','#6fa86f','#c0504d']
x=np.arange(len(models))
ax.bar(x,acc,yerr=err,capsize=4,color=colors,edgecolor='#333',lw=1.0,error_kw=dict(ecolor='#444',lw=1.2))
for i,(a,e) in enumerate(zip(acc,err)): ax.text(i,a+e+0.7,f'{a:.1f}',ha='center',fontsize=9,fontweight='bold')
ax.set_xticks(x); ax.set_xticklabels(models,fontsize=8.0)
ax.set_ylabel('Test accuracy (%)'); ax.set_ylim(55,99)
ax.axhline(91.9,ls=':',color='#c0504d',lw=1,alpha=0.6)
ax.set_title('Architectural progression: 2D$\\,\\to\\,$3D$\\,\\to\\,$3D with temporal attention',fontsize=10)
ax.grid(axis='y',ls=':',alpha=0.4)
import matplotlib.patches as mp
leg=[mp.Patch(fc='#9aa7b1',label='2D / recurrent (low-res)'),mp.Patch(fc='#e6a35c',label='Transformer (param-matched)'),mp.Patch(fc='#6fa86f',label='3D conv. (hi-fi, global pool)'),mp.Patch(fc='#c0504d',label='Proposed (3D + attention)')]
ax.legend(handles=leg,fontsize=7.6,loc='upper left',framealpha=0.92)
plt.tight_layout(); plt.savefig(FIG+'family_v2.pdf',bbox_inches='tight'); plt.savefig('/tmp/f2.png',dpi=105,bbox_inches='tight')
print("fig2 done")

# ===== FIG 3: temporal attention vs global pool (paired McNemar) =====
fig,(ax1,ax2)=plt.subplots(1,2,figsize=(9,3.8),gridspec_kw={'width_ratios':[1,1.15]})
m=['Global\naverage pool','Temporal\nattention']; a=[88.7,91.9]; e=[4.9,2.8]
ax1.bar(m,a,yerr=e,capsize=5,color=['#6fa86f','#c0504d'],edgecolor='#333',lw=1.1)
for i,(v,ee) in enumerate(zip(a,e)): ax1.text(i,v+ee+0.4,f'{v:.1f}',ha='center',fontweight='bold')
ax1.set_ylabel('Test accuracy (%)'); ax1.set_ylim(80,98)
ax1.annotate('+3.2 pt',xy=(1,91.9),xytext=(0.5,95.7),ha='center',fontsize=10,color='#c0504d',arrowprops=dict(arrowstyle='->',color='#c0504d'))
ax1.set_title('Accuracy (r3d-18, 5 seeds)',fontsize=9.5); ax1.grid(axis='y',ls=':',alpha=0.4)
cats=['Attention corrects\n(global wrong)','Global corrects\n(attention wrong)']; vals=[44,17]
ax2.barh(cats,vals,color=['#c0504d','#6fa86f'],edgecolor='#333',lw=1.1)
for i,v in enumerate(vals): ax2.text(v+0.6,i,str(v),va='center',fontweight='bold')
ax2.set_xlabel('Discordant clips'); ax2.set_xlim(0,52)
ax2.set_title('McNemar paired test\n$b{=}44,\\ c{=}17,\\ \\chi^2{=}11.1,\\ p{=}9{\\times}10^{-4}$',fontsize=9)
ax2.invert_yaxis()
plt.tight_layout(); plt.savefig(FIG+'attention_v2.pdf',bbox_inches='tight'); plt.savefig('/tmp/f3.png',dpi=105,bbox_inches='tight')
print("fig3 done")
