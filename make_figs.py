import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import numpy as np, json, glob
plt.rcParams.update({'font.family':'serif','font.size':9})
FIG='figures/'

# ============ FIG 1: ARCHITECTURE (progression CNN-TSM -> 3D + temporal attention) ============
fig, ax = plt.subplots(figsize=(11, 5.4)); ax.set_xlim(0,100); ax.set_ylim(0,52); ax.axis('off')
def box(x,y,w,h,label,fc,ec='#333',fs=8.3,lw=1.2,tc='black'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.15,rounding_size=0.6",fc=fc,ec=ec,lw=lw,zorder=2))
    ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=fs,color=tc,zorder=3)
def arrow(x1,y1,x2,y2,lw=1.4,col='#222',style='-|>'):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle=style,mutation_scale=12,lw=lw,color=col,zorder=1))
# main pipeline (top)
y0=35
for i,dx in enumerate([0,1.0,2.0]):
    ax.add_patch(Rectangle((3+dx,y0+dx*0.7),9,9,fc='#dfeaf5',ec='#557',lw=1,zorder=2-i*0.1))
ax.text(8.5,y0-2.6,'Clip $V$\n32 frames, $224^2$',ha='center',va='top',fontsize=8)
arrow(15,y0+5,21,y0+5)
box(21,y0,15,11,'3D ResNet\nbackbone $\\Phi$\n(Kinetics-400)','#cfe8d4',fs=8.3)
arrow(36,y0+5,42,y0+5)
for i,dx in enumerate([0,0.9,1.8]):
    ax.add_patch(Rectangle((42+dx,y0+dx*0.6),8,9,fc='#f3e2c7',ec='#a86',lw=1,zorder=2-i*0.1))
ax.text(47,y0-2.6,'Feature volume\n$C{\\times}T\'{\\times}H\'{\\times}W\'$',ha='center',va='top',fontsize=8)
arrow(53,y0+5,59,y0+5)
box(59,y0,15,11,'Per-step\nspatial pool\n$z_\\tau\\in\\mathbb{R}^{C}$','#e7d7ef',fs=8.3)
arrow(74,y0+5,80,y0+5)
box(80,y0,16,11,'Temporal\nattention head','#f6d2d2',fs=8.6,lw=1.7,ec='#c44')
ax.annotate('',xy=(88,22),xytext=(88,34.5),arrowprops=dict(arrowstyle='-',ls=':',color='#c44',lw=1.2))
# inset detail
yb=8.5
ax.add_patch(FancyBboxPatch((40,yb-2.0),56,18,boxstyle="round,pad=0.2",fc='#fcf5f5',ec='#c44',lw=1.3,ls='--',zorder=0))
ax.text(68,yb+14.6,'Temporal-attention pooling head',ha='center',fontsize=9,color='#c44',style='italic')
for i in range(5):
    ax.add_patch(Rectangle((43+i*3.0,yb+9),2.4,4,fc='#e7d7ef',ec='#85a',lw=0.9))
ax.text(43+7.5,yb+8.0,'$z_1\\dots z_{T\'}$',ha='center',va='top',fontsize=8)
arrow(58.5,yb+11,62,yb+11)
box(62,yb+8,12.5,6,'score $a_\\tau$\n$w_2^{\\!\\top}\\tanh(W_1 z_\\tau{+}b_1)$','#fff3cf',fs=6.6)
arrow(74.5,yb+11,78,yb+11)
box(78,yb+8,9,6,'softmax\n$\\alpha_\\tau$','#fff3cf',fs=7.3)
arrow(82.5,yb+8,82.5,yb+4.6)
box(74.5,yb-0.4,16,4.6,'$\\bar z=\\sum_\\tau \\alpha_\\tau z_\\tau$','#ffe6cc',fs=8)
arrow(74.5,yb+1.9,70.5,yb+1.9)
box(58,yb-0.4,12.5,4.6,'FC + softmax\n6 classes','#d7e3f7',fs=7.3)
ax.text(64.2,yb-2.4,'$\\hat p$',ha='center',va='top',fontsize=9)
axx=np.linspace(0,1,40); w=np.exp(-((axx-0.62)**2)/0.012); w/=w.max()
ax.plot(43+axx*13.5, yb+2.2+w*3.8, color='#85a', lw=1.4)
ax.text(43+7.0, yb+0.5,'learned weights peak near contact (illustrative)',ha='center',va='top',fontsize=6.0,color='#666',style='italic')
plt.tight_layout(); plt.savefig(FIG+'architecture_v2.pdf',bbox_inches='tight'); plt.savefig('/tmp/f1.png',dpi=105,bbox_inches='tight')
print("fig1 architecture done")
