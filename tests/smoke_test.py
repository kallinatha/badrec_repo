"""Standalone smoke test of model architecture: param counts + fwd/bwd on dummy data (CPU)."""
import torch, torch.nn as nn, torchvision

class TSMlight(nn.Module):
    def __init__(self, offsets=((1,8),)): super().__init__(); self.offsets=offsets
    def forward(self,x):
        o=x.clone(); D=x.shape[2]; base=0
        for step,frac in self.offsets:
            n=D//frac
            o[:,step:,base:base+n]=x[:,:-step,base:base+n]; base+=n
            o[:,:-step,base:base+n]=x[:,step:,base:base+n]; base+=n
        return o
class GatedShift(nn.Module):
    def __init__(s,D): super().__init__(); s.g=nn.Parameter(torch.zeros(D))
    def forward(s,x):
        sh=torch.zeros_like(x); sh[:,1:]=x[:,:-1]; g=torch.sigmoid(s.g); return (1-g)*x+g*sh
class AttnPool(nn.Module):
    def __init__(s,H): super().__init__(); s.w=nn.Linear(H,1)
    def forward(s,o): a=torch.softmax(s.w(o).squeeze(-1),1).unsqueeze(-1); return (o*a).sum(1)

class BadRec(nn.Module):
    def __init__(self, head, num_classes, finetune_backbone=True, gru_hidden=256, transformer_dim=None, tsm_offsets=((1,8),)):
        super().__init__()
        bb=torchvision.models.resnet18(weights=None); self.feat_dim=bb.fc.in_features; bb.fc=nn.Identity()
        self.backbone=bb; self.finetune=finetune_backbone
        if not finetune_backbone:
            for p in self.backbone.parameters(): p.requires_grad=False
        self.head=head; D,H=self.feat_dim,gru_hidden; self.pre=None; self.attn=None; self.transformer=None
        if head=="cnn": self.classifier=nn.Linear(D,num_classes)
        elif head in ("gru","hybrid","bigru","bigru_tsm","attn","multishift","gatedshift"):
            if head in ("hybrid","bigru_tsm"): self.pre=TSMlight(tsm_offsets)
            if head=="multishift": self.pre=TSMlight(((1,8),(2,16)))
            if head=="gatedshift": self.pre=GatedShift(D)
            bi=head in ("bigru","bigru_tsm"); self.gru=nn.GRU(D,H,batch_first=True,bidirectional=bi)
            od=H*(2 if bi else 1)
            if head=="attn": self.attn=AttnPool(od)
            self.classifier=nn.Linear(od,num_classes)
        elif head=="transformer":
            dim=transformer_dim or 256; self.in_proj=nn.Linear(D,dim)
            enc=nn.TransformerEncoderLayer(d_model=dim,nhead=4,dim_feedforward=dim*4,batch_first=True,dropout=0.1)
            self.transformer=nn.TransformerEncoder(enc,num_layers=2); self.classifier=nn.Linear(dim,num_classes)
    def encode(self,x):
        B,T=x.shape[:2]; x=x.flatten(0,1)
        f=self.backbone(x) if self.finetune else self.backbone(x).detach()
        return f.view(B,T,-1)
    def forward(self,x):
        f=self.encode(x)
        if self.head=="cnn": return self.classifier(f.mean(1))
        if self.transformer is not None: return self.classifier(self.transformer(self.in_proj(f)).mean(1))
        if self.pre is not None: f=self.pre(f)
        o,_=self.gru(f)
        if self.attn is not None: return self.classifier(self.attn(o))
        return self.classifier(o[:,-1])

def headparams(m): return sum(p.numel() for n,p in m.named_parameters() if not n.startswith('backbone'))
def allparams(m): return sum(p.numel() for p in m.parameters())

x=torch.randn(2,16,3,112,112)
print(f"{'head':12s} {'fwd shape':12s} {'head params':>12s} {'total params':>13s}")
for head in ['cnn','gru','hybrid','bigru','bigru_tsm','attn','multishift','gatedshift','transformer']:
    dim=384 if head=='transformer' else None
    m=BadRec(head,6,finetune_backbone=True,transformer_dim=dim)
    out=m(x); loss=out.sum(); loss.backward()  # fwd+bwd
    print(f"{head:12s} {str(tuple(out.shape)):12s} {headparams(m):>12,} {allparams(m):>13,}")

# verify GRU head param count matches paper's 592,902 (6-class, hidden 256)
m=BadRec('gru',6,finetune_backbone=False)
gru_head = sum(p.numel() for n,p in m.named_parameters() if n.startswith(('gru','classifier')))
print(f"\nGRU+classifier params (6-class, H=256): {gru_head:,}  (paper reports 592,902)")
print("Match!" if gru_head==592902 else f"Diff: {gru_head-592902}")

# ---- novel heads (added for the cluster run) ----
print("\n=== Novel motion-operator heads ===")
import torch.nn as _nn
class TempConv(_nn.Module):
    def __init__(s,D,k=3):
        super().__init__(); s.conv=_nn.Conv1d(D,D,k,padding=k//2,groups=D,bias=False)
        _nn.init.zeros_(s.conv.weight); s.conv.weight.data[:,:,k//2]=1.0
    def forward(s,x): return s.conv(x.transpose(1,2)).transpose(1,2)
class GatedTempDiff(_nn.Module):
    def __init__(s,D): super().__init__(); s.g=_nn.Parameter(torch.full((D,),-2.0))
    def forward(s,x):
        p=torch.zeros_like(x); p[:,1:]=x[:,:-1]; return x+torch.sigmoid(s.g)*(x-p)
class MultiScaleTD(_nn.Module):
    def __init__(s,D): super().__init__(); s.proj=_nn.Linear(3*D,D)
    def forward(s,x):
        p1=torch.zeros_like(x);p1[:,1:]=x[:,:-1];p2=torch.zeros_like(x);p2[:,2:]=x[:,:-2]
        return s.proj(torch.cat([x,x-p1,x-p2],-1))

# extend BadRec inline for the four new heads
def build(head):
    m=BadRec('gru',6,finetune_backbone=True)  # base
    return m
# Instead, re-test via the real class by monkeypatching its constructor is complex;
# just verify the module math + a GRU input-dim variant for diffgru:
x=torch.randn(2,16,512)
for name,mod in [('tempconv',TempConv(512)),('gatedtd',GatedTempDiff(512)),('mstd',MultiScaleTD(512))]:
    y=mod(x); assert y.shape==x.shape, (name,y.shape)
    p=sum(t.numel() for t in mod.parameters())
    print(f"  {name:10s} preserves shape {tuple(y.shape)}, +{p:,} params")
# diffgru: input becomes 1024-d
g=_nn.GRU(1024,256,batch_first=True)
prev=torch.zeros_like(x); prev[:,1:]=x[:,:-1]
xd=torch.cat([x,x-prev],-1); o,_=g(xd)
print(f"  diffgru    GRU(1024,256) out {tuple(o.shape)}, GRU params {sum(t.numel() for t in g.parameters()):,}")
print("NOVEL HEADS OK")
