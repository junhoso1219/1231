import math, torch, torch.nn as nn, torch.nn.functional as F
from einops import rearrange

def sigma_embedding(sigma, dim):
    half = dim//2
    freqs = torch.exp(-math.log(10000.0)*torch.arange(0,half,device=sigma.device)/half)
    x = sigma.unsqueeze(-1)*freqs
    emb = torch.cat([torch.sin(x), torch.cos(x)], dim=-1)
    if dim%2==1: emb = torch.cat([emb, torch.zeros_like(emb[...,:1])], dim=-1)
    return emb

class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, emb_ch, drop=0.0):
        super().__init__()
        self.in_layers = nn.Sequential(nn.GroupNorm(32,in_ch), nn.SiLU(), nn.Conv2d(in_ch,out_ch,3,padding=1))
        self.emb = nn.Sequential(nn.SiLU(), nn.Linear(emb_ch,out_ch))
        self.out_layers = nn.Sequential(nn.GroupNorm(32,out_ch), nn.SiLU(), nn.Dropout(drop), nn.Conv2d(out_ch,out_ch,3,padding=1))
        self.skip = nn.Conv2d(in_ch,out_ch,1) if in_ch!=out_ch else nn.Identity()
    def forward(self, x, e):
        h = self.in_layers(x); h = h + self.emb(e).unsqueeze(-1).unsqueeze(-1); h = self.out_layers(h); return h + self.skip(x)

class Attn(nn.Module):
    def __init__(self, ch, heads=4):
        super().__init__(); self.nh=heads
        self.norm=nn.GroupNorm(32,ch); self.qkv=nn.Conv2d(ch,3*ch,1); self.proj=nn.Conv2d(ch,ch,1)
    def forward(self,x):
        b,c,h,w=x.shape; x0=x; x=self.norm(x); q,k,v=self.qkv(x).chunk(3,1)
        q=q.view(b,self.nh,c//self.nh,h*w); k=k.view(b,self.nh,c//self.nh,h*w); v=v.view(b,self.nh,c//self.nh,h*w)
        attn=(q.transpose(-2,-1)@k)/math.sqrt(c//self.nh); attn=attn.softmax(-1)
        out=(attn@v.transpose(-2,-1)).transpose(-2,-1).reshape(b,c,h,w); return x0+self.proj(out)

class UNet(nn.Module):
    def __init__(self, in_ch=3, base=128, ch_mult=(1,2,2,2), res_blocks=2, with_attn=(False,True,True,False), emb_ch=256, drop=0.0):
        super().__init__(); self.emb = nn.Sequential(nn.Linear(1,emb_ch), nn.SiLU(), nn.Linear(emb_ch,emb_ch))
        self.in_conv = nn.Conv2d(in_ch, base, 3, padding=1); chs=[base]; c=base; downs=[]
        for i,m in enumerate(ch_mult):
            oc=base*m
            for _ in range(res_blocks):
                downs += [ResBlock(c,oc,emb_ch,drop)]; c=oc; 
                if with_attn[i]: downs+=[Attn(c)]
            if i!=len(ch_mult)-1: downs += [nn.Conv2d(c,c,3,2,1)]
            chs.append(c)
        self.down=nn.ModuleList(downs); self.mid=nn.ModuleList([ResBlock(c,c,emb_ch,drop), Attn(c), ResBlock(c,c,emb_ch,drop)])
        ups=[]; 
        for i,m in list(enumerate(ch_mult))[::-1]:
            oc=base*m
            for _ in range(res_blocks+1):
                ups += [ResBlock(chs.pop()+c, oc, emb_ch, drop)]; c=oc; 
                if with_attn[i]: ups += [Attn(c)]
            if i!=0: ups += [nn.ConvTranspose2d(c,c,4,2,1)]
        self.up=nn.ModuleList(ups); self.out=nn.Sequential(nn.GroupNorm(32,c), nn.SiLU(), nn.Conv2d(c,in_ch,3,padding=1))
    def forward(self, x, sigma):
        x=self.in_conv(x); e=self.emb(sigma.view(-1,1)); hs=[x]
        for m in self.down: x = m(x,e) if isinstance(m,ResBlock) else m(x); hs.append(x)
        for m in self.mid: x = m(x,e) if isinstance(m,ResBlock) else m(x)
        for m in self.up: x = torch.cat([x, hs.pop()],1) if isinstance(m,ResBlock) else m(x); x = m(x,e) if isinstance(m,ResBlock) else x
        return self.out(x)
