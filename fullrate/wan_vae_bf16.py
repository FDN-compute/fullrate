"""The Wan video VAE on our kernels. Same weights and same maths, but data stays channels-last [T,H,W,C] from start to end,
padding is done inside the convolution, and each layer's input is written once, straight behind the two frames it must remember."""
import torch, torch.nn.functional as F
from . import fdn_vae
new=lambda *s: torch.empty(s,dtype=torch.bfloat16,device="cuda")
last=lambda w: w.contiguous(memory_format=torch.channels_last_3d if w.dim()==5 else torch.channels_last)
class FastVAE:
    def __init__(s,vae):  # vae: Wan2pt1VAEInterface
        s.v=vae.model; s.m=vae.model.model; s.w={}
        for n in s.m.modules():
            if isinstance(n,(torch.nn.Conv3d,torch.nn.Conv2d)): s.w[n]=last(n.weight.data)
            elif type(n).__name__=="RMS_norm": s.w[n]=(n.gamma.data.float().flatten()*n.scale).contiguous()
    def conv(s,c,x,pad=(0,1,1),stride=1): return F.conv3d(x[None].permute(0,4,1,2,3),s.w[c],c.bias,padding=pad,stride=stride)[0].permute(1,2,3,0).contiguous()
    def flat(s,c,x,pad=1,stride=1): return F.conv2d(x.permute(0,3,1,2),s.w[c],c.bias,padding=pad,stride=stride).permute(0,2,3,1).contiguous()
    def past(s,c,t,h,w,n):  # room for t frames behind the 2 remembered ones
        b=new(t+2,h,w,n)
        if c in s.mem: b[:2]=s.mem[c]
        else: b[:2]=0
        return b
    def causal(s,c,b,pad=(0,1,1)): s.mem[c]=b[-2:].clone(); return s.conv(c,b,pad)
    def first(s,c,x): b=s.past(c,*x.shape); b[2:]=x; return s.causal(c,b)
    def norm_conv(s,n,c,x): b=s.past(c,*x.shape); fdn_vae.norm_act(x,b[2:],s.w[n],True); return s.causal(c,b)
    def res(s,r,x):
        q=r.residual; y=s.norm_conv(q[3],q[6],s.norm_conv(q[0],q[2],x)); return y.add_(x if isinstance(r.shortcut,torch.nn.Identity) else s.conv(r.shortcut,x,0))
    def attn(s,a,x):
        t,h,w,c=x.shape; y=new(t,h,w,c); fdn_vae.norm_act(x,y,s.w[a.norm],False)
        q,k,v=s.flat(a.to_qkv,y,0).view(t,1,h*w,3*c).chunk(3,-1); return s.flat(a.proj,F.scaled_dot_product_attention(q,k,v).reshape(t,h,w,c),0).add_(x)
    def up(s,r,x):
        t,h,w,c=x.shape
        if r.mode=="upsample3d":
            if r in s.seen: b=s.past(r.time_conv,*x.shape); b[2:]=x; x=s.causal(r.time_conv,b,0); t*=2
            s.seen.add(r)
        y=new(t,2*h,2*w,c); fdn_vae.up2(x,y); return s.flat(r.resample[1],y)
    def down(s,r,x):
        x=s.flat(r.resample[1],F.pad(x,(0,0,0,1,0,1)),0,2)
        if r.mode=="downsample3d":
            old=s.mem.get(r); s.mem[r]=x[-1:].clone()
            if old is not None: x=s.conv(r.time_conv,torch.cat([old,x]),0,(2,1,1))
        return x
    def layer(s,l,x):
        n=type(l).__name__; return s.res(l,x) if n=="ResidualBlock" else s.attn(l,x) if n=="AttentionBlock" else s.up(l,x) if l.mode.startswith("up") else s.down(l,x)
    def start(s): s.mem={}; s.seen=set()
    @torch.no_grad()
    def decode(s,z):  # [1,16,t,h,w] -> [1,3,1+4(t-1),8h,8w], float32
        s.start(); d=s.m.decoder; m,k=(i.view(1,-1,1,1,1) for i in s.v.scale); z=z.to(torch.bfloat16)/k+m
        z=s.conv(s.m.conv2,z[0].permute(1,2,3,0).contiguous(),0); T,H,W,_=z.shape; out=torch.empty(1,3,1+4*(T-1),8*H,8*W,device="cuda"); at=0
        for i in range(T):
            x=s.first(d.conv1,z[i:i+1])
            for l in (*d.middle,*d.upsamples): x=s.layer(l,x)
            x=s.norm_conv(d.head[0],d.head[2],x); out[0,:,at:at+len(x)]=x.permute(3,0,1,2); at+=len(x)
        s.start(); return out
    @torch.no_grad()
    def encode(s,x):  # [1,3,1+4n,H,W] -> [1,16,1+n,H/8,W/8], float32
        s.start(); e=s.m.encoder; f=x[0].permute(1,2,3,0).to(torch.bfloat16).contiguous(); r=[]
        for i in range(1+(len(f)-1)//4):
            y=s.first(e.conv1,f[:1] if i==0 else f[4*i-3:4*i+1])
            for l in (*e.downsamples,*e.middle): y=s.layer(l,y)
            r.append(s.norm_conv(e.head[0],e.head[2],y))
        mu=s.conv(s.m.conv1,torch.cat(r),0)[...,:16].permute(3,0,1,2)[None]; m,k=(i.view(1,-1,1,1,1) for i in s.v.scale); s.start(); return ((mu-m)*k).float()
