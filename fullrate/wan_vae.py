"""The Wan video VAE on our own convolution. Data is fp16 (11 bits of precision against bf16's 8) and channels-last [T,H,W,C] from start to end.
decode_to(z, sink) hands over finished frames while later ones are still being made."""
import torch, torch.nn.functional as F
from . import fdn_conv, fdn_vae
hf=torch.float16; new=lambda *s: torch.empty(s,dtype=hf,device="cuda"); last=lambda w: w.contiguous(memory_format=torch.channels_last_3d if w.dim()==5 else torch.channels_last)
def pack(w):  # [N,C,T,3,3] -> the order the kernel reads: [N/96,T,C/16,9 shifts,6,32 lanes,8]
    N,C,K=w.shape[:3]; return w.to(hf).reshape(N//96,6,2,8,C//16,2,4,2,K,9).permute(0,8,4,9,1,3,6,2,5,7).contiguous().view(N//96,K,C//16,9,6,32,8)
def pack4(w): a,b,c=w.unbind(2); return pack(torch.stack([a,(a+b+c)/2,(a-b+c)/2,c],2))  # mixed weights for the Winograd kernel, used when frames come in pairs
class FastVAE:
    def __init__(s,vae,path=None):  # path: the checkpoint, to take the weights at full precision instead of the bf16 copy
        s.v=vae.model; s.m=m=vae.model.model; s.w={}; s.b={}; s.w4={}; s.mine=set(); full=torch.load(path,map_location="cpu",mmap=True,weights_only=True) if path else {}
        for name,n in m.named_modules():
            if isinstance(n,(torch.nn.Conv3d,torch.nn.Conv2d)):
                w=full.get(name+".weight",n.weight.data).cuda().float(); b=full.get(name+".bias",n.bias.data).cuda().float().contiguous(); w5=w if w.dim()==5 else w[:,:,None]; N,C,K,a,c=w5.shape; st=n.stride[-1]
                if a==c==3 and K in (1,3) and st==1 and C%16==0 and N%96==0:
                    s.w[n]=pack(w5); s.b[n]=b; s.mine.add(n)
                    if K==3: s.w4[n]=pack4(w5)
                else: s.w[n]=last(w.to(hf)); s.b[n]=b.to(hf)
            elif type(n).__name__=="RMS_norm": s.w[n]=(n.gamma.data.float().flatten()*n.scale).contiguous()
    def conv(s,c,x,pad=(0,1,1),stride=1,add=None):
        if c in s.mine:
            t=len(x)-s.w[c].shape[1]+1; y=new(t,*x.shape[1:3],len(s.b[c])); fdn_conv.conv(x,s.w4[c] if c in s.w4 and t%2==0 else s.w[c],s.b[c],add,y); return y
        if s.w[c].dim()==4: y=F.conv2d(x.permute(0,3,1,2),s.w[c],s.b[c],padding=pad if isinstance(pad,int) else pad[1:],stride=stride).permute(0,2,3,1).contiguous()
        else: y=F.conv3d(x[None].permute(0,4,1,2,3),s.w[c],s.b[c],padding=pad,stride=stride)[0].permute(1,2,3,0).contiguous()
        return y if add is None else y.add_(add)
    def past(s,c,t,h,w,n):  # room for t frames behind the 2 remembered ones
        b=new(t+2,h,w,n)
        if c in s.mem: b[:2]=s.mem[c]
        else: b[:2]=0
        return b
    def causal(s,c,b,pad=(0,1,1),add=None): s.mem[c]=b[-2:].clone(); return s.conv(c,b,pad,add=add)
    def first(s,c,x): b=s.past(c,*x.shape); b[2:]=x; return s.causal(c,b)
    def norm_conv(s,n,c,x,add=None): b=s.past(c,*x.shape); fdn_conv.norm_act(x,b[2:],s.w[n],True); return s.causal(c,b,add=add)
    def res(s,r,x): q=r.residual; return s.norm_conv(q[3],q[6],s.norm_conv(q[0],q[2],x),x if isinstance(r.shortcut,torch.nn.Identity) else s.conv(r.shortcut,x,0))
    def attn(s,a,x):
        t,h,w,c=x.shape; y=new(t,h,w,c); fdn_conv.norm_act(x,y,s.w[a.norm],False)
        q,k,v=s.conv(a.to_qkv,y,0).view(t,1,h*w,3*c).chunk(3,-1); return s.conv(a.proj,F.scaled_dot_product_attention(q,k,v).reshape(t,h,w,c),0).add_(x)
    def up(s,r,x):
        t,h,w,c=x.shape
        if r.mode=="upsample3d":
            if r in s.seen: b=s.past(r.time_conv,*x.shape); b[2:]=x; x=s.causal(r.time_conv,b,0); t*=2
            s.seen.add(r)
        y=new(t,2*h,2*w,c); fdn_vae.up2(x.view(torch.bfloat16),y.view(torch.bfloat16)); return s.conv(r.resample[1],y,1)
    def down(s,r,x):
        x=s.conv(r.resample[1],F.pad(x,(0,0,0,1,0,1)),0,2)
        if r.mode=="downsample3d":
            old=s.mem.get(r); s.mem[r]=x[-1:].clone()
            if old is not None: x=s.conv(r.time_conv,torch.cat([old,x]),0,(2,1,1))
        return x
    def layer(s,l,x):
        n=type(l).__name__; return s.res(l,x) if n=="ResidualBlock" else s.attn(l,x) if n=="AttentionBlock" else s.up(l,x) if l.mode.startswith("up") else s.down(l,x)
    def start(s): s.mem={}; s.seen=set()
    @torch.no_grad()
    def decode_to(s,z,sink):  # sink gets [t,8h,8w,3] fp16 pieces in order
        s.start(); d=s.m.decoder; m,k=(i.view(1,-1,1,1,1).float() for i in s.v.scale); z=z.float()/k+m
        z=s.conv(s.m.conv2,z[0].permute(1,2,3,0).to(hf).contiguous(),0)
        try:
            for i in range(len(z)):
                x=s.first(d.conv1,z[i:i+1])
                for l in (*d.middle,*d.upsamples): x=s.layer(l,x)
                sink(s.norm_conv(d.head[0],d.head[2],x))
        finally: s.start()  # never keep card memory after a failure
    def decode(s,z): r=[]; s.decode_to(z,r.append); return torch.cat(r).permute(3,0,1,2)[None].float()
    def encode(s,x): f=x[0].permute(1,2,3,0); return s.pieces(f[:1] if i==0 else f[4*i-3:4*i+1] for i in range(1+(len(f)-1)//4))  # [1,3,1+4n,H,W] -> [1,16,1+n,H/8,W/8], float32
    def encode_photo(s,x,frames=25,total=81):  # x: [3,H,W]. The photo, then blank frames made as we go; once the answer has settled its last frame is repeated
        e=s.pieces(x.permute(1,2,0)[None] if i==0 else torch.zeros(4,*x.shape[1:],3,device="cuda") for i in range(1+(frames-1)//4)); return torch.cat([e,e[:,:,-1:].expand(-1,-1,1+(total-1)//4-e.shape[2],-1,-1)],2)
    @torch.no_grad()
    def pieces(s,xs):
        s.start(); e=s.m.encoder; r=[]
        try:
            for x in xs:
                y=s.first(e.conv1,x.to(hf).contiguous())
                for l in (*e.downsamples,*e.middle): y=s.layer(l,y)
                r.append(s.norm_conv(e.head[0],e.head[2],y))
        finally: s.start()
        mu=s.conv(s.m.conv1,torch.cat(r),0)[...,:16].float().permute(3,0,1,2)[None]; m,k=(i.view(1,-1,1,1,1).float() for i in s.v.scale); return (mu-m)*k
