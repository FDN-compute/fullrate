"""Self-test for fdn_conv, for `python -m fullrate`: every kernel against exact maths, plus the fallback. Needs about 1 GiB of the card and a few seconds."""
import torch, torch.nn.functional as F
def check(fdn_conv,pack,pack4,say):  # say(name, passed)
    D=dict(device="cuda"); hf=torch.float16; torch.manual_seed(3); rel=lambda a,b:((a.double()-b.double()).norm()/b.double().norm()).item()
    for K,C,N,T,H,W in ((3,96,96,1,33,50),(3,96,96,4,40,56),(3,192,384,2,23,39),(3,384,96,4,8,9),(1,192,96,3,31,17),(3,16,96,2,1,1)):
        x=F.silu(torch.randn(T+K-1,H,W,C,**D)*1.5).to(hf); w=torch.randn(N,C,K,3,3,**D)/(9*C*K)**.5; b=torch.randn(N,**D); a=torch.randn(T,H,W,N,dtype=hf,**D); want=F.conv3d(x.permute(3,0,1,2)[None].double(),w.double(),b.double(),padding=(0,1,1))[0].permute(1,2,3,0)
        for kind,p in [("direct",pack(w))]+([("winograd",pack4(w))] if K==3 and T%2==0 else []):
            y=torch.full_like(a,float("nan")); fdn_conv.conv(x,p,b,None,y); z=torch.empty_like(a); fdn_conv.conv(x,p,b,a,z); say(f"convolution {kind} {K}x3x3 {C}->{N}, {T}x{H}x{W}",rel(y,want)<1.5e-3 and rel(z,want+a.double())<1.5e-3)
    x=torch.randn(3,17,23,384,dtype=hf,**D); s=torch.rand(384,**D)*384**.5; y=torch.empty_like(x); fdn_conv.norm_act(x,y,s,True); say("norm + silu, fp16",rel(y,F.silu(F.normalize(x.double(),dim=-1)*s))<1e-3)
    def refuses(f):
        try: f(); return False
        except RuntimeError: return True
    x=torch.zeros(3,8,8,96,dtype=hf,**D); w=torch.zeros(96,96,3,3,3,**D); b=torch.zeros(96,**D); say("wrong shapes are refused",refuses(lambda:fdn_conv.conv(x,pack(w),b,None,torch.empty(2,8,8,96,dtype=hf,**D))) and refuses(lambda:fdn_conv.conv(x,pack4(w),b,None,torch.empty(1,8,8,96,dtype=hf,**D))))
