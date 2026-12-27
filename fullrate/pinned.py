import torch


class Pinned:
    """Keeps a model in fixed main memory, so moving it to the card takes about a second and moving it back takes none."""
    def __init__(s,m):
        # Fixed copies packed into 1 GiB blocks: pinning each weight alone rounds it up to a power of two and wastes a third.
        s.m=m; s.t=list(m.parameters())+list(m.buffers()); s.pin=[]; i=0; size=lambda t: (t.numel()*t.element_size()+63)//64*64
        while i<len(s.t):
            k,n=i,0
            while k<len(s.t) and (k==i or n+size(s.t[k])<=2**30): n+=size(s.t[k]); k+=1
            block=torch.empty(max(n,1),dtype=torch.uint8,pin_memory=True); at=0
            for t in s.t[i:k]:
                c=block[at:at+t.numel()*t.element_size()].view(t.dtype).view(t.shape); c.copy_(t.data); t.data=c; s.pin.append(c); at+=size(t)
            i=k
        torch.cuda.empty_cache()
    def __enter__(s):
        try:
            for t,c in zip(s.t,s.pin): t.data=c.to("cuda",non_blocking=True)
        except BaseException: s.__exit__(); raise  # the card was full: give back what was already loaded, or it stays taken
        return s.m
    def __exit__(s,*e):
        for t,c in zip(s.t,s.pin): t.data=c
        torch.cuda.empty_cache()
