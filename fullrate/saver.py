"""Save the video while it is still being made: each finished piece goes card -> pinned memory -> ffmpeg on its own thread. Same ffmpeg settings and same bytes as encode()."""
import subprocess,tempfile,threading,queue,torch
class Saver:
    def __init__(s,w,h,fps=16):
        s.o=tempfile.NamedTemporaryFile(suffix=".mp4",dir="/dev/shm"); s.q=queue.Queue(); s.bad=None
        s.p=subprocess.Popen(["ffmpeg","-y","-v","error","-f","rawvideo","-pix_fmt","rgb24","-s",f"{w}x{h}","-r",str(fps),"-i","-","-c:v","libx264","-preset","veryfast","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",s.o.name],stdin=subprocess.PIPE,stderr=subprocess.PIPE)
        s.t=threading.Thread(target=s.run,daemon=True); s.t.start()
    def __call__(s,x):  # x: [t,h,w,3] in -1..1 on the card
        f=((x.float().clamp(-1,1)+1)*127.5).round().to(torch.uint8).contiguous(); c=torch.empty(f.shape,dtype=torch.uint8,pin_memory=True); c.copy_(f,non_blocking=True); e=torch.cuda.Event(); e.record(); s.q.put((e,c,f))
    def run(s):
        while (i:=s.q.get()) is not None:
            if s.bad: continue
            try: i[0].synchronize(); s.p.stdin.write(memoryview(i[1].numpy()).cast("B"))
            except Exception as x: s.bad=x
    def done(s):  # -> the mp4 bytes
        s.q.put(None); s.t.join()
        try: s.p.stdin.close()
        except Exception as x: s.bad=s.bad or x
        r=s.p.wait(); s.p.stderr.close(); d=open(s.o.name,"rb").read(); s.o.close()
        if r or s.bad: raise RuntimeError("could not save the video")
        return d
