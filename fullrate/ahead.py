"""Pinned, with a head start: start() begins sending a model to the card while the card is still busy with something else.
The bytes travel on their own stream; `with` then only waits for what is left. Works like fullrate.Pinned if start() is never called."""
import torch
from .pinned import Pinned
class Ahead(Pinned):
    side=None; on=None
    def start(s):  # room for the whole model must be free on the card now
        if s.on is not None: return s
        Ahead.side=Ahead.side or torch.cuda.Stream()
        with torch.cuda.stream(Ahead.side): s.on=[c.to("cuda",non_blocking=True) for c in s.pin]; s.ready=Ahead.side.record_event()  # own stream, own memory pool: never touches memory other work still uses
        return s
    def __enter__(s):
        s.start(); torch.cuda.current_stream().wait_event(s.ready)
        for t,c in zip(s.t,s.on): t.data=c
        return s.m
    def __exit__(s,*e):
        torch.cuda.synchronize(); s.on=None  # nothing may still be reading the weights when their memory goes back
        for t,c in zip(s.t,s.pin): t.data=c
        torch.cuda.empty_cache()
