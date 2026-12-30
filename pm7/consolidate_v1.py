"""Replay a bounded sensory history into a new upper observer."""
import numpy as np
from .hierarchy_v1 import Unit

def encode(frames,units):
    codes=[]
    for j,u in enumerate(units):
        x=frames[:-1,j]
        r=frames[1:,j]-x@u.w
        codes.append((x[:,:,None]*r[:,None,:]).reshape(len(x),-1)@u.aligned)
    return np.column_stack(codes)

def rebuild(codes,previous):
    observer=Unit(4,4,1)
    for batch in codes.reshape(-1,64,8):
        observer.observe(batch[:,:4],batch[:,4:])
    if (previous.aligned*observer.aligned).sum()<0:observer.aligned*=-1
    return observer
