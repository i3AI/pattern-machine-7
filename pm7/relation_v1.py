"""Third repetition of hierarchy_v1 on two concurrent learned messages."""
import numpy as np
from .hierarchy_v1 import Unit

def average(a,k=64):
    h=np.pad(a,((k-1,0),(0,0)))
    return np.lib.stride_tricks.sliding_window_view(h,k,axis=0).mean(2)

def relation(x,y):
    model=Unit(x.shape[1],y.shape[1],1)
    rows=[]
    for i in range(0,len(x),64):
        a,_,g,p=model.observe(x[i:i+64],y[i:i+64])
        rows.append((a,g,p))
    msgs,updates,forecast=map(np.vstack,zip(*rows))
    return average(msgs),average(updates),forecast
