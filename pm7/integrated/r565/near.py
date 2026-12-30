import numpy as np
from pm7.integrated.r563.coarse import network
from pm7.integrated.r546.unit import Unit
def adjacent(a):
    return np.concatenate([np.roll(a,s,axis).reshape(49,-1) for axis in (0,1) for s in (1,-1)],1)
def features(frames,p):
    x=frames.reshape(4,7,2,2,7,2,2).mean((3,6)).transpose(1,3,0,2,4).reshape(7,7,4,4)
    here=x[:,:,-1].mean(2)
    delta=here-x[:,:,1].mean(2)
    L=x.reshape(49,16)-.5;base=here.reshape(49,1)
    extra=[adjacent(p)-base,adjacent(here)-base,adjacent(np.roll(p,3,1))-base,adjacent(delta)]
    return base,np.stack([np.column_stack([L,e]) for e in extra]),L[None],np.column_stack([L,adjacent(x-.5)])[None]
def predict(y):
    units=[Unit(np.zeros((n,f,1))) for n,f in [(4,20),(1,16),(1,80)]]
    pending=None
    for t,out,msg,p,U,V in network(y):
        b,*xs=features(y[t-3:t+1],out[2])
        if pending is not None:
            for u,ticket in zip(units,pending):u.observe(ticket,b[None])
        pending=[u.issue(X,np.broadcast_to(b,(*X.shape[:2],1))) for u,X in zip(units,xs)]
        a=np.concatenate([ticket[2] for ticket in pending]+[b[None]])
        yield t,out[2],a.reshape(7,7,7).clip(0,1),xs

