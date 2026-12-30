import sys,json,numpy as np
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.hierarchy_v1 import Unit
from pm7.live_v1 import Ridge

def world(seed):
    rng=np.random.default_rng(seed);n=16384
    def ar(d,r):
        a=rng.normal(size=(n,d))
        for i in range(1,n):a[i]=r*a[i-1]+np.sqrt(1-r*r)*a[i]
        return a
    dial=np.tanh(ar(1,.985))
    source=.35*ar(4,.55)
    vel=np.column_stack([source,dial*(source@np.linalg.qr(rng.normal(size=(4,4)))[0])+rng.normal(0,.03,(n,4))])
    phase=np.vstack([rng.uniform(-np.pi,np.pi,(1,8)),vel]).cumsum(0)
    gain=np.ones_like(phase)
    phase[12289:]+=rng.uniform(-np.pi,np.pi,8)
    gain[12289:]=rng.uniform(.65,1.35,8)
    frames=gain[:,:,None]*np.stack([np.cos(phase),np.sin(phase)],2)+rng.normal(0,.025,(n+1,8,2))
    command=rng.normal(size=n);target=command*dial[:,0]+rng.normal(0,.05,n)
    return frames,vel,dial[:,0],command,target

