import sys,json,numpy as np
from pathlib import Path
from copy import deepcopy
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.hierarchy_v1 import Hierarchy
from pm7.live_v1 import Ridge

def world(seed,separate):
    rng=np.random.default_rng(seed);n=128*64
    a=rng.choice([-1.,1.],n)
    state=rng.normal(size=(n,2))
    for i in range(1,n):
        state[i]=.94*state[i-1]+[.25*a[i-1]+.2*state[i,0],np.sqrt(1-.94**2)*state[i,1]]
    x=rng.normal(size=(n,4))
    x[:6144]*=np.sqrt(2)*(rng.integers(2,size=(6144,1))==np.arange(4)//2)
    assert np.all((x[:6144]!=0).sum(1)==2) and np.all(x[6144:]!=0)
    q,v=[np.linalg.qr(rng.normal(size=(4,4)))[0] for _ in range(2)]
    main=np.sqrt(2)*x@q[:,:2]@v[:,:2].T
    sl=slice(2,4) if separate else slice(0,2)
    second=np.sqrt(2)*x@q[:,sl]@np.array([[0,1],[-1,0]])@v[:,sl].T
    strength=.15+1.65*np.clip((np.arange(n)//64-63)/16,0,1)
    y=state[:,0,None]*main+(strength*state[:,1])[:,None]*second+rng.normal(0,.25,(n,4))
    cmd=[];obs=[]
    for z in np.column_stack([x,y]).T:
        u=rng.normal(size=(8*n,4))
        w=np.linalg.qr(rng.normal(size=(4,2)))[0]
        reading=u@w[:,0]+np.repeat(z,8)*(u@w[:,1])+rng.normal(0,.05,len(u))
        cmd.append(u);obs.append(reading[:,None])
    return np.array(cmd),np.array(obs),a,state,np.column_stack([x,y]),q,v

