from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
sys.path.insert(0,str(here.parent/'525'))
import importlib
base=importlib.import_module('experiments.525.run')
from pm7.integrated.r526.group import directions
from pm7.integrated.r527.replay import fit,predict
def world(k):
    frames,_=base.world(k)
    bank=next(base.stream(frames[:579],k))[2][1,0]
    r=np.random.default_rng([527,k])
    practice=[];scenes=[]
    for j in range(40):
        start=int(r.integers(8,15));row=int(r.integers(28));mask=(np.arange(28)-row)%28<8
        y=np.zeros((2,24,28,28),np.uint8)
        for i,d in enumerate(r.choice(np.delete(directions,4,0),2,replace=False)):
            pos=r.integers(0,28,2);turn=np.array([-d[1],d[0]])*r.choice([-1,1])
            tile=np.pad(base.images[k,2*j+i],((0,14),(0,14)))
            for m in range(2):
                for t in range(24):
                    loc=pos+t*d+m*max(0,t-start+1)*(turn-d)
                    y[m,t]=np.maximum(y[m,t],np.roll(tile,loc,axis=(0,1)))
        y=y/255
        if j<24:practice.append(y[j%2]);continue
        obs=y.copy();obs[:,start:start+4,mask,:]=0
        scenes.append((y,obs,start,mask))
    return bank,practice,scenes
def run(k):
    bank,practice,scenes=world(k)
    W=fit(practice,bank,k)
    rows=[];samples=[];worst=-np.inf
    for j,(y,obs,start,mask) in enumerate(scenes):
        both=[]
        for m in range(2):
            L=[]
            for offset in (1,2,3,-2,6):
                t=start+offset;v=obs[m,t-4:t+1];actual=y[m,t+1]
                p,z,props=predict(v,bank,W,actual)
                loss=(p-actual)**2
                L.append(np.stack([loss[:,mask].mean((1,2)),loss[:,~mask].mean((1,2)),loss.mean((1,2))]))
                extra=L[-1][0,0]-L[-1][0,2]
                if (j==0 and offset in (2,3)) or (m==1 and offset in (1,2) and extra>worst):
                    q=int(np.argmax((loss[2]-loss[0]).ravel()**2))
                    e=dict(scene=j,turned=m,t=t,start=start,mask=mask,history=v,target=actual,out=p,cost=loss.mean((1,2)),pixel=q,z=z[q],alternatives=props[q])
                    if j==0 and offset in (2,3):samples.append(e)
                    if m==1 and offset in (1,2) and extra>worst:worst=extra;fail=e
            both.append(np.stack([np.mean(L[:2],0)[0],L[2][0],np.mean(L[:3],0)[1],np.mean(L[3:],0)[2]]))
        rows.append(both)
    a=np.mean(rows,0);c=np.vstack([a[0],a[1],a.mean(0)])
    return dict(seed=k,cost=c,scenes=rows,bank=bank,weights=W,samples=samples+[fail],win=bool(c[8,0]<c[8,1]),local=bool(c[8,0]<c[8,2]))
def estimate(rows):
    idx=np.random.default_rng([527,2]).integers(0,12,(50000,12))
    def stat(v):
        lo,hi=np.quantile(v[idx].mean(1),[.025,.975])
        return [v.mean(),lo,hi,int(sum(v>0)),v.min(),int(v.argmin())]
    c=np.array([r['cost'] for r in rows])
    return dict(cost=c.mean(0),absolute=[[stat(v) for v in (x-x[:,:1]).T] for x in c.transpose(1,0,2)],effects=[[None if (v==0).any() else stat(100*(1-x[:,0]/v)) for v in x.T] for x in c.transpose(1,0,2)])
if __name__=='__main__':
    rows=[run(k) for k in range(12)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))


