import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r846.unit import *
import importlib.util
spec=importlib.util.spec_from_file_location("source845",here.parent/'845/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
def stream(k):
    _,z,_,_,_,_,_,ref,vis=prev.stream(k)
    r=np.random.default_rng([846,k])
    n=2400
    rules=np.array([[0,0],[1,0],[0,1]])[r.integers(3,size=n)]
    rules[1632:2016]=1
    start=z[r.integers(len(z),size=(n,2)),r.integers(16,size=(n,2))]
    y=(start+r.integers(2,size=(n,2,1)))%2
    frames=[y]
    for i in range(7):
        y=(y+rules[:,:,None]+(r.random(y.shape)<.08))%2
        frames.append(y)
    x=np.stack(frames,2)
    m=r.random(x.shape).argsort(3)<6
    return x,m,rules,ref
def run(k):
    x,m,rules,ref=stream(k)
    with np.load(here.parent/f'845/raw{k}.npz') as old:
        D=learn(old['fast'][0],x,m,rules)
        D['probes']=np.stack([prev.probe(old['fast'],old['slow'],old['cent'],z,v,j) for j,(z,v) in enumerate(ref)])
        assert np.array_equal(D['probes'],old['probes'][-1])
    np.savez(here/f'raw{k}.npz',**D)
    cost=[];data=[]
    for a in [1632,2016]:
        ix=np.arange(a,a+384)
        for j,h in enumerate([5,7]):
            def ex(i):
                return dict(i=i,x=np.where(m[i,:,:5],x[i,:,:5],-1),votes=D['votes'][i],feat=D['feat'][i],rules=rules[i],local=D['local'][i],sens=D['sens'][i],truth=x[i,:,h],pred=D['P'][i-1632,j])
            e=((D['P'][ix-1632,j]-x[ix,None,:,h])**2).mean((2,3))
            cost.append(e.mean(0));data.append([ex(ix[0]),ex(ix[e[:,0].argmax()])])
    cost=np.stack(cost)
    return dict(k=k,cost=cost,data=data,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([846,1]).integers(0,12,(50000,12))
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(np.stack([r['cost'] for r in rows])))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
