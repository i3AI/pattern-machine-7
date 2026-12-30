import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r848.unit import *
import importlib.util
spec=importlib.util.spec_from_file_location("source847",here.parent/'847/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
def stream(k,w):
    r=np.random.default_rng([848,k,w])
    wire=prev.stream(k,w)[3].argmax(2)
    g=r.permutation(w)%2
    labels=np.array([[0,0],[1,1],[0,1]])[r.integers(3,size=2688)]
    labels[1536:1920]=[1,0];labels[1920:2304]=[0,1]
    labels[2304:]=r.integers(2,size=(384,1))
    rule=labels[:,g]
    ops=wire[rule,np.arange(w)]
    x=[r.integers(2,size=ops.shape)]
    for i in range(7):x.append(np.take_along_axis(x[-1],ops,1)^(r.random(ops.shape)<.08))
    x=np.stack(x,1)
    m=r.random((len(x),5,w)).argsort(2)<w//2
    with np.load(here.parent/f'847/raw{k}_{w}.npz') as old:maps=old['mats'][0]
    return x,m,maps,g,r.permutation(w)%2,ops,rule,wire
def run(k):
    cost=[];data=[];acc=[];match=[]
    for w in [12,48]:
        x,m,maps,g,random,ops,rule,wire=stream(k,w)
        D=learn(np.where(m,2.*x[:,:5]-1,0),maps,g,random,ops)
        np.savez(here/f'raw{k}_{w}.npz',**D)
        match.append([max((a==g).mean(),(a!=g).mean()) for a in D['labels'][[0,3,5]]])
        swap=(maps.argmax(2)==wire[::-1]).sum()>(maps.argmax(2)==wire).sum()
        for a in [1536,1920,2304]:
            ix=np.arange(a,a+384)
            acc.append((D['sel'][ix]==(rule[ix,None]^int(swap))).mean((0,2)))
            for j,h in enumerate([5,7]):
                def ex(i):
                    return dict(i=i,x=np.where(m[i],x[i,:5],-1),truth=x[i,h],pred=D['P'][i,j],e=D['e'][i],labels=D['labels'],groups=g,idx=D['idx'][i],ops=ops[i])
                e=((D['P'][ix,j]-x[ix,None,h])**2).mean(2)
                cost.append(e.mean(0));data.append([ex(a),ex(a+e[:,0].argmax())])
    cost=np.stack(cost)
    return dict(k=k,cost=cost,data=data,acc=acc,match=match,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([848,1]).integers(0,12,(50000,12))
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(np.stack([r['cost'] for r in rows])))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
