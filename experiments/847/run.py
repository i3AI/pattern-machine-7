import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r847.unit import *
import importlib.util
spec=importlib.util.spec_from_file_location("source845",here.parent/'845/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
def stream(k,w):
    r=np.random.default_rng([847,k,w])
    wires=[]
    while len(wires)<2:
        p=r.permutation(w)
        if all((p!=a).all() for a in [np.arange(w)]+wires):wires.append(p)
    wires=np.stack(wires)
    rule=np.array([[0,0],[0,1],[1,0]])[r.integers(3,size=2816)]
    rule[2048:2432]=1
    rule=rule.ravel()
    x=[r.integers(2,size=(len(rule),w))]
    for i in range(7):x.append(np.take_along_axis(x[-1],wires[rule],1)^(r.random(x[0].shape)<.08))
    x=np.stack(x,1)
    m=r.random((len(rule),5,w)).argsort(2)<w//2
    return x,m,rule,np.eye(w)[wires],r
def run(k):
    cost=[];data=[];acc=[]
    with np.load(here.parent/f'845/raw{k}.npz') as old:
        ref=prev.stream(k)[-2]
        assert np.array_equal(np.stack([prev.probe(old['fast'],old['slow'],old['cent'],z,v,j) for j,(z,v) in enumerate(ref)]),old['probes'][-1])
    for w in [12,48]:
        x,m,rule,wire,r=stream(k,w)
        D=fit(np.where(m,2.*x[:,:5]-1,0),rule,wire,r)
        np.savez(here/f'raw{k}_{w}.npz',**D)
        acc.append(max((D['sel'][4096:,0]==rule[4096:]).mean(),(D['sel'][4096:,0]!=rule[4096:]).mean()))
        for a in [4096,4864]:
            ix=np.arange(a,a+768)
            for j,h in enumerate([5,7]):
                def ex(i):
                    sl=slice(i,i+2)
                    return dict(i=i//2,x=np.where(m[sl],x[sl,:5],-1),truth=x[sl,h],pred=D['P'][i-4096:i-4094,j].transpose(1,0,2),sel=D['sel'][sl],rules=rule[sl],wire=wire.argmax(2))
                e=((D['P'][ix-4096,j]-x[ix,None,h])**2).mean(2).reshape(384,2,7).mean(1)
                cost.append(e.mean(0));data.append([ex(a),ex(a+2*e[:,0].argmax())])
    cost=np.stack(cost)
    return dict(k=k,cost=cost,data=data,acc=acc,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([847,1]).integers(0,12,(50000,12))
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
