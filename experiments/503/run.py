from pathlib import Path
import json,sys,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r503.continual import run_stream
def world(k):
    r=np.random.default_rng([503,k])
    mats=[]
    for _ in range(8):
        q,a=np.linalg.qr(r.normal(size=(8,8)));mats.append(q*np.sign(a.diagonal()))
    lengths=r.integers(64,129,768)
    ids=np.arange(768)%4;ids[256:512]+=4
    rule=np.repeat(ids,lengths)
    x=r.normal(size=(len(rule)+1,8))
    for t,l in enumerate(rule):x[t+1]=.82*(mats[l]@x[t])+np.sqrt(1-.82**2)*x[t+1]
    t=768;times=[];g=np.random.default_rng([503,k,1])
    while t+144<=len(rule):
        times.append(t)
        t+=128+int(g.integers(192,321))
    return x,times,lengths.reshape(3,256).sum(1).cumsum()

def run(k):
    x,times,edges=world(k)
    probes=[]
    for b in run_stream(x,times):
        t=b['t']
        i=int(np.searchsorted(edges,t,side='right'))
        b['phase']=i if t+320<=edges[i] else -1
        if b['phase']<0:b['fast']=None
        probes.append(b)
    return dict(seed=k,probes=probes)
def estimate(rows):
    idx=np.random.default_rng([503,2]).integers(0,24,(50000,24))
    def stat(d):
        lo,hi=np.quantile(d[idx].mean(1),[.025,.975])
        return [d.mean(),lo,hi,int((d>0).sum()),d.min(),int(d.argmin())]
    result=[]
    for cut in [slice(-32,None),slice(8)]:
        a=np.array([[[np.column_stack([b['fast'],b['cost'],b['alpha']]) for b in r['probes'] if b['phase']==i][cut] for i in range(3)] for r in rows]).mean(2)
        gains=100*(1-a[:,:,[1],0]/a[:,:,:,0])
        fb=100*(1-a[:,:,:,1]/a[:,:,:,2])
        result.append(dict(mean=a.mean(0),fast=[[stat(v) for v in h.T] for h in gains.transpose(1,0,2)],
                           slow=[[stat(v) for v in h.T] for h in fb.transpose(1,0,2)]))
        if len(result)==1:
            for r,v,h in zip(rows,gains,fb):r.update(win=bool(v[1,0]>0),retained=bool(h[2,1]>0))
    return result
if __name__=='__main__':
    rows=[run(k) for k in range(24)]
    stats=estimate(rows)
    for key,obj in [('results',rows),('estimates',stats)]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
