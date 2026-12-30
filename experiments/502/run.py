from pathlib import Path
import json,sys,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r502.loop import run_stream
def world(k):
    r=np.random.default_rng([502,k])
    mats=[]
    for _ in range(4):
        q,a=np.linalg.qr(r.normal(size=(8,8)));mats.append(q*np.sign(a.diagonal()))
    lengths=r.integers(64,129,768)
    ids=np.r_[np.arange(256),r.permutation(np.arange(256,512)),np.arange(512,768)]
    rule=np.repeat(ids%4,lengths[ids])
    x=r.normal(size=(len(rule)+1,8))
    for t,l in enumerate(rule):x[t+1]=.82*(mats[l]@x[t])+np.sqrt(1-.82**2)*x[t+1]
    t=768;times=[];g=np.random.default_rng([502,k,1])
    while t+144<=len(rule):
        times.append(t)
        t+=128+int(g.integers(192,321))
    return x,times,lengths.reshape(3,256).sum(1).cumsum()

def run(k):
    x,times,edges=world(k)
    probes=list(run_stream(x,times))
    for b in probes:
        t=b['t']
        i=int(np.searchsorted(edges,t,side='right'))
        b['phase']=i if t+144<=edges[i] else -1
    return dict(seed=k,probes=probes)

def estimate(rows):
    idx=np.random.default_rng([502,2]).integers(0,24,(50000,24))
    def stat(d):
        lo,hi=np.quantile(d[idx].mean(1),[.025,.975])
        return [d.mean(),lo,hi,int((d>0).sum()),d.min(),int(d.argmin())]
    result=[]
    for cut in [slice(-32,None),slice(8)]:
        a=np.array([[[b['cost'].tolist()+[b['trust']] for b in r['probes'] if b['phase']==i][cut] for i in range(3)] for r in rows]).mean(2)
        both=a[:,[0,2]].mean(1)
        c=np.concatenate([a,both[:,None]],axis=1)
        gain=100*(1-c[:,:,:1]/c[:,:,:7])
        tg=100*(1-c[:,:,6]/c[:,:,3])
        result.append(dict(cost=c.mean(0),effects=[[stat(v) for v in h.T] for h in gain.transpose(1,0,2)],
                           contrast=stat(gain[:,3,3]-gain[:,1,3]),trust=[stat(v) for v in tg.T]))
        if len(result)==1:
            for r,v in zip(rows,c):r.update(win=bool(v[3,0]<v[3,3]),flat=bool(v[3,0]<v[3,5]))
    return result
if __name__=='__main__':
    rows=[run(k) for k in range(24)]
    stats=estimate(rows)
    for key,obj in [('results',rows),('estimates',stats)]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
