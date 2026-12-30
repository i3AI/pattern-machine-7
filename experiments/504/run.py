from pathlib import Path
import json,sys,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r504.message import Replace,Head,messages
def world(k):
    r=np.random.default_rng([504,k])
    mats=[]
    for _ in range(8):
        q,a=np.linalg.qr(r.normal(size=(8,8)));mats.append(q*np.sign(a.diagonal()))
    lengths=r.integers(64,129,768)
    ids=np.arange(768)%4;ids[256:512]+=4
    rule=np.repeat(ids,lengths)
    x=r.normal(size=(len(rule)+1,8))
    for t,l in enumerate(rule):x[t+1]=.82*(mats[l]@x[t])+np.sqrt(1-.82**2)*x[t+1]
    t=768;times=[];g=np.random.default_rng([504,k,1])
    while t+144<=len(rule):
        times.append(t)
        t+=128+int(g.integers(192,321))
    return x,times,lengths.reshape(3,256).sum(1).cumsum()

def run(k):
    x,times,edges=world(k)
    rng=np.random.default_rng([504,k,2])
    Q,b=np.linalg.qr(rng.normal(size=(64,8)));Q*=np.sign(b.diagonal())
    model=Replace(x)
    heads=[Head(i) for i in [8,8,8,8,64,64,0]]
    start=512;probes=[]
    for t in times:
        model.update(x[start:t+1])
        msg=messages(model,x[t-32:t+1],Q,rng.permutation(8))
        start=t+128
        out=np.stack([h.predict(f,x[start]) for h,f in zip(heads,msg)])
        cost=((out-x[start+1])**2).mean(1)
        mat=x[start:start+16].T@x[start+1:start+17]/16
        for h,f in zip(heads,msg):h.teach(f,mat)
        i=int(np.searchsorted(edges,t,side='right'))
        probes.append(dict(t=t,phase=i if t+144<=edges[i] else -1,msg=msg,x=x[start],target=x[start+1],
                           mat=mat,out=out,cost=cost))
    return dict(seed=k,probes=probes)
def estimate(rows):
    idx=np.random.default_rng([504,3]).integers(0,24,(50000,24))
    def stat(d):
        lo,hi=np.quantile(d[idx].mean(1),[.025,.975])
        return [d.mean(),lo,hi,int((d>0).sum()),d.min(),int(d.argmin())]
    result=[]
    for cut in [slice(-32,None),slice(8)]:
        a=np.array([[[b['cost'] for b in r['probes'] if b['phase']==i][cut] for i in range(3)] for r in rows]).mean(2)
        c=np.concatenate([a,a.mean(1,keepdims=True)],1)
        result.append(dict(cost=c.mean(0),effects=[[[stat(d) for d in (100*(1-v[:,[h]]/v)).T] for h in range(7)] for v in c.transpose(1,0,2)]))
        if len(result)==1:
            for r,v in zip(rows,c[:,3]):r.update(win=bool(v[2]<v[0]),raw=bool(v[2]<v[3]))
    return result
if __name__=='__main__':
    rows=[run(k) for k in range(24)]
    stats=estimate(rows)
    for key,obj in [('results',rows),('estimates',stats)]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
