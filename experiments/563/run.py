from pathlib import Path
import sys,json,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r563.coarse import network
old=importlib.import_module('experiments.534.run')
def coarse(y):return y.reshape(-1,7,4,7,4).mean((2,4))
def split(k):
    a=np.arange(192).reshape(6,32)
    return [g for j in range(2) for b in [a[(j+k)%2::2]] for g in [*b,b[1:].flatten()]]
def run(k):
    y=old.world(k);g=coarse(y)
    val=[];samples={};worst={};drift=[]
    for t,out,msg,p,U,V in network(y):
        if t%24 not in (4,8,12,16):continue
        delta=out-g[t+4]
        v=np.stack([(a*a).mean((1,2)) for a in (delta,delta-np.roll(delta,-1,2))])
        val.append(v)
        j=(t//192+k)%2
        if t%192==12 or t>=384 and v[0,0]-v[0,2]>worst.get(j,-np.inf):
            e=dict(t=t,x=y[t-3:t+1],out=out,target=g[t+4],full=y[t+4],msg=msg,local=p+.5,localtarget=y[t+1].reshape(14,2,14,2).mean((1,3)),u=U,v=V)
            if t%192==12:samples[j,t//384]=e
            if t>=384 and v[0,0]-v[0,2]>worst.get(j,-np.inf):
                worst[j]=v[0,0]-v[0,2];samples[j,3]=e
        if len(val)>1:drift.append([np.linalg.norm(A@A.T-B@B.T) for A,B in zip((U,V),last)])
        last=U,V
    cost=np.concatenate([np.array(val)[ids].mean(0) for ids in split(k)])
    return dict(seed=k,values=val,cost=cost,samples=[samples[j,i] for j in range(2) for i in range(4)],drift=drift,win=[cost[i,0]<cost[i,2] for i in (6,7,14,15)])
def estimate(rows):
    draws=np.random.default_rng([563,2]).integers(0,12,(50000,12))
    def stat(v):return [v.mean(),*np.percentile(v[draws].mean(1),[2.5,97.5]),int(sum(v>0)),v.min(),int(v.argmin())]
    c=np.array([r['cost'] for r in rows]).transpose(1,0,2)
    def fx(j):return [[stat(a-x[:,j]) for a in x.T] for x in c]
    return dict(cost=c.mean(1),effects=fx(0),variance=fx(1),means=fx(2),flat=fx(4))
if __name__=='__main__':
    rows=[run(k) for k in range(12)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

