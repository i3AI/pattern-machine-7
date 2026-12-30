from pathlib import Path
import sys,json,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r564.look import run_stream
old=importlib.import_module('experiments.534.run')
def world(k):
    y=old.world(k)
    r=np.random.default_rng([564,k])
    high=np.zeros((144,49),bool)
    for row in high:row[r.choice(49,12,replace=False)]=True
    high=high.repeat(8,0)
    def expand(a):return a.reshape(-1,7,7).repeat(4,1).repeat(4,2)
    bias=expand(r.normal(size=high.shape)*np.where(high,.11,.012))
    obs=(y+bias+r.normal(size=y.shape)*expand(np.where(high,.06,.012))).clip(0,1)
    return y,obs,high,r.random(high.shape)
def aggregate(values,times,k):
    dom=(times//192+k)%2
    return np.concatenate([values[(dom==j)&g].mean(0) for j in range(2) for g in [times<384,(times>=384)&(times<768),times>=768,times>=384]])
def run(k):
    y,obs,high,r=world(k);samples={};worst={};values=[];times=[]
    for t,F,C,mask,s,a,p,q in run_stream(y,obs,r):
        if t%24 not in (4,8,12,16):continue
        g=y[t+4].reshape(7,4,7,4).mean((1,3))
        v=np.stack([((a-y[t])**2).mean((1,2)),((p-y[t+1])**2).mean((1,2)),((q-g.ravel())**2).mean(1),(mask*high[t]).sum(1)/8])
        times.append(t);values.append(v)
        j=(t//192+k)%2
        if t%192==12 or t>=384 and v[1,0]-v[1,1]>worst.get(j,-np.inf):
            e=dict(t=t,obs=obs[t],truth=y[t],high=high[t],mask=mask,s=s,f=F,c=C,p=p,q=q,next=y[t+1],later=g)
            if t%192==12:samples[j,t//384]=e
            if t>=384 and v[1,0]-v[1,1]>worst.get(j,-np.inf):
                samples[j,3]=e;worst[j]=v[1,0]-v[1,1]
    cost=aggregate(np.array(values),np.array(times),k)
    return dict(seed=k,cost=cost,values=values,times=times,samples=[samples[j,i] for j in range(2) for i in range(4)],win=[cost[i,0]<cost[i,1] for i in (13,29)])
def estimate(rows):
    draws=np.random.default_rng([564,2]).integers(0,12,(50000,12))
    def stat(v):return [v.mean(),*np.percentile(v[draws].mean(1),[2.5,97.5]),int(sum(v>0)),v.min(),int(v.argmin())]
    c=np.array([r['cost'] for r in rows]).transpose(1,0,2)
    def fx(j):return [[stat((a-x[:,j])*(-1 if i%4==3 else 1)) for a in x.T] for i,x in enumerate(c)]
    return dict(cost=c.mean(1),effects=fx(0),fine=fx(1),slow=fx(3))
if __name__=='__main__':
    rows=[run(k) for k in range(12)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

