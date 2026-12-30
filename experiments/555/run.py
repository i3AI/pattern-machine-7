from pathlib import Path
import sys,json,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r555.live import path
prev=importlib.import_module('experiments.553.run')
def schedule(k,y,starts,flip):
    mask=np.ones((len(y),2),bool)
    for l,t in enumerate(starts):
        if l>=3:
            j=(l+k+flip)%2
            mask[t+7:t+15,j]=False
            mask[t+56:t+64,1-j]=False
    return mask
def run(k,d):
    y,c,starts=prev.world(k,d)
    values=[[] for _ in range(10)];mass=[[],[]];sample={};fail={}
    for flip in (0,1):
        m=schedule(k,y,starts,flip)
        for j in (0,1):
            for t,out,w,retro,valid,ids,x in path(y,m,j):
                if t+1<starts[3] or t+1>=len(y):continue
                l=int(np.searchsorted(starts,t+1,'right')-1)
                new=prev.order[l] not in prev.order[:l]
                off=t+1-starts[l]
                p=(2*new+int(off>=56)) if not m[t+1,j] else 4
                v=((out-y[t+1,j])**2).mean(1)
                values[p*2+j].append([flip,t,l,*v])
                if p==4:continue
                match=np.r_[False,(c[ids]==c[t])&(np.array(ids)<starts[l])]
                if p==0:mass[j].append(w[match].sum()-match[valid].mean())
                e=dict(t=t,flip=flip,p=p,j=j,l=l,x=y[t-1:t+1,1-j],message=x,out=out,target=y[t+1,j],w=w,retro=retro,valid=valid,match=match,ages=t-np.r_[t,ids])
                if (p,j) not in sample or l<sample[p,j]['l']:sample[p,j]=e
                if j not in fail or v[0]-v[1]>fail[j][0]:fail[j]=v[0]-v[1],e
    cost=[np.array(v)[:,3:].mean(0) for v in values]
    return dict(seed=k,d=d,cost=cost,values=values,mass=np.mean(mass,1),
        samples=[sample[p,j] for p in range(4) for j in range(2)]+[fail[j][1] for j in (0,1)],win=[cost[j][0]<cost[j][1] for j in (0,1)])
def estimate(rows):
    draws=np.random.default_rng([555,2]).integers(0,12,(50000,12))
    def stat(v):return [v.mean(),*np.percentile(v[draws].mean(1),[2.5,97.5]),int(sum(v>0)),v.min(),int(v.argmin())]
    c=[np.array([r['cost'][i] for r in rows if r['d']==d]) for d in (3,9) for i in range(10)]
    return dict(cost=[x.mean(0) for x in c],effects=[[stat(a-x[:,0]) for a in x.T] for x in c],
        mass=[stat(np.array([r['mass'][j] for r in rows if r['d']==d])) for d in (3,9) for j in (0,1)])
if __name__=='__main__':
    rows=[run(k,d) for d in (3,9) for k in range(12)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

