from pathlib import Path
import json,sys,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r571.repair import repair
old=importlib.import_module('experiments.569.run')
def setup(k,n,j):
    d=old.train(k,n,j)
    rng=np.random.default_rng([571,k,n])
    cols=rng.choice(32,8,replace=False)
    return d,cols,rng.normal(0,.2,(n,8))
def step(p,state,g,hist,n):
    l=np.array(hist[-7:])
    base=.9**8*state+((.9**np.arange(7,0,-1))*np.sign(l))@p[abs(l)-1]
    a=p[n:];dot=a@(g-base)
    b=((a*a).sum(1)-2*abs(dot)).argmin()
    u=(b+n+1)*(1 if dot[b]>=0 else -1)
    return u,base+np.sign(u)*p[abs(u)-1]
def advance(state,hist,y):
    u=hist[-7]
    return .9*state+np.sign(u)*y[abs(u)-1]
def run(k,n,j):
    (reader,A,c,state,x,y,queue,eps,q),cols,noise=setup(k,n,j)
    m=n//2;hist=list(queue)
    corrupted=x.copy();corrupted[:,cols]*=-1
    sums=np.zeros((len(x),8));counts=np.zeros(len(x),int)
    for t in range(n):
        p=reader.predict(1,A/(1.1+c),y)
        u,_=step(p,state,q[t],hist,n)
        b=abs(u)-1
        A[b]+=corrupted[b]+np.sign(u)*eps[t];c[b]+=1
        state=advance(state,hist,y);hist.append(u)
        if t>=7:
            l=hist[-8];i=abs(l)-1
            sums[i]+=y[i,:8]+np.sign(l)*noise[t-7];counts[i]+=1
    Z=A/(1.1+c)
    codes,outputs=repair(reader,Z,sums,counts,y)
    paths=[]
    for h,(z,p) in enumerate(zip(codes,outputs)):
        w=state;actions=hist.copy();traj=[state];samples=[]
        for t in range(n,n+m):
            u,out=step(p,w,q[t],actions,n);b=abs(u)-1
            if t in (n,n+m//2,n+m-1):
                samples.append(dict(t=t,state=w,goal=q[t],pending=actions[-7:],action=u,prior=Z[b],code=z[b],early=x[b],count=counts[b],teacher=sums[b]/max(1,counts[b]),pulse=np.sign(u)*p[b],actual=np.sign(u)*y[b],out=out))
            w=advance(w,actions,y);actions.append(u);traj.append(w)
        for l in actions[-7:]:
            w=.9*w+np.sign(l)*y[abs(l)-1];traj.append(w)
        truth=np.array(traj[8:])
        for e in samples:e['truth']=truth[e['t']-n]
        loss=((truth-q[n:n+m])**2).reshape(m,2,8).mean(2)
        cost=[((z[n:]-x[n:])**2).mean(),*((p[n:]-y[n:])**2).reshape(m,2,8).mean((0,2)),loss.mean(),*loss.mean(0),loss[m//2:].mean()]
        paths.append(dict(actions=actions[n+7:],cost=cost,loss=loss,samples=samples))
    cost=np.array([p['cost'] for p in paths]).T
    return dict(seed=k,n=n,condition=j,cols=cols,training=hist[7:],taught=int(sum(counts>0)),paths=paths,cost=cost,win=[cost[3,0]<cost[3,l] for l in (1,4,5)])

def estimate(rows):
    draws=np.random.default_rng([571,2]).integers(0,12,(50000,12))
    out=[]
    for i in range(0,len(rows),12):
        group=rows[i:i+12];a=np.array([r['cost'] for r in group])
        effects=[]
        for j in [0,1,3,4,5,6]:
            d=a-a[:,:,[j]]
            lo,hi=np.percentile(d[draws].mean(1),[2.5,97.5],axis=0)
            effects.append(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1))
        out.append(dict(cost=a.mean(0),effects=effects))
    return out
if __name__=='__main__':
    rows=[run(k,n,j) for j in [0,1] for n in [48,192] for k in range(12)]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

