from pathlib import Path
import json,sys,numpy as np,importlib,copy
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r567.act import act
from pm7.integrated.r566.relay import Relay
world=importlib.import_module('experiments.566.run').world
names=['Budget','Greedy','Survey','Blind','Direct','Ideal','Idle']
def run(k,n,j):
    x,y,f,i,s,u,v,q=world(k,n,j)
    U=u-s[:,None]*x[i];V=v-s[:,None]*y[i]
    m=n//2;start=n*12;end=start+5*m
    g=np.random.default_rng([567,k,n]).normal(size=(5*m//12,8))
    goals=np.repeat(4*g/np.linalg.norm(g,axis=1,keepdims=True),12,0)
    warm=Relay(n+m,f);state=np.zeros(8)
    for t in range(start):
        warm.tick(t,u[t-1] if t else None,v[t-8] if t>=8 else None)
        if t>=8:state=.9*state+s[t-8]*y[i[t-8]]
        warm.press(t,i[t],s[t],s[t]*x[i[t]])
    spans=[slice(0,m//2),slice(0,3*m),slice(2*m,3*m),slice(3*m,5*m)]
    histories=[];samples=[];cost=[];fraction=[]
    for policy in names:
        r=copy.deepcopy(warm);w=state.copy()
        a=i.copy();b=s.copy();used=np.zeros(m,bool)
        records=[];traj=[]
        for t in range(start,end+8):
            h=t-start
            w=.9*w+b[t-8]*y[a[t-8]]
            traj.append(w)
            if t>=end:
                a[t]=0;b[t]=0
                continue
            r.tick(t,b[t-1]*x[a[t-1]]+U[t-1],b[t-8]*y[a[t-8]]+V[t-8] if a[t-8]<n else None)
            if h in (0,3*m):r.refresh()
            menu=np.arange(n,n+m) if h<3*m else np.arange(n)
            z,d,base,p=act(r,t,w,goals[h],menu,zip(a[t-7:t],b[t-7:t]),used,h if h<3*m else -1,policy,y)
            a[t]=z;b[t]=d
            r.press(t,z,d,d*x[z])
            if h<3*m and d:used[z-n]=True
            records.append(dict(h=h,state=w,goal=goals[h],pending=(a[t-7:t]+1)*b[t-7:t],action=(z+1)*d,base=base,pulse=p,out=base+p,actual=d*y[z]))
        loss=((np.array(traj[8:])-goals)**2).mean(1)
        actions=(a[start:end]+1)*b[start:end]
        histories.append(dict(actions=actions,loss=loss))
        samples.append([dict(**records[l],truth=traj[l+8]) for l in (0,m//2-1,int(loss[:3*m].argmax()),3*m)])
        cost.append([loss[p].mean() for p in spans])
        fraction.append([len(set(abs(actions[p]))-{0})/(n if l==3 else m) for l,p in enumerate(spans)])
    c=np.array(cost).T
    return dict(seed=k,n=n,family=j,cost=c,fraction=np.array(fraction).T,histories=histories,samples=samples,win=[c[1,h]<c[1,4] for h in range(3)])
def estimate(rows):
    draws=np.random.default_rng([567,2]).integers(0,12,(50000,12))
    out=[]
    for i in range(0,len(rows),12):
        group=rows[i:i+12];a=np.array([r['cost'] for r in group])
        effects=[]
        for j in [0,1,2,5]:
            d=a-a[:,:,[j]]
            lo,hi=np.percentile(d[draws].mean(1),[2.5,97.5],axis=0)
            effects.append(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1))
        out.append(dict(cost=a.mean(0),effects=effects,fraction=np.mean([r['fraction'] for r in group],0)))
    return out
if __name__=='__main__':
    rows=[run(k,n,j) for j in [0,1] for n in [48,192] for k in range(12)]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

