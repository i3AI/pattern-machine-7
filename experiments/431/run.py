from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.recruit_v2 import Bank,Rule

def world(seed):
    r=np.random.default_rng(seed)
    familiar=[0,1,2,4,8]
    states=np.concatenate([r.permutation(familiar) for _ in range(3)]+[r.permutation([i for i in range(16) if i not in familiar]),r.permutation(familiar)])
    sizes=r.integers(12,21,len(states));phase=np.repeat(np.arange(len(states)),sizes)
    n=len(phase)
    base=np.linalg.qr(r.normal(size=(8,8)))[0]
    x=r.normal(size=(n,64,8))
    y=x@base
    for j in range(4):
        k=(states[phase]&(1<<j))!=0
        y[k,:,2*j:2*j+2]=y[k,:,2*j:2*j+2]@np.array([[0,1],[-1,0]])
    y+=r.normal(0,.1,y.shape)
    perm=np.eye(8)[:,r.permutation(8)]
    mix=np.linalg.qr(r.normal(size=(8,8)))[0]
    return np.concatenate([np.ones((n,64,1)),x],2),y,states,phase,perm,perm@mix

from pm7.coordinates_v1 import discover
def run(seed):
    x,y,states,phase,_,mat=world(seed);z=y@mat
    learned,sensor,w=discover(x[:144],z[:144])
    maps=[learned,sensor,np.eye(8),mat.T]
    purity=[((mat@v).reshape(4,2,8)**2).sum(1).max(0).mean() for v in maps]
    groups=[[Bank(6,1) for _ in range(8)] for v in maps]+[[Bank(28,8)]]
    start=np.r_[0,np.flatnonzero(np.diff(phase))+1]
    keep=set([start[15],start[15]+1,start[15]+2,start[21]+1,start[26]+1,len(x)-1])
    log=[];examples=[]
    for i,(a,b) in enumerate(zip(x,z)):
        forecast=[];parts=[]
        for j,group in enumerate(groups):
            target=b@maps[j] if j<4 else b
            outputs=[];details=[]
            for bank,obs in zip(group,np.hsplit(target,len(group))):
                p,_,fast=bank.predict(a);outputs.append(p)
                if i in keep:
                    details.append(dict(alpha=bank.alpha,prior=bank.loss,experts=bank.pred[:,0],target=obs[0],prediction=p[0]))
                bank.learn(a,obs)
            p=np.column_stack(outputs)
            forecast.append(p@maps[j].T if j<4 else p);parts.append(details)
        pred=np.array(forecast+[fast])
        log.append([phase[i],states[phase[i]],*((pred-b)**2).mean((1,2))])
        if i in keep:examples.append(dict(t=i,x=a[0],target=b[0],pred=pred[:,0],parts=parts))
    l=np.array(log);off=np.arange(len(l))-start[phase]
    def score(mask):
        return np.stack([l[mask&sel,2:].mean(0) for sel in [off==0,(off>0)&(off<3),off>=3,off>=0]])
    s=score((phase>=15)&(phase<26));t=score(phase>=26);e=s[1];a=t[2]
    checks=[e[0]<=.8*min(e[1],e[2],e[4],e[5]),e[0]<=1.5*e[3]+.01,a[0]<=1.5*a[3]+.01,s[3,0]<=.9*s[3,4]]
    warm=dict(x=x[143,0],pred=x[143,0]@w[-1],actual=z[143,0],w=w[-1])
    return dict(seed=seed,maps=maps,purity=purity,loading=mat@learned,warm=warm,log=l,examples=examples,score=s,ret=t,checks=checks,passes=bool(all(checks)),viable=bool(e[3]<=.7*min(e[4],e[5])),pure=bool(purity[0]>=.95))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(43100,43120)],default=lambda x:x.tolist(),allow_nan=False))
