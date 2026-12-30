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

def run(seed,mixed,capacity=33):
    x,y,states,phase,*maps=world(seed)
    mat=maps[int(mixed)];z=y@mat
    groups=[[Bank(6,1) for _ in range(8)],[Bank(6,8)],[Bank(capacity,8)],[Bank(6,2) for _ in range(4)]]
    recent=Rule(9,8,True)
    start=np.r_[0,np.flatnonzero(np.diff(phase))+1]
    keep=set([start[15],start[15]+1,start[15]+2,start[21]+1,start[26]+1,len(x)-1])
    log=[];examples=[]
    for i,(a,b) in enumerate(zip(x,z)):
        forecast=[];parts=[]
        for j,group in enumerate(groups):
            target=y[i] if j==3 else b
            outputs=[];details=[]
            for bank,obs in zip(group,np.hsplit(target,len(group))):
                p,_,f=bank.predict(a)
                if j==1:fast=f
                outputs.append(p)
                if i in keep:
                    details.append(dict(alpha=bank.alpha,prior=bank.loss,experts=bank.pred[:,0],target=obs[0],prediction=p[0]))
                bank.learn(a,obs)
            p=np.column_stack(outputs)
            forecast.append(p@mat if j==3 else p);parts.append(details)
        forecast.extend([fast,a@recent.w])
        recent.add(a.T@a,a.T@b,len(a))
        pred=np.array(forecast)
        counts=[sum(len(bank.models) for bank in group) for group in groups]
        log.append([phase[i],states[phase[i]],*counts,*((pred-b)**2).mean((1,2))])
        if i in keep:
            examples.append(dict(t=i,x=a[0],target=b[0],pred=pred[:,0],parts=parts))
    l=np.array(log);off=np.arange(len(l))-start[phase]
    def score(mask):
        return np.stack([l[mask&sel,6:].mean(0) for sel in [off==0,(off>0)&(off<3),off>=3,off>=0]])
    s=score((phase>=15)&(phase<26));t=score(phase>=26)
    e=s[1];a=t[2]
    checks=[e[0]<=.8*min(e[1],e[2],e[4],e[5]),e[0]<=1.5*e[3]+.01,a[0]<=1.5*a[3]+.01,s[3,0]<=.9*s[3,2]]
    return dict(seed=seed,mixed=mixed,matrix=mat,log=l,examples=examples,score=s,ret=t,checks=checks,passes=bool(all(checks)),viable=bool(e[3]<=.7*min(e[2],e[4])))
if __name__=='__main__':
    for filename,capacity in [('results.json',33),('matched.json',28)]:
        output=json.dumps([run(i,m,capacity) for m in (False,True) for i in range(43000,43020)],default=lambda x:x.tolist(),allow_nan=False)
        target=here/filename
        if target.exists():assert target.read_text()==output
        else:target.write_text(output)
