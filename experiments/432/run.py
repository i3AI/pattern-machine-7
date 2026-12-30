from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.recruit_v2 import Bank,Rule
from pm7.coordinates_v2 import update

def world(seed):
    r=np.random.default_rng(seed)
    familiar=[0,1,2,4,8]
    states=np.concatenate([r.permutation(familiar) for _ in range(3)]+[r.permutation([i for i in range(16) if i not in familiar]),r.permutation(familiar)])
    sizes=r.integers(12,21,len(states));phase=np.repeat(np.arange(len(states)),sizes)
    n=len(phase)
    mat=np.linalg.qr(r.normal(size=(8,8)))[0]@np.diag(np.linspace(.65,1.35,8))@np.linalg.qr(r.normal(size=(8,8)))[0]
    signs=2*((states[phase,None]>>np.arange(4))&1)-1
    step=.94*np.exp(.75j*signs)
    noise=r.normal(size=(n*64+1,8))
    latent=noise.view(complex).copy()
    latent[1:]*=np.sqrt(1-.94**2)
    for i,v in enumerate(np.repeat(step,64,axis=0)):latent[i+1]+=latent[i]*v
    def sensor(u):return 2*np.tanh(u.view(float)@mat/2)
    y=sensor(latent)
    ref=sensor(latent[:-1].reshape(n,64,4)*step[:,None])
    return np.concatenate([np.ones((n,64,1)),y[:-1].reshape(n,64,8)],2),y[1:].reshape(n,64,8),states,phase,mat,ref

def run(seed):
    x,z,states,phase,mat,ref=world(seed)
    groups=[[Bank(6,1) for _ in range(8)] for _ in range(4)]+[[Bank(28,8)]]
    start=np.r_[0,np.flatnonzero(np.diff(phase))+1]
    keep=set([start[15],start[15]+1,start[15]+2,start[21]+1,start[26]+1,len(x)-1])
    log=[];examples=[];changes=[]
    old=[np.eye(8),np.eye(8)];early=np.eye(8)
    maps=[old[0],early,old[1],np.linalg.inv(mat)]
    for i,(a,b) in enumerate(zip(x,z)):
        if i>=64 and i%64==0:
            q=slice(max(0,i-256),i)
            old,warm=update(x[q],z[q],old)
            if i==64:early=old[0]
            maps=[old[0],early,old[1],np.linalg.inv(mat)]
            changes.append(dict(t=i,maps=maps,warm=warm))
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
            forecast.append(p@np.linalg.inv(maps[j]) if j<4 else p);parts.append(details)
        pred=np.array(forecast+[fast,ref[i]])
        log.append([phase[i],states[phase[i]],*((pred-b)**2).mean((1,2))])
        if i in keep:examples.append(dict(t=i,x=a[0],target=b[0],pred=pred[:,0],parts=parts,version=len(changes)-1))
    l=np.array(log);off=np.arange(len(l))-start[phase]
    def score(mask):
        return np.stack([l[mask&sel,2:].mean(0) for sel in [off==0,(off>0)&(off<3),off>=3,off>=0]])
    s=score((phase>=15)&(phase<26));t=score(phase>=26);e=s[1];a=t[2]
    checks=[e[0]<=.9*min(e[2],e[4]),e[0]<=.95*e[5],e[0]<=1.25*e[3]+.01,a[0]<=1.25*a[3]+.01,s[3,0]<=.95*s[3,4]]
    return dict(seed=seed,changes=changes,matrix=mat,log=l,examples=examples,score=s,ret=t,checks=checks,passes=bool(all(checks)),viable=bool(e[3]<=min(.8*e[4],.95*e[5])),beats=bool(e[0]<=.9*e[1]))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(43200,43220)],default=lambda x:x.tolist(),allow_nan=False))
