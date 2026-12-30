from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.recruit_v1 import Bank,Rule

def stream(seed,kind,stationary):
    rng=np.random.default_rng(seed)
    sizes=rng.integers(24,41,12);phase=np.repeat(np.arange(12),sizes)
    label=np.array([0,1,0,2,1,2,0,1,2,0,2,1])[phase] if kind=='motor' else phase%2
    if stationary:label[:]=0
    n=len(phase)
    if kind=='motor':
        x=rng.normal(size=(n,256,8))
        w=[np.linalg.qr(rng.normal(size=(8,8)))[0] for _ in range(2)]
        u,_,v=np.linalg.svd(w[0]+w[1]);w.append(u@v)
        y=x@np.array(w)[label]+rng.normal(0,.1,x.shape)
    else:
        sources=[(here.parent/f).read_bytes() for f in ['223/corpus.txt','427/code.txt']]
        z=np.empty((n,256),np.uint8)
        for j,s in enumerate(sources):
            count=(label==j).sum()
            z[label==j]=np.frombuffer(s[:count*256],np.uint8).reshape(count,256)
        y=np.unpackbits(z[:,:,None],axis=2).astype(float)*2-1
        x=np.roll(y.reshape(-1,8),1,0).reshape(y.shape);x[0,0]=0
    return np.concatenate([np.ones((n,256,1)),x],2),y,phase,label

def run(seed,kind,stationary):
    x,y,phase,label=stream(seed,kind,stationary)
    grow=Bank(6);single=Bank(1);recent=Rule(9,8,True);alltime=Rule(9,8)
    known=[Rule(9,8) for _ in range(3)]
    log=[];examples=[];start=np.r_[0,np.flatnonzero(np.diff(phase))+1]
    for i,(a,b) in enumerate(zip(x,y)):
        k=known[label[i]]
        g,h,f=grow.predict(a);singlepred=single.predict(a)[0]
        p=np.stack([g,singlepred,h,a@recent.w,a@alltime.w,a@k.w,f])
        expert=grow.pred[:,0].copy();alpha=grow.alpha.copy();old=grow.loss.copy()
        result=grow.learn(a,b);single.learn(a,b)
        for rule in [recent,alltime,k]:rule.add(a.T@a,a.T@b,len(a))
        if result[2] or i in [start[2],start[2]+1,start[4]+2,len(x)-1]:
            examples.append(dict(t=i,x=a[0],target=b[0],pred=p[:,0],experts=expert,alpha=alpha,old=old))
        log.append([phase[i],label[i],*result,*((p-b)**2).mean((1,2))])
    l=np.array(log);idx=np.arange(len(l))
    active=phase>=2
    if kind=='motor':active&=phase!=3
    q=idx-start[phase];end=np.r_[start[1:],len(l)][phase]-idx
    masks=[active&(q>=1)&(q<4),active&(end<=8),active,active&(q==0)]
    s=np.array([l[m,9:].mean(0) for m in masks]);e,t,u,_=s
    count=len(grow.models)
    checks=[e[0]<=.95*e[3],u[0]<=.97*min(u[4],u[1]),t[0]<=1.05*t[5]+.005,count==len(set(label))]
    return dict(seed=seed,kind=kind,stationary=stationary,log=l,examples=examples,score=s,count=count,checks=checks,passes=bool(all(checks)),correct=bool(checks[-1]),viable=bool(e[5]<=.95*e[3]),mix=bool(u[0]<=.98*u[2]))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i,k,t) for t in (False,True) for k in ('motor','text') for i in range(42900,42920)],default=lambda x:x.tolist(),allow_nan=False))
