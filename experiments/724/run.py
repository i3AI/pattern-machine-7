import numpy as np,sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r724.unit import Agent
def world(k,L):
    rng=np.random.default_rng([724,k,L])
    delay=int(rng.integers(3,L+1))
    h=np.linalg.qr(rng.normal(size=(12,2)))[0]
    h[:,1]=.6*h[:,0]+.8*h[:,1]
    x=rng.normal(size=(2048,8,12))
    g=rng.normal(size=(2048,2));g[:512,1]=0;g[::4,1]=0
    g/=np.linalg.norm(g,axis=1,keepdims=True)
    return delay,x,g,x@h,.15*rng.normal(size=(2048,2)),rng.integers(8,size=2048)
def windows(v):
    return np.stack([v[256:512].mean(0),v[768:1024][np.arange(256)%4!=0].mean(0),v[1024::4].mean(0),v[1024:][np.arange(1024)%4!=0].mean(0)])
def run(k):
    scores=[];cost=[];data=[];lags=[]
    for L in [12,48]:
        delay,x,g,y,noise,explore=world(k,L)
        agents=[Agent(L,j,delay if j==3 else None) for j in range(6)]
        picks=np.zeros((2048,6),int);loss=np.zeros((2048,6))
        worst=-1;cases=[]
        for t in range(2048):
            p=np.stack([u.issue(t,x[t]) for u in agents])
            v=y[t]@g[t]
            picks[t]=explore[t] if t<256 or 512<=t<768 else (p@g[t]).argmax(1)
            loss[t]=v.max()-v[picks[t]]
            received=[]
            for j,(u,a) in enumerate(zip(agents,picks[t])):
                s=t-delay
                r=y[s,picks[s,j],1]+noise[s,1] if s>=512 else None
                received.append(r)
                u.learn(t,x[t,a],p[j,a],y[t,a,0]+noise[t,0],r)
            def ex():return dict(t=t,x=x[t],g=g[t],p=p,y=y[t],pick=picks[t],loss=loss[t],received=received,lag=[u.lag for u in agents[:4]])
            if t in (511,769,1025):cases.append(ex())
            if t>=1024 and t%4 and loss[t,0]>worst:bad=ex();worst=loss[t,0]
        data.append(cases+[bad]);scores.append(loss);cost.extend(windows(loss))
        lags.append([delay,agents[0].lag,agents[1].lag])
    cost=np.array(cost)
    return dict(k=k,data=data,lags=lags,cost=cost,win=cost[:,0]<cost[:,1]),np.stack(scores)
def stats(a):
    idx=np.random.default_rng([724,1]).integers(0,12,(50000,12))
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(np.stack([r['cost'] for r in rows])))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
