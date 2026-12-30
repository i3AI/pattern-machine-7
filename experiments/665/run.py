from pathlib import Path
import json,numpy as np,sys
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r665.system import System
def world(k,w):
    r=np.random.default_rng([665,k,w]);n=768*264
    a=r.uniform(.12,.45,w//2);a[:2]=[.26,.33]
    h=r.normal(size=(n,w//2,2));s=h[:,:,0]+1j*h[:,:,1];del h
    s[1:]*=np.sqrt(1-.94**2);rot=.94*np.exp(1j*a)
    for t in range(1,n):s[t]+=rot*s[t-1]
    flips=r.random(s.shape)<.004;flips[0]=r.random(w//2)<.5
    s*=.5+np.cumsum(flips,0,dtype=np.uint8)%2
    c=np.stack([s.real,s.imag],2).reshape(n,w)
    x=c@np.linalg.qr(r.normal(size=(w,w)))[0]+.06*r.normal(size=c.shape)
    return x.reshape(768,264,w),c[:,:4].copy().reshape(768,264,4)
def trial(k,w):
    X,C=world(k,w);m=System(k,w)
    H=np.zeros((768,3,7));cases=[]
    for t,(x,c) in enumerate(zip(X,C)):
        x=x[:256];b=t//128%2
        vals,f=m.observe(x);f=np.stack(f,1)
        target=np.column_stack([c[h:h+256,j] for j in (0,2) for h in (2,8)])
        H[t,2,:6]=((np.concatenate([f,np.zeros((256,1,4))],1)-target[:,None])**2).reshape(256,3,2,2).mean((0,3)).ravel()
        if t>=256:
            a,p=m.forecast(x,c[:256],vals)
            y=(c[:256].reshape(4,64,2,2)[:,32:]**2).mean((1,3))
            err=(p-y[:,None])**2;H[t,:2]=err.mean(0).T
            if t%128==0:best=-1
            j=err[:,0].mean(1).argmax();v=err[j,0].mean()
            if t%128==0 or v>best:
                def sample(i):
                    h=i*64+31
                    return dict(t=t,i=int(i),x=x[h],z=[l[-1][h] for l in vals],f=f[h],target=target[h],a=[l[i] for l in a],p=p[i],y=y[i])
                if t%128==0:cases.extend([sample(0),sample(j)])
                else:cases[-1]=sample(j)
                best=v
            m.learn(a,p,y)
        for i,u in enumerate(m.fast):u.adapt(vals[i],target[:,2*b:2*b+2],f[:,i],b)
    cost=np.vstack([H[512:,:2].mean((0,1)),H[256:512,:2].mean((0,1)),H[512:,:2].mean(0),*[H[t-32:t,2].mean(0) for t in range(128,769,128)]])
    return cases,H,cost
def run(k):
    cases,H,cost=zip(*(trial(k,w) for w in (24,96)));cost=np.vstack(cost)
    return dict(k=k,cost=cost,data=cases,win=cost[:,0]<cost[:,2]),np.stack(H)
def stats(rows):
    idx=np.random.default_rng([665,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(rows))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

