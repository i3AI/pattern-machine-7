from pathlib import Path
import json,numpy as np,sys
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r668.system import start,switch
def world(k,w):
    r=np.random.default_rng([668,k,w]);n=1024*264
    a=r.uniform(.12,.45,w//2);a[:2]=[.26,.33]
    h=r.normal(size=(n,w//2,2));s=h[:,:,0]+1j*h[:,:,1];del h
    s[1:]*=np.sqrt(1-.94**2);rot=.94*np.exp(1j*a)
    for t in range(1,n):s[t]+=rot*s[t-1]
    flips=r.random(s.shape)<.004;flips[0]=r.random(w//2)<.5
    b=np.random.default_rng([668,k,w,3]);j=b.random((256*264,w))<.035;j[0]=b.random(w)<.5
    v=1.-2*(np.cumsum(j,0,dtype=np.uint8)%2)
    s[512*264:768*264]=v[:,::2]+1j*v[:,1::2]
    s*=.5+np.cumsum(flips,0,dtype=np.uint8)%2
    c=np.stack([s.real,s.imag],2).reshape(n,w)
    x=c@np.linalg.qr(r.normal(size=(w,w)))[0]+.06*r.normal(size=c.shape)
    return x.reshape(1024,264,w),c[:,:6].copy().reshape(1024,264,6)
def trial(k,w):
    X,C=world(k,w);units=start(k,w)
    H=np.zeros((1024,4,7));cases=[]
    for t,(x,c) in enumerate(zip(X,C)):
        if t in (512,768):switch(units,k,w)
        x=x[:256]
        target=np.column_stack([c[h:h+256,j] for j in (0,2,4) for h in (2,8)])
        y=(c[:256,4:].reshape(4,64,2)[:,32:]**2).mean((1,2))[:,None]
        q=c[4:260,5:6]
        vals=[u.predict(x) for u in units]
        for i,(z,f,a,p,h) in enumerate(vals+[(x,np.zeros_like(target),None,0,0)]):
            H[t,:2,i]=((target[:,:4]-f[:,:4])**2).reshape(256,2,2).mean((0,2))
            if t>=256:H[t,2,i]=((y-p)**2).mean()
            if t>=512:H[t,3,i]=((q-h)**2).mean()
        if t>=512:
            err=(y-vals[0][3])[:,0]**2
            j=int(err.argmax())
            if t%128==0 or err[j]>best:
                def sample(l):
                    h=l*64+31
                    return dict(t=t,i=l,x=x[h],target=target[h],y=y[l,0],q=q[h,0],io=[dict(z=z[h],f=f[h],a=a[l],p=p[l,0],h=u[h,0]) for z,f,a,p,u in vals])
                if t%128==0:cases.extend([sample(0),sample(j)])
                else:cases[-1]=sample(j)
                best=err[j]
        for u,v in zip(units,vals):u.adapt(x,v,t,target,y,q)
    cost=np.vstack([H[t+i:t+j].mean(0) for t in [512,768] for i,j in [(0,16),(16,48),(96,128),(224,256)]])
    return cases,H,cost
def run(k):
    cases,H,cost=zip(*(trial(k,w) for w in (24,96)));cost=np.vstack(cost)
    return dict(k=k,cost=cost,data=cases,win=cost[:,0]<cost[:,1]),np.stack(H)
def stats(rows):
    idx=np.random.default_rng([668,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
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

