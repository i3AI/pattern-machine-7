from pathlib import Path
import json,sys,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r496.trust import Trust
N=20480
def draws(k):
    rng=np.random.default_rng([499,k])
    def orth():
        q,r=np.linalg.qr(rng.normal(size=(8,8)))
        return q*np.sign(r.diagonal())
    M=orth()
    T=np.array([[orth() for _ in range(8)] for _ in range(9)])
    L=np.array([orth() for _ in range(8)])
    ix=rng.integers(8,size=N)
    a=np.eye(8)[ix]*rng.choice([-1,1],(N,1))
    x=.3*rng.normal(size=8)
    noise=.08*rng.normal(size=(N,8))
    mask=rng.random((N+1,8)).argsort(1).argsort(1)>=2
    return M,T,L,ix,a,x,noise,mask

from pm7.integrated.r497.bank import Bank
from pm7.integrated.r499.lifetime import Lifetime
H=3072
def visits():
    M,T,L,ix,a,x,noise,mask=map(np.stack,zip(*(draws(k) for k in range(24))))
    rng=[np.random.default_rng([499,k,1]) for k in range(24)]
    second=np.stack([r.normal(size=8)*.3 for r in rng])
    for v in range(2):
        s=x if v==0 else second
        z=np.stack([r.choice([-1.,1.],8) for r in rng])
        def sense(t):
            return np.vstack([np.where(mask[:,t],s,np.nan),np.where(mask[:,t+2*H],z,np.nan)])
        before=sense(v*H)
        for t in range(v*H,(v+1)*H):
            u=a[:,t];b=a[:,t+2*H]
            s=.68*s+.12*np.roll(s,1,1)+np.einsum('bij,bj->bi',M,u)+.55*u.sum(1)[:,None]*np.einsum('bij,bj->bi',T[np.arange(24),0,ix[:,t]],s)+noise[:,t]
            z=np.where(b!=0,b,np.roll(z,1,1))
            after=sense(t+1)
            yield v,t%H,before,np.vstack([u,b]),after
            before=after

def reference():
    separate=Bank(48,np.arange(48));answers=[]
    for v,t,x,a,y in visits():
        if t==0 and v:fresh=Bank(48,np.arange(48))
        p=separate.tick(x,a,y)[0][5]
        q=fresh.tick(x,a,y)[0][5] if v else p
        answers.append(np.stack([p,q]))
    return np.array(answers)

def timeline():
    ref=reference()
    stream=list(visits())
    model=Lifetime(48)
    for pos in range(4):
        v=pos//2
        order=np.roll(np.arange(48),24*(pos%2))
        for t in range(H):
            i=v*H+t
            _,_,x,a,y=stream[i]
            shared,adapt,recent,native,w=model.tick(x[order],a[order],y[order])
            out=np.stack([shared[order],adapt[order],recent[order],*ref[i],native[order],np.nan_to_num(x)])
            yield pos,t,x,a,y,out,w[order]

def run():
    rows=[dict(seed=i%24,domain=i//24,blocks=[]) for i in range(48)]
    for pos,t,x,a,y,out,w in timeline():
        if t==0:cost=[];weights=[];samples=[[] for _ in rows]
        c=np.nanmean((out-y)**2,axis=2)
        cost.append(c.T);weights.append(w)
        if t in [0,127,511,3071]:
            for k in range(48):
                samples[k].append(dict(t=t,x=[v if np.isfinite(v) else None for v in x[k]],a=a[k],
                    y=[v if np.isfinite(v) else None for v in y[k]],pred=out[:,k],err=c[:,k]))
        if t==H-1:
            for k,(r,b,h) in enumerate(zip(rows,np.array(cost).transpose(1,0,2),np.array(weights).T)):
                r['blocks'].append(dict(cost=b.reshape(24,128,7).mean(1),samples=samples[k],trust=h.reshape(24,128).mean(1)))
            print(pos,flush=True)
    for r in rows:
        b=np.mean([x['cost'][:4] for x in r['blocks'][2:]],(0,1))
        r.update(win=bool(b[0]<b[4]),hold=bool(b[0]<b[6]))
    return rows
def estimate(rows):
    cost=np.array([[b['cost'] for b in r['blocks']] for r in rows]).reshape(2,24,4,24,7)
    idx=np.random.default_rng([499,2]).integers(0,24,(50000,24))
    def stat(d):
        lo,hi=np.quantile(d[idx].mean(1),[.025,.975])
        return [d.mean(),lo,hi,int((d>0).sum()),d.min(),int(d.argmin())]
    out=[]
    for p,q in [(slice(2,4),slice(4)),(slice(2,4),slice(1)),(slice(2,4),slice(-8,None)),(slice(2,4),slice(24)),(slice(2),slice(24)),(slice(2),slice(4))]:
        c=cost[:,:,p,q].mean((2,3))
        out.append(dict(cost=c.mean(1),effects=[[[stat(d) for d in (100*(1-v[:,[i]]/v)).T] for i in (0,5)] for v in c]))
    return out
if __name__=='__main__':
    rows=run()
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
