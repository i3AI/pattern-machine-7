from pathlib import Path
import json,sys,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r496.trust import Trust
N=20480
def draws(k):
    rng=np.random.default_rng([497,k])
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
end=16384
def stream():
    M,T,L,ix,a,x,noise,mask=map(np.stack,zip(*(draws(k) for k in range(24))))
    D=T.copy()
    for k in range(24):
        rng=np.random.default_rng([497,k,1])
        for law in D[k,1:]:
            for m in law:
                q,r=np.linalg.qr(rng.normal(size=(8,8)))
                m[:]=q*np.sign(r.diagonal())
    s=np.tile(x,(3,1,1))
    obs=[np.where(mask[:,0],s,np.nan)]
    idx=np.arange(24)
    for t in range(end):
        j=(t-12288)//1024
        h=max(0,(t-4096)//2048+1)
        laws=[h]*3 if j<0 else [j+1,j+5,j+5]
        z=np.stack([pool[idx,l,ix[:,t]] for pool,l in zip([T,T,D],laws)])
        u=a[:,t]
        s=.68*s+.12*np.roll(s,1,2)+np.einsum('bij,bj->bi',M,u)+.55*u.sum(1)[:,None]*np.einsum('dbij,dbj->dbi',z,s)+noise[:,t]
        y=s if j<0 else np.einsum('bij,dbj->dbi',L[:,j],s)
        obs.append(np.where(mask[:,t+1],y,np.nan))
    return np.array(obs).reshape(end+1,72,8),np.tile(a[:,:end].transpose(1,0,2),(1,3,1))

def estimate(rows):
    cost=np.array([r['cost'] for r in rows]).reshape(2,24,4,8,6)
    idx=np.random.default_rng([497,2]).integers(0,24,(50000,24))
    def stat(d):
        lo,hi=np.quantile(d[idx].mean(1),[.025,.975])
        return [d.mean(),lo,hi,int((d>0).sum()),d.min(),int(d.argmin())]
    out=[]
    for p in [slice(4),slice(1),slice(4,8),slice(8)]:
        c=cost[:,:,:,p].mean((2,3))
        dif=100*(1-c[:,:,[5]]/c)
        out.append(dict(cost=c.mean(1),effects=[[stat(d) for d in arr.T] for arr in [*dif,dif[0]-dif[1]]]))
    return out

def run():
    obs,a=stream()
    model=Bank(72,np.tile(np.arange(48,72),2))
    rows=[dict(seed=k%24,novel=k//24,samples=[]) for k in range(48)]
    cost=[];ws=[]
    for t in range(end):
        out,w,forecasts=model.tick(obs[t],a[t],obs[t+1])
        if t<12288:continue
        err=np.nanmean((out-obs[t+1,:48])**2,axis=2)
        cost.append(err.T)
        i=(t-12288)//1024
        ws.append(w[0,5+2*i:7+2*i].sum(0))
        if t%1024 in (0,127,511,1023):
            for k,r in enumerate(rows):
                r['samples'].append(dict(t=t,x=[v if np.isfinite(v) else None for v in obs[t,k]],a=a[t,k],
                    y=[v if np.isfinite(v) else None for v in obs[t+1,k]],pred=out[:,k],w=w[:,:,k],bank=forecasts[:,:,k],err=err[:,k]))
    for r,c,w in zip(rows,np.array(cost).transpose(1,0,2),np.array(ws).T):
        r['cost']=c.reshape(4,8,128,6).mean(2)
        r['weight']=w.reshape(4,8,128).mean(2)
        v=r['cost'][:,:4].mean((0,1))
        r['gain']=100*(1-v[5]/v[2])
        r['win']=bool(v[5]<v[2])
        r['foreign']=bool(v[5]<v[4])
    return rows
if __name__=='__main__':
    rows=run()
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
