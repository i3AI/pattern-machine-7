from pathlib import Path
import json,sys,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r496.trust import Trust
N=20480
def draws(k):
    rng=np.random.default_rng([496,k])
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

def stream():
    M,T,L,ix,a,x,noise,mask=map(np.stack,zip(*(draws(k) for k in range(24))))
    s=np.tile(x,(2,1,1))
    obs=[np.where(mask[:,0],s,np.nan)]
    idx=np.arange(24)
    for t in range(N):
        i=(t-4096)//2048
        away=i>=0 and t%2048<1024
        law=[1,i+1] if away and i%2 else [0,0]
        z=T[idx, np.array(law)[:,None],ix[:,t]]
        u=a[:,t]
        s=.68*s+.12*np.roll(s,1,2)+np.einsum('bij,bj->bi',M,u)+.55*u.sum(1)[:,None]*np.einsum('dbij,dbj->dbi',z,s)+noise[:,t]
        y=np.einsum('dbij,dbj->dbi',L[:,[0,i]].transpose(1,0,2,3),s) if away and i%2==0 else s
        obs.append(np.where(mask[:,t+1],y,np.nan))
    return np.array(obs).reshape(N+1,48,8),np.tile(a.transpose(1,0,2),(1,2,1))

def estimate(rows):
    costs=np.array([r['cost'] for r in rows]).reshape(2,24,16,4,5)
    weights=np.array([r['weight'] for r in rows]).reshape(2,24,16,4)
    ids=np.random.default_rng([496,2]).integers(0,24,(50000,24))
    def stat(d):
        lo,hi=np.quantile(d[ids].mean(1),[.025,.975])
        return [d.mean(),lo,hi,int((d>0).sum()),d.min(),int(d.argmin())]
    out={}
    for name,b in [('all',slice(None)),('sensors',slice(0,None,4)),('law',slice(2,None,4)),('home',slice(1,None,2))]:
        out[name]={}
        for period,p in [('all',slice(None)),('early',slice(0,1)),('late',slice(3,4))]:
            c=costs[:,:,b,p].mean((2,3))
            dif=100*(1-c[:,:,[3]]/c)
            out[name][period]=dict(cost=c.mean(1),weight=weights[:,:,b,p].mean((1,2,3)),
                effects=[[stat(d) for d in arr.T] for arr in [*dif,dif[1]-dif[0]]])
    out['privileged']=costs.mean(3)[...,:2].min(-1).mean((1,2))
    return out

def run():
    obs,a=stream()
    model=Trust(48)
    rows=[dict(seed=k%24,diversity=k//24,samples=[]) for k in range(48)]
    cost=[];weights=[]
    for t in range(N):
        out,err,w=model.tick(obs[t],a[t],obs[t+1])
        if t<4096:continue
        cost.append(err.T)
        weights.append(w)
        if t%4096 in (0,128,1023,1152,2176,3071,3200):
            for k,r in enumerate(rows):
                r['samples'].append(dict(t=t,x=[v if np.isfinite(v) else None for v in obs[t,k]],a=a[t,k],
                    y=[v if np.isfinite(v) else None for v in obs[t+1,k]],pred=out[:,k],w=w[k],err=err[:,k]))
    for r,c,w in zip(rows,np.array(cost).transpose(1,0,2),np.array(weights).T):
        r['cost']=c.reshape(16,4,256,5).mean(2)
        r['weight']=w.reshape(16,4,256).mean(2)
        r['win']=bool(c[:,3].mean()<c[:,2].mean())
        r['recent']=bool(c[:,3].mean()<c[:,1].mean())
    return rows
if __name__=='__main__':
    rows=run()
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

