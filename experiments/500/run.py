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
def visits(checks=False):
    M,T,L,ix,a,x,noise,mask=map(np.stack,zip(*(draws(k) for k in range(24))))
    rng=[np.random.default_rng([499,k,1]) for k in range(24)]
    second=np.stack([r.normal(size=8)*.3 for r in rng])
    for v in range(2):
        s=x if v==0 else second
        z=np.stack([r.choice([-1.,1.],8) for r in rng])
        def sense(t):
            full=np.vstack([s,z])
            sensor=np.vstack([L[:,0],L[:,1]])
            mixed=np.einsum("bij,bj->bi",sensor,full) if v else full
            if checks and v:np.testing.assert_allclose(np.einsum("bji,bj->bi",sensor,mixed),full,atol=1e-10)
            valid=np.vstack([mask[:,t],mask[:,t+2*H]])
            return np.where(np.tile(valid,(2,1)),np.vstack([full,mixed]),np.nan)
        before=sense(v*H)
        for t in range(v*H,(v+1)*H):
            u=a[:,t];b=a[:,t+2*H]
            s=.68*s+.12*np.roll(s,1,1)+np.einsum('bij,bj->bi',M,u)+.55*u.sum(1)[:,None]*np.einsum('bij,bj->bi',T[np.arange(24),0,ix[:,t]],s)+noise[:,t]
            z=np.where(b!=0,b,np.roll(z,1,1))
            after=sense(t+1)
            yield v,t%H,before,np.vstack([u,b,u,b]),after
            before=after

from pm7.integrated.r500.views import Views

def run():
    rows=[dict(seed=k%24,domain=(k//24)%2,changed=k//48,blocks=[]) for k in range(96)]
    prev=json.loads((here.parent/'499/results.json').read_text())
    data=list(visits())
    model=Views(96)
    for pos in range(4):
        order=np.roll(np.arange(96).reshape(2,48),24*(pos%2),1).ravel()
        cost=[];ws=[];samples=[[] for _ in rows]
        for v,t,x,a,y in data[(pos//2)*H:(pos//2+1)*H]:
            out,err,w=model.tick(x[order],a[order],y[order])
            out=out[:,order];err=err[:,order];w=w[order]
            if v==0:assert np.array_equal(out[:,:48],out[:,48:])
            cost.append(err.T);ws.append(w)
            if t in (0,127,511,3071):
                for k in range(96):
                    if k<48:
                        p=prev[k]['blocks'][pos]['samples'][len(samples[k])]
                        np.testing.assert_array_equal(out[:2,k],np.array(p['pred'])[[0,5]])
                    samples[k].append(dict(t=t,x=[v if np.isfinite(v) else None for v in x[k]],a=a[k],
                        y=[v if np.isfinite(v) else None for v in y[k]],pred=out[:,k],w=w[k],err=err[:,k]))
        for k,(r,c,h) in enumerate(zip(rows,np.array(cost).transpose(1,0,2),np.array(ws).T)):
            b=c.reshape(24,128,5).mean(1)
            if k<48:np.testing.assert_array_equal(b[:,:2],np.array(prev[k]['blocks'][pos]['cost'])[:,[0,5]])
            r['blocks'].append(dict(cost=b,samples=samples[k],weight=h.reshape(24,128).mean(1)))
        print(pos,flush=True)
    for r in rows:
        b=np.mean([x['cost'][:4] for x in r['blocks'][2:]],(0,1))
        r.update(win=bool(b[4]<b[1]),direct=bool(b[1]<b[0]))
    return rows

def estimate(rows):
    cost=np.array([[b['cost'] for b in r['blocks'][2:]] for r in rows]).reshape(4,24,2,24,5)
    weights=np.array([[b['weight'] for b in r['blocks'][2:]] for r in rows]).reshape(4,24,2,24)
    idx=np.random.default_rng([500,2]).integers(0,24,(50000,24))
    def stat(d):
        lo,hi=np.quantile(d[idx].mean(1),[.025,.975])
        return [d.mean(),lo,hi,int((d>0).sum()),d.min(),int(d.argmin())]
    out=[]
    for p in [slice(4),slice(1),slice(-8,None),slice(24)]:
        orders=cost[:,:,:,p].mean(3)
        c=orders.mean(2)
        adv=100*(1-c[:,:,0]/c[:,:,1])
        gain=100*(1-c[:,:,[4]]/c)
        out.append(dict(cost=c.mean(1),orders=orders.mean(1),weight=weights[:,:,:,p].mean((1,2,3)),
            advantage=[stat(x) for x in adv],interaction=stat((adv[2:]-adv[:2]).mean(0)),
            effects=[[stat(d) for d in v.T] for v in [*gain,gain.mean(0)]]))
    return out
if __name__=='__main__':
    rows=run()
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
