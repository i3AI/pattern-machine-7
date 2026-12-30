from pathlib import Path
import json,sys,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r496.trust import Trust
N=20480
def draws(k):
    rng=np.random.default_rng([498,k])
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
from pm7.integrated.r498.action import read,plan,paths
import itertools
start=11904
U=np.array([(a*np.eye(8)[i]+b*np.eye(8)[j])/np.sqrt(2) for i,j in itertools.combinations(range(8),2) for a,b in itertools.product([-1,1],repeat=2)])
def stream():
    data=[draws(k) for k in range(24)]
    M,T,L,ix,a,x,noise,mask=map(np.stack,zip(*data))
    s=np.tile(x,(2,1,1))
    idx=np.arange(24)
    m=Bank(48,np.arange(48))
    prev=np.tile(np.where(mask[:,0],x,np.nan),(2,1))
    for t in range(start+4096):
        j=(t-start)//1024
        h=max(0,(t-3712)//2048+1)
        laws=[h,h] if j<0 else [j+1,j+5]
        z=T[idx,np.array(laws)[:,None],ix[:,t]]
        u=a[:,t]
        s=.68*s+.12*np.roll(s,1,2)+np.einsum('bij,bj->bi',M,u)+.55*u.sum(1)[:,None]*np.einsum('dbij,dbj->dbi',z,s)+noise[:,t]
        y=s if j<0 else np.einsum('bij,dbj->dbi',L[:,j],s)
        obs=np.where(mask[:,t+1],y,np.nan).reshape(48,8)
        m.tick(prev,np.tile(u,(2,1)),obs)
        prev=obs
        if t+1==start:
            for q in (m.base.W,m.base.s.B,prev):np.testing.assert_array_equal(q[:24],q[24:])
        age=(t-start)%1024+1
        if j>=0 and age in (128,512,960):yield m,j,age,data

def probes(k,j,d,data):
    M,T,L=data[:3]
    T=T[j+1+4*d];L=L[j]
    r=np.random.default_rng([498,k,2,j])
    u=U[r.choice(112,4,replace=False)]
    q=.3*r.normal(size=(32,8))
    for _ in range(24):
        i=r.integers(8,size=32);b=r.choice([-1,1],(32,1))
        q=.68*q+.12*np.roll(q,1,1)+b*(M.T[i]+.55*np.einsum('bij,bj->bi',T[i],q))+.08*r.normal(size=q.shape)
    mask=r.random(q.shape).argsort(1).argsort(1)>=2
    target=r.integers(256,size=32)
    noise=.08*r.normal(size=(32,4,8))
    return M,T,L,u,q,mask,target,noise

def evaluate(inputs,models):
    M,T,L,u,q,mask,target,noise=inputs
    x=np.where(mask,q@L.T,0)
    A=.68*np.eye(8)+.12*np.roll(np.eye(8),1,axis=0)+.55*np.einsum('ki,ijh->kjh',u,T)
    b=u@M.T
    idx=np.arange(32)
    goal=paths(q,A,b,4)[idx,target]
    actual=paths(q,A,b,4,noise)
    costs=((actual-goal[:,None])**2).sum(2)
    choice,pred=plan(x,goal@L.T,u,*models)
    loss=costs[idx,choice]
    avg=np.r_[loss.mean(1),costs.mean(),costs[idx,target].mean()]
    score=100*(avg[-2]-avg[:5])/(avg[-2]-avg[-1])
    samples=[]
    for i in [0,int((loss[3]-loss[0]).argmax())]:
        samples.append(dict(i=i,x=x[i],goal=goal[i]@L.T,target=target[i],choice=choice[:,i],pred=pred[:,i],actual=actual[i,choice[:,i]]@L.T,loss=loss[:,i]))
    return dict(score=score,choice=choice,cost=avg,samples=samples,w=models[2],commands=u)
def run():
    rows=[dict(seed=k%24,novel=k//24,blocks=[]) for k in range(48)]
    for m,j,t,data in stream():
        for n,r in enumerate(rows):
            k=n%24
            r['blocks'].append(evaluate(probes(k,j,n//24,data[k]),read(m,n)))
        print(j,t,flush=True)
    for r in rows:
        v=np.array([b['score'] for b in r['blocks']]).reshape(4,3,5)[:,1:].mean((0,1))
        r.update(win=bool(v[3]>v[0]),persist=bool(v[4]>v[3]))
    return rows

def estimate(rows):
    arr=np.array([[b['score'] for b in r['blocks']] for r in rows]).reshape(2,24,4,3,5)
    idx=np.random.default_rng([498,3]).integers(0,24,(50000,24))
    def stat(d):
        lo,hi=np.quantile(d[idx].mean(1),[.025,.975])
        return [d.mean(),lo,hi,int((d>0).sum()),d.min(),int(d.argmin())]
    out=[]
    for p in [slice(1,3),slice(1),slice(1,2),slice(2,3)]:
        c=arr[:,:,:,p].mean((2,3))
        dif=c[:,:,[3]]-c
        dif[:,:,4]*=-1
        out.append(dict(score=c.mean(1),effects=[[stat(d) for d in a.T] for a in [*dif,dif[0]-dif[1]]]))
    return out
if __name__=='__main__':
    rows=run()
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
