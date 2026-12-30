from pathlib import Path
import json,numpy as np,sys
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r603.predict import stream
def world(k):
    r=np.random.default_rng([603,k])
    W=np.array([np.linalg.qr(r.normal(size=(8,8)))[0] for _ in range(3)])
    z=[r.normal(size=(8,8))]
    tag=np.zeros((256,8),int)
    tag[:48]=np.arange(48)[:,None]//16;tag[48:160]=np.arange(48,160)[:,None]%3
    tag[160:208]=(np.arange(160,208)[:,None]+np.arange(8))%3
    tag[208:]=r.integers(3,size=(48,8))
    for m in tag:
        for _ in range(12):z.append(.98*np.einsum('ij,ijk->ik',z[-1],W[m])+np.sqrt(1-.98**2)*r.normal(size=(8,8)))
    q=r.normal(size=(256,3,8,8,8));q/=np.linalg.norm(q,axis=-1,keepdims=True)
    return np.array(z),tag,q
def run(k):
    z,tag,q=world(k);loss=[];counts=[];history=[];samples={}
    groups=[np.r_[12:16,28:32,44:48],np.array([48]),np.arange(128,160),np.arange(160,208),np.arange(208,256)]
    for t,(p,h,prior,n) in enumerate(stream(z,tag)):
        y=z[12*t+np.array([1,4,5])]
        scores=np.einsum('hijd,hmid->hmij',q[t],p)
        truth=np.einsum('hijd,hid->hij',q[t],y)
        pick=scores.argmax(-1)
        reg=truth.max(-1)[:,None]-np.take_along_axis(truth[:,None],pick[...,None],axis=-1)[...,0]
        err=((p-y[:,None])**2).mean(-1)
        loss.append(np.stack([err.mean(-1),reg.mean(-1)],1));counts.append(n);history.append(h)
        for i,g in enumerate(groups):
            if t not in g:continue
            for j,v in enumerate([np.full(8,-t),err[0,0]-err[0,5]]):
                a=v.argmax()
                if (i,j) not in samples or samples[i,j]['val']<v[a]:
                    samples[i,j]=dict(t=t,site=a,val=v[a],x=z[12*t:12*t+5,a],prior=prior[a],ids=h[:,a],tag=tag[t,a],pred=p[:,:,a],target=y[:,a],pick=pick[:,:,a],truth=truth[:,a],q=q[t,:,a])
    cost=np.stack([np.array(loss)[g].mean(0) for g in groups])
    return dict(seed=k,cost=cost,loss=loss,counts=counts,history=history,samples=[samples[i,j] for i in range(5) for j in range(2)],win=cost[3,:2,:,0].flatten()<cost[3,:2,:,1].flatten())
def estimate(rows):
    a=np.array([r['cost'] for r in rows]);d=np.random.default_rng([603,2]).integers(0,12,(50000,12));effects=[]
    for j in [0,5,6]:
        v=a-a[...,[j]]
        def band(x):return np.quantile(x[d].mean(1),[.025,.975],axis=0)
        lo,hi=np.stack([band(u) for u in v.transpose(1,0,2,3,4)],1)
        effects.append(np.stack([v.mean(0),lo,hi,(v>0).sum(0),v.min(0),v.argmin(0)],-1))
    return [dict(cost=a.mean(0),effects=effects)]
if __name__=='__main__':
    rows=[run(k) for k in range(12)]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
