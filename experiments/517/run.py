from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r517.relations import steps
def world(k):
    r=np.random.default_rng([517,k])
    def rot():
        q,a=np.linalg.qr(r.normal(size=(8,8)));return q*np.sign(a.diagonal())
    D=np.stack([rot()*np.array([.25,.35,.5,.7,1,1.3,1.6,2]) for _ in range(5)])
    R=np.stack([rot() for _ in range(5)])
    visits=[]
    for j in range(12):
        if j==10:visits.extend([(4,4,12)]*4)
        ids=r.permutation(4)
        while visits and visits[-1][0]==ids[0]:ids=r.permutation(4)
        visits.extend((i,(i+int(8<=j<10))%4,j) for i in ids)
    lengths=r.integers(81,144,len(visits))
    rule,view,phase=np.repeat(visits,lengths,axis=0).T
    age=np.concatenate([np.arange(l) for l in lengths]);n=len(age)
    def unit(*shape):
        v=r.normal(size=(*shape,8));return v/np.linalg.norm(v,axis=-1,keepdims=True)
    x=unit(n);m=D[rule]@R[view].transpose(0,2,1)
    def outcome(v):return np.einsum('ti,tij->tj',v,m)+r.normal(0,.08,(n,8))
    y=outcome(x);z=unit(n);other=outcome(z)
    probes=unit(n,16,3)
    H=D[rule]@D[rule].transpose(0,2,1)
    early=(age>=8)&(age<32)
    windows=[(phase==8)&early,phase==8,(phase==9)&early,(phase==10)&early,(phase==6)|(phase==7),phase==12]
    return x,y,z,other,probes,H,windows,rule,view
def run(k):
    x,y,z,other,q,H,windows,rule,view=world(k)
    n=len(x);M=np.zeros((n,8,8,8));M[:,7]=H
    log={}
    for t,p,h,a in steps(x,y):
        M[t:t+8,:6]=p
        idx=((H[t:t+8,None]-h)**2).sum((2,3)).argmin(1)
        M[t:t+8,6]=h[idx];log[t]=a
    u=q[:,:,1:]-q[:,:,:1]
    v=u.reshape(n,32,8)
    ds=np.sum((v[:,None]@M)*v[:,None],axis=-1).reshape(n,8,16,2)
    picks=ds.argmin(-1);ok=picks==picks[:,7:8]
    f=np.einsum('ti,tmij,tj->tm',x,M,z);g=(y*other).sum(1)
    acc=np.stack([ok[w].mean((0,2)) for w in windows])
    cost=np.stack([((f[w]-g[w,None])**2).mean(0) for w in windows])
    samples=[]
    for w in [windows[4],windows[0],windows[3],windows[0]]:
        i=np.flatnonzero(w)[0] if len(samples)<3 else np.where(w,(ok[:,2]-ok[:,0].astype(int)).sum(1),-100).argmax()
        j=int(np.argmax(ok[i,2]>ok[i,0]));t=i//8*8
        samples.append(dict(t=int(i),start=int(t),rule=int(rule[i]),view=int(view[i]),commands=q[i,j],dist=ds[i,:,j],x=x[i],z=z[i],out=f[i],target=g[i],recent=x[i]@log[t]['w'],short=x[i]@log[t]['short'],raw=x[i]@log[t]['raw'],actual=y[i],history=x[t-32:t],responses=y[t-32:t],info=log[t]))
    return dict(seed=k,acc=acc,cost=cost,samples=samples,counts=log[max(log)]['counts'],win=bool(acc[0,0]>acc[0,1]),ret=bool(acc[3,0]>acc[3,1]))
def estimate(rows):
    idx=np.random.default_rng([517,2]).integers(0,24,(50000,24))
    def stat(d):
        lo,hi=np.quantile(d[idx].mean(1),[.025,.975])
        return [d.mean(),lo,hi,int((d>0).sum()),d.min(),int(d.argmin())]
    a=np.array([r['acc'] for r in rows])
    return dict(acc=a.mean(0),cost=np.mean([r['cost'] for r in rows],0),effects=[[stat(v) for v in (100*(w[:,:1]-w)).T] for w in a.transpose(1,0,2)])
if __name__=='__main__':
    rows=[run(k) for k in range(24)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
