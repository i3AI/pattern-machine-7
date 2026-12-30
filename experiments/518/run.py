from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r518.feedback import predict
def world(k):
    r=np.random.default_rng([518,k])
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
    x,y,_,_,_,T,windows,rule,view=world(k)
    p,w,z,f,rel=predict(x,y,T)
    loss=((p-y[:,None])**2).mean(2)
    cost=np.stack([loss[a].mean(0) for a in windows])
    ex=[]
    for j in [0,3,5,-1]:
        i=np.flatnonzero(windows[j])[0] if j>=0 else np.where(windows[5],loss[:,0]-loss[:,1],-np.inf).argmax()
        t=i//8*8
        ex.append(dict(t=int(i),start=int(t),rule=int(rule[i]),view=int(view[i]),x=x[i],target=y[i],out=p[i],w=w[i],features=z[i],fits=f[i],prior=rel[t//8-4,0],commands=x[t-32:t],history=y[t-32:t]))
    return dict(seed=k,cost=cost,samples=ex,win=bool(cost[0,0]<cost[0,1]),new=bool(cost[5,0]<cost[5,1]))
def estimate(rows):
    idx=np.random.default_rng([518,2]).integers(0,24,(50000,24))
    def stat(d):
        lo,hi=np.quantile(d[idx].mean(1),[.025,.975])
        return [d.mean(),lo,hi,int((d>0).sum()),d.min(),int(d.argmin())]
    a=np.array([r['cost'] for r in rows])
    return dict(cost=np.mean([r['cost'] for r in rows],0),effects=[[stat(v) for v in (100*(1-w[:,:1]/w)).T] for w in a.transpose(1,0,2)])
if __name__=='__main__':
    rows=[run(k) for k in range(24)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

