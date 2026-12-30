from pathlib import Path
import json,sys,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r576.context import network
def world(k,d):
    rng=np.random.default_rng([576,k,d])
    h=rng.choice([-1.,1.],(3072,d))
    z=h[:,:4];m=np.zeros_like(z)
    for t in range(1,len(z)):m[t]=.75*m[t-1]+np.sqrt(1-.75**2)*z[t-1]
    A=np.linalg.qr(rng.normal(size=(d,d)))[0]
    b=np.arange(d);B=np.sqrt(2/d)*np.cos(np.pi*b[:,None]*(b+.5)/d)
    B[0]/=np.sqrt(2);B=B[rng.permutation(d)]
    t=np.arange(len(h));port=((t>=1024)&(t<2048))|(t>=2560)
    X=np.c_[(h@A)*(~port[:,None]),(h@B)*port[:,None]]
    R=X@np.vstack([np.linalg.qr(rng.normal(size=(d,4)))[0] for _ in range(2)])
    E=z+rng.normal(0,.6,z.shape)
    y=(z[:,0]*m[:,1]-z[:,1]*m[:,0]+z[:,2]*m[:,3]+z[:,3]*m[:,2])/2
    a=rng.choice([-1,1],len(y));L=a*y+rng.normal(0,.15,len(y))
    show=(~port)&~((z[:,0]>0)&np.r_[False,z[:-1,1]>0])
    return (X,R,z,m,E,L,a,show),y,port
def windows(port,show):
    t=np.arange(len(port))
    return [(t>=l)&(t<r) for l,r in [(512,1024),(1024,1152),(1536,2048),(2048,2176),(2560,3072)]]+[(t>=512)&~port&~show]
def run(k,d):
    data,y,port=world(k,d)
    X,R,z,m,E,L,a,show=data
    result=list(network(*data))
    out=np.array([v[2] for v in result])
    loss=np.stack([(out-y[:,None])**2,abs(y[:,None])-np.where(out>=0,1,-1)*y[:,None]],1)
    masks=windows(port,show);cost=[];examples=[];counts=[]
    for mask in masks:
        cost.extend(loss[mask].mean(0));counts.append(mask.sum())
        for t in [np.flatnonzero(mask)[0],np.where(mask,loss[:,0,0],-1).argmax()]:
            p,F,o,r=result[t]
            examples.append(dict(t=t,x=X[t].reshape(2,d)[int(port[t])],p=p,F=F[:,:8],out=o,repeat=r,action=a[t],target=y[t],early=z[t],read=E[t],late=L[t],visible=show[t]))
    cost=np.array(cost)
    return dict(seed=k,d=d,cost=cost,counts=counts,examples=examples,out=out,target=y,win=[cost[i,0]<cost[i,1] for i in (4,10)])

def estimate(rows):
    draws=np.random.default_rng([576,2]).integers(0,12,(50000,12))
    out=[]
    for i in range(0,len(rows),12):
        group=rows[i:i+12];a=np.array([r['cost'] for r in group])
        effects=[]
        for j in [0,1,6]:
            d=a-a[:,:,[j]]
            lo,hi=np.percentile(d[draws].mean(1),[2.5,97.5],axis=0)
            effects.append(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1))
        out.append(dict(cost=a.mean(0),effects=effects))
    return out
if __name__=='__main__':
    rows=[run(k,d) for d in (16,64) for k in range(12)]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

