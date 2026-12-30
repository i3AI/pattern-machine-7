from pathlib import Path
import json,sys,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r577.select import learn
old=importlib.import_module('experiments.576.run')
def world(k,d):
    (X,_,_,_,_,L,a,show),y,port=old.world(k,d)
    z=np.random.default_rng([576,k,d]).choice([-1.,1.],(len(y),d))[:,:12]
    rng=np.random.default_rng([577,k,d])
    U=np.linalg.qr(rng.normal(size=(12,12)))[0]
    clean=z@U;E=clean+rng.normal(0,.6,clean.shape)
    fixed=np.linalg.qr(rng.normal(size=(12,4)))[0]
    return (X,E,a,L,show,fixed,U[:4].T),clean,y,port
def run(k,d):
    data,clean,y,port=world(k,d)
    X,E,a,L,show,fixed,known=data
    out,p,v,frames=learn(*data)
    loss=np.stack([(out-y[:,None])**2,abs(y[:,None])-np.where(out>=0,1,-1)*y[:,None]],1)
    masks=old.windows(port,show);cost=[];examples=[];counts=[]
    for mask in masks:
        cost.extend(loss[mask].mean(0));counts.append(mask.sum())
        for t in [np.flatnonzero(mask)[0],np.where(mask,loss[:,0,0],-1).argmax()]:
            U=frames[t//32*32]
            examples.append(dict(t=t,x=X[t].reshape(2,d)[int(port[t])],p=p[t],v=v[t],current=p[t]@U,past=v[t]@U,out=out[t],target=y[t],early=clean[t],read=E[t],action=a[t],late=L[t],visible=show[t]))
    cost=np.array(cost)
    overlap=[((frames[t].transpose(0,2,1)@known)**2).sum((1,2))/4 for t in [1024,2048,2560]]
    return dict(seed=k,d=d,cost=cost,counts=counts,examples=examples,out=out,target=y,overlap=overlap,win=[cost[i,0]<cost[i,4] for i in (4,10)])

def estimate(rows):
    draws=np.random.default_rng([577,2]).integers(0,12,(50000,12))
    out=[]
    for i in range(0,len(rows),12):
        group=rows[i:i+12];a=np.array([r['cost'] for r in group])
        effects=[]
        for j in [0,1,3,4]:
            d=a-a[:,:,[j]]
            lo,hi=np.percentile(d[draws].mean(1),[2.5,97.5],axis=0)
            effects.append(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1))
        out.append(dict(cost=a.mean(0),effects=effects))
    return out
if __name__=='__main__':
    rows=[run(k,d) for d in (16,64) for k in range(12)]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

