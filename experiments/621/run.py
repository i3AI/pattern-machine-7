from pathlib import Path
import sys,numpy as np,json,importlib
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r621.state import Unit
data=importlib.import_module('experiments.620.run').data
def prepare(k):
    z,p,m,g=data(k,True)
    clean,_,order,_=data(k,False)
    donor=Unit(z[0])
    for t in range(2687):donor.step(t,z[t],z[t+1],p,m[t])
    live=donor.fork(donor,0);live.W=donor.W.copy()
    donor.step(2687,clean[2687],clean[2688],p,order[2687])
    for t in range(2687,19072):live.step(t,z[t],z[t+1],p,m[t])
    return live,donor,z,p,m,g[:6]
def run(k):
    live,donor,z,p,m,g=prepare(k)
    start=19072
    arms=[]
    for a in range(8):
        u=live.fork(donor,a)
        arms.append(tuple(map(np.stack,zip(*(u.step(t,z[t],z[t+1],p,m[t]) for t in range(start,len(m)))))))
    pred,O,B,w=[np.stack(v,axis=1) for v in zip(*arms)]
    y=z[start+1:]
    best=((O-y[:,None,:,None])**2).mean(-1).min(-1)
    err=np.concatenate([((pred-y[:,None,None])**2).mean(-1),best[:,:,None]],2)
    loss=np.take_along_axis(err,m[start:,None,None,4:],axis=3).mean(3)
    groups=[i-start for i in g]
    cases=[]
    for ids in groups:
        for i in (ids[0],ids[(loss[ids,0,0]-loss[ids,7,0]).argmax()]):
            t=i+start;v=m[t,:4];h=m[t,4:]
            j=h[(err[i,0,0,h]-err[i,7,0,h]).argmax()]
            cases.append(dict(t=t,j=j,v=v,prev=z[t],seen=z[t+1,v],target=y[i,j],pred=pred[i,:,:,j],opts=O[i,:,j],prob=B[i,:,j],weights=w[i,:,j]))
    cost=np.stack([loss[i].mean(0) for i in groups])
    return dict(k=k,cost=cost,samples=cases,win=cost[:,:,0]<cost[:,0:1,0]),loss
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:
        out=[]
        for r in ex.map(run,range(12)):
            print(r[0]['k'],flush=True);out.append(r)
    rows,scores=zip(*out)
    np.save(here/'scores.npy',np.stack(scores))
    (here/'results.json').write_text(json.dumps(rows,default=lambda v:v.tolist(),allow_nan=False))
