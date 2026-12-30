from pathlib import Path
import sys,numpy as np,importlib,json
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r620.trust import stream
def data(k,insert):
    z,perm,m,g=importlib.import_module('experiments.619.run').data(k)
    g=g+[np.arange(2688,2752)]
    if insert:
        _,_,a,_,_,b=importlib.import_module('experiments.618.run').source()
        z=np.concatenate([z[:2688],a[:16384],z[2688:]])
        m=np.concatenate([m[:2688],b[:16383],b[16382:16383],m[2688:]])
        g=[i+16384 for i in g]+[np.arange(2687+i,2687+i+4096) for i in (8192,12288)]
    return z,perm,m,g
def run(k,insert):
    z,perm,m,g=data(k,insert)
    p,w,c=map(np.stack,zip(*stream(z,perm,m)))
    err=((p-z[1:,None])**2).mean(-1)
    loss=np.take_along_axis(err,m[:,None,4:],axis=2).mean(-1)
    wt=w[np.arange(len(m))[:,None],m[:,4:]].mean(1)
    samples=[]
    for ids in g:
        for t in [ids[0],ids[(loss[ids,0]-loss[ids,3]).argmax()]]:
            v=m[t,:4];h=m[t,4:];j=h[(err[t,0,h]-err[t,3,h]).argmax()]
            samples.append(dict(t=t,j=j,v=v,seen=z[t+1,v],prev=z[t],pred=p[t,:,j],target=z[t+1,j],weights=w[t,j],codes=c[t]))
    return dict(k=k,insert=insert,cost=[loss[i].mean(0) for i in g],trust=[wt[i].mean(0) for i in g],windows=[loss[i].reshape(4,1024,5).mean(1) for i in g[6:]],samples=samples,win=[loss[i,0].mean()<loss[i,3].mean() for i in g]),loss
if __name__=='__main__':
    rows=[];scores=[]
    for k in range(12):
        for s in (False,True):
            r,a=run(k,s);rows.append(r);scores.append(a)
        print(k,flush=True)
    np.save(here/'scores.npy',np.concatenate(scores))
    (here/'results.json').write_text(json.dumps(rows,default=lambda v:v.tolist(),allow_nan=False))
