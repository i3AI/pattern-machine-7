from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r533.residual import network,pack
sys.path.insert(0,str(here.parent/'525'))
from source import load
images,_=load()
import importlib
world=importlib.import_module('experiments.532.run').world
def run(k):
    x,Q=world(k);p,paths,slow,prior,read=network(x,k)
    idx=np.arange(192).reshape(32,6)[:,:5].ravel()
    delta=p[idx]-x[4*idx+4,None]
    loss=(delta**2).mean((2,3,4));parts=((delta@Q)**2).mean((2,3))
    def summary(a):return np.array([v.mean(0) for v in (a,a[:40],a[40:120],a[120:],a[40:])])
    cost=summary(loss);samples=[]
    for j in [8,43,128,40+np.argmax(loss[40:,0]-loss[40:,4])]:
        i=idx[j];t=4*i+3;I=[t,i,i,i,i,t]
        samples.append(dict(t=int(t),x=pack(x[[t-3,t,t+1]])+.5,out=pack(p[i])+.5,cost=loss[j],prior=pack(prior[t]) [0]+.5,
        axes=[a[2][b] for a,b in zip(paths,I)],input=[a[0][b] for a,b in zip(paths,I)],sent=[a[1][b] for a,b in zip(paths,I)],probe=[*read[i][0],read[i][1]]))
    return dict(seed=k,cost=cost,values=loss,components=summary(parts),samples=samples,win=cost[-1,0]<cost[-1],bounds=[p.min(),p.max(),min(a[0].min() for a in paths),max(a[0].max() for a in paths)])
def estimate(rows):
    idx=np.random.default_rng([533,2]).integers(0,12,(50000,12))
    def stat(v):
        lo,hi=np.quantile(v[idx].mean(1),[.025,.975])
        return [v.mean(),lo,hi,int(sum(v>0)),v.min(),int(v.argmin())]
    c=np.array([r['cost'] for r in rows])
    return dict(cost=c.mean(0),components=np.mean([r['components'] for r in rows],0),effects=[[[stat(100*(1-x[:,i]/v)) for v in x.T] for i in (0,1,2,5,6,7)] for x in c.transpose(1,0,2)])
if __name__=='__main__':
    rows=[run(k) for k in range(12)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))



