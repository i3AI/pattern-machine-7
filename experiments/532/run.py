from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r532.clocks import network,pack
sys.path.insert(0,str(here.parent/'525'))
from source import load
images,_=load()
def world(k):
    r=np.random.default_rng([532,k]);Q=np.linalg.qr(r.normal(size=(4,4)))[0]
    frames=[]
    for a in [*range(8),*range(48,64),*range(8,16)]:
        y=images[k,a]/255
        u,v=r.choice([(u,v) for u in (-1,0,1) for v in (-1,0,1) if u or v])
        f=r.choice([-.3,.3],(14,14))
        for t in range(24):
            if t:f=np.where(r.random(f.shape)<.55,f,r.choice([-.3,.3],f.shape))
            frames.append(np.dstack([f,.3*np.roll(y,(u*(t//4),v*(t//4)),axis=(0,1)),r.uniform(-1,1,(14,14,2))*[.21,.06]]))
    src=np.array(frames)
    return .5*(src-src.mean((1,2),keepdims=True))@Q.T,Q
def run(k):
    x,Q=world(k);p,paths,axes=network(x,k)
    idx=np.arange(192).reshape(32,6)[:,:5].ravel()
    delta=p[idx]-x[4*idx+4,None]
    loss=(delta**2).mean((2,3,4));parts=((delta@Q)**2).mean((2,3))
    align=abs(np.stack([axes[0][4*idx+3],axes[1][idx],axes[3][4*idx+3],axes[4][idx]],1)@Q)
    assert max(abs(p).max(),abs(x).max(),max(abs(v-.5).max() for a in paths for v in a[:2]))<=.5
    def summary(a):return np.array([v.mean(0) for v in (a,a[:40],a[40:120],a[120:],a[40:])])
    cost=summary(loss);samples=[]
    for j in [8,43,128,40+np.argmax(loss[40:,0]-loss[40:,1])]:
        i=idx[j];t=4*i+3;I=[t,i,i,t,i]
        samples.append(dict(t=int(t),x=pack(x[[t-3,t,t+1]])+.5,out=pack(p[i])+.5,cost=loss[j],
        axes=[a[b] for a,b in zip(axes,I)],input=[a[0][b] for a,b in zip(paths,I)],sent=[a[1][b] for a,b in zip(paths,I)]))
    return dict(seed=k,cost=cost,values=loss,components=summary(parts),alignment=summary(align),samples=samples,win=cost[-1,0]<cost[-1])
def estimate(rows):
    idx=np.random.default_rng([532,2]).integers(0,12,(50000,12))
    def stat(v):
        lo,hi=np.quantile(v[idx].mean(1),[.025,.975])
        return [v.mean(),lo,hi,int(sum(v>0)),v.min(),int(v.argmin())]
    c=np.array([r['cost'] for r in rows])
    return dict(cost=c.mean(0),components=np.mean([r['components'] for r in rows],0),alignment=np.mean([r['alignment'] for r in rows],0),effects=[[stat(100*(1-x[:,0]/v)) for v in x.T] for x in c.transpose(1,0,2)])
if __name__=='__main__':
    rows=[run(k) for k in range(12)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))


