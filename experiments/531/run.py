from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r531.channel import predict,pack
sys.path.insert(0,str(here.parent/'525'))
from source import load
images,_=load()
def world(k):
    r=np.random.default_rng([531,k])
    Q=np.linalg.qr(r.normal(size=(4,4)))[0]
    frames=[]
    for j in range(4):
        for a in range(8):
            if (j+k)%2==0:
                y=images[k,48*(j//2)+a]/255
                u,v=r.choice([(u,v) for u in (-1,0,1) for v in (-1,0,1) if u or v])
                frames.extend(np.roll(y,(u*t,v*t),(0,1)) for t in range(24))
            else:
                y=(r.random((14,14))<.06).astype(int)
                for t in range(24):
                    frames.append(y==1)
                    near=sum(np.roll((y==1).astype(int),s,axis) for s in (-1,1) for axis in (0,1))
                    y=np.where(y==0,near>0,(y+1)%5)
    f=np.array(frames);src=np.concatenate([.36*f[...,None],r.uniform(-1,1,(*f.shape,3))*[.36,.2,.055]],-1)
    return .5*(src-src.mean((1,2),keepdims=True))@Q.T,Q[:,0]
def groups(k):
    ids=np.arange(4*192);v=ids//192;first=ids%192<24
    return [np.flatnonzero(b&(ids%24>0)&(ids%24<23)) for b in [*[v==j for j in range(4)],*[(v==j)&first for j in range(4)],v>=2,v==2+k%2,v==3-k%2,(v>=2)&first]]
def side(y):
    a=((y-.5)**2).reshape(*y.shape[:-2],28,2,14).sum((-3,-1))
    return np.sign(a[...,0]-a[...,1])
def run(k):
    x,q=world(k);y=pack(x)+.5
    p,d,z,h=predict(x,k)
    assert min(y.min(),z.min())>=0 and max(y.max(),z.max())<=1
    loss=((p[:-1]-y[1:,None])**2).mean((2,3))
    acc= .5+.5*side(p[:-1])*side(y[1:,None])
    G=groups(k);align=abs(d@q)
    cost=np.array([loss[g].mean(0) for g in G])
    f=G[8];fail=f[np.argmax(loss[f,0]-loss[f,1])]
    samples=[dict(t=int(t),prev=y[t-1],x=y[t],input=z[t],sent=h[t],axes=d[t],out=p[t],target=y[t+1],cost=loss[t]) for t in [14,206,398,590,fail]]
    return dict(seed=k,cost=cost,accuracy=[acc[g].mean(0) for g in G],alignment=[align[g].mean(0) for g in G],samples=samples,loss=loss,correct=acc,win=cost[8,0]<cost[8])
def estimate(rows):
    idx=np.random.default_rng([531,2]).integers(0,12,(50000,12))
    def stat(v):
        lo,hi=np.quantile(v[idx].mean(1),[.025,.975])
        return [v.mean(),lo,hi,int(sum(v>0)),v.min(),int(v.argmin())]
    c=np.array([r['cost'] for r in rows])
    return dict(cost=c.mean(0),accuracy=np.mean([r['accuracy'] for r in rows],0),alignment=np.mean([r['alignment'] for r in rows],0),effects=[[stat(100*(1-x[:,0]/v)) for v in x.T] for x in c.transpose(1,0,2)])
if __name__=='__main__':
    rows=[run(k) for k in range(12)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

