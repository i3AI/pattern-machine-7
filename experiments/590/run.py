from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r590.control import fit_control,local,predict
from pm7.integrated.r588.send import lift
end=17408
def stream(k):
    r=np.random.default_rng([590,k])
    def orth(d):return np.linalg.qr(r.normal(size=(12,d)))[0]
    Q=[orth(12) for j in range(4)]
    M=[r.normal(size=(16,12))/4 for j in range(2)]
    G=[orth(4) for j in range(2)];W=r.normal(size=(16,4))/4
    R=np.array([[orth(8),orth(8)] for _ in range(3)])
    def batch(n):
        z=r.normal(size=(n,4,12));z[:,:,4:]*=1.3
        x=np.stack([z[:,j]@Q[j] for j in range(4)],1)+r.normal(0,.25,z.shape)
        b=np.stack([lift(z[:,j*2:j*2+2,:4])[:,8:]@M[j] for j in range(2)],1)
        y=lift(np.stack([b[:,j]@G[j] for j in range(2)],1))[:,8:]@W
        return x,b,y
    yield R,batch(1024),r.normal(0,.1,(end,2,12)),r.normal(0,.1,(end,4)),batch(4096),r.normal(size=(256,4))
    for _ in range(32):yield batch(8192),r.normal(size=(512,4))
def score(out,truth,g):
    d=np.mean((truth.reshape(-1,16,4)-g[:,None])**2,2)
    pick=[np.mean((p.reshape(-1,16,4)-g[:,None])**2,2).argmin(1) for p in out]
    pick=np.stack(pick+[np.zeros(len(g),int),d.argmin(1)],1)
    return pick,d[np.arange(len(g))[:,None],pick]-d.min(1)[:,None]
def run(k):
    it=stream(k);R,(x,b,y),e,f,probe,pg=next(it)
    histories=[]
    for j in range(3):
        X=np.zeros((end,4,12));B=np.zeros((end,2,12));Y=np.zeros((end,4))
        X[:1024]=x;B[:1024]=b+e[:1024];Y[:1024]=y+f[:1024]
        histories.append((X,B,np.zeros_like(B),Y))
    choices=[];loss=[];probes=[];samples={};frozen=None
    for t,((x,b,y),g) in zip(range(1024,end,512),it):
        joint=5120<=t<13312;stage=0 if t<5120 else 1 if joint else 2
        models=[]
        for j,h in enumerate(histories):
            if j==1 and frozen is not None:m=frozen
            else:m=fit_control(*h,R,t,'wide' if j==2 else 'send')
            if j==1 and t==5120:frozen=m
            models.append(m)
        if t in [5120,13312]:
            px,pb,py=probe
            u=[predict(px,m) for m in models]
            probes.extend([score([local(h) for h,v in u],local(pb),pg)[1],score([v for h,v in u],py,pg)[1]])
        u=[predict(x,m) for m in models]
        truth=y if joint else local(b);out=[v if joint else local(h) for h,v in u]
        pick,reg=score(out,truth,g);choices.append(pick);loss.append(reg)
        for j,(X,B,H,Y) in enumerate(histories):
            ids=16*np.arange(512)+pick[:,j];sl=slice(t,t+512)
            X[sl]=x[ids];B[sl]=b[ids]+e[sl];Y[sl]=y[ids]+f[sl];H[sl]=u[j][0][ids]
        for a,i in enumerate([0,reg[:,0].argmax()]):
            key=stage,a
            if key in samples and (not a or samples[key]['regret'][0]>=reg[i,0]):continue
            v=slice(16*i,16*i+16)
            samples[key]=dict(t=t+i,menu=np.arange(64).reshape(16,4),goal=g[i],dims=4,actual=truth[v],preds=[p[v] for p in out]+[truth[v]],inputs=x[v],choices=pick[i],regret=reg[i],early=[h[v] for h,_ in u],target=b[v])
    L=np.stack(loss).mean(1);p=np.array(probes).mean(1)
    cost=np.stack([L[:8].mean(0),L[8:12].mean(0),L[20:24].mean(0),L[24:].mean(0),*p,p[2]-p[0],p[1]-p[3]])
    return dict(seed=k,cost=cost,blocks=L,probes=probes,choices=[''.join(format(i,'x') for i in a) for a in np.vstack(choices).T],samples=[samples[i,j] for i in range(3) for j in range(2)],win=[cost[2,0]<cost[2,j] for j in [1,2,3]])
def estimate(rows):
    draws=np.random.default_rng([590,2]).integers(0,12,(50000,12))
    out=[]
    for i in range(0,len(rows),12):
        group=rows[i:i+12];a=np.array([r['cost'] for r in group])
        effects=[]
        for j in [0,1,4]:
            d=a-a[:,:,[j]]
            lo,hi=np.percentile(d[draws].mean(1),[2.5,97.5],axis=0)
            effects.append(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1))
        out.append(dict(cost=a.mean(0),effects=effects))
    return out
if __name__=='__main__':
    rows=[run(k) for k in range(12)]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

