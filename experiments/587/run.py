from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r587.credit import train,lift,predict
def world(k,n,c):
    r=np.random.default_rng([587,k,n]);z=r.normal(size=(4*n,12));z[:,4:]*=1.3
    Q=np.array([np.linalg.qr(r.normal(size=(12,12)))[0] for _ in range(2)])
    sensor=(z.reshape(2,2*n,12)@Q).reshape(4*n,12)
    W=r.normal(size=(24,4))/np.sqrt(16 if c else 24)
    if c:W[:8]=0
    a=np.arange(n)
    old=r.permutation(np.vstack([np.c_[a,2*n+(a+b)%n] for b in r.permutation(n)[:8]]))
    def menus(p):return np.array([p[r.choice(len(p),16,replace=False)] for _ in range(n)])
    first=menus(old);new=menus(np.vstack([np.c_[n+a,3*n+(a+b)%n] for b in range(n)]))
    g=r.normal(size=(2*n,4))
    return z[:,:4],sensor,Q.transpose(0,2,1)[:,:,:4],W,old,np.concatenate([first,new,first]),np.concatenate([g,g[:n]]),r.normal(0,.25,(11*n,2,12)),r.normal(0,.1,(11*n,4)),r.normal(0,.25,(2*n,12))
def run(k,n,c):
    z,s,G,W,old,menus,g,noise,eps,intro=world(k,n,c)
    T=8*n;new=np.r_[n:2*n,3*n:4*n]
    truth=(lift(z[menus.reshape(-1,2)])@W).reshape(3*n,16,4)
    A=np.zeros((3*n,7,2),int);reg=np.zeros((3*n,7));pred=np.zeros((3*n,7,16,4));codes=[[] for _ in range(6)];inputs=[];match=[];angles=[]
    dist=np.mean((truth-g[:,None])**2,2)
    for b in [0,2]:
        a=slice(b*n,(b+1)*n);dist[a]=np.mean((truth[a,:,:2]-g[a,None,:2])**2,2)
    A[:,6]=menus[np.arange(3*n),dist.argmin(1)];pred[:,6]=truth
    for m in range(6):
        h=np.zeros_like(s);counts=np.full(len(s),1.1)
        p=np.zeros((11*n,2),int);p[:T]=old
        Y=np.zeros((11*n,4));Y[:T]=lift(z[old])@W+eps[:T]
        for t in range(1,11*n):
            ij=p[t-1]
            h[ij]+=(s[ij]+noise[t-1]-h[ij])/(counts[ij,None]+1);counts[ij]+=1
            a=t-T
            if a<0:continue
            if a==n:h[new]=(s[new]+intro)/2.1;counts[new]+=1
            if a%32==0:
                shared=m==0 and a==n
                fits=train(h,p[:t-5],Y[:t-5],G,range(6) if shared else [m]);model=fits[m]
                if shared:
                    for i in range(6):
                        f=predict(h,menus[n:2*n].reshape(-1,2),fits[i])[0]
                        match.append(np.mean((f-truth[n:2*n].reshape(-1,4))**2))
                        angles.append(np.sum((G.transpose(0,2,1)@fits[i][0])**2,(1,2))/4)
            v=menus[a];d=4 if n<=a<2*n else 2
            y,u=predict(h,v,model);pred[a,m]=y;codes[m].append(u)
            if not m:inputs.append(h[v].copy())
            j=np.mean((y[:,:d]-g[a,:d])**2,1).argmin()
            A[a,m]=p[t]=v[j];Y[t]=truth[a,j]+eps[t];reg[a,m]=dist[a,j]-dist[a].min()
    cost=np.vstack([reg.reshape(3,n,7).mean(1),match+[0.]])
    samples=[]
    for b in range(3):
        for a in [b*n,b*n+reg[b*n:(b+1)*n,0].argmax()]:
            samples.append(dict(t=T+a,menu=menus[a],goal=g[a],dims=4 if b==1 else 2,actual=truth[a],preds=pred[a],codes=[q[a] for q in codes],inputs=inputs[a],choices=np.all(menus[a,None]==A[a,:,None],2).argmax(1),regret=reg[a]))
    return dict(seed=k,n=n,c=c,cost=cost,reg=reg,actions=A,angles=angles,samples=samples,win=[cost[1,0]<cost[1,j] for j in [1,2,4]])
def estimate(rows):
    draws=np.random.default_rng([587,2]).integers(0,12,(50000,12))
    out=[]
    for i in range(0,len(rows),12):
        group=rows[i:i+12];a=np.array([r['cost'] for r in group])
        effects=[]
        for j in [0,5,1]:
            d=a-a[:,:,[j]]
            lo,hi=np.percentile(d[draws].mean(1),[2.5,97.5],axis=0)
            effects.append(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1))
        out.append(dict(cost=a.mean(0),effects=effects))
    return out
if __name__=='__main__':
    rows=[run(k,n,c) for c in (0,1) for n in (32,128) for k in range(12)]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

